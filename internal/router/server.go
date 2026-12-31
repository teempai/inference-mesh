package router

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/cluster"
	"github.com/teempai/inference-mesh/internal/policy"
)

// Version is the inference-mesh router build version.
const Version = "0.3.0"

// AdminController is optionally implemented by the daemon to mutate fleet
// membership/trust state through admin endpoints.
type AdminController interface {
	Approve(nodeID string, tags []string) error
	Revoke(nodeID string) error
	Drain(nodeID, reason string) error
	Undrain(nodeID string) error
}

// Config configures a Server.
type Config struct {
	Policy     *Policy
	PolicyPath string
	Provider   FleetProvider
	Upstream   Upstream
	Prefix     *PrefixTable
	Admin      AdminController
	AdminKey   string
	ClientKeys []string
	Version    string
	PrefixMax  int
	// ClusterStatus exposes live cluster/leader state in introspect/status.
	ClusterStatus func() cluster.Status
	// GatewayURL advertises this node's local OpenAI gateway base URL.
	GatewayURL string
	// SpecDec enables live cross-node speculative decoding on the request path.
	SpecDec SpecDecBackend
	// ColdStartLoader optionally loads catalog-runnable but unloaded models on demand.
	ColdStartLoader ColdStartLoader
	// ColdStartTimeout bounds on-demand readiness waiting; defaults to DefaultColdStartTimeout.
	ColdStartTimeout time.Duration
	// SupervisorStatus optionally reports live managed engine status in /v1/introspect.
	SupervisorStatus func() any
	// RequestHooks optionally wires request start/end/use events into the
	// daemon supervisor for active-stream/P0 eviction protection.
	RequestHooks RequestHooks
}

// Metrics tracks aggregate router counters.
type Metrics struct {
	mu             sync.Mutex
	Requests       int64
	Errors         int64
	Successes      int64
	Superseded     int64
	Preempted      int64
	Deadlines      int64
	NoCapacity     int64
	ByLane         map[string]int64
	ByStatus       map[int]int64
	RequestHistory []RequestRecord
}

// RequestRecord is a bounded recent-request diagnostic entry.
type RequestRecord struct {
	At         time.Time `json:"at"`
	Lane       string    `json:"lane"`
	Capability string    `json:"capability"`
	Node       string    `json:"node,omitempty"`
	Status     int       `json:"status"`
	PrefixHit  bool      `json:"prefix_hit"`
	Tokens     int       `json:"tokens,omitempty"`
	Cached     int       `json:"cached_tokens,omitempty"`
	QueueMs    int64     `json:"queue_ms"`
	LatencyMs  int64     `json:"latency_ms"`
}

func newMetrics() *Metrics {
	return &Metrics{ByLane: map[string]int64{}, ByStatus: map[int]int64{}}
}

func (m *Metrics) record(rec RequestRecord) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Requests++
	m.ByLane[rec.Lane]++
	m.ByStatus[rec.Status]++
	if rec.Status >= 200 && rec.Status < 300 {
		m.Successes++
	}
	if len(m.RequestHistory) < 100 {
		m.RequestHistory = append(m.RequestHistory, rec)
	} else {
		copy(m.RequestHistory, m.RequestHistory[1:])
		m.RequestHistory[len(m.RequestHistory)-1] = rec
	}
}

func (m *Metrics) bumpError(kind string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Errors++
	switch kind {
	case "superseded":
		m.Superseded++
	case "preempted":
		m.Preempted++
	case "deadline":
		m.Deadlines++
	case "no_capacity":
		m.NoCapacity++
	}
}

// Server is the local-only HTTP router and agent-facing control surface.
type Server struct {
	mu                sync.RWMutex
	policy            *Policy
	policyPath        string
	provider          FleetProvider
	upstream          Upstream
	prefix            *PrefixTable
	scheduler         *Scheduler
	breaker           *CircuitBreaker
	metrics           *Metrics
	admin             AdminController
	adminKey          string
	clientKeys        []string
	version           string
	started           time.Time
	clusterStatus     func() cluster.Status
	gatewayURL        string
	specdec           SpecDecBackend
	supervisorStatus  func() any
	requestHooks      RequestHooks
	inFlight          *InFlightTracker
	coldStart         ColdStartLoader
	coldStartTimeout  time.Duration
	coldStartMu       sync.Mutex
	coldStartInFlight map[string]*coldStartCall
	sidecarClient     *http.Client
}

// NewServer builds a router server.
func NewServer(cfg Config) (*Server, error) {
	p := cfg.Policy
	if p == nil {
		p = DefaultPolicy()
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	p.ApplyDefaults()
	provider := cfg.Provider
	if provider == nil {
		provider = NewStaticProvider(FleetSnapshot{})
	}
	upstream := cfg.Upstream
	if upstream == nil {
		upstream = NewHTTPUpstream()
	}
	prefix := cfg.Prefix
	if prefix == nil {
		max := cfg.PrefixMax
		if max <= 0 {
			max = 2048
		}
		prefix = NewPrefixTable(max, 30*time.Minute)
	}
	ver := cfg.Version
	if ver == "" {
		ver = Version
	}
	s := &Server{
		policy:            p,
		policyPath:        ResolvePolicyPath(cfg.PolicyPath),
		provider:          provider,
		upstream:          upstream,
		prefix:            prefix,
		scheduler:         NewScheduler(p),
		breaker:           NewCircuitBreaker(),
		metrics:           newMetrics(),
		admin:             cfg.Admin,
		adminKey:          cfg.AdminKey,
		clientKeys:        cfg.ClientKeys,
		version:           ver,
		started:           time.Now(),
		clusterStatus:     cfg.ClusterStatus,
		gatewayURL:        cfg.GatewayURL,
		specdec:           cfg.SpecDec,
		supervisorStatus:  cfg.SupervisorStatus,
		requestHooks:      cfg.RequestHooks,
		inFlight:          NewInFlightTracker(),
		coldStart:         cfg.ColdStartLoader,
		coldStartTimeout:  cfg.ColdStartTimeout,
		coldStartInFlight: map[string]*coldStartCall{},
		sidecarClient:     newSidecarHTTPClient(),
	}
	if s.coldStartTimeout <= 0 {
		s.coldStartTimeout = DefaultColdStartTimeout
	}
	return s, nil
}

// Policy returns the active policy snapshot.
func (s *Server) Policy() *Policy {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.policy
}

// Prefix returns the prefix affinity table.
func (s *Server) Prefix() *PrefixTable { return s.prefix }

// Scheduler returns the scheduler.
func (s *Server) Scheduler() *Scheduler { return s.scheduler }

// Breaker returns the circuit breaker.
func (s *Server) Breaker() *CircuitBreaker { return s.breaker }

// Upstream returns the configured upstream (used by embedding code/tests).
func (s *Server) Upstream() Upstream { return s.upstream }

// InFlight exposes the router's active request/stream tracker for graceful
// drain and observability.
func (s *Server) InFlight() *InFlightTracker { return s.inFlight }

// ActiveStreams returns the number of active upstream requests/streams.
func (s *Server) ActiveStreams() int { return s.inFlight.ActiveStreams() }

// SetBackendDraining stops (or resumes) routing new requests to nodeID.
func (s *Server) SetBackendDraining(nodeID string, draining bool) {
	s.inFlight.SetDraining(nodeID, draining)
}

// WaitInFlight waits up to ctx for all active requests/streams to complete.
func (s *Server) WaitInFlight(ctx context.Context) error {
	return s.inFlight.WaitInFlight(ctx)
}

// DrainGraceful marks nodeID draining, waits bounded by ctx for its active
// streams to finish, and returns ctx.Err() if the grace period expires.
func (s *Server) DrainGraceful(ctx context.Context, nodeID string) error {
	return s.inFlight.DrainGraceful(ctx, nodeID)
}

func (s *Server) beginRequestHooks(modelID string) {
	if modelID == "" {
		return
	}
	if s.requestHooks.BeginRequest != nil {
		s.requestHooks.BeginRequest(modelID)
	}
	if s.requestHooks.MarkUsed != nil {
		s.requestHooks.MarkUsed(modelID)
	}
}

func (s *Server) endRequestHooks(modelID string) {
	if modelID == "" {
		return
	}
	if s.requestHooks.EndRequest != nil {
		s.requestHooks.EndRequest(modelID)
	}
}

func (s *Server) markModelUsed(modelID string) {
	if modelID == "" || s.requestHooks.MarkUsed == nil {
		return
	}
	s.requestHooks.MarkUsed(modelID)
}

// SetPolicy swaps policy without dropping connections.
func (s *Server) SetPolicy(p *Policy) error {
	if p == nil {
		return errors.New("nil policy")
	}
	if err := p.Validate(); err != nil {
		return err
	}
	p.ApplyDefaults()
	s.mu.Lock()
	s.policy = p
	s.mu.Unlock()
	s.scheduler.SetPolicyAndReset(p)
	return nil
}

// ServeHTTP routes all HTTP traffic, enforcing local-only CORS allowlists on
// client routes and strict Origin/Host/CSRF protections on /admin/* and
// /cluster/*.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path
	isAdminOrCluster := strings.HasPrefix(path, "/admin/") || strings.HasPrefix(path, "/cluster/")
	if isAdminOrCluster {
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		if r.Header.Get("Origin") != "" {
			WriteError(w, http.StatusForbidden, ErrorPayload{
				Code: "cross_origin_forbidden", Message: "cross-origin requests are forbidden on admin/cluster endpoints", Component: "router-auth",
				Remediation: []string{"call admin endpoints directly from CLI or trusted local tooling without a browser Origin header"},
			})
			return
		}
	} else {
		origin := strings.TrimSpace(r.Header.Get("Origin"))
		if origin != "" {
			if !isAllowedCORSOrigin(origin) {
				WriteError(w, http.StatusForbidden, ErrorPayload{
					Code: "cross_origin_forbidden", Message: fmt.Sprintf("cross-origin request from %q rejected (only local/LAN/mesh origins are allowed)", origin), Component: "router-cors",
					Remediation: []string{"access inference-mesh from localhost, mesh.local, or a private LAN origin"},
				})
				return
			}
			applyCORS(w, r, origin)
		} else if r.Method == http.MethodOptions {
			applyCORS(w, r, "")
		}
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
	}
	switch path {
	case "/health":
		s.handleHealth(w, r)
		return
	case "/llms.txt":
		s.handleLLMs(w, r)
		return
	case "/openapi.json":
		s.handleOpenAPI(w, r)
		return
	case "/v1/introspect":
		s.handleIntrospect(w, r)
		return
	case "/v1/models":
		s.handleModels(w, r)
		return
	case "/v1/capabilities":
		s.handleCapabilities(w, r)
		return
	case "/v1/catalog/runnable":
		s.handleCatalogRunnable(w, r)
		return
	case "/v1/cluster":
		s.handleClusterStatus(w, r)
		return
	case "/admin/metrics":
		s.handleAdminMetrics(w, r)
		return
	case "/admin/reload":
		s.handleAdminReload(w, r)
		return
	case "/admin/nodes":
		s.handleAdminNodes(w, r)
		return
	case "/admin/approve":
		s.handleAdminApprove(w, r)
		return
	case "/admin/revoke":
		s.handleAdminRevoke(w, r)
		return
	case "/admin/drain":
		s.handleAdminDrain(w, r)
		return
	case "/admin/undrain":
		s.handleAdminUndrain(w, r)
		return
	}
	if strings.HasPrefix(path, "/lanes/") {
		rest := strings.TrimPrefix(path, "/lanes/")
		idx := strings.Index(rest, "/")
		if idx <= 0 {
			WriteError(w, http.StatusNotFound, ErrorPayload{
				Code: "unknown_route", Message: "lane path must be /lanes/{lane}/v1/...", Component: "router",
				Remediation: []string{"curl $MESH_URL/llms.txt"},
			})
			return
		}
		lane := rest[:idx]
		sub := rest[idx:]
		if !s.handleInferenceRoute(w, r, lane, sub) {
			WriteError(w, http.StatusNotFound, ErrorPayload{
				Code: "unknown_route", Message: "unsupported inference endpoint " + sub, Component: "router",
				Remediation: []string{"curl $MESH_URL/openapi.json"},
			})
		}
		return
	}
	if path == "/v1/audio/speech" || path == "/v1/audio/transcriptions" || path == "/v1/images/generations" {
		s.handleSidecar(w, r, "interactive", path)
		return
	}
	if path == "/v1/chat/completions" || path == "/v1/completions" || path == "/v1/embeddings" {
		lane := "interactive"
		if path == "/v1/embeddings" {
			if _, ok := s.Policy().Lanes["batch"]; ok {
				lane = "batch"
			}
		}
		s.handleInference(w, r, lane, path)
		return
	}
	WriteError(w, http.StatusNotFound, ErrorPayload{
		Code: "unknown_route", Message: "route not found: " + path, Component: "router",
		Remediation: []string{"curl $MESH_URL/llms.txt", "curl $MESH_URL/openapi.json"},
	})
}

func (s *Server) handleInferenceRoute(w http.ResponseWriter, r *http.Request, lane, sub string) bool {
	switch sub {
	case "/v1/chat/completions", "/v1/completions", "/v1/embeddings":
		s.handleInference(w, r, lane, sub)
		return true
	case "/v1/audio/speech", "/v1/audio/transcriptions", "/v1/images/generations":
		s.handleSidecar(w, r, lane, sub)
		return true
	}
	return false
}

func (s *Server) requireMethod(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method != method {
		WriteError(w, http.StatusMethodNotAllowed, ErrorPayload{
			Code: "method_not_allowed", Message: fmt.Sprintf("%s requires %s", r.URL.Path, method), Component: "router",
			Remediation: []string{fmt.Sprintf("retry with -X %s %s", method, r.URL.Path)},
		})
		return false
	}
	return true
}

// isAllowedCORSOrigin permits only local, private LAN, private mesh (.local,
// .lan, .ts.net, .mesh), and mobile-app WebView origins. Public internet web
// origins are denied fail-closed to prevent drive-by browser data disclosure.
func isAllowedCORSOrigin(origin string) bool {
	u, err := url.Parse(strings.TrimSpace(origin))
	if err != nil {
		return false
	}
	scheme := strings.ToLower(u.Scheme)
	host := u.Hostname()
	switch scheme {
	case "capacitor", "ionic", "app":
		return strings.EqualFold(host, "localhost")
	case "http", "https":
		return policy.IsLocalHost(host)
	default:
		return false
	}
}

// isLocalRequestHost checks a Host header value against local/private/mesh
// hostnames to defend against DNS rebinding attacks.
func isLocalRequestHost(hostHeader string) bool {
	h := strings.TrimSpace(hostHeader)
	if h == "" {
		return true
	}
	if host, _, err := net.SplitHostPort(h); err == nil {
		h = host
	}
	return policy.IsLocalHost(h)
}

// applyCORS sets headers required by local/LAN/mobile OpenAI chat applications
// for validated local origins. Public origins are rejected before reaching here.
func applyCORS(w http.ResponseWriter, r *http.Request, allowedOrigin string) {
	h := w.Header()
	if allowedOrigin != "" {
		h.Set("Access-Control-Allow-Origin", allowedOrigin)
		h.Add("Vary", "Origin")
	}
	h.Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	h.Set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Mesh-Capability, X-Mesh-Cascade, X-Mesh-SpecDec, X-QoS-Capability, X-QoS-Deadline-Ms, X-QoS-Prefix-Key, X-QoS-Supersede-Key, X-Supersede-Key, X-Requested-With, Accept")
	h.Set("Access-Control-Expose-Headers", "Content-Type, X-Request-Id, X-Mesh-Node, X-Mesh-Lane, X-Mesh-Local-Only, X-Mesh-Prefix-Hit, X-Mesh-Queue-Ms, X-Mesh-Cached-Tokens, X-Mesh-Cascade, X-Mesh-Cascade-Reason, X-Mesh-SpecDec, X-Mesh-SpecDec-Acceptance")
	h.Set("Access-Control-Max-Age", "600")
}

func (s *Server) localGatewayURL() string {
	if strings.TrimSpace(s.gatewayURL) != "" {
		return s.gatewayURL
	}
	return "http://127.0.0.1:4000/v1"
}

func (s *Server) clusterSnapshot() (cluster.Status, bool) {
	if s.clusterStatus == nil {
		return cluster.Status{}, false
	}
	return s.clusterStatus(), true
}

func (s *Server) handleClusterStatus(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	st, ok := s.clusterSnapshot()
	if !ok {
		WriteJSON(w, http.StatusOK, map[string]any{
			"object": "cluster_status", "local_only": true, "available": false,
			"gateway_url": s.gatewayURL, "mesh_name": cluster.DefaultMeshName,
		})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{
		"object": "cluster_status", "local_only": true, "available": true,
		"cluster": st, "leader": st.Leader, "gateway_url": s.gatewayURL,
		"local_gateway": s.localGatewayURL(),
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{
		"status":     "ok",
		"local_only": true,
		"version":    s.version,
		"uptime_s":   int64(time.Since(s.started).Seconds()),
	})
}

func (s *Server) doAuth(w http.ResponseWriter, r *http.Request, admin bool) bool {
	if admin {
		return s.requireAdmin(w, r)
	}
	if len(s.clientKeys) == 0 {
		return true
	}
	key := bearerToken(r)
	if key == "" {
		key = r.Header.Get("X-API-Key")
	}
	for _, allowed := range s.clientKeys {
		if allowed != "" && subtle.ConstantTimeCompare([]byte(key), []byte(allowed)) == 1 {
			return true
		}
	}
	WriteError(w, http.StatusUnauthorized, ErrorPayload{
		Code: "unauthorized", Message: "valid client API key required", Component: "router-auth",
		Remediation: []string{"set MESH_CLIENT_KEYS and send Authorization: Bearer <client-key>"},
	})
	return false
}

func (s *Server) requireAdmin(w http.ResponseWriter, r *http.Request) bool {
	if r.Header.Get("Origin") != "" {
		WriteError(w, http.StatusForbidden, ErrorPayload{
			Code: "cross_origin_forbidden", Message: "cross-origin admin requests are forbidden", Component: "router-auth",
			Remediation: []string{"call admin endpoints directly without a browser Origin header"},
		})
		return false
	}
	if s.adminKey != "" {
		key := r.Header.Get("X-Admin-Key")
		if key == "" {
			key = bearerToken(r)
		}
		if subtle.ConstantTimeCompare([]byte(key), []byte(s.adminKey)) != 1 {
			WriteError(w, http.StatusForbidden, ErrorPayload{
				Code: "admin_auth_failed", Message: "admin key required (client keys are never accepted as admin)", Component: "router-auth",
				Remediation: []string{"export MESH_ADMIN_KEY=<admin-key> and send X-Admin-Key", "mesh doctor --json"},
			})
			return false
		}
		return true
	}
	// Loopback fallback when MESH_ADMIN_KEY is unset: defend against DNS
	// rebinding (Host must be local) and CORS-simple CSRF (POST must be JSON).
	if !isLocalRequestHost(r.Host) {
		WriteError(w, http.StatusForbidden, ErrorPayload{
			Code: "invalid_host", Message: fmt.Sprintf("admin Host header %q is not local (DNS rebinding protection)", r.Host), Component: "router-auth",
			Remediation: []string{"connect via 127.0.0.1 or set MESH_ADMIN_KEY"},
		})
		return false
	}
	if r.Method == http.MethodPost {
		ct := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type")))
		if ct != "" && !strings.HasPrefix(ct, "application/json") {
			WriteError(w, http.StatusUnsupportedMediaType, ErrorPayload{
				Code: "unsupported_media_type", Message: "admin POST requests require Content-Type: application/json", Component: "router-auth",
				Remediation: []string{"send -H 'Content-Type: application/json'"},
			})
			return false
		}
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err == nil {
		if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
			return true
		}
	}
	WriteError(w, http.StatusForbidden, ErrorPayload{
		Code: "admin_local_only", Message: "admin endpoints require MESH_ADMIN_KEY for non-loopback clients", Component: "router-auth",
		Remediation: []string{"export MESH_ADMIN_KEY=<admin-key>", "mesh doctor --json"},
	})
	return false
}

func bearerToken(r *http.Request) string {
	auth := r.Header.Get("Authorization")
	if strings.HasPrefix(strings.ToLower(auth), "bearer ") {
		return strings.TrimSpace(auth[7:])
	}
	return ""
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	snap := s.provider.Snapshot()
	created := snap.GeneratedAt.Unix()
	if created <= 0 {
		created = time.Now().Unix()
	}
	aliases, byModel := buildModelAliases(snap.Runnable)
	data := make([]map[string]any, 0, len(snap.Runnable))
	for _, m := range snap.Runnable {
		data = append(data, map[string]any{
			"id":                    m.ID,
			"object":                "model",
			"created":               created,
			"owned_by":              "inference-mesh",
			"display_name":          m.DisplayName,
			"aliases":               nonNilStrings(byModel[m.ID]),
			"capabilities":          nonNilStrings(m.Capabilities),
			"context_length":        m.ContextLength,
			"quantization":          m.Quantization,
			"runtime":               m.Runtime,
			"required_memory_gb":    m.RequiredMemoryGB,
			"estimated_tok_per_sec": m.EstimatedTokPerSec,
			"strategy":              m.Strategy,
			"eligible_nodes":        nonNilStrings(m.EligibleNodes),
			"disk_requirement_gb":   m.DiskRequirementGB,
			"downloaded":            m.Downloaded,
			"loaded":                m.Loaded,
		})
	}
	WriteJSON(w, http.StatusOK, map[string]any{
		"object":         "list",
		"data":           data,
		"aliases":        aliases,
		"friendly_names": sortedAliasNames(aliases),
		"local_only":     true,
	})
}

// buildModelAliases returns friendly capability/model aliases mapped to raw
// runnable model IDs. Raw IDs remain the authoritative entries in /v1/models;
// capability names (auto, fast, reasoning, code, vision, embed, ...) are
// accepted transparently as the OpenAI "model" field for third-party chat apps.
func buildModelAliases(models []RunnableModel) (map[string]string, map[string][]string) {
	aliases := map[string]string{}
	byModel := map[string][]string{}
	add := func(alias, target string) {
		if alias == "" || target == "" {
			return
		}
		if _, exists := aliases[alias]; exists {
			return
		}
		aliases[alias] = target
		byModel[target] = append(byModel[target], alias)
	}
	for _, m := range models {
		add("model:"+m.ID, m.ID)
	}
	if len(models) > 0 {
		add("auto", models[0].ID)
		add("default", models[0].ID)
		add("chat", models[0].ID)
	}
	for _, m := range models {
		for _, c := range m.Capabilities {
			add(c, m.ID)
		}
	}
	for id := range byModel {
		sort.Strings(byModel[id])
	}
	return aliases, byModel
}

func sortedAliasNames(aliases map[string]string) []string {
	out := make([]string, 0, len(aliases))
	for k := range aliases {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func resolveModelAlias(models []RunnableModel, requested string) string {
	requested = strings.TrimSpace(requested)
	if requested == "" || requested == "auto" {
		return requested
	}
	for _, m := range models {
		if m.ID == requested {
			return requested
		}
	}
	aliases, _ := buildModelAliases(models)
	if target, ok := aliases[requested]; ok {
		return target
	}
	if target, ok := aliases[strings.ToLower(requested)]; ok {
		return target
	}
	return requested
}

func (s *Server) handleCapabilities(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	p := s.Policy()
	snap := s.provider.Snapshot()
	caps := ResolveCapabilities(p, snap)
	WriteJSON(w, http.StatusOK, map[string]any{
		"object":       "list",
		"data":         caps,
		"local_only":   true,
		"generated_at": snap.GeneratedAt,
	})
}

func (s *Server) handleCatalogRunnable(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	snap := s.provider.Snapshot()
	models := snap.Runnable
	if models == nil {
		models = []RunnableModel{}
	}
	WriteJSON(w, http.StatusOK, map[string]any{
		"object":       "list",
		"generated_at": snap.GeneratedAt,
		"data":         models,
		"count":        len(models),
		"local_only":   true,
	})
}

func (s *Server) handleIntrospect(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, false) {
		return
	}
	p := s.Policy()
	snap := s.provider.Snapshot()
	caps := ResolveCapabilities(p, snap)
	laneSummary := map[string]any{}
	for name, lane := range p.Lanes {
		laneSummary[name] = map[string]any{
			"priority":             lane.Priority,
			"sub_priority":         lane.SubPriority,
			"default_capability":   lane.DefaultCapability,
			"allowed_capabilities": lane.AllowedCapabilities,
			"default_deadline_ms":  lane.DefaultDeadlineMs,
			"max_deadline_ms":      lane.MaxDeadlineMs,
			"supersede_enabled":    lane.SupersedeEnabled,
		}
	}
	capSummary := map[string]any{}
	for name, cp := range p.Capabilities {
		capSummary[name] = map[string]any{
			"require_tags":    cp.RequireTags,
			"prefer_roles":    cp.PreferRoles,
			"enforced_params": cp.EnforcedParams,
		}
	}
	WriteJSON(w, http.StatusOK, map[string]any{
		"schema_version": 1,
		"version":        s.version,
		"local_only":     true,
		"uptime_s":       int64(time.Since(s.started).Seconds()),
		"policy": map[string]any{
			"version":                     p.Version,
			"local_only":                  p.LocalOnly,
			"header_prefix":               p.HeaderPrefix,
			"auto_expose_runnable_models": p.AutoExposeRunnableModels,
			"scheduler":                   p.Scheduler,
			"lanes":                       laneSummary,
			"capabilities":                capSummary,
			"automation":                  p.EffectiveAutomation(),
			"safety":                      p.EffectiveSafety(),
			"overrides":                   p.Overrides,
		},
		"supervisor": func() any {
			if s.supervisorStatus != nil {
				return s.supervisorStatus()
			}
			return nil
		}(),
		"fleet": map[string]any{
			"nodes":        snap.Nodes,
			"runnable":     snap.Runnable,
			"capabilities": caps,
			"generated_at": snap.GeneratedAt,
		},
		"scheduler":    s.scheduler.Snapshot(),
		"prefix_cache": s.prefix.Stats(),
		"circuits":     s.breaker.Snapshot(),
		"metrics":      s.metricsSnapshot(),
		"diagnostics": map[string]any{
			"http_listen_local_only": true,
			"cloud_overflow":         false,
			"in_flight":              s.inFlight.Snapshot(),
		},
		"gateway": map[string]any{
			"local_url":       s.localGatewayURL(),
			"advertised_url":  s.gatewayURL,
			"mesh_url":        "http://mesh.local:4000/v1",
			"cors_preflight":  true,
			"sse_done_marker": true,
		},
		"cluster": func() any {
			if st, ok := s.clusterSnapshot(); ok {
				return st
			}
			return nil
		}(),
	})
}

func (s *Server) handleAdminMetrics(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	WriteJSON(w, http.StatusOK, s.metricsSnapshot())
}

// MetricsSnapshot returns a copy of current router metrics for dashboards and admin views.
func (s *Server) MetricsSnapshot() map[string]any { return s.metricsSnapshot() }

func (s *Server) metricsSnapshot() map[string]any {
	s.metrics.mu.Lock()
	defer s.metrics.mu.Unlock()
	var hitRate float64
	ps := s.prefix.Stats()
	hitRate = ps.HitRate
	return map[string]any{
		"requests":        s.metrics.Requests,
		"successes":       s.metrics.Successes,
		"errors":          s.metrics.Errors,
		"superseded":      s.metrics.Superseded,
		"preempted":       s.metrics.Preempted,
		"deadlines":       s.metrics.Deadlines,
		"no_capacity":     s.metrics.NoCapacity,
		"by_lane":         copyIntMap(s.metrics.ByLane),
		"by_status":       copyStatusMap(s.metrics.ByStatus),
		"prefix_cache":    ps,
		"prefix_hit_rate": hitRate,
		"scheduler":       s.scheduler.Snapshot(),
		"circuits":        s.breaker.Snapshot(),
		"recent":          append([]RequestRecord(nil), s.metrics.RequestHistory...),
	}
}

func copyIntMap(m map[string]int64) map[string]int64 {
	out := make(map[string]int64, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func copyStatusMap(m map[int]int64) map[int]int64 {
	out := make(map[int]int64, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func (s *Server) handleAdminReload(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	if s.policyPath == "" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "no_policy_path", Message: "server was started without a policy path; cannot reload", Component: "router-reload",
			Remediation: []string{"restart with mesh up --policy policy.json", "mesh doctor --json"},
		})
		return
	}
	p, err := LoadPolicy(s.policyPath)
	if err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "policy_reload_failed", Message: err.Error(), Component: "router-reload",
			Remediation: []string{"mesh apply --dry-run --json", "mesh doctor --json"},
		})
		return
	}
	if err := s.SetPolicy(p); err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "policy_reload_failed", Message: err.Error(), Component: "router-reload",
			Remediation: []string{"mesh apply --dry-run --json", "mesh doctor --json"},
		})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "reloaded": true, "policy_path": s.policyPath, "version": p.Version})
}

func (s *Server) handleAdminNodes(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	snap := s.provider.Snapshot()
	WriteJSON(w, http.StatusOK, map[string]any{"nodes": snap.Nodes, "count": len(snap.Nodes)})
}

func (s *Server) handleAdminApprove(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	if s.admin == nil {
		WriteError(w, http.StatusNotImplemented, ErrorPayload{
			Code: "admin_unavailable", Message: "no admin controller attached to router", Component: "router-admin",
			Remediation: []string{"run mesh up to enable admin endpoints", "mesh nodes --json"},
		})
		return
	}
	var req struct {
		NodeID string   `json:"node_id"`
		Tags   []string `json:"tags"`
	}
	if err := readJSONBody(r, &req, 1<<20); err != nil || req.NodeID == "" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "invalid_request", Message: "node_id is required", Component: "router-admin",
			Remediation: []string{"curl -X POST -d '{\"node_id\":\"<id>\",\"tags\":[\"local\",\"approved\"]}' /admin/approve"},
		})
		return
	}
	if err := s.admin.Approve(req.NodeID, req.Tags); err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{
			Code: "approve_failed", Message: err.Error(), Component: "router-admin",
			Remediation: []string{"mesh nodes --json", "mesh approve " + req.NodeID + " --tags local,approved"},
		})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "node_id": req.NodeID, "state": "approved", "tags": req.Tags})
}

func (s *Server) handleAdminRevoke(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	if s.admin == nil {
		WriteError(w, http.StatusNotImplemented, ErrorPayload{Code: "admin_unavailable", Message: "no admin controller attached", Component: "router-admin", Remediation: []string{"mesh up"}})
		return
	}
	var req struct {
		NodeID string `json:"node_id"`
	}
	if err := readJSONBody(r, &req, 1<<20); err != nil || req.NodeID == "" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_request", Message: "node_id is required", Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	if err := s.admin.Revoke(req.NodeID); err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "revoke_failed", Message: err.Error(), Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "node_id": req.NodeID, "state": "revoked"})
}

func (s *Server) handleAdminDrain(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	if s.admin == nil {
		WriteError(w, http.StatusNotImplemented, ErrorPayload{Code: "admin_unavailable", Message: "no admin controller attached", Component: "router-admin", Remediation: []string{"mesh up"}})
		return
	}
	var req struct {
		NodeID string `json:"node_id"`
		Reason string `json:"reason"`
	}
	if err := readJSONBody(r, &req, 1<<20); err != nil || req.NodeID == "" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_request", Message: "node_id is required", Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	if err := s.admin.Drain(req.NodeID, req.Reason); err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "drain_failed", Message: err.Error(), Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "node_id": req.NodeID, "state": "draining", "reason": req.Reason})
}

func (s *Server) handleAdminUndrain(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.doAuth(w, r, true) {
		return
	}
	if s.admin == nil {
		WriteError(w, http.StatusNotImplemented, ErrorPayload{Code: "admin_unavailable", Message: "no admin controller attached", Component: "router-admin", Remediation: []string{"mesh up"}})
		return
	}
	var req struct {
		NodeID string `json:"node_id"`
	}
	if err := readJSONBody(r, &req, 1<<20); err != nil || req.NodeID == "" {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "invalid_request", Message: "node_id is required", Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	if err := s.admin.Undrain(req.NodeID); err != nil {
		WriteError(w, http.StatusBadRequest, ErrorPayload{Code: "undrain_failed", Message: err.Error(), Component: "router-admin", Remediation: []string{"mesh nodes --json"}})
		return
	}
	WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "node_id": req.NodeID, "state": "approved"})
}

func readJSONBody(r *http.Request, dst any, limit int64) error {
	if limit <= 0 {
		limit = 8 << 20
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		return err
	}
	if int64(len(body)) > limit {
		return fmt.Errorf("request body exceeds %d bytes", limit)
	}
	if len(body) == 0 {
		return errors.New("empty request body")
	}
	return json.Unmarshal(body, dst)
}

func nonNilStrings(xs []string) []string {
	if xs == nil {
		return []string{}
	}
	return xs
}

// AdminKeyFromEnv reads MESH_ADMIN_KEY without ever accepting it from a
// plaintext policy file.
func AdminKeyFromEnv() string { return os.Getenv("MESH_ADMIN_KEY") }

// ClientKeysFromEnv reads comma-separated client keys.
func ClientKeysFromEnv() []string {
	raw := strings.TrimSpace(os.Getenv("MESH_CLIENT_KEYS"))
	if raw == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

// SortStrings returns a sorted copy.
func SortStrings(xs []string) []string {
	out := append([]string(nil), xs...)
	sort.Strings(out)
	return out
}
