package router

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/cluster"
)

type mockUpstream struct {
	mu    sync.Mutex
	calls []mockCall
	fn    func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error)
}

type mockCall struct {
	node NodeView
	path string
	body []byte
}

func (m *mockUpstream) Do(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
	m.mu.Lock()
	m.calls = append(m.calls, mockCall{node: node, path: path, body: append([]byte(nil), body...)})
	fn := m.fn
	m.mu.Unlock()
	if fn != nil {
		return fn(ctx, node, path, body, headers)
	}
	return UpstreamResponse{StatusCode: 200, Body: []byte(`{"id":"cmpl-1","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
}

func (m *mockUpstream) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.calls)
}

func (m *mockUpstream) lastBody() []byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.calls) == 0 {
		return nil
	}
	return m.calls[len(m.calls)-1].body
}

func testNode(id, url string, tags, roles, caps, models []string) NodeView {
	return NodeView{
		ID: id, URL: url, State: "approved", Tags: tags, Roles: roles,
		Capabilities: caps, Models: models, Healthy: true,
	}
}

func testSnapshot() FleetSnapshot {
	n1 := testNode("node-a", "http://127.0.0.1:8101", []string{"local", "approved", "low_latency"}, []string{"gpu_node"}, []string{"fast", "reasoning", "code", "embed", "auto"}, []string{"qwen-fast", "deep-reasoner"})
	n2 := testNode("node-b", "http://10.0.0.5:8102", []string{"local", "approved"}, []string{"high_ram_island"}, []string{"reasoning", "auto"}, []string{"deep-reasoner"})
	q := testNode("node-q", "http://192.168.1.9:8103", []string{"local", "approved", "low_latency"}, []string{"gpu_node"}, []string{"fast", "reasoning"}, []string{"qwen-fast"})
	q.State = "quarantined"
	q.Quarantined = true
	return FleetSnapshot{
		Nodes: []NodeView{n1, n2, q},
		Runnable: []RunnableModel{
			{ID: "qwen-fast", Capabilities: []string{"fast", "code"}, RequiredMemoryGB: 8, EstimatedTokPerSec: 90, Strategy: "single", EligibleNodes: []string{"node-a"}, DiskRequirementGB: 5, Downloaded: true, Loaded: true},
			{ID: "deep-reasoner", Capabilities: []string{"reasoning", "code"}, RequiredMemoryGB: 40, EstimatedTokPerSec: 35, Strategy: "dp", EligibleNodes: []string{"node-a", "node-b"}, DiskRequirementGB: 24, Downloaded: true},
		},
		GeneratedAt: time.Unix(1700000000, 0).UTC(),
	}
}

func newTestServer(t *testing.T, up Upstream, cfgFn func(*Config)) (*Server, *StaticProvider) {
	t.Helper()
	p := DefaultPolicy()
	prov := NewStaticProvider(testSnapshot())
	cfg := Config{Policy: p, Provider: prov, Upstream: up, AdminKey: "admin-secret", ClientKeys: nil}
	if cfgFn != nil {
		cfgFn(&cfg)
	}
	s, err := NewServer(cfg)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	return s, prov
}

func TestLocalOnlyURLValidationRejectsPublic(t *testing.T) {
	allowed := []string{
		"http://127.0.0.1:8000", "http://localhost:11434", "http://10.1.2.3:8080/x",
		"http://172.16.4.5:9000", "http://192.168.1.20:7000", "http://100.100.1.1:8080",
		"http://169.254.10.2:8000", "http://[::1]:8080", "http://[fd12:3456::1]:8080",
		"http://worker.local:8000",
	}
	for _, u := range allowed {
		if err := ValidateInferenceURL(u); err != nil {
			t.Errorf("expected local URL %s accepted, got %v", u, err)
		}
	}
	rejected := []string{
		"https://api.openai.com/v1", "https://api.anthropic.com/v1", "https://openrouter.ai/api",
		"http://8.8.8.8:8000", "http://1.1.1.1", "https://example.com/v1", "http://0.0.0.0:8000",
		"ftp://127.0.0.1:8000", "http://203.0.113.10:80", "http://[2606:4700::1111]:80", "://bad",
	}
	for _, u := range rejected {
		if err := ValidateInferenceURL(u); err == nil {
			t.Errorf("expected non-local URL %s rejected", u)
		}
	}
}

func TestIsLocalIPRanges(t *testing.T) {
	local := []string{"127.0.0.1", "10.0.0.1", "172.31.255.254", "192.168.0.1", "100.64.0.1", "169.254.1.1", "::1", "fc00::1", "fd00::abcd", "fe80::1"}
	for _, s := range local {
		ip := net.ParseIP(s)
		if !IsLocalIP(ip) {
			t.Errorf("expected %s local", s)
		}
	}
	remote := []string{"8.8.8.8", "1.1.1.1", "172.32.0.1", "100.128.0.1", "203.0.113.5", "2606:4700::1111"}
	for _, s := range remote {
		ip := net.ParseIP(s)
		if IsLocalIP(ip) {
			t.Errorf("expected %s non-local", s)
		}
	}
	if IsLocalIP(nil) {
		t.Error("nil IP must not be local")
	}
}

func TestPolicyValidationAndExample(t *testing.T) {
	p, err := LoadPolicy(filepath.Join("..", "..", "policy.example.json"))
	if err != nil {
		t.Fatalf("load example policy: %v", err)
	}
	if !p.LocalOnly || p.HeaderPrefix != "X-QoS" {
		t.Fatalf("unexpected example policy: %+v", p)
	}
	bad := `{"version":1,"local_only":false,"lanes":{"interactive":{"priority":1}},"capabilities":{}}`
	if _, err := ParsePolicy([]byte(bad)); err == nil {
		t.Fatal("expected local_only=false to be rejected")
	}
	badNode := `{"version":1,"local_only":true,"lanes":{"interactive":{"priority":1,"default_capability":"auto"}},"capabilities":{},"nodes":[{"id":"x","url":"https://api.openai.com/v1"}]}`
	if _, err := ParsePolicy([]byte(badNode)); err == nil {
		t.Fatal("expected public node URL to be rejected")
	}
	unknown := `{"version":1,"local_only":true,"lanes":{"interactive":{"priority":1}},"capabilities":{},"bogus":1}`
	if _, err := ParsePolicy([]byte(unknown)); err == nil {
		t.Fatal("expected unknown field rejected")
	}
	badPrio := `{"version":1,"local_only":true,"lanes":{"x":{"priority":9}},"capabilities":{}}`
	if _, err := ParsePolicy([]byte(badPrio)); err == nil {
		t.Fatal("expected priority >3 rejected")
	}
}

func TestQuarantinedAndTagFailClosed(t *testing.T) {
	up := &mockUpstream{}
	s, prov := newTestServer(t, up, nil)
	// Quarantined node has fast capability+tags but must receive zero traffic.
	snap := testSnapshot()
	for i := range snap.Nodes {
		if snap.Nodes[i].ID == "node-q" {
			snap.Nodes[i].State = "approved"
			snap.Nodes[i].Quarantined = false
		}
	}
	// Keep node-q quarantined; remove other low_latency node so only quarantined matches.
	snap.Nodes = []NodeView{snap.Nodes[2]}
	prov.Set(snap)
	body := `{"model":"qwen-fast","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d body=%s", rec.Code, rec.Body.String())
	}
	var env ErrorEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
		t.Fatalf("parse error envelope: %v", err)
	}
	if env.Error.Code != "no_eligible_capacity" || env.Error.Component == "" || len(env.Error.Remediation) == 0 {
		t.Fatalf("bad structured error: %+v", env.Error)
	}
	if !strings.Contains(strings.Join(env.Error.Remediation, " "), "mesh approve") {
		t.Errorf("expected approve remediation, got %v", env.Error.Remediation)
	}
	if up.callCount() != 0 {
		t.Fatalf("quarantined node must receive zero traffic, got %d calls", up.callCount())
	}
	// Missing low_latency tag fails closed even on approved node.
	prov.Set(testSnapshot())
	snap2 := testSnapshot()
	snap2.Nodes[0].Tags = []string{"local", "approved"}
	prov.Set(snap2)
	rec2 := httptest.NewRecorder()
	s.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body)))
	if rec2.Code != http.StatusServiceUnavailable || up.callCount() != 0 {
		t.Fatalf("require_tags must fail closed: code=%d calls=%d", rec2.Code, up.callCount())
	}
}

func TestModelsCapabilitiesCatalogIntrospectEndpoints(t *testing.T) {
	s, _ := newTestServer(t, &mockUpstream{}, nil)
	for _, path := range []string{"/v1/models", "/v1/capabilities", "/v1/catalog/runnable", "/v1/introspect", "/openapi.json", "/health"} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Errorf("%s: expected 200, got %d", path, rec.Code)
		}
		if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "application/json") {
			t.Errorf("%s: content-type %q", path, ct)
		}
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var models struct {
		Object string `json:"object"`
		Data   []struct {
			ID           string   `json:"id"`
			Capabilities []string `json:"capabilities"`
			Strategy     string   `json:"strategy"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &models); err != nil {
		t.Fatal(err)
	}
	if models.Object != "list" || len(models.Data) != 2 || models.Data[0].ID != "qwen-fast" {
		t.Fatalf("unexpected models: %+v", models)
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/capabilities", nil))
	if !strings.Contains(rec.Body.String(), `"available":true`) || !strings.Contains(rec.Body.String(), `"name":"fast"`) {
		t.Fatalf("capabilities missing resolved entries: %s", rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/catalog/runnable", nil))
	if !strings.Contains(rec.Body.String(), `"required_memory_gb":8`) || !strings.Contains(rec.Body.String(), `"strategy":"dp"`) {
		t.Fatalf("catalog details missing: %s", rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/introspect", nil))
	if !strings.Contains(rec.Body.String(), `"cloud_overflow":false`) || !strings.Contains(rec.Body.String(), `"node-a"`) {
		t.Fatalf("introspect missing data: %s", rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/openapi.json", nil))
	if !strings.Contains(rec.Body.String(), `"openapi":"3.1.0"`) || !strings.Contains(rec.Body.String(), `/v1/catalog/runnable`) {
		t.Fatalf("openapi incomplete: %s", rec.Body.String()[:200])
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/llms.txt", nil))
	llms := rec.Body.String()
	for _, want := range []string{"mesh approve", "/v1/catalog/runnable", "/lanes/{lane}/v1/...", "node-a", "mesh mcp", "local-only"} {
		if !strings.Contains(llms, want) {
			t.Errorf("llms.txt missing %q", want)
		}
	}
}

func TestEnforcedParamsAndCapabilityAllowList(t *testing.T) {
	up := &mockUpstream{}
	s, _ := newTestServer(t, up, nil)
	body := `{"model":"qwen-fast","temperature":0.9,"messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("X-QoS-Capability", "fast")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d %s", rec.Code, rec.Body.String())
	}
	if up.callCount() != 1 {
		t.Fatalf("expected 1 upstream call, got %d", up.callCount())
	}
	var forwarded map[string]any
	if err := json.Unmarshal(up.lastBody(), &forwarded); err != nil {
		t.Fatal(err)
	}
	if forwarded["temperature"] != float64(0) {
		t.Errorf("enforced temperature=0 not applied: %v", forwarded["temperature"])
	}
	// Capability not allowed on lane -> 400.
	req2 := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req2.Header.Set("X-QoS-Capability", "reasoning")
	rec2 := httptest.NewRecorder()
	s.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusBadRequest || !strings.Contains(rec2.Body.String(), "capability_not_allowed") {
		t.Fatalf("expected 400 capability_not_allowed, got %d %s", rec2.Code, rec2.Body.String())
	}
}

func TestPrefixAffinityAndEvictionFeedback(t *testing.T) {
	var mu sync.Mutex
	cachedByCall := []int{0, 12, 0, 0}
	callNum := 0
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		mu.Lock()
		i := callNum
		callNum++
		cached := 0
		if i < len(cachedByCall) {
			cached = cachedByCall[i]
		}
		mu.Unlock()
		resp := map[string]any{
			"id": "x", "choices": []any{},
			"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": map[string]any{"cached_tokens": cached}},
		}
		b, _ := json.Marshal(resp)
		return UpstreamResponse{StatusCode: 200, Body: b, Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	}}
	s, prov := newTestServer(t, up, func(c *Config) {
		cp := c.Policy.Capabilities["reasoning"]
		cp.PreferRoles = []string{}
		c.Policy.Capabilities["reasoning"] = cp
	})
	body := `{"model":"deep-reasoner","messages":[{"role":"user","content":"system prefix shared long prompt"}]}`
	doReq := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("X-QoS-Prefix-Key", "chat-1")
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("unexpected status %d: %s", rec.Code, rec.Body.String())
		}
		return rec
	}
	rec1 := doReq()
	if rec1.Header().Get("X-Mesh-Node") != "node-a" || rec1.Header().Get("X-Mesh-Prefix-Hit") != "false" {
		t.Fatalf("first call: node=%s hit=%s", rec1.Header().Get("X-Mesh-Node"), rec1.Header().Get("X-Mesh-Prefix-Hit"))
	}
	// Make node-a busier; affinity must still prefer node-a for the same prefix.
	snap := testSnapshot()
	snap.Nodes[0].ActiveRequests = 9
	prov.Set(snap)
	rec2 := doReq()
	if rec2.Header().Get("X-Mesh-Node") != "node-a" || rec2.Header().Get("X-Mesh-Prefix-Hit") != "true" {
		t.Fatalf("affinity call: node=%s hit=%s", rec2.Header().Get("X-Mesh-Node"), rec2.Header().Get("X-Mesh-Prefix-Hit"))
	}
	// cached_tokens=0 now signals eviction: mapping dropped, hit false.
	rec3 := doReq()
	if rec3.Header().Get("X-Mesh-Prefix-Hit") != "false" {
		t.Fatalf("expected eviction on cached_tokens=0, got hit=%s", rec3.Header().Get("X-Mesh-Prefix-Hit"))
	}
	stats := s.Prefix().Stats()
	if stats.Evictions < 1 || stats.Hits < 1 {
		t.Fatalf("expected hits & evictions, got %+v", stats)
	}
	// After eviction node-b (less loaded) should be selected.
	rec4 := doReq()
	if rec4.Header().Get("X-Mesh-Node") != "node-b" {
		t.Fatalf("expected failover to node-b after eviction, got %s", rec4.Header().Get("X-Mesh-Node"))
	}
}

func TestPrefixTableBoundedLRU(t *testing.T) {
	pt := NewPrefixTable(3, time.Minute)
	for _, k := range []string{"a", "b", "c"} {
		pt.Record(k, "n1")
	}
	if id, ok := pt.Lookup("a"); !ok || id != "n1" {
		t.Fatal("expected a")
	}
	pt.Record("d", "n2") // evicts b (LRU)
	if _, ok := pt.Lookup("b"); ok {
		t.Fatal("expected b evicted")
	}
	if _, ok := pt.Lookup("d"); !ok {
		t.Fatal("expected d present")
	}
	if pt.Stats().Entries > 3 {
		t.Fatal("table exceeded bound")
	}
	if HashPromptPrefix("  hello world ") != HashPromptPrefix("hello world") {
		t.Fatal("hash should trim space")
	}
	if HashPromptPrefix("") != "" {
		t.Fatal("empty prefix should hash empty")
	}
	pt2 := NewPrefixTable(4, time.Minute)
	if hit, evicted := pt2.RecordFeedback("k", "n1", 0, 0); hit || evicted {
		t.Fatal("first feedback should not be a hit or eviction")
	}
	if hit, evicted := pt2.RecordFeedback("k", "n1", 0, 20); hit || !evicted {
		t.Fatal("zero cached tokens on known prefix must evict")
	}
	if pt2.Evict("missing") {
		t.Fatal("evict missing should return false")
	}
}

func TestDeadlineExceededReturns504(t *testing.T) {
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		<-ctx.Done()
		return UpstreamResponse{}, ctx.Err()
	}}
	s, _ := newTestServer(t, up, nil)
	body := `{"model":"qwen-fast","messages":[{"role":"user","content":"slow"}]}`
	req := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("X-QoS-Deadline-Ms", "40")
	rec := httptest.NewRecorder()
	start := time.Now()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504, got %d body=%s", rec.Code, rec.Body.String())
	}
	if time.Since(start) > 2*time.Second {
		t.Fatal("deadline not enforced promptly")
	}
	var env ErrorEnvelope
	_ = json.Unmarshal(rec.Body.Bytes(), &env)
	if env.Error.Code != "deadline_exceeded" || env.Error.Component == "" || len(env.Error.Remediation) == 0 {
		t.Fatalf("bad 504 payload: %+v", env.Error)
	}
	// Invalid deadline header -> 400.
	req2 := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req2.Header.Set("X-QoS-Deadline-Ms", "not-a-number")
	rec2 := httptest.NewRecorder()
	s.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusBadRequest || !strings.Contains(rec2.Body.String(), "invalid_deadline") {
		t.Fatalf("expected 400 invalid_deadline, got %d", rec2.Code)
	}
}

func TestReservedP0SlotsAndPreemption(t *testing.T) {
	p := DefaultPolicy()
	p.Scheduler.MaxConcurrent = 2
	p.Scheduler.P0ReservedSlots = 1
	p.Scheduler.P3MaxConcurrentFraction = 0.5
	sched := NewScheduler(p)

	l1, err := sched.Acquire(context.Background(), 1, "interactive", "")
	if err != nil {
		t.Fatal(err)
	}
	// Second P1 must block because reserved P0 slot is protected.
	ctx2, cancel2 := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel2()
	if _, err := sched.Acquire(ctx2, 1, "interactive", ""); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected second P1 blocked by P0 reservation, got %v", err)
	}
	// P0 proceeds immediately using reserved slot.
	p0ctx, cancelP0 := context.WithTimeout(context.Background(), time.Second)
	defer cancelP0()
	l0, err := sched.Acquire(p0ctx, 0, "realtime", "")
	if err != nil {
		t.Fatalf("P0 should be admitted via reserved slot: %v", err)
	}
	snap := sched.Snapshot()
	if snap.Active != 2 || snap.ActiveByPrio[0] != 1 || snap.ActiveByPrio[1] != 1 {
		t.Fatalf("unexpected scheduler snapshot: %+v", snap)
	}
	l0.Release()
	l1.Release()

	// Preemption with zero reserved slots and single capacity.
	p2 := DefaultPolicy()
	p2.Scheduler.MaxConcurrent = 1
	p2.Scheduler.P0ReservedSlots = 0
	sched2 := NewScheduler(p2)
	low, err := sched2.Acquire(context.Background(), 2, "background", "")
	if err != nil {
		t.Fatal(err)
	}
	high, err := sched2.Acquire(context.Background(), 0, "realtime", "")
	if err != nil {
		t.Fatalf("P0 preempt acquire failed: %v", err)
	}
	if low.CancelReason() != "preempted" {
		t.Fatalf("expected low lease preempted, got %q", low.CancelReason())
	}
	select {
	case <-low.Ctx().Done():
	default:
		t.Fatal("preempted lease context should be canceled")
	}
	high.Release()
	low.Release() // idempotent
}

func TestSchedulerSupersedingLatestWins(t *testing.T) {
	p := DefaultPolicy()
	sched := NewScheduler(p)
	old, err := sched.Acquire(context.Background(), 0, "realtime", "latest-key")
	if err != nil {
		t.Fatal(err)
	}
	newer, err := sched.Acquire(context.Background(), 0, "realtime", "latest-key")
	if err != nil {
		t.Fatal(err)
	}
	if old.CancelReason() != "superseded" {
		t.Fatalf("old request should be superseded, got %q", old.CancelReason())
	}
	select {
	case <-old.Ctx().Done():
	default:
		t.Fatal("superseded ctx should be canceled")
	}
	if newer.CancelReason() != "" {
		t.Fatalf("new lease should be active, got %q", newer.CancelReason())
	}
	snap := sched.Snapshot()
	if snap.Active != 1 {
		t.Fatalf("expected 1 active after supersede, got %d", snap.Active)
	}
	newer.Release()
}

func TestSchedulerP3FractionAndAging(t *testing.T) {
	p := DefaultPolicy()
	p.Scheduler.MaxConcurrent = 4
	p.Scheduler.P0ReservedSlots = 1
	p.Scheduler.P3MaxConcurrentFraction = 0.5
	sched := NewScheduler(p)
	a, err := sched.Acquire(context.Background(), 3, "batch", "")
	if err != nil {
		t.Fatal(err)
	}
	b, err := sched.Acquire(context.Background(), 3, "batch", "")
	if err != nil {
		t.Fatal(err)
	}
	ctx3, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	if _, err := sched.Acquire(ctx3, 3, "batch", ""); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("third P3 should be limited by fraction, got %v", err)
	}
	c, err := sched.Acquire(context.Background(), 1, "interactive", "")
	if err != nil {
		t.Fatalf("P1 should still be admitted: %v", err)
	}
	a.Release()
	b.Release()
	c.Release()
	// Aging boosts starved low-priority waiters.
	w := &waiter{priority: 3, created: time.Now().Add(-35 * time.Millisecond)}
	sched.Aging = 10 * time.Millisecond
	if ep := sched.effectivePriority(w, time.Now()); ep > 1 {
		t.Fatalf("expected aged priority <=1, got %d", ep)
	}
}

func TestSupersedeHTTPEndpoint(t *testing.T) {
	started := make(chan struct{})
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		var req map[string]any
		_ = json.Unmarshal(body, &req)
		if s, _ := req["messages"].([]any); len(s) > 0 {
			if m, _ := s[0].(map[string]any); m != nil {
				if c, _ := m["content"].(string); c == "first" {
					close(started)
					<-ctx.Done()
					return UpstreamResponse{}, ctx.Err()
				}
			}
		}
		return UpstreamResponse{StatusCode: 200, Body: []byte(`{"choices":[]}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	}}
	s, _ := newTestServer(t, up, nil)
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(`{"model":"qwen-fast","messages":[{"role":"user","content":"first"}]}`))
		req.Header.Set("X-QoS-Supersede-Key", "slot-1")
		req.Header.Set("X-QoS-Deadline-Ms", "2000")
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, req)
		firstDone <- rec
	}()
	<-started
	req2 := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(`{"model":"qwen-fast","messages":[{"role":"user","content":"second"}]}`))
	req2.Header.Set("X-QoS-Supersede-Key", "slot-1")
	req2.Header.Set("X-QoS-Deadline-Ms", "2000")
	rec2 := httptest.NewRecorder()
	s.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("newer request failed: %d %s", rec2.Code, rec2.Body.String())
	}
	select {
	case r1 := <-firstDone:
		if r1.Code != http.StatusConflict || !strings.Contains(r1.Body.String(), "superseded") {
			t.Fatalf("expected 409 superseded for old request, got %d %s", r1.Code, r1.Body.String())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("superseded request did not return")
	}
}

func TestCircuitBreakerHalfOpen(t *testing.T) {
	cb := NewCircuitBreaker()
	cb.Threshold = 2
	cb.Cooldown = 20 * time.Millisecond
	if !cb.Allow("n1") {
		t.Fatal("closed should allow")
	}
	cb.RecordFailure("n1")
	if !cb.Allow("n1") {
		t.Fatal("one failure should allow")
	}
	cb.RecordFailure("n1")
	if cb.Allow("n1") {
		t.Fatal("open circuit should block")
	}
	time.Sleep(30 * time.Millisecond)
	if cb.State("n1") != CircuitHalfOpen {
		t.Fatalf("expected half_open, got %s", cb.State("n1"))
	}
	if !cb.Allow("n1") {
		t.Fatal("half-open should allow one probe")
	}
	if cb.Allow("n1") {
		t.Fatal("half-open should allow only one concurrent probe")
	}
	cb.RecordFailure("n1")
	if cb.State("n1") != CircuitOpen {
		t.Fatalf("failed probe should reopen, got %s", cb.State("n1"))
	}
	time.Sleep(30 * time.Millisecond)
	if !cb.Allow("n1") {
		t.Fatal("second half-open probe should be allowed")
	}
	cb.RecordSuccess("n1")
	if cb.State("n1") != CircuitClosed || !cb.Allow("n1") {
		t.Fatal("success should close circuit")
	}
	snap := cb.Snapshot()
	if snap["n1"].Failures != 0 {
		t.Fatalf("failures should reset: %+v", snap)
	}
}

func TestUpstreamFailureFailoverAndCircuit(t *testing.T) {
	var counts [2]int
	var mu sync.Mutex
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		mu.Lock()
		if node.ID == "node-a" {
			counts[0]++
		} else {
			counts[1]++
		}
		mu.Unlock()
		if node.ID == "node-a" {
			return UpstreamResponse{}, errors.New("connection refused")
		}
		return UpstreamResponse{StatusCode: 200, Body: []byte(`{"usage":{"prompt_tokens":5,"cached_tokens":2}}`), Header: http.Header{"Content-Type": []string{"application/json"}}}, nil
	}}
	s, _ := newTestServer(t, up, nil)
	body := `{"model":"deep-reasoner","messages":[{"role":"user","content":"hello"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected failover success, got %d %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Mesh-Node") != "node-b" {
		t.Fatalf("expected node-b after failover, got %s", rec.Header().Get("X-Mesh-Node"))
	}
	// All nodes fail -> structured 503.
	up2 := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		return UpstreamResponse{StatusCode: 500, Body: []byte(`{"error":"boom"}`)}, nil
	}}
	s2, _ := newTestServer(t, up2, nil)
	rec2 := httptest.NewRecorder()
	s2.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	if rec2.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 upstream_unavailable, got %d %s", rec2.Code, rec2.Body.String())
	}
	var env ErrorEnvelope
	_ = json.Unmarshal(rec2.Body.Bytes(), &env)
	if env.Error.Code != "upstream_unavailable" || len(env.Error.Remediation) == 0 {
		t.Fatalf("bad upstream error: %+v", env.Error)
	}
}

func TestAdminAuthAndClientKeySeparation(t *testing.T) {
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.AdminKey = "adm-key"
		c.ClientKeys = []string{"client-key"}
	})
	// No auth -> 403.
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/admin/metrics", nil))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403, got %d", rec.Code)
	}
	// Client key must never be accepted as admin key.
	req := httptest.NewRequest(http.MethodGet, "/admin/metrics", nil)
	req.Header.Set("X-Admin-Key", "client-key")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("client key accepted as admin: %d", rec.Code)
	}
	req = httptest.NewRequest(http.MethodGet, "/admin/metrics", nil)
	req.Header.Set("X-Admin-Key", "adm-key")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin key rejected: %d %s", rec.Code, rec.Body.String())
	}
	// Inference without client key -> 401.
	body := `{"model":"qwen-fast","messages":[{"role":"user","content":"hi"}]}`
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body)))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for missing client key, got %d", rec.Code)
	}
	// Admin key must not authenticate as client either.
	req = httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer adm-key")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("admin key accepted as client: %d", rec.Code)
	}
	req = httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer client-key")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("valid client key rejected: %d %s", rec.Code, rec.Body.String())
	}
}

func TestPolicyHotReloadZeroDowntime(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")
	valid, _ := json.Marshal(DefaultPolicy())
	if err := os.WriteFile(path, valid, 0o600); err != nil {
		t.Fatal(err)
	}
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.PolicyPath = path
		c.AdminKey = "adm"
	})
	// Invalid local_only=false policy is rejected and old policy retained.
	bad := `{"version":1,"local_only":false,"lanes":{"interactive":{"priority":1,"default_capability":"auto"}},"capabilities":{}}`
	_ = os.WriteFile(path, []byte(bad), 0o600)
	req := httptest.NewRequest(http.MethodPost, "/admin/reload", nil)
	req.Header.Set("X-Admin-Key", "adm")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest || !s.Policy().LocalOnly {
		t.Fatalf("expected reload rejection, got %d policy=%+v", rec.Code, s.Policy().LocalOnly)
	}
	// Valid new policy with changed header prefix reloads live.
	np := DefaultPolicy()
	np.HeaderPrefix = "X-MeshQoS"
	nb, _ := json.Marshal(np)
	_ = os.WriteFile(path, nb, 0o600)
	req = httptest.NewRequest(http.MethodPost, "/admin/reload", nil)
	req.Header.Set("X-Admin-Key", "adm")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || s.Policy().HeaderPrefix != "X-MeshQoS" {
		t.Fatalf("expected reload, got %d prefix=%s body=%s", rec.Code, s.Policy().HeaderPrefix, rec.Body.String())
	}
}

func TestAdminNodeLifecycleEndpoints(t *testing.T) {
	ctrl := &fakeAdmin{states: map[string]string{}}
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.Admin = ctrl
		c.AdminKey = "adm"
	})
	post := func(path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(body))
		req.Header.Set("X-Admin-Key", "adm")
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, req)
		return rec
	}
	if rec := post("/admin/approve", `{"node_id":"n1","tags":["local","approved"]}`); rec.Code != 200 {
		t.Fatalf("approve failed: %d %s", rec.Code, rec.Body.String())
	}
	if ctrl.states["n1"] != "approved:local,approved" {
		t.Fatalf("approve not applied: %v", ctrl.states)
	}
	if rec := post("/admin/drain", `{"node_id":"n1","reason":"owner"}`); rec.Code != 200 || ctrl.states["n1"] != "draining" {
		t.Fatalf("drain failed: %d %v", rec.Code, ctrl.states)
	}
	if rec := post("/admin/undrain", `{"node_id":"n1"}`); rec.Code != 200 || ctrl.states["n1"] != "approved" {
		t.Fatalf("undrain failed: %d %v", rec.Code, ctrl.states)
	}
	if rec := post("/admin/revoke", `{"node_id":"n1"}`); rec.Code != 200 || ctrl.states["n1"] != "revoked" {
		t.Fatalf("revoke failed: %d %v", rec.Code, ctrl.states)
	}
	if rec := post("/admin/approve", `{}`); rec.Code != 400 {
		t.Fatalf("expected 400 for missing node_id, got %d", rec.Code)
	}
	// GET /admin/nodes
	req := httptest.NewRequest(http.MethodGet, "/admin/nodes", nil)
	req.Header.Set("X-Admin-Key", "adm")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "node-a") {
		t.Fatalf("nodes endpoint failed: %d %s", rec.Code, rec.Body.String())
	}
}

type fakeAdmin struct {
	states map[string]string
}

func (f *fakeAdmin) Approve(id string, tags []string) error {
	f.states[id] = "approved:" + strings.Join(tags, ",")
	return nil
}
func (f *fakeAdmin) Revoke(id string) error        { f.states[id] = "revoked"; return nil }
func (f *fakeAdmin) Drain(id, reason string) error { f.states[id] = "draining"; return nil }
func (f *fakeAdmin) Undrain(id string) error       { f.states[id] = "approved"; return nil }

func TestUnknownRouteAndMethodErrors(t *testing.T) {
	s, _ := newTestServer(t, &mockUpstream{}, nil)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/nope", nil))
	if rec.Code != 404 || !strings.Contains(rec.Body.String(), "unknown_route") {
		t.Fatalf("expected 404 unknown_route, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/chat/completions", nil))
	if rec.Code != 405 {
		t.Fatalf("expected 405, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/lanes/nope/v1/chat/completions", strings.NewReader(`{"model":"x"}`)))
	if rec.Code != 404 || !strings.Contains(rec.Body.String(), "unknown_lane") {
		t.Fatalf("expected 404 unknown_lane, got %d %s", rec.Code, rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(`{bad`)))
	if rec.Code != 400 || !strings.Contains(rec.Body.String(), "invalid_json") {
		t.Fatalf("expected 400 invalid_json, got %d", rec.Code)
	}
}

func TestNonLocalNodeURLIsNeverContacted(t *testing.T) {
	up := &mockUpstream{}
	s, prov := newTestServer(t, up, nil)
	snap := testSnapshot()
	snap.Nodes[0].URL = "https://api.openai.com/v1"
	prov.Set(snap)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(`{"model":"qwen-fast","messages":[{"role":"user","content":"hi"}]}`)))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 for public node URL, got %d", rec.Code)
	}
	if up.callCount() != 0 {
		t.Fatal("public node URL must never be contacted")
	}
	if !strings.Contains(rec.Body.String(), "cloud_overflow_blocked") {
		t.Fatalf("expected local-only marker in error: %s", rec.Body.String())
	}
}

func TestCORSPreflightAndCompatibilityHeaders(t *testing.T) {
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.ClientKeys = []string{"client-secret"}
	})
	req := httptest.NewRequest(http.MethodOptions, "/v1/chat/completions", nil)
	req.Header.Set("Origin", "http://127.0.0.1:5173")
	req.Header.Set("Access-Control-Request-Method", "POST")
	req.Header.Set("Access-Control-Request-Headers", "authorization,content-type")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusNoContent && rec.Code != http.StatusOK {
		t.Fatalf("preflight must succeed without auth, got %d", rec.Code)
	}
	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "http://127.0.0.1:5173" {
		t.Fatalf("allow-origin=%q", got)
	}
	if !strings.Contains(rec.Header().Get("Access-Control-Allow-Methods"), "POST") {
		t.Fatalf("allow-methods missing POST: %q", rec.Header().Get("Access-Control-Allow-Methods"))
	}
	allowHeaders := strings.ToLower(rec.Header().Get("Access-Control-Allow-Headers"))
	for _, want := range []string{"authorization", "content-type", "x-mesh-capability"} {
		if !strings.Contains(allowHeaders, want) {
			t.Errorf("allow-headers missing %s: %q", want, allowHeaders)
		}
	}
	// Regular GET responses carry CORS headers for browser/mobile OpenAI apps,
	// and enforce client auth when ClientKeys are configured.
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Origin", "http://192.168.1.50:3000")
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized || rec.Header().Get("Access-Control-Allow-Origin") != "http://192.168.1.50:3000" {
		t.Fatalf("unauthenticated GET /v1/models expected 401 with CORS, got code=%d headers=%v", rec.Code, rec.Header())
	}
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Origin", "http://192.168.1.50:3000")
	req.Header.Set("Authorization", "Bearer client-secret")
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Header().Get("Access-Control-Allow-Origin") != "http://192.168.1.50:3000" {
		t.Fatalf("GET CORS failed: code=%d headers=%v", rec.Code, rec.Header())
	}
}

func TestModelAliasesRawIDsAndResolution(t *testing.T) {
	up := &mockUpstream{}
	s, _ := newTestServer(t, up, nil)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var payload struct {
		Data []struct {
			ID      string   `json:"id"`
			Aliases []string `json:"aliases"`
		} `json:"data"`
		Aliases       map[string]string `json:"aliases"`
		FriendlyNames []string          `json:"friendly_names"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Data) != 2 || payload.Data[0].ID != "qwen-fast" || payload.Data[1].ID != "deep-reasoner" {
		t.Fatalf("raw runnable IDs must remain the data entries: %+v", payload.Data)
	}
	if payload.Aliases["fast"] != "qwen-fast" || payload.Aliases["auto"] != "qwen-fast" {
		t.Fatalf("friendly aliases not exposed: %+v", payload.Aliases)
	}
	for alias, target := range payload.Aliases {
		if target != "qwen-fast" && target != "deep-reasoner" {
			t.Fatalf("alias %q targets non-runnable %q", alias, target)
		}
	}
	if len(payload.FriendlyNames) == 0 {
		t.Fatal("friendly_names should list aliases")
	}
	// Sending a friendly capability alias resolves transparently to a raw runnable ID.
	body := `{"model":"fast","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("X-QoS-Capability", "fast")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("alias request failed: %d %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(string(up.lastBody()), `"model":"qwen-fast"`) {
		t.Fatalf("alias was not rewritten to raw model id: %s", up.lastBody())
	}
	// Raw IDs pass through unchanged.
	rawBody := `{"model":"deep-reasoner","messages":[{"role":"user","content":"hi"}]}`
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(rawBody))
	req.Header.Set("X-QoS-Capability", "reasoning")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(string(up.lastBody()), `"model":"deep-reasoner"`) {
		t.Fatalf("raw model id changed: code=%d body=%s", rec.Code, up.lastBody())
	}
}

func TestSSENormalizationAddsUsageAndDone(t *testing.T) {
	streamBody := "data: {\"id\":\"chatcmpl-up\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen-fast\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n" +
		"data: {\"id\":\"chatcmpl-up\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen-fast\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"}}]}\n\n"
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		return UpstreamResponse{StatusCode: 200, Body: []byte(streamBody), Header: http.Header{"Content-Type": []string{"text/event-stream"}}}, nil
	}}
	s, _ := newTestServer(t, up, nil)
	body := `{"model":"qwen-fast","stream":true,"messages":[{"role":"user","content":"say hello"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("stream status=%d body=%s", rec.Code, rec.Body.String())
	}
	out := rec.Body.String()
	if strings.Count(out, "data: [DONE]") != 1 || !strings.HasSuffix(out, "data: [DONE]\n\n") {
		t.Fatalf("expected exactly one terminal [DONE], got:\n%s", out)
	}
	events := parseSSEData([]byte(out))
	hasUsage := false
	hasContent := false
	for _, ev := range events {
		if ev == "[DONE]" {
			continue
		}
		var obj map[string]any
		if json.Unmarshal([]byte(ev), &obj) != nil {
			t.Fatalf("invalid SSE JSON event: %s", ev)
		}
		if u, ok := obj["usage"].(map[string]any); ok {
			if u["total_tokens"] == nil || u["prompt_tokens"] == nil || u["completion_tokens"] == nil {
				t.Fatalf("usage missing fields: %+v", u)
			}
			hasUsage = true
		}
		if strings.Contains(ev, "Hello") {
			hasContent = true
		}
	}
	if !hasUsage || !hasContent {
		t.Fatalf("stream missing usage or content (usage=%t content=%t):\n%s", hasUsage, hasContent, out)
	}
}

func TestPreTTFTRetryOnAnotherHealthyNode(t *testing.T) {
	var mu sync.Mutex
	attempts := 0
	firstNode := ""
	up := &mockUpstream{fn: func(ctx context.Context, node NodeView, path string, body []byte, headers http.Header) (UpstreamResponse, error) {
		mu.Lock()
		attempts++
		if attempts == 1 {
			firstNode = node.ID
			mu.Unlock()
			// Worker fails before first token with a valid-looking 200 SSE stream.
			return UpstreamResponse{StatusCode: 200, Body: []byte("data: {\"error\":{\"message\":\"worker crashed before first token\"}}\n\n"), Header: http.Header{"Content-Type": []string{"text/event-stream"}}}, nil
		}
		mu.Unlock()
		return UpstreamResponse{StatusCode: 200, Body: []byte("data: {\"id\":\"chatcmpl-b\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}]}\n\n"), Header: http.Header{"Content-Type": []string{"text/event-stream"}}}, nil
	}}
	s, _ := newTestServer(t, up, nil)
	body := `{"model":"deep-reasoner","stream":true,"messages":[{"role":"user","content":"hello"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("pre-TTFT retry failed: %d %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Mesh-Node") == "" || rec.Header().Get("X-Mesh-Node") == firstNode {
		t.Fatalf("expected retry on another node, first=%q served=%q", firstNode, rec.Header().Get("X-Mesh-Node"))
	}
	if up.callCount() != 2 {
		t.Fatalf("expected 2 upstream attempts, got %d", up.callCount())
	}
	out := rec.Body.String()
	if !strings.Contains(out, "recovered") || !strings.Contains(out, "data: [DONE]") {
		t.Fatalf("retried response invalid:\n%s", out)
	}
}

func TestClusterStatusAndGatewayIntrospection(t *testing.T) {
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.GatewayURL = "http://127.0.0.1:4000/v1"
		c.ClusterStatus = func() cluster.Status {
			return cluster.Status{
				MeshName: "mesh.local", NodeID: "node-a",
				Leader: cluster.LeaderInfo{LeaderID: "node-a", Endpoint: "http://127.0.0.1:4000", IsLeader: true, Healthy: true, Term: 3},
			}
		}
	})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/cluster", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("cluster status code=%d", rec.Code)
	}
	var payload map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload["available"] != true || payload["local_gateway"] != "http://127.0.0.1:4000/v1" {
		t.Fatalf("cluster payload missing gateway/availability: %+v", payload)
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/introspect", nil))
	for _, want := range []string{`"cors_preflight":true`, `"sse_done_marker":true`, `"mesh_url":"http://mesh.local:4000/v1"`, `"leader_id":"node-a"`} {
		if !strings.Contains(rec.Body.String(), want) {
			t.Errorf("introspect missing %s: %s", want, rec.Body.String())
		}
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/openapi.json", nil))
	for _, want := range []string{"/v1/cluster", "/cluster/rpc", "/ui/data.json", "http://127.0.0.1:4000"} {
		if !strings.Contains(rec.Body.String(), want) {
			t.Errorf("openapi missing %s", want)
		}
	}
}

func TestLocalGatewayReportsEffectiveListenOverride(t *testing.T) {
	const custom = "http://127.0.0.1:43123/v1"
	s, _ := newTestServer(t, &mockUpstream{}, func(c *Config) {
		c.GatewayURL = custom
		c.ClusterStatus = func() cluster.Status { return cluster.Status{MeshName: "mesh.local", NodeID: "node-custom"} }
	})
	for _, path := range []string{"/v1/cluster", "/v1/introspect"} {
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), custom) {
			t.Fatalf("%s did not report effective local gateway %q: %d %s", path, custom, rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Body.String(), "127.0.0.1:4000/v1") {
			t.Fatalf("%s still reports hardcoded gateway: %s", path, rec.Body.String())
		}
	}
}
