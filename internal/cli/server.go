package cli

import (
	"context"
	"crypto/subtle"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/cluster"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
	"github.com/teempai/inference-mesh/internal/runtime"
	"github.com/teempai/inference-mesh/internal/telemetry"
	"github.com/teempai/inference-mesh/internal/ui"
)

type daemonServer struct {
	addr               string
	tlsEnabled         bool
	clientAuthRequired bool
	httpServer         *http.Server
	mockServer         *http.Server
	store              *stateStore
	cluster            *cluster.Cluster
	supervisor         *runtime.Supervisor
	mdns               *cluster.MDNSResponder
	rpcProxy           *runtime.AuthenticatedRPCProxy
	mgr                *node.Manager

	cancel       context.CancelFunc
	wg           sync.WaitGroup
	shutdownOnce sync.Once
	shutdownErr  error
}

// track registers a background goroutine so Shutdown can wait for it to exit
// before returning (and before callers tear down temp dirs/state files).
func (d *daemonServer) track(fn func()) {
	d.wg.Add(1)
	go func() {
		defer d.wg.Done()
		fn()
	}()
}

// Shutdown cancels the daemon's internal context, stops HTTP/cluster/mDNS/
// supervisor resources, and waits (bounded by timeout) for every tracked
// background goroutine to exit so no state/TLS writes overlap cleanup.
func (d *daemonServer) Shutdown(timeout time.Duration) error {
	if d == nil {
		return nil
	}
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	d.shutdownOnce.Do(func() {
		if d.cancel != nil {
			d.cancel()
		}
		if d.httpServer != nil {
			gctx, gcancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
			if err := d.httpServer.Shutdown(gctx); err != nil {
				if cerr := d.httpServer.Close(); cerr != nil && d.shutdownErr == nil {
					d.shutdownErr = cerr
				}
			}
			gcancel()
		}
		if d.mockServer != nil {
			gctx, gcancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
			if err := d.mockServer.Shutdown(gctx); err != nil {
				if cerr := d.mockServer.Close(); cerr != nil && d.shutdownErr == nil {
					d.shutdownErr = cerr
				}
			}
			gcancel()
		}
		if d.supervisor != nil {
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			d.supervisor.Close(ctx)
			cancel()
		}
		if d.cluster != nil {
			_ = d.cluster.Close()
		}
		if d.mdns != nil {
			_ = d.mdns.Close()
		}
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		done := make(chan struct{})
		go func() {
			d.wg.Wait()
			close(done)
		}()
		select {
		case <-done:
		case <-ctx.Done():
			d.shutdownErr = ctx.Err()
		}
		if d.supervisor != nil && d.shutdownErr == nil {
			if err := d.supervisor.WaitBackground(ctx); err != nil {
				d.shutdownErr = err
			}
		}
		cancel()
		// Close the store gate after all background workers exit so no new or
		// in-flight mutate can run concurrently with the final state save.
		if d.store != nil {
			d.store.close()
		}
		// Persist the final merged state only after every background worker has
		// exited so no mutate can race with or overwrite this write.
		if d.store != nil && d.mgr != nil {
			if err := d.store.finalize(d.mgr); err != nil && d.shutdownErr == nil {
				d.shutdownErr = err
			}
		}
	})
	return d.shutdownErr
}

// stateStore coordinates the daemon's in-memory node manager with the
// persisted state file so external CLI/MCP mutations are visible immediately
// and are never clobbered by daemon admin writes or graceful shutdown.
var errStateStoreClosed = errors.New("state store closed")

type stateStore struct {
	path   string
	mu     sync.Mutex
	sig    string
	closed bool
}

func (s *stateStore) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

func newStateStore(path string) *stateStore {
	return &stateStore{path: path}
}

// sync reloads the manager from disk under the state lock whenever the state
// file changed externally (for example through the CLI or MCP server).
func (s *stateStore) sync(mgr *node.Manager) error {
	if s == nil || s.path == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errStateStoreClosed
	}
	return node.WithStateFileLock(s.path, func() error {
		sig := stateFileSignature(s.path)
		if sig == "" || sig == s.sig {
			return nil
		}
		if err := mgr.LoadState(s.path); err != nil {
			return err
		}
		s.sig = sig
		return nil
	})
}

// mutate reloads the latest disk state, applies fn, and atomically persists
// the result while holding the cross-process lock so concurrent external
// mutations are merged rather than overwritten.
func (s *stateStore) mutate(mgr *node.Manager, fn func() error) error {
	if s == nil || s.path == "" {
		return fn()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errStateStoreClosed
	}
	return node.WithStateFileLock(s.path, func() error {
		if stateFileSignature(s.path) != "" {
			if err := mgr.LoadState(s.path); err != nil {
				return err
			}
		}
		if err := fn(); err != nil {
			return err
		}
		if err := mgr.SaveState(s.path); err != nil {
			return err
		}
		s.sig = stateFileSignature(s.path)
		return nil
	})
}

// finalize reloads the newest persisted state before the daemon's final save
// so graceful shutdown preserves newer external CLI/MCP edits.
func (s *stateStore) finalize(mgr *node.Manager) error {
	if s == nil || s.path == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return node.WithStateFileLock(s.path, func() error {
		if stateFileSignature(s.path) != "" {
			if err := mgr.LoadState(s.path); err != nil {
				return err
			}
		}
		if err := mgr.SaveState(s.path); err != nil {
			return err
		}
		s.sig = stateFileSignature(s.path)
		return nil
	})
}

func routerDefaultPolicy() *router.Policy { return router.DefaultPolicy() }

// loadRouterPolicy loads a router policy from disk. If the file uses the
// internal policy schema, it converts transparently via JSON.
func loadRouterPolicy(path string) (*router.Policy, error) {
	if rp, err := router.LoadPolicy(path); err == nil {
		return rp, nil
	}
	ip, err := policy.LoadPolicy(path)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(ip)
	if err != nil {
		return nil, err
	}
	rp, err := router.ParsePolicy(b)
	if err != nil {
		return nil, err
	}
	return rp, nil
}

// dynamicProvider derives a live router FleetSnapshot from the node manager
// and catalog engine on every request, keeping /v1/models, /v1/capabilities
// and /v1/catalog/runnable accurate as nodes join, drain, or leave.
type dynamicProvider struct {
	mgr                *node.Manager
	engine             *catalog.Engine
	pol                *policy.Policy
	mock               bool
	mockAddr           string
	gatewayURL         string
	store              *stateStore
	cluster            *cluster.Cluster
	routerSrv          *router.Server
	progress           *catalog.PullProgressTracker
	sup                *runtime.Supervisor
	clientAuthRequired bool
}

func newDynamicProvider(mgr *node.Manager, pol *policy.Policy, mock bool) *dynamicProvider {
	if pol == nil {
		pol = policy.DefaultPolicy()
	}
	return &dynamicProvider{mgr: mgr, engine: catalog.NewEngine(pol), pol: pol, mock: mock}
}

func nodeURL(n node.Node) string {
	addr := strings.TrimSpace(n.Address)
	if addr == "" {
		return ""
	}
	if strings.Contains(addr, "://") {
		return addr
	}
	return "http://" + addr
}

func (p *dynamicProvider) Snapshot() router.FleetSnapshot {
	if p.store != nil {
		// Best-effort refresh so live CLI/MCP state edits appear on the very
		// next HTTP request without restarting the daemon.
		_ = p.store.sync(p.mgr)
	}
	nodes := p.mgr.List()
	if p.mock {
		const mockID = "mesh-mock-local"
		found := false
		for _, n := range nodes {
			if n.ID == mockID {
				found = true
				break
			}
		}
		if !found {
			mockAddr := p.mockAddr
			if mockAddr == "" {
				mockAddr = "127.0.0.1:11434"
			}
			nodes = append(nodes, node.Node{
				ID: mockID, Name: "local mock runtime", Address: mockAddr,
				State: node.StateApproved, Role: "gpu_node",
				Tags: []string{"local", "approved", "low_latency"},
				Hardware: node.Hardware{
					RAMTotalGB: 64, RAMFreeGB: 64, VRAMTotalGB: 32, VRAMFreeGB: 32,
					MemoryBandwidthGBs: 500, DiskTotalGB: 1000, DiskFreeGB: 800,
					DiskBudgetGB: 700, MaxDiskGB: 500, AutoDownload: true,
				},
				Runtimes: []string{"mock"},
			})
		}
	}
	if p.cluster != nil {
		recs := make([]cluster.NodeRecord, 0, len(nodes))
		for _, n := range nodes {
			recs = append(recs, cluster.NodeRecordFromNode(n, ""))
		}
		_ = p.cluster.SyncNodes(recs)
		// Merge confirmed approved peer state replicated by the cluster into
		// the router snapshot; this keeps isolated-state-file daemons coherent
		// across peer/leader failover without any shared filesystem.
		local := make(map[string]bool, len(nodes))
		for _, n := range nodes {
			local[n.ID] = true
		}
		state := p.cluster.State()
		ids := make([]string, 0, len(state.Nodes))
		for id := range state.Nodes {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, id := range ids {
			rec := state.Nodes[id]
			if local[id] || rec.State != string(node.StateApproved) {
				continue
			}
			if rec.Address != "" {
				if err := policy.ValidateAddress(rec.Address); err != nil {
					continue
				}
			}
			nodes = append(nodes, nodeFromClusterRecord(rec))
			local[id] = true
		}
	}
	csnap := p.engine.Snapshot(nodes)
	out := router.FleetSnapshot{
		GeneratedAt:  time.Now().UTC(),
		Nodes:        make([]router.NodeView, 0, len(nodes)),
		Runnable:     make([]router.RunnableModel, 0, len(csnap.Runnable)),
		Capabilities: map[string]router.CapabilitySummary{},
	}
	// Per-node models/capabilities derived from the live runnable catalog.
	nodeModels := map[string][]string{}
	nodeCapSet := map[string]map[string]bool{}
	for _, rm := range csnap.Runnable {
		for _, id := range rm.EligibleNodes {
			nodeModels[id] = append(nodeModels[id], rm.ID)
			if nodeCapSet[id] == nil {
				nodeCapSet[id] = map[string]bool{}
			}
			for _, c := range rm.Capabilities {
				nodeCapSet[id][c] = true
			}
		}
		out.Runnable = append(out.Runnable, router.RunnableModel{
			ID: rm.ID, DisplayName: rm.ID, Capabilities: rm.Capabilities, Roles: rm.Roles,
			ContextLength: rm.ContextLength, Quantization: rm.Quantization, Runtime: rm.Runtime,
			RequiredMemoryGB: rm.RequiredMemoryGB, EstimatedTokPerSec: rm.EstimatedTokS,
			Strategy: rm.Placement, EligibleNodes: rm.EligibleNodes,
			Replicas: rm.Replicas, ReplicaGroups: rm.ReplicaGroups, LayerSplits: rm.LayerSplits,
			DiskRequirementGB: rm.DiskRequirementGB, Downloaded: rm.Downloaded, Loaded: rm.Loaded,
		})
	}
	for _, n := range nodes {
		state := string(n.State)
		quarantined := n.State == node.StateQuarantined
		roles := []string{}
		if n.Role != "" && n.Role != "auto" {
			roles = append(roles, n.Role)
		}
		caps := make([]string, 0, len(nodeCapSet[n.ID]))
		for c := range nodeCapSet[n.ID] {
			caps = append(caps, c)
		}
		healthy := state == string(node.StateApproved)
		modelsForNode := append([]string(nil), nodeModels[n.ID]...)
		if strings.HasPrefix(n.ID, "local-sidecar-") && p.sup != nil && len(n.LoadedModels) > 0 {
			running := map[string]bool{}
			for _, mp := range p.sup.Status().Processes {
				if mp.State == "running" {
					running[strings.ToLower(mp.ModelID)] = true
				}
			}
			live := make([]string, 0, len(n.LoadedModels))
			for _, m := range n.LoadedModels {
				if running[strings.ToLower(m)] {
					live = append(live, m)
				}
			}
			if len(live) == 0 {
				healthy = false
			}
			modelsForNode = live
		}
		out.Nodes = append(out.Nodes, router.NodeView{
			ID: n.ID, URL: nodeURL(n), State: state, Quarantined: quarantined,
			Tags: append([]string(nil), n.Tags...), Roles: roles,
			Capabilities: caps, Models: modelsForNode,
			Healthy:  healthy,
			MemoryGB: n.UsableMemoryGB(), BandwidthGBs: n.Hardware.MemoryBandwidthGBs,
			Runtime: firstRuntime(n.Runtimes),
		})
	}
	for _, c := range p.engine.ResolveCapabilities(nodes) {
		out.Capabilities[c.Capability] = router.CapabilitySummary{
			Name: c.Capability, Available: c.Available,
			Models: c.Models, RequiredTags: c.RequireTags, Nodes: c.Nodes,
		}
	}
	return out
}

func nodeFromClusterRecord(rec cluster.NodeRecord) node.Node {
	return node.Node{
		ID: rec.ID, Address: rec.Address, State: node.State(rec.State), Role: rec.Role,
		Tags: append([]string(nil), rec.Tags...), Hardware: rec.Hardware,
		Runtimes:         append([]string(nil), rec.Runtimes...),
		DownloadedModels: append([]string(nil), rec.DownloadedModels...),
		LoadedModels:     append([]string(nil), rec.LoadedModels...),
		DrainReason:      rec.DrainReason, QuarantineReason: rec.QuarantineReason,
		LastSeen: rec.LastSeen,
	}
}

func firstNonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

func firstRuntime(rs []string) string {
	if len(rs) == 0 {
		return ""
	}
	return rs[0]
}

func (p *dynamicProvider) DashboardData() ui.Data {
	snap := p.Snapshot()
	now := time.Now().UTC()
	gw := p.gatewayURL
	if gw == "" {
		gw = "http://127.0.0.1:4000/v1"
	}
	data := ui.Data{
		SchemaVersion: 1, Version: Version, LocalOnly: true, ClientAuthRequired: p.clientAuthRequired, GeneratedAt: now,
		Nodes:    make([]ui.NodeCard, 0, len(snap.Nodes)),
		MeshName: cluster.DefaultMeshName, Leader: "", GatewayURL: gw,
	}
	if p.routerSrv != nil {
		ms := p.routerSrv.MetricsSnapshot()
		if v, ok := ms["requests"].(int64); ok {
			data.Metrics.Requests = v
		}
		if v, ok := ms["prefix_hit_rate"].(float64); ok {
			data.Metrics.PrefixHitRate = v
		}
		if ss, ok := ms["scheduler"].(router.SchedulerSnapshot); ok {
			data.Metrics.ActiveRequests = ss.Active
			data.Metrics.QueueDepth = ss.Pending
		}
	}
	if p.cluster != nil {
		st := p.cluster.Status()
		data.MeshName = st.MeshName
		data.Leader = st.Leader.LeaderID
		data.LeaderEndpoint = st.Leader.Endpoint
		data.IsLeader = st.Leader.IsLeader
		data.LeaderHealthy = st.Leader.Healthy
		data.Term = st.Leader.Term
	}
	drainByID := map[string]string{}
	transientByID := map[string]bool{}
	batteryByID := map[string]bool{}
	for _, n := range p.mgr.List() {
		drainByID[n.ID] = n.DrainReason
		transientByID[n.ID] = cluster.IsTransient(n)
		batteryByID[n.ID] = n.Hardware.OnBattery
	}
	for _, n := range snap.Nodes {
		data.Nodes = append(data.Nodes, ui.NodeCard{
			ID: n.ID, Role: strings.Join(n.Roles, ","), State: n.State,
			OwnerBusy: n.OwnerBusy, MemoryGB: n.MemoryGB, Bandwidth: n.BandwidthGBs,
			Tags: n.Tags, Runtimes: []string{n.Runtime},
			DrainReason: drainByID[n.ID], Transient: transientByID[n.ID], OnBattery: batteryByID[n.ID],
		})
	}
	for _, m := range snap.Runnable {
		data.Runnable = append(data.Runnable, ui.ModelCard{
			ID: m.ID, Strategy: m.Strategy, RequiredMemoryGB: m.RequiredMemoryGB,
			DiskRequirementGB: m.DiskRequirementGB,
			EstimatedTokPerS:  m.EstimatedTokPerSec, EligibleNodes: m.EligibleNodes,
			Downloaded: m.Downloaded, Loaded: m.Loaded, Capabilities: m.Capabilities,
		})
		data.Placements = append(data.Placements, ui.PlacementRow{
			ModelID: m.ID, Strategy: m.Strategy, Nodes: m.EligibleNodes,
			Primary: firstString(m.EligibleNodes),
		})
	}
	if p.progress != nil {
		for _, lp := range p.progress.Snapshot() {
			data.ActiveLoads = append(data.ActiveLoads, ui.LoadProgress{
				ModelID: lp.ModelID, Runtime: lp.Runtime, Phase: lp.Phase,
				BytesDone: lp.BytesDone, BytesTotal: lp.BytesTotal,
				Percent: lp.Percent, Message: lp.Message,
			})
		}
	}
	return data
}

func firstString(xs []string) string {
	if len(xs) == 0 {
		return ""
	}
	return xs[0]
}

// adminAdapter exposes node.Manager lifecycle operations to router admin endpoints.
type adminAdapter struct {
	mgr   *node.Manager
	store *stateStore
}

func (a *adminAdapter) Approve(id string, tags []string) error {
	return a.store.mutate(a.mgr, func() error {
		_, err := a.mgr.Approve(id, tags)
		return err
	})
}

func (a *adminAdapter) Revoke(id string) error {
	return a.store.mutate(a.mgr, func() error {
		_, err := a.mgr.Revoke(id)
		return err
	})
}

func (a *adminAdapter) Drain(id, reason string) error {
	return a.store.mutate(a.mgr, func() error {
		_, err := a.mgr.Drain(id, reason)
		return err
	})
}

func (a *adminAdapter) Undrain(id string) error {
	return a.store.mutate(a.mgr, func() error {
		_, err := a.mgr.Undrain(id)
		return err
	})
}

func clientKeysFromEnv() []string {
	raw := os.Getenv("MESH_CLIENT_KEYS")
	if raw == "" {
		return nil
	}
	return splitCSV(raw)
}

func isLoopbackBindHost(host string) bool {
	h := strings.TrimSpace(strings.Trim(host, "[]"))
	if h == "" || strings.EqualFold(h, "localhost") {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return ip.IsLoopback()
	}
	return false
}

type daemonOptions struct {
	nodeID                  string
	advertiseEndpoint       string
	meshName                string
	clusterPeers            string
	serviceHook             string
	autoDiscover            bool
	plugAndPlay             bool
	allowUnauthenticatedLAN bool
}

func startDaemon(ctx context.Context, listen, statePath, polPath string, mgr *node.Manager, pol *policy.Policy, rpol *router.Policy, mock bool) (*daemonServer, error) {
	return startDaemonWithOptions(ctx, listen, statePath, polPath, mgr, pol, rpol, mock, daemonOptions{})
}

func startDaemonWithOptions(ctx context.Context, listen, statePath, polPath string, mgr *node.Manager, pol *policy.Policy, rpol *router.Policy, mock bool, opts daemonOptions) (*daemonServer, error) {
	dctx, dcancel := context.WithCancel(ctx)
	ok := false
	defer func() {
		if !ok {
			dcancel()
		}
	}()
	ln, err := net.Listen("tcp", listen)
	if err != nil {
		dcancel()
		return nil, fmt.Errorf("listen %s: %w", listen, err)
	}
	store := newStateStore(statePath)
	ds := &daemonServer{store: store, mgr: mgr}
	provider := newDynamicProvider(mgr, pol, mock)
	provider.store = store

	var mockSrv *http.Server
	if mock {
		mln, merr := net.Listen("tcp", "127.0.0.1:0")
		if merr != nil {
			ln.Close()
			dcancel()
			return nil, fmt.Errorf("start local mock runtime: %w", merr)
		}
		ma := runtime.NewMock()
		mockSrv = &http.Server{Handler: ma, ReadHeaderTimeout: 5 * time.Second}
		provider.mockAddr = mln.Addr().String()
		ds.track(func() {
			_ = mockSrv.Serve(mln)
		})
	}

	// Zero-SPOF control plane: every daemon runs a cluster participant and its
	// own local OpenAI gateway. Leader lease defaults to 3s (failover <=5s).
	// Load persisted 0600 cluster.json pairing config as fallback when env vars
	// are unset so multi-device clusters work without manual env setup.
	addr := ln.Addr().String()
	provider.gatewayURL = "http://" + addr + "/v1"
	clusterCfgPath := discovery.ClusterConfigPath(statePath)
	persistedClusterCfg, _, _ := discovery.LoadClusterConfig(clusterCfgPath)

	clusterKey := strings.TrimSpace(os.Getenv("MESH_CLUSTER_KEY"))
	if clusterKey == "" {
		clusterKey = strings.TrimSpace(persistedClusterCfg.ClusterKey)
	}
	host, port, _ := net.SplitHostPort(addr)
	peerEnv := strings.TrimSpace(firstNonEmpty(opts.clusterPeers, os.Getenv("MESH_CLUSTER_PEERS")))
	if peerEnv != "" && clusterKey == "" {
		ln.Close()
		if mockSrv != nil {
			_ = mockSrv.Close()
		}
		dcancel()
		return nil, fmt.Errorf("%w: MESH_CLUSTER_KEY is required when MESH_CLUSTER_PEERS is configured", policy.ErrLocalOnly)
	}
	tel0 := telemetry.ProbeLocal()
	supCfg := runtime.SupervisorConfigFromPolicyAndHardware(pol, node.Hardware{
		CPU: tel0.CPU, RAMTotalGB: tel0.RAMTotalGB, RAMFreeGB: tel0.RAMFreeGB,
		VRAMTotalGB: tel0.VRAMTotalGB, VRAMFreeGB: tel0.VRAMFreeGB, UnifiedMemory: tel0.UnifiedMemory,
		OnBattery: tel0.OnBattery, LidClosed: tel0.LidClosed,
	})
	// Live battery/lid telemetry drives proactive health-probe drain in production.
	supCfg.HardwareHealth = func() runtime.HardwarePowerState {
		snap := telemetry.ProbeLocal()
		return runtime.HardwarePowerState{OnBattery: snap.OnBattery, LidClosed: snap.LidClosed, BatteryPct: snap.BatteryPct}
	}
	sup := runtime.NewSupervisor(supCfg)
	nodeID := strings.TrimSpace(opts.nodeID)
	if nodeID == "" {
		nodeID = strings.TrimSpace(os.Getenv("MESH_NODE_ID"))
	}
	if nodeID == "" {
		nodeID = strings.TrimSpace(persistedClusterCfg.NodeID)
	}
	if nodeID == "" {
		hn, _ := os.Hostname()
		if hn == "" {
			hn = "node"
		}
		nodeID = hn + "-" + port
	}
	ctls, _ := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(statePath), nodeID)
	tlsEnabled := resolveClusterTLSEnabled(os.Getenv, persistedClusterCfg)
	if tlsEnabled && ctls == nil {
		ln.Close()
		if mockSrv != nil {
			_ = mockSrv.Close()
		}
		dcancel()
		return nil, fmt.Errorf("cluster TLS enabled but CA/mTLS bootstrap failed")
	}
	// Active health probe loop covers managed engines plus discovered loopback
	// local engines, and consumes live HardwareHealth for battery/lid drain.
	sup.StartHealthProbe(dctx, func() []runtime.HealthProbeTarget {
		discovered := runtime.DiscoverLocalEndpoints(dctx)
		targets := make([]runtime.HealthProbeTarget, 0, len(discovered))
		for _, eng := range discovered {
			if !eng.Running || strings.TrimSpace(eng.Address) == "" {
				continue
			}
			u, uerr := url.Parse(eng.Address)
			if uerr != nil || u.Hostname() == "" || !policy.IsLocalHost(u.Hostname()) {
				continue
			}
			modelID := ""
			if len(eng.LoadedModels) > 0 {
				modelID = eng.LoadedModels[0]
			}
			targets = append(targets, runtime.HealthProbeTarget{
				ModelID: modelID, Runtime: eng.Runtime, Endpoint: eng.Address, Local: true,
			})
		}
		return targets
	}, nil)
	scheme := "http"
	if tlsEnabled {
		scheme = "https"
	}
	provider.gatewayURL = scheme + "://" + addr + "/v1"
	advertiseEndpoint := strings.TrimSpace(opts.advertiseEndpoint)
	if advertiseEndpoint == "" {
		advertiseEndpoint = strings.TrimSpace(os.Getenv("MESH_ADVERTISE_ENDPOINT"))
	}
	if advertiseEndpoint == "" {
		advertiseEndpoint = strings.TrimSpace(persistedClusterCfg.AdvertiseEndpoint)
	}
	if advertiseEndpoint == "" {
		if host == "" || host == "0.0.0.0" || host == "::" {
			host = "127.0.0.1"
		}
		advertiseEndpoint = scheme + "://" + net.JoinHostPort(host, port)
	} else if tlsEnabled && len(advertiseEndpoint) >= 7 && strings.EqualFold(advertiseEndpoint[:7], "http://") {
		advertiseEndpoint = "https://" + advertiseEndpoint[7:]
	}
	tel := telemetry.ProbeLocal()
	allowBatteryLeader := strings.EqualFold(strings.TrimSpace(os.Getenv("MESH_CLUSTER_ALLOW_BATTERY_LEADER")), "1") ||
		strings.EqualFold(strings.TrimSpace(os.Getenv("MESH_CLUSTER_ALLOW_BATTERY_LEADER")), "true")
	onBattery := tel.OnBattery && !allowBatteryLeader
	lidClosed := tel.LidClosed && !allowBatteryLeader
	ht := cluster.NewHTTPTransport()
	ht.ClusterKey = clusterKey
	if tlsEnabled && ctls != nil {
		ht.EnableTLS(ctls.ClientTLSConfig("", persistedClusterCfg.CAFingerprint))
	}
	mdnsResp := cluster.NewMDNSResponder()
	_ = mdnsResp.Start(dctx) // best-effort LAN :5353 responder; falls back gracefully if port busy
	ccfg := cluster.Config{
		NodeID: nodeID, MeshName: firstNonEmpty(opts.meshName, firstNonEmpty(os.Getenv("MESH_MESH_NAME"), persistedClusterCfg.MeshName)),
		Endpoint: advertiseEndpoint, GatewayURL: scheme + "://" + addr + "/v1",
		Eligible:  os.Getenv("MESH_CLUSTER_INELIGIBLE") == "",
		OnBattery: onBattery, LidClosed: lidClosed,
		Transient:  onBattery || lidClosed,
		Transport:  ht,
		Advertiser: cluster.NewFallbackAdvertiser(mdnsResp),
	}
	seenPeers := map[string]bool{}
	if peerEnv != "" {
		for _, entry := range strings.Split(peerEnv, ",") {
			entry = strings.TrimSpace(entry)
			if entry == "" {
				continue
			}
			parts := strings.SplitN(entry, "=", 2)
			if len(parts) != 2 {
				ln.Close()
				if mockSrv != nil {
					_ = mockSrv.Close()
				}
				dcancel()
				return nil, fmt.Errorf("%w: invalid MESH_CLUSTER_PEERS entry %q (want id=url)", policy.ErrLocalOnly, entry)
			}
			pid, purl := strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1])
			if err := ht.SetPeer(pid, purl); err != nil {
				ln.Close()
				if mockSrv != nil {
					_ = mockSrv.Close()
				}
				dcancel()
				return nil, fmt.Errorf("%w: peer %q rejected: %v", policy.ErrLocalOnly, pid, err)
			}
			seenPeers[pid] = true
			ccfg.InitialPeers = append(ccfg.InitialPeers, cluster.Member{ID: pid, Endpoint: purl, Eligible: true})
		}
	} else if clusterKey != "" {
		for pid, purl := range persistedClusterCfg.Peers {
			if pid == "" || pid == nodeID || seenPeers[pid] {
				continue
			}
			if err := ht.SetPeer(pid, purl); err != nil {
				continue
			}
			seenPeers[pid] = true
			ccfg.InitialPeers = append(ccfg.InitialPeers, cluster.Member{ID: pid, Endpoint: purl, Eligible: true})
		}
	}
	if cmd := strings.TrimSpace(firstNonEmpty(opts.serviceHook, os.Getenv("MESH_SERVICE_HOOK_COMMAND"))); cmd != "" {
		argv := strings.Fields(cmd)
		ccfg.ServiceHook = &cluster.CommandHook{LeaderCommand: argv}
	}
	cl, cerr := cluster.New(ccfg)
	if cerr != nil {
		ln.Close()
		dcancel()
		return nil, cerr
	}
	if serr := cl.Start(dctx); serr != nil {
		ln.Close()
		dcancel()
		return nil, serr
	}
	if pb, merr := json.Marshal(pol); merr == nil {
		_ = cl.SetPolicy(pb)
	}
	provider.cluster = cl

	// Authenticated rpc-server tunnel proxy route: loopback-only upstream,
	// cluster key and/or verified mTLS peer cert, paired-peer IP allowlist,
	// and explicit loopback worker port allowlist.
	var rpcProxy *runtime.AuthenticatedRPCProxy
	{
		peerIPs := []string{"127.0.0.1", "::1"}
		seenIP := map[string]bool{"127.0.0.1": true, "::1": true}
		addEndpointIP := func(ep string) {
			u, uerr := url.Parse(strings.TrimSpace(ep))
			if uerr != nil {
				return
			}
			host := u.Hostname()
			if ip := net.ParseIP(host); ip != nil && !ip.IsUnspecified() {
				key := ip.String()
				if !seenIP[key] {
					seenIP[key] = true
					peerIPs = append(peerIPs, key)
				}
			}
		}
		for _, ep := range persistedClusterCfg.Peers {
			addEndpointIP(ep)
		}
		for _, m := range ccfg.InitialPeers {
			addEndpointIP(m.Endpoint)
		}
		for _, m := range cl.Status().Peers {
			addEndpointIP(m.Endpoint)
		}
		ports := make([]int, 0, 24)
		for p := 50052; p <= 50075; p++ {
			ports = append(ports, p)
		}
		for _, eng := range runtime.DiscoverLocalEndpoints(dctx) {
			if !eng.Running {
				continue
			}
			if u, uerr := url.Parse(eng.Address); uerr == nil {
				if pnum, perr := strconv.Atoi(u.Port()); perr == nil && pnum >= 1024 {
					ports = append(ports, pnum)
				}
			}
		}
		rpcProxy, _ = runtime.NewAuthenticatedRPCProxy(runtime.RPCProxyConfig{
			ClusterKey: clusterKey, AllowedPeerIPs: peerIPs, AllowedPorts: ports, RequireMTLS: tlsEnabled,
		})
	}

	var specDecBackend router.SpecDecBackend
	if pol != nil && pol.EffectiveAutomation().SpecDecAuto {
		specDecBackend = router.NewHTTPSpecDecBackend()
	}
	progress := catalog.NewPullProgressTracker()
	provider.progress = progress
	provider.sup = sup
	var coldLoader router.ColdStartLoader
	if !mock {
		coldLoader = &daemonColdStartLoader{
			NodeID: nodeID, Manager: mgr, Store: store, Policy: pol, Supervisor: sup,
			Progress: progress, OllamaURL: os.Getenv("MESH_OLLAMA_URL"),
		}
	}
	clientKeys := clientKeysFromEnv()
	if !isLoopbackBindHost(host) && len(clientKeys) == 0 && !opts.allowUnauthenticatedLAN && (pol == nil || pol.EffectiveSafety().RequireClientAuthOnLANEnabled()) {
		ck := strings.TrimSpace(persistedClusterCfg.ClientKey)
		if ck == "" {
			if generated, gerr := discovery.GenerateClusterKey(); gerr == nil {
				ck = generated
				persistedClusterCfg.ClientKey = ck
				if persistedClusterCfg.NodeID == "" {
					persistedClusterCfg.NodeID = nodeID
				}
				_ = discovery.SaveClusterConfig(clusterCfgPath, persistedClusterCfg)
			}
		}
		if ck != "" {
			clientKeys = []string{ck}
		}
	}
	provider.clientAuthRequired = len(clientKeys) > 0
	ds.clientAuthRequired = len(clientKeys) > 0
	rs, err := router.NewServer(router.Config{
		Policy:           rpol,
		PolicyPath:       polPath,
		Provider:         provider,
		Admin:            &adminAdapter{mgr: mgr, store: store},
		AdminKey:         os.Getenv("MESH_ADMIN_KEY"),
		ClientKeys:       clientKeys,
		Version:          Version,
		ClusterStatus:    cl.Status,
		GatewayURL:       scheme + "://" + addr + "/v1",
		SpecDec:          specDecBackend,
		SupervisorStatus: func() any { return sup.Status() },
		ColdStartLoader:  coldLoader,
		ColdStartTimeout: 30 * time.Second,
		RequestHooks: router.RequestHooks{
			BeginRequest: func(modelID string) { sup.BeginRequest(modelID) },
			EndRequest:   func(modelID string) { sup.EndRequest(modelID) },
			MarkUsed:     func(modelID string) { sup.MarkUsed(modelID) },
		},
	})
	if err != nil {
		_ = cl.Close()
		ln.Close()
		dcancel()
		return nil, err
	}
	provider.routerSrv = rs
	_ = provider.Snapshot()
	dash := ui.NewDashboard(provider)
	dash.SetClientKeys(clientKeys)
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.TrimSpace(r.Host) == "" {
			http.Error(w, "missing host header", http.StatusBadRequest)
			return
		}
		reqHost := r.Host
		if h, _, err := net.SplitHostPort(reqHost); err == nil {
			reqHost = h
		}
		if !policy.IsLocalHost(reqHost) {
			allowedCustom := false
			if pol != nil {
				for _, a := range pol.AllowLocalHostnames {
					if strings.EqualFold(a, reqHost) {
						allowedCustom = true
						break
					}
				}
			}
			if !allowedCustom {
				http.Error(w, "invalid non-local host header", http.StatusForbidden)
				return
			}
		}
		if strings.HasPrefix(r.URL.Path, "/cluster/") && r.URL.Path != "/cluster/pair-join" && tlsEnabled && (r.TLS == nil || len(r.TLS.VerifiedChains) == 0) {
			http.Error(w, "cluster mTLS peer certificate required", http.StatusUnauthorized)
			return
		}
		if r.URL.Path == "/cluster/link-probe" {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			if r.Header.Get("Origin") != "" {
				http.Error(w, "cross-origin cluster link-probe forbidden", http.StatusForbidden)
				return
			}
			if clusterKey == "" {
				http.Error(w, "cluster key required for /cluster/link-probe", http.StatusForbidden)
				return
			}
			got := r.Header.Get("X-Cluster-Key")
			if subtle.ConstantTimeCompare([]byte(got), []byte(clusterKey)) != 1 {
				http.Error(w, "unauthorized cluster link-probe", http.StatusUnauthorized)
				return
			}
			cluster.HandleLinkProbeHTTP(w, r)
			return
		}
		if r.URL.Path == "/cluster/shard-worker" {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			if r.Header.Get("Origin") != "" {
				http.Error(w, "cross-origin cluster shard-worker forbidden", http.StatusForbidden)
				return
			}
			if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type"))), "application/json") {
				http.Error(w, "content-type must be application/json", http.StatusUnsupportedMediaType)
				return
			}
			if clusterKey == "" {
				http.Error(w, "cluster key required for /cluster/shard-worker", http.StatusForbidden)
				return
			}
			got := r.Header.Get("X-Cluster-Key")
			if subtle.ConstantTimeCompare([]byte(got), []byte(clusterKey)) != 1 {
				http.Error(w, "unauthorized cluster shard-worker", http.StatusUnauthorized)
				return
			}
			var req runtime.ShardWorkerRequest
			if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 256<<10)).Decode(&req); err != nil {
				http.Error(w, "bad shard-worker request", http.StatusBadRequest)
				return
			}
			resp := runtime.HandleShardWorker(r.Context(), nodeID, sup, pol, req)
			w.Header().Set("Content-Type", "application/json")
			if !resp.Accepted && resp.Error != "" {
				w.WriteHeader(http.StatusForbidden)
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}
		if r.URL.Path == "/cluster/pair-join" {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			if r.Header.Get("Origin") != "" {
				http.Error(w, "cross-origin cluster pair-join forbidden", http.StatusForbidden)
				return
			}
			if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type"))), "application/json") {
				http.Error(w, "content-type must be application/json", http.StatusUnsupportedMediaType)
				return
			}
			if clusterKey == "" {
				http.Error(w, "cluster key required for /cluster/pair-join", http.StatusForbidden)
				return
			}
			got := r.Header.Get("X-Cluster-Key")
			if subtle.ConstantTimeCompare([]byte(got), []byte(clusterKey)) != 1 {
				http.Error(w, "unauthorized cluster pair-join", http.StatusUnauthorized)
				return
			}
			var req struct {
				Member cluster.Member `json:"member"`
				CSRPEM string         `json:"csr_pem,omitempty"`
			}
			if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 256<<10)).Decode(&req); err != nil {
				http.Error(w, "bad pair-join request", http.StatusBadRequest)
				return
			}
			// Prevent silently hijacking/overwriting an already-enrolled peer ID
			// (or this node's own ID), and require a non-empty peer endpoint.
			reqPeerID := strings.TrimSpace(req.Member.ID)
			reqPeerEP := strings.TrimSpace(req.Member.Endpoint)
			if reqPeerID == "" || reqPeerID == nodeID {
				http.Error(w, "peer rejected: invalid or conflicting node id", http.StatusConflict)
				return
			}
			if reqPeerEP == "" {
				http.Error(w, "peer rejected: endpoint is required", http.StatusBadRequest)
				return
			}
			for _, existing := range cl.Status().Peers {
				if existing.ID == reqPeerID && !strings.EqualFold(strings.TrimRight(existing.Endpoint, "/"), strings.TrimRight(reqPeerEP, "/")) {
					http.Error(w, "peer rejected: node id already enrolled with a different endpoint", http.StatusConflict)
					return
				}
			}
			// Validate and sign any CSR BEFORE mutating cluster membership,
			// rpc-proxy peer allowlist, or persisted cluster.json.
			var signedPEM []byte
			if strings.TrimSpace(req.CSRPEM) != "" && ctls != nil && ctls.CAKey != nil {
				var extraIPs []net.IP
				if u, uerr := url.Parse(req.Member.Endpoint); uerr == nil {
					if ip := net.ParseIP(u.Hostname()); ip != nil {
						extraIPs = append(extraIPs, ip)
					}
				}
				var serr error
				signedPEM, serr = ctls.SignPeerCSR([]byte(req.CSRPEM), req.Member.ID, extraIPs)
				if serr != nil {
					http.Error(w, "peer CSR rejected: "+serr.Error(), http.StatusBadRequest)
					return
				}
			}
			if err := cl.RegisterPeer(req.Member); err != nil {
				http.Error(w, "peer rejected: "+err.Error(), http.StatusBadRequest)
				return
			}
			if rpcProxy != nil && req.Member.Endpoint != "" {
				_ = rpcProxy.AllowPeerEndpoint(req.Member.Endpoint)
			}
			// Persist the paired peer into 0600 cluster.json so restarts remember it.
			if cfg, _, lerr := discovery.LoadClusterConfig(clusterCfgPath); lerr == nil && req.Member.Endpoint != "" {
				if cfg.Peers == nil {
					cfg.Peers = map[string]string{}
				}
				cfg.NodeID = nodeID
				cfg.ClusterKey = clusterKey
				cfg.AdvertiseEndpoint = advertiseEndpoint
				cfg.Peers[req.Member.ID] = req.Member.Endpoint
				_ = discovery.SaveClusterConfig(clusterCfgPath, cfg)
			}
			peersOut := map[string]string{nodeID: advertiseEndpoint}
			for _, m := range cl.Status().Peers {
				if m.ID != "" && m.Endpoint != "" {
					peersOut[m.ID] = m.Endpoint
				}
			}
			respPayload := map[string]any{"accepted": true, "peers": peersOut}
			if len(signedPEM) > 0 && ctls != nil {
				respPayload["ca_cert_pem"] = string(ctls.CAPEM)
				respPayload["node_cert_pem"] = string(signedPEM)
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(respPayload)
			return
		}
		if r.URL.Path == runtime.RPCProxyPath {
			if rpcProxy == nil {
				http.Error(w, "rpc proxy unavailable: authentication not configured", http.StatusServiceUnavailable)
				return
			}
			rpcProxy.ServeHTTP(w, r)
			return
		}
		if r.URL.Path == "/cluster/rpc" {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			if r.Header.Get("Origin") != "" {
				http.Error(w, "cross-origin cluster rpc forbidden", http.StatusForbidden)
				return
			}
			if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type"))), "application/json") {
				http.Error(w, "content-type must be application/json", http.StatusUnsupportedMediaType)
				return
			}
			if clusterKey == "" {
				http.Error(w, "MESH_CLUSTER_KEY is required for /cluster/rpc", http.StatusForbidden)
				return
			}
			got := r.Header.Get("X-Cluster-Key")
			if subtle.ConstantTimeCompare([]byte(got), []byte(clusterKey)) != 1 {
				http.Error(w, "unauthorized cluster rpc", http.StatusUnauthorized)
				return
			}
			var msg cluster.RPCMessage
			if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&msg); err != nil {
				http.Error(w, "bad rpc", http.StatusBadRequest)
				return
			}
			resp := cl.HandleRPC(r.Context(), msg)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
			return
		}
		if r.URL.Path == "/ui" || r.URL.Path == "/ui/" || r.URL.Path == "/ui/data.json" {
			dash.ServeHTTP(w, r)
			return
		}
		rs.ServeHTTP(w, r)
	})
	srv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
		BaseContext:       func(net.Listener) context.Context { return dctx },
	}
	if tlsEnabled && ctls != nil {
		srv.TLSConfig = ctls.ServerTLSConfigForGateway()
	}
	ds.track(func() {
		if tlsEnabled && ctls != nil {
			_ = srv.ServeTLS(ln, "", "")
			return
		}
		_ = srv.Serve(ln)
	})

	// Unified host enrollment runs in the background so daemon HTTP and leader
	// election are never delayed by local runtime probing; the host node with
	// hardware telemetry is present even when zero engines are running.
	if !mock {
		ds.track(func() {
			_ = store.mutate(mgr, func() error {
				_, herr := autoEnrollHostNode(dctx, mgr, pol, true, nodeID)
				if herr == nil && opts.plugAndPlay {
					if cur, ok := mgr.Get(nodeID); ok && !cur.Hardware.AutoDownload {
						cur.Hardware.AutoDownload = true
						_, _ = mgr.Heartbeat(nodeID, cur.Hardware, cur.Runtimes)
					}
				}
				return herr
			})
		})
	}

	// Reciprocal startup handshake with persisted/configured peers so both
	// sides learn each other dynamically after a 1-command `mesh pair`.
	if clusterKey != "" && len(ccfg.InitialPeers) > 0 {
		selfMember := cluster.Member{
			ID:         nodeID,
			Endpoint:   advertiseEndpoint,
			GatewayURL: scheme + "://" + addr + "/v1",
			Eligible:   ccfg.Eligible,
		}
		initialPeers := append([]cluster.Member(nil), ccfg.InitialPeers...)
		ds.track(func() {
			for _, peer := range initialPeers {
				if peer.Endpoint == "" {
					continue
				}
				var pairTLS *tls.Config
				if tlsEnabled && ctls != nil {
					pairTLS = ctls.ClientTLSConfigForURL(peer.Endpoint, persistedClusterCfg.CAFingerprint)
				}
				if peersResp, ok := sendPairJoinHandshakeTLS(dctx, peer.Endpoint, clusterKey, selfMember, pairTLS); ok {
					for pid, pep := range peersResp {
						if pid != "" && pid != nodeID {
							_ = cl.RegisterPeer(cluster.Member{ID: pid, Endpoint: pep, Eligible: true})
							if rpcProxy != nil {
								_ = rpcProxy.AllowPeerEndpoint(pep)
							}
						}
					}
				}
			}
			// Measure real inter-node RTT + throughput on startup and every 60s
			// so planner.go automatically knows LAN/RDMA vs WAN links.
			probeAll := func() {
				var measured []node.Link
				for _, m := range cl.Status().Peers {
					if m.ID == "" || m.ID == nodeID || m.Endpoint == "" {
						continue
					}
					pctx, cancel := context.WithTimeout(dctx, 15*time.Second)
					var link node.Link
					var perr error
					if tlsEnabled && ctls != nil {
						link, perr = cluster.ProbePeerLinkTLS(pctx, m.ID, m.Endpoint, clusterKey, 512*1024, ctls.ClientTLSConfigForURL(m.Endpoint, persistedClusterCfg.CAFingerprint))
					} else {
						link, perr = cluster.ProbePeerLink(pctx, m.ID, m.Endpoint, clusterKey, 512*1024)
					}
					cancel()
					if perr == nil {
						measured = append(measured, link)
					}
				}
				if len(measured) > 0 {
					_ = store.mutate(mgr, func() error {
						if _, ok := mgr.Get(nodeID); !ok {
							if _, herr := autoEnrollHostNode(dctx, mgr, pol, true, nodeID); herr != nil {
								return nil
							}
						}
						return mgr.SetLinks(nodeID, measured)
					})
				}
			}
			probeAll()
			pt := time.NewTicker(60 * time.Second)
			defer pt.Stop()
			for {
				select {
				case <-dctx.Done():
					return
				case <-pt.C:
					probeAll()
				}
			}
		})
	}

	// Leader-driven cluster shard reconciliation loop: recomputes optimal
	// placement, executes shard plans, stops orphaned peer workers, and
	// degrades gracefully when peer capacity is lost. Non-leaders and policies
	// without auto_reconfigure_shards skip safely.
	if !mock {
		reconciler := &runtime.ClusterShardReconciler{
			NodeID: nodeID, Policy: pol, ClusterKey: clusterKey, LocalSupervisor: sup,
		}
		if tlsEnabled && ctls != nil {
			reconciler.TLSClientConfig = ctls.ClientTLSConfig("", persistedClusterCfg.CAFingerprint)
		}
		ds.track(func() {
			run := func() {
				status := cl.Status()
				peers := map[string]string{}
				for _, m := range status.Peers {
					if m.ID != "" && m.Endpoint != "" {
						peers[m.ID] = m.Endpoint
					}
				}
				reconciler.SetPeerEndpoints(peers)
				nodes := mgr.List()
				local := make(map[string]bool, len(nodes))
				for _, n := range nodes {
					local[n.ID] = true
				}
				state := cl.State()
				ids := make([]string, 0, len(state.Nodes))
				for id := range state.Nodes {
					ids = append(ids, id)
				}
				sort.Strings(ids)
				for _, id := range ids {
					rec := state.Nodes[id]
					if local[id] || rec.State != string(node.StateApproved) {
						continue
					}
					nodes = append(nodes, nodeFromClusterRecord(rec))
				}
				pnodes := plannerNodes(nodes)
				snap := catalog.NewEngine(pol).Snapshot(nodes)
				models := make([]planner.Model, 0, len(snap.Runnable))
				for _, rm := range snap.Runnable {
					models = append(models, planner.Model{
						ID: rm.ID, RequiredMemoryGB: rm.RequiredMemoryGB, MoE: rm.MoE,
						ContextLength: rm.ContextLength, Capabilities: rm.Capabilities,
					})
				}
				_, _ = reconciler.ReconcileClusterShards(dctx, status.Leader.IsLeader, pnodes, models)
			}
			t := time.NewTicker(5 * time.Second)
			defer t.Stop()
			for {
				select {
				case <-dctx.Done():
					return
				case <-sup.ReplanEvents():
					run()
				case <-t.C:
					run()
				}
			}
		})
	}

	// Automatic background local engine discovery & opt-in supervisor loop:
	// newly started engines or newly pulled models appear automatically.
	if opts.autoDiscover && !mock {
		ds.track(func() {
			reconcileOnce := func() {
				_ = store.mutate(mgr, func() error {
					if _, herr := autoEnrollHostNode(dctx, mgr, pol, true, nodeID); herr != nil {
						return herr
					}
					if opts.plugAndPlay {
						if cur, ok := mgr.Get(nodeID); ok && !cur.Hardware.AutoDownload {
							cur.Hardware.AutoDownload = true
							_, _ = mgr.Heartbeat(nodeID, cur.Hardware, cur.Runtimes)
						}
					}
					_, _, err := autoEnrollLocalEngines(dctx, mgr, pol, true)
					return err
				})
				if pol != nil && pol.EffectiveAutomation().AutoLaunchEngines {
					specs := buildSupervisorLaunchSpecs(pol, mgr)
					if len(specs) > 0 {
						_ = sup.ReconcilePlan(dctx, specs)
					}
				}
			}
			reconcileOnce()
			t := time.NewTicker(10 * time.Second)
			defer t.Stop()
			for {
				select {
				case <-dctx.Done():
					return
				case <-t.C:
					reconcileOnce()
				}
			}
		})
	}

	ds.addr = addr
	ds.tlsEnabled = tlsEnabled
	ds.httpServer = srv
	ds.mockServer = mockSrv
	ds.cluster = cl
	ds.supervisor = sup
	ds.mdns = mdnsResp
	ds.rpcProxy = rpcProxy
	ds.cancel = dcancel
	ok = true
	return ds, nil
}
