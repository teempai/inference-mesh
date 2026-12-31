package cluster

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

type testNode struct {
	cluster *Cluster
	adv     *MemoryAdvertiser
	peer    *testHook
}

type testHook struct {
	mu      sync.Mutex
	leaders []ServiceEndpoint
	stops   []ServiceEndpoint
}

func (h *testHook) OnLeader(_ context.Context, s ServiceEndpoint) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.leaders = append(h.leaders, s)
	return nil
}

func (h *testHook) OnFollower(_ context.Context, s ServiceEndpoint) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.stops = append(h.stops, s)
	return nil
}

func (h *testHook) leaderCalls() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.leaders)
}

func waitFor(t *testing.T, timeout time.Duration, cond func() bool, msg string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", msg)
}

type testClusterOpts struct {
	eligible  bool
	onBattery bool
	transient bool
	tags      []string
}

func buildTestCluster(t *testing.T, netw *Network, id, endpoint string, peers []Member, opts testClusterOpts) *testNode {
	t.Helper()
	adv := NewMemoryAdvertiser()
	hook := &testHook{}
	c, err := New(Config{
		NodeID: id, Endpoint: endpoint, Eligible: opts.eligible,
		OnBattery: opts.onBattery, Transient: opts.transient, Tags: opts.tags,
		InitialPeers: peers, Transport: netw, Advertiser: adv, ServiceHook: hook,
		LeaseTTL: 600 * time.Millisecond, HeartbeatInterval: 60 * time.Millisecond,
		ElectionTick: 15 * time.Millisecond, ElectionTimeout: 120 * time.Millisecond,
		ElectionJitter: 40 * time.Millisecond, RPCTimeout: 80 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("New(%s): %v", id, err)
	}
	if err := c.Start(context.Background()); err != nil {
		t.Fatalf("Start(%s): %v", id, err)
	}
	return &testNode{cluster: c, adv: adv, peer: hook}
}

func TestReplicatedStateAndSingleWriterPlacements(t *testing.T) {
	netw := NewNetwork()
	members := []Member{
		{ID: "a", Endpoint: "http://10.0.0.1:4000", Eligible: true},
		{ID: "b", Endpoint: "http://10.0.0.2:4000", Eligible: true},
	}
	a := buildTestCluster(t, netw, "a", "http://10.0.0.1:4000", members, testClusterOpts{eligible: true})
	b := buildTestCluster(t, netw, "b", "http://10.0.0.2:4000", members, testClusterOpts{eligible: true})
	defer a.cluster.Close()
	defer b.cluster.Close()
	waitFor(t, 2*time.Second, func() bool { return a.cluster.IsLeader() || b.cluster.IsLeader() }, "initial leader")
	if a.cluster.IsLeader() && b.cluster.IsLeader() {
		t.Fatal("two leaders in same term")
	}
	leader, follower := a, b
	if b.cluster.IsLeader() {
		leader, follower = b, a
	}
	if err := leader.cluster.UpsertNode(NodeRecord{
		ID: "node-1", State: "approved", Tags: []string{"local", "approved"},
		LoadedModels: []string{"qwen-fast"}, LastSeen: time.Now().UTC(),
	}); err != nil {
		t.Fatalf("UpsertNode: %v", err)
	}
	waitFor(t, time.Second, func() bool {
		_, ok := follower.cluster.State().Nodes["node-1"]
		return ok
	}, "replicated node record")
	if err := leader.cluster.SetPolicy([]byte(`{"local_only":true,"version":1}`)); err != nil {
		t.Fatalf("SetPolicy: %v", err)
	}
	if err := leader.cluster.SetPolicy([]byte(`{"local_only":false}`)); err == nil {
		t.Fatal("expected local_only=false policy rejection")
	}
	waitFor(t, time.Second, func() bool {
		return strings.Contains(string(follower.cluster.State().Policy), `"local_only":true`)
	}, "replicated policy")
	if err := follower.cluster.SetPlacements([]Placement{{ModelID: "qwen-fast", Nodes: []string{"node-1"}}}); err != ErrNotLeader {
		t.Fatalf("follower placement write must return ErrNotLeader, got %v", err)
	}
	if err := leader.cluster.SetPlacements([]Placement{{ModelID: "qwen-fast", Strategy: "single", Nodes: []string{"node-1"}, Primary: "node-1"}}); err != nil {
		t.Fatalf("leader SetPlacements: %v", err)
	}
	waitFor(t, time.Second, func() bool {
		ps := follower.cluster.State().Placements
		return len(ps) == 1 && ps[0].ModelID == "qwen-fast"
	}, "replicated placements")
	if got, ok := leader.adv.Lookup(DefaultMeshName); !ok || got != leader.cluster.cfg.Endpoint {
		t.Fatalf("mesh.local advertised %q, want %q", got, leader.cluster.cfg.Endpoint)
	}
}

func TestLeaderFailoverReplicatesStateAndReadvertises(t *testing.T) {
	netw := NewNetwork()
	members := []Member{
		{ID: "node-a", Endpoint: "http://10.0.0.10:4000", Eligible: true},
		{ID: "node-b", Endpoint: "http://10.0.0.11:4000", Eligible: true},
		{ID: "node-c", Endpoint: "http://10.0.0.12:4000", Eligible: true},
	}
	a := buildTestCluster(t, netw, "node-a", "http://10.0.0.10:4000", members, testClusterOpts{eligible: true})
	b := buildTestCluster(t, netw, "node-b", "http://10.0.0.11:4000", members, testClusterOpts{eligible: true})
	c := buildTestCluster(t, netw, "node-c", "http://10.0.0.12:4000", members, testClusterOpts{eligible: true})
	defer b.cluster.Close()
	defer c.cluster.Close()
	all := []*testNode{a, b, c}
	waitFor(t, 2*time.Second, func() bool {
		for _, n := range all {
			if n.cluster.IsLeader() {
				return true
			}
		}
		return false
	}, "initial leader")
	var oldLeader *testNode
	var survivors []*testNode
	for _, n := range all {
		if n.cluster.IsLeader() {
			oldLeader = n
		} else {
			survivors = append(survivors, n)
		}
	}
	if oldLeader == nil {
		t.Fatal("leader not found")
	}
	// Replicate state before the crash.
	if err := oldLeader.cluster.UpsertNode(NodeRecord{
		ID: "gpu-1", State: "approved", PublicKey: "ed25519:abc", Tags: []string{"local", "approved"},
		LoadedModels: []string{"qwen-fast"}, LastSeen: time.Now().UTC(),
	}); err != nil {
		t.Fatalf("UpsertNode: %v", err)
	}
	if err := oldLeader.cluster.SetPolicy([]byte(`{"local_only":true,"version":7}`)); err != nil {
		t.Fatalf("SetPolicy: %v", err)
	}
	waitFor(t, time.Second, func() bool {
		for _, s := range survivors {
			st := s.cluster.State()
			if _, ok := st.Nodes["gpu-1"]; !ok || !strings.Contains(string(st.Policy), `"version":7`) {
				return false
			}
		}
		return true
	}, "state replication before crash")

	crashAt := time.Now()
	if err := oldLeader.cluster.stop(false); err != nil {
		t.Fatalf("simulated crash: %v", err)
	}
	waitFor(t, 3*time.Second, func() bool {
		for _, s := range survivors {
			if s.cluster.IsLeader() {
				return true
			}
		}
		return false
	}, "new leader after crash")
	elapsed := time.Since(crashAt)
	if elapsed > 3*time.Second {
		t.Fatalf("failover took %s, want <= lease timeout budget", elapsed)
	}
	var newLeader *testNode
	for _, s := range survivors {
		if s.cluster.IsLeader() {
			if newLeader != nil {
				t.Fatal("multiple surviving leaders")
			}
			newLeader = s
		}
	}
	if newLeader == nil {
		t.Fatal("no new leader")
	}
	st := newLeader.cluster.State()
	rec, ok := st.Nodes["gpu-1"]
	if !ok || rec.PublicKey != "ed25519:abc" || !strings.Contains(string(st.Policy), `"version":7`) {
		t.Fatalf("replicated state lost after failover: %+v", st)
	}
	waitFor(t, time.Second, func() bool {
		got, ok := newLeader.adv.Lookup(DefaultMeshName)
		return ok && got == newLeader.cluster.cfg.Endpoint
	}, "mesh.local re-advertised to new leader")
	if newLeader.peer.leaderCalls() == 0 {
		t.Fatal("service hook not invoked on new leader")
	}
	// Leader reconciles placements automatically for loaded models.
	waitFor(t, time.Second, func() bool {
		ps := newLeader.cluster.State().Placements
		return len(ps) == 1 && ps[0].ModelID == "qwen-fast" && ps[0].Primary == "gpu-1"
	}, "leader placement reconcile")
}

func TestBatteryAndTransientNodesExcludedFromLeadership(t *testing.T) {
	netw := NewNetwork()
	members := []Member{
		{ID: "desktop", Endpoint: "http://10.0.0.20:4000", Eligible: true},
		{ID: "laptop", Endpoint: "http://10.0.0.21:4000", Eligible: true, OnBattery: true, Transient: true, Tags: []string{"laptop"}},
	}
	desktop := buildTestCluster(t, netw, "desktop", "http://10.0.0.20:4000", members, testClusterOpts{eligible: true, tags: []string{"always_on"}})
	laptop := buildTestCluster(t, netw, "laptop", "http://10.0.0.21:4000", members, testClusterOpts{eligible: true, onBattery: true, transient: true, tags: []string{"laptop", "battery"}})
	defer laptop.cluster.Close()
	waitFor(t, 2*time.Second, func() bool { return desktop.cluster.IsLeader() }, "desktop leader")
	time.Sleep(300 * time.Millisecond)
	if laptop.cluster.IsLeader() {
		t.Fatal("battery/transient laptop must never become leader")
	}
	if err := desktop.cluster.stop(false); err != nil {
		t.Fatal(err)
	}
	time.Sleep(800 * time.Millisecond)
	if laptop.cluster.IsLeader() {
		t.Fatal("battery/transient laptop became leader after desktop crash")
	}
	st := laptop.cluster.Status()
	for _, id := range st.LeaderEligible {
		if id == "laptop" {
			t.Fatal("laptop listed as leader eligible")
		}
	}
}

func TestBatteryOnlyClusterHasNoLeader(t *testing.T) {
	netw := NewNetwork()
	members := []Member{{ID: "laptop", Endpoint: "http://10.0.0.30:4000", Eligible: true, OnBattery: true, Transient: true}}
	lp := buildTestCluster(t, netw, "laptop", "http://10.0.0.30:4000", members, testClusterOpts{eligible: true, onBattery: true, transient: true})
	defer lp.cluster.Close()
	time.Sleep(500 * time.Millisecond)
	if lp.cluster.IsLeader() {
		t.Fatal("battery-only cluster must not elect a leader")
	}
	if _, ok := lp.adv.Lookup(DefaultMeshName); ok {
		t.Fatal("battery-only cluster must not advertise mesh.local")
	}
}

func TestSingleEligibleNodeBecomesLeaderAndAdvertises(t *testing.T) {
	netw := NewNetwork()
	n := buildTestCluster(t, netw, "solo", "http://127.0.0.1:4000", nil, testClusterOpts{eligible: true})
	defer n.cluster.Close()
	waitFor(t, 2*time.Second, func() bool { return n.cluster.IsLeader() }, "solo leader")
	if got, _ := n.adv.Lookup(DefaultMeshName); got != "http://127.0.0.1:4000" {
		t.Fatalf("advertised %q", got)
	}
}

func TestTransportHTTPAndAdvertisePacket(t *testing.T) {
	var got RPCMessage
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/cluster/rpc" {
			t.Errorf("path %s", r.URL.Path)
		}
		_ = http.NewRequest
		var msg RPCMessage
		_ = decodeJSON(r, &msg)
		got = msg
		writeJSON(w, RPCMessage{Type: "ack", From: "peer", Accepted: true})
	}))
	defer srv.Close()
	tr := NewHTTPTransport()
	if err := tr.SetPeer("peer", srv.URL); err != nil {
		t.Fatal(err)
	}
	if err := tr.SetPeer("bad", "https://api.openai.com/v1"); err == nil {
		t.Fatal("public endpoint must be rejected")
	}
	resp, err := tr.Send(context.Background(), "local", "peer", RPCMessage{Type: "heartbeat", From: "local", Term: 3})
	if err != nil || !resp.Accepted || got.Term != 3 {
		t.Fatalf("http rpc failed resp=%+v err=%v got=%+v", resp, err, got)
	}
	packet := encodeMDNSPacket("inference-mesh", "mesh.local", []byte{10, 0, 0, 5}, 4000, 120)
	if len(packet) < 12 || packet[2] != 0x84 {
		t.Fatalf("invalid mdns packet: %x", packet)
	}
	adv := NewMDNSAdvertiser()
	adv.Address = "224.0.0.251:5353"
	var wrote int
	adv.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		return fakeConn{write: func(b []byte) (int, error) { wrote += len(b); return len(b), nil }}, nil
	}
	if err := adv.Advertise(context.Background(), DefaultMeshName, "http://10.0.0.5:4000"); err != nil {
		t.Fatal(err)
	}
	if wrote == 0 {
		t.Fatal("mdns packet not sent")
	}
	if err := adv.Withdraw(context.Background(), DefaultMeshName, "http://10.0.0.5:4000"); err != nil {
		t.Fatal(err)
	}
	if _, ok := adv.Lookup(DefaultMeshName); ok {
		t.Fatal("advertisement should be withdrawn")
	}
}

func TestCommandHookEnvAndArgs(t *testing.T) {
	var out strings.Builder
	hook := &HookFunc{
		Leader: func(_ context.Context, s ServiceEndpoint) error {
			out.WriteString(s.Name + "|" + s.Endpoint + "|" + s.NodeID)
			return nil
		},
	}
	if err := hook.OnLeader(context.Background(), ServiceEndpoint{Name: DefaultMeshName, Endpoint: "http://10.0.0.1:4000", NodeID: "a"}); err != nil {
		t.Fatal(err)
	}
	if out.String() != "mesh.local|http://10.0.0.1:4000|a" {
		t.Fatalf("unexpected hook call %q", out.String())
	}
	ch := &CommandHook{LeaderCommand: []string{"true"}}
	if err := ch.OnLeader(context.Background(), ServiceEndpoint{}); err != nil {
		t.Fatal(err)
	}
	// TailscaleHook with no commands is a safe no-op.
	th := &TailscaleHook{}
	if err := th.OnLeader(context.Background(), ServiceEndpoint{}); err != nil {
		t.Fatal(err)
	}
	if err := th.OnFollower(context.Background(), ServiceEndpoint{}); err != nil {
		t.Fatal(err)
	}
}
