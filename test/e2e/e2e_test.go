package e2e

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/cascade"
	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/cli"
	"github.com/teempai/inference-mesh/internal/coop"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/moe"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
	"github.com/teempai/inference-mesh/internal/specdec"
	"github.com/teempai/inference-mesh/internal/ui"
)

func localNode(id, addr string) node.Node {
	return node.Node{
		ID: id, Address: addr, Role: "gpu_node", Runtimes: []string{"mock", "llama-server"},
		Hardware: node.Hardware{
			RAMTotalGB: 64, RAMFreeGB: 48, VRAMTotalGB: 48, VRAMFreeGB: 40,
			MemoryBandwidthGBs: 800, DiskTotalGB: 1000, DiskFreeGB: 800,
			DiskBudgetGB: 700, MaxDiskGB: 500, AutoDownload: true,
		},
	}
}

func TestDiscoveryQuarantineApprovalCatalogRouterLifecycle(t *testing.T) {
	mgr := node.NewManager()
	svc := discovery.NewService(mgr, []byte("e2e-secret"))
	svc.AddSource(discovery.StaticSource{Peers: []discovery.Peer{
		{ID: "n1", Address: "127.0.0.1:8080"},
		{ID: "public", Address: "8.8.8.8:8080"},
	}})
	peers := svc.Discover()
	if len(peers) != 1 || peers[0].Address != "127.0.0.1:8080" {
		t.Fatalf("public peers must be filtered fail-closed: %+v", peers)
	}
	token, err := svc.IssueToken("n1", "127.0.0.1:8080", time.Minute, []string{"local"})
	if err != nil {
		t.Fatal(err)
	}
	enrolled, err := svc.SubmitJoin(token, localNode("n1", "127.0.0.1:8080"))
	if err != nil {
		t.Fatal(err)
	}
	if enrolled.State != node.StateQuarantined {
		t.Fatalf("new node must start quarantined, got %s", enrolled.State)
	}
	// Local-only rejection at join boundary.
	if _, err := svc.SubmitJoin(token, localNode("n1", "https://api.openai.com/v1")); err == nil {
		t.Fatal("expected non-local join to be rejected")
	}

	pol := policy.DefaultPolicy()
	pol.Normalize()
	eng := catalog.NewEngine(pol)
	// Quarantined node has zero runnable models.
	snap := eng.Snapshot(mgr.List())
	if len(snap.Runnable) != 0 {
		t.Fatalf("quarantined fleet exposed runnable models: %+v", snap.Runnable)
	}
	if _, err := mgr.Approve("n1", []string{"low_latency"}); err != nil {
		t.Fatal(err)
	}
	snap = eng.Snapshot(mgr.List())
	if len(snap.Runnable) == 0 {
		t.Fatal("approved node should expose runnable models")
	}

	// Router must reject public inference URLs and expose agent surfaces.
	if err := router.ValidateInferenceURL("https://api.openai.com/v1/chat/completions"); err == nil {
		t.Fatal("router must reject public inference URL")
	}
	fleet := router.NewStaticProvider(router.FleetSnapshot{})
	rpol := router.DefaultPolicy()
	srv, err := router.NewServer(router.Config{Policy: rpol, Provider: fleet, Version: "e2e"})
	if err != nil {
		t.Fatal(err)
	}
	for _, route := range []string{"/llms.txt", "/openapi.json", "/v1/introspect", "/v1/models", "/v1/capabilities", "/v1/catalog/runnable"} {
		rr := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, route, nil)
		srv.ServeHTTP(rr, req)
		if rr.Code != http.StatusOK {
			t.Fatalf("route %s returned %d: %s", route, rr.Code, rr.Body.String())
		}
	}

	// Drain removes capacity; revoke quarantines.
	if _, err := mgr.Drain("n1", "maintenance"); err != nil {
		t.Fatal(err)
	}
	if got := len(eng.Snapshot(mgr.List()).Runnable); got != 0 {
		t.Fatalf("draining node still runnable: %d", got)
	}
	if _, err := mgr.Revoke("n1"); err != nil {
		t.Fatal(err)
	}
	if n, _ := mgr.Get("n1"); n.State != node.StateQuarantined {
		t.Fatalf("revoked node state=%s", n.State)
	}
}

func TestPlacementCascadeUISpecDecCoopAndMoE(t *testing.T) {
	// Planner: single-node fit yields local-only DP placement.
	nodes := []planner.Node{
		{ID: "gpu", Role: "gpu_node", MemoryGB: 48, BandwidthGBs: 900, Runtimes: []string{"mock"}},
		{ID: "laptop", Role: "edge", MemoryGB: 16, BandwidthGBs: 100, Transient: true},
	}
	pl := planner.Plan(planner.Model{ID: "small", RequiredMemoryGB: 8, ContextLength: 8192}, nodes)
	if !pl.LocalOnly || pl.PrimaryNode != "gpu" || (pl.Strategy != "single" && pl.Strategy != "dp") {
		t.Fatalf("unexpected placement: %+v", pl)
	}
	res := planner.PlanFleet([]planner.Model{{ID: "huge", RequiredMemoryGB: 500}}, nodes)
	if len(res.Placements) != 0 {
		t.Fatalf("huge model must be unplaced locally: %+v", res)
	}

	// Cascade escalation across local capability tiers.
	cr, err := cascade.NewRouter(cascade.Config{Enabled: true, Tiers: []cascade.Tier{
		{Name: "fast", Capability: "fast", Model: "small", LocalNodes: []string{"gpu"}, MaxTokens: 256},
		{Name: "reason", Capability: "reasoning", Model: "large", LocalNodes: []string{"gpu"}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	dec := cr.Decide(cascade.Request{Lane: "interactive", Complexity: 0.9})
	if dec.Tier == "" {
		t.Fatalf("cascade returned empty tier: %+v", dec)
	}

	// UI dashboard serves local-only HTML and JSON.
	dash := ui.NewDashboard(nil)
	rr := httptest.NewRecorder()
	dash.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/ui/data.json", nil))
	if rr.Code != http.StatusOK || !strings.Contains(rr.Body.String(), `"local_only":true`) {
		t.Fatalf("ui data unexpected: %d %s", rr.Code, rr.Body.String())
	}

	// Speculative decoding frame validates tokenizer and exact verification.
	f := specdec.Frame{TokenIDs: []int{1, 2}, DraftLogp: []float64{-0.1, -0.2}, VocabSize: 100, TokenizerID: "tok"}
	b, err := specdec.EncodeFrame(f)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := specdec.DecodeFrame(b); err != nil {
		t.Fatal(err)
	}
	if err := specdec.CheckTokenizer(100, "tok", 100, "other"); !errors.Is(err, specdec.ErrTokenizerMismatch) {
		t.Fatalf("expected tokenizer mismatch, got %v", err)
	}

	// Cooperative tenant pool with weighted fair-share and preemption.
	pool := coop.NewPool(1)
	defer pool.Close()
	if err := pool.RegisterTenant(coop.Tenant{ID: "interactive", Owner: true, Weight: 4}); err != nil {
		t.Fatal(err)
	}
	lease, err := pool.Acquire(context.Background(), "interactive")
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()
	if pool.Stats().Admitted == 0 {
		t.Fatal("expected coop leases to be accounted")
	}

	// Asymmetric odd-fleet MoE EP placement and hot-expert migration.
	spec := moe.ModelSpec{
		Name: "mixtral-8x7b", TotalExperts: 8, ActiveExpertsPerToken: 2, SharedExperts: 1, Layers: 32,
		AttentionFootprintGB: 1, SharedFootprintGB: 0.5, ExpertFootprintGB: 1,
	}
	mnodes := []moe.Node{
		{ID: "gpu-pc", MemoryGB: 8, BandwidthGBs: 1000},
		{ID: "island-mac", MemoryGB: 6, BandwidthGBs: 400},
		{ID: "mini-pc", MemoryGB: 5, BandwidthGBs: 60},
	}
	plan, err := moe.SolveEP(spec, mnodes, []float64{80, 1, 1, 1, 70, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	total := 0
	for _, p := range plan.Placements {
		total += len(p.Experts) + len(p.DiskSpilled)
	}
	if total != spec.TotalExperts || !plan.LocalOnly {
		t.Fatalf("incomplete MoE plan: %+v", plan)
	}
	reb := moe.NewRebalancer(0.2, 0, 2)
	mig, err := reb.PlanMigration(spec, mnodes, plan, []float64{1, 1, 1, 1, 1, 90, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !mig.ZeroDowntime {
		t.Fatalf("migration must be zero-downtime: %+v", mig)
	}
}

func TestAgentFirstCLIAndMCPInProcess(t *testing.T) {
	var out strings.Builder
	rc := cli.Run(context.Background(), []string{"version", "--json"}, cli.IO{Stdout: &out})
	if rc != 0 {
		t.Fatalf("version rc=%d", rc)
	}
	var env struct {
		SchemaVersion int             `json:"schema_version"`
		OK            bool            `json:"ok"`
		Data          json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(out.String())), &env); err != nil {
		t.Fatal(err)
	}
	if env.SchemaVersion != 1 || !env.OK {
		t.Fatalf("bad envelope: %+v", env)
	}

	var mcpOut strings.Builder
	stdin := strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}` + "\n")
	if rc := cli.Run(context.Background(), []string{"mcp"}, cli.IO{Stdin: stdin, Stdout: &mcpOut}); rc != 0 {
		t.Fatalf("mcp rc=%d", rc)
	}
	if !strings.Contains(mcpOut.String(), `"jsonrpc":"2.0"`) || !strings.Contains(mcpOut.String(), `"result"`) {
		t.Fatalf("bad mcp reply: %s", mcpOut.String())
	}
}
