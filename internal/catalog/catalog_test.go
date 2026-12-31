package catalog

import (
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func fleetNode(id, role string, ramFree, vramFree float64, unified bool, bw, disk float64, autoDownload bool, tags []string, runtimes []string, links ...node.Link) node.Node {
	return node.Node{
		ID: id, Role: role, State: node.StateApproved, Tags: append([]string{"local", "approved"}, tags...),
		Runtimes: runtimes,
		Links:    links,
		Hardware: node.Hardware{
			RAMTotalGB: ramFree + 4, RAMFreeGB: ramFree,
			VRAMTotalGB: vramFree, VRAMFreeGB: vramFree,
			UnifiedMemory: unified, MemoryBandwidthGBs: bw,
			DiskTotalGB: disk * 2, DiskFreeGB: disk, DiskBudgetGB: disk * 0.8, MaxDiskGB: disk * 0.5,
			AutoDownload: autoDownload,
		},
	}
}

func findModel(models []RunnableModel, id string) (RunnableModel, bool) {
	for _, m := range models {
		if m.ID == id {
			return m, true
		}
	}
	return RunnableModel{}, false
}

func TestSingleLaptopFleet(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	laptop := fleetNode("laptop-1", "laptop", 16, 0, false, 100, 100, true, nil, []string{"llama-server", "mock"})
	laptop.Hardware.UnifiedMemory = true
	laptop.Hardware.RAMFreeGB = 8
	laptop.Hardware.VRAMFreeGB = 8
	models := eng.Runnable([]node.Node{laptop})
	small, ok := findModel(models, "qwen2.5-0.5b-instruct")
	if !ok || !small.Runnable || small.Placement != "single" {
		t.Fatalf("small model should run on laptop: %+v", small)
	}
	if small.EstimatedTokS <= 0 || small.RequiredMemoryGB <= 0 {
		t.Fatalf("expected positive estimates: %+v", small)
	}
	if _, ok := findModel(models, "llama3.3-70b-instruct"); ok {
		t.Fatal("70B model must not be runnable on 8GB laptop")
	}
	if len(models) == 0 {
		t.Fatal("expected some runnable models")
	}
}

func TestGPUPCFleet(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	gpu := fleetNode("gpu-pc", "gpu_node", 64, 20, false, 900, 1000, true, []string{"low_latency"}, []string{"llama-server", "vllm", "mock"})
	models := eng.Runnable([]node.Node{gpu})
	for _, id := range []string{"mistral-small-24b-instruct", "qwen2.5-coder-14b-instruct", "qwen2.5-vl-7b-instruct", "nomic-embed-text-v1.5"} {
		if _, ok := findModel(models, id); !ok {
			t.Errorf("expected %s runnable on 20GB GPU", id)
		}
	}
	if _, ok := findModel(models, "llama3.3-70b-instruct"); ok {
		t.Fatal("70B model must not fit in 20GB VRAM")
	}
	// Fast model should have high throughput on 900 GB/s.
	fast, _ := findModel(models, "qwen2.5-3b-instruct")
	if fast.EstimatedTokS < 100 {
		t.Errorf("expected fast tok/s on 900GB/s GPU, got %v", fast.EstimatedTokS)
	}
}

func TestDualHighRAMMacsDPAndTP(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	link1 := node.Link{PeerID: "mac-2", Kind: "rdma", ThroughputGbps: 40, RTTMs: 0.1}
	link2 := node.Link{PeerID: "mac-1", Kind: "rdma", ThroughputGbps: 40, RTTMs: 0.1}
	m1 := fleetNode("mac-1", "high_ram_island", 96, 96, true, 400, 2000, true, nil, []string{"mlx-lm", "vllm-mlx", "mock"}, link1)
	m2 := fleetNode("mac-2", "high_ram_island", 96, 96, true, 400, 2000, true, nil, []string{"mlx-lm", "vllm-mlx", "mock"}, link2)
	models := eng.Runnable([]node.Node{m1, m2})
	m, ok := findModel(models, "llama3.3-70b-instruct")
	if !ok || m.Placement != "dp" || len(m.EligibleNodes) != 2 || m.Replicas != 2 {
		t.Fatalf("expected 70B DP across dual Macs, got %+v", m)
	}

	// Now reduce per-node usable memory below single-node requirement but above
	// half so TP across the RDMA island is selected.
	m1.Hardware.RAMFreeGB = 32
	m1.Hardware.VRAMFreeGB = 32
	m2.Hardware.RAMFreeGB = 32
	m2.Hardware.VRAMFreeGB = 32
	models = eng.Runnable([]node.Node{m1, m2})
	tp, ok := findModel(models, "llama3.3-70b-instruct")
	if !ok || tp.Placement != "tp" || len(tp.EligibleNodes) != 2 {
		t.Fatalf("expected TP placement across RDMA island, got %+v", tp)
	}

	// Without a fast interconnect TP must fail closed.
	m1.Links = nil
	m2.Links = nil
	models = eng.Runnable([]node.Node{m1, m2})
	if _, ok := findModel(models, "llama3.3-70b-instruct"); ok {
		t.Fatal("TP must require fast interconnect between nodes")
	}
}

func TestMoEEPPlacementAcrossHeterogeneousNodes(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	n1 := fleetNode("n1", "gpu_node", 64, 20, false, 900, 500, true, nil, []string{"mock"})
	n2 := fleetNode("n2", "high_ram_island", 40, 20, false, 300, 500, true, nil, []string{"mock"})
	// mixtral requires ~33GB; neither fits 20GB alone, MoE can use EP over any
	// local nodes without fast interconnect.
	models := eng.Runnable([]node.Node{n1, n2})
	m, ok := findModel(models, "mixtral-8x7b-instruct")
	if !ok || m.Placement != "ep" {
		t.Fatalf("expected MoE EP placement, got %+v (ok=%v)", m, ok)
	}
	// Non-MoE fused 70B still must not span non-fast nodes.
	if _, ok := findModel(models, "llama3.3-70b-instruct"); ok {
		t.Fatal("dense model must not TP over non-fast links")
	}
}

func TestMixedFleetPrefersFastNodeAndDP(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	gpu := fleetNode("gpu", "gpu_node", 64, 20, false, 900, 1000, true, []string{"low_latency"}, []string{"llama-server", "vllm", "mock"})
	mac := fleetNode("mac", "high_ram_island", 96, 96, true, 400, 1000, true, nil, []string{"mlx-lm", "vllm-mlx", "mock"})
	models := eng.Runnable([]node.Node{gpu, mac})
	m, ok := findModel(models, "qwen2.5-coder-7b-instruct")
	if !ok || m.Placement != "dp" || len(m.EligibleNodes) != 2 {
		t.Fatalf("expected DP across homogeneous supported nodes, got %+v", m)
	}
	if m.EligibleNodes[0] != "gpu" {
		t.Errorf("expected faster GPU first, got %v", m.EligibleNodes)
	}
}

func TestDynamicCatalogUpdatesOnJoinApproveDrainLeave(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	mgr := node.NewManager()
	n20 := fleetNode("gpu", "gpu_node", 32, 8, false, 900, 500, true, nil, []string{"llama-server", "mock"})
	if _, err := mgr.Enroll(n20); err != nil {
		t.Fatal(err)
	}
	// Quarantined: zero runnable models.
	if got := eng.Runnable(mgr.Snapshot()); len(got) != 0 {
		t.Fatalf("quarantined node must expose no runnable models, got %d", len(got))
	}
	// Approve -> small models become runnable.
	if _, err := mgr.Approve("gpu", []string{"low_latency"}); err != nil {
		t.Fatal(err)
	}
	afterApprove := eng.Runnable(mgr.Snapshot())
	if len(afterApprove) == 0 {
		t.Fatal("expected runnable models after approval")
	}
	if _, ok := findModel(afterApprove, "mistral-small-24b-instruct"); ok {
		t.Fatal("24B model should not fit 8GB VRAM")
	}
	// Upgrade hardware via heartbeat (join/update) -> bigger model appears.
	n20.State = node.StateApproved
	n20.Tags = []string{"local", "approved", "low_latency"}
	n20.Hardware.VRAMTotalGB = 24
	n20.Hardware.VRAMFreeGB = 20
	_, _ = mgr.Heartbeat("gpu", n20.Hardware, n20.Runtimes)
	afterJoin := eng.Runnable(mgr.Snapshot())
	if _, ok := findModel(afterJoin, "mistral-small-24b-instruct"); !ok {
		t.Fatal("24B model should appear after memory upgrade")
	}
	// Drain -> no models runnable.
	_, _ = mgr.Drain("gpu", "owner_busy")
	if got := eng.Runnable(mgr.Snapshot()); len(got) != 0 {
		t.Fatalf("draining node must expose zero runnable models, got %d", len(got))
	}
	_, _ = mgr.Undrain("gpu")
	if len(eng.Runnable(mgr.Snapshot())) == 0 {
		t.Fatal("undrain should restore runnable models")
	}
	// Leave -> no models runnable.
	_, _ = mgr.Leave("gpu")
	if got := eng.Runnable(mgr.Snapshot()); len(got) != 0 {
		t.Fatalf("offline node must expose zero runnable models, got %d", len(got))
	}
}

func TestDiskSafetyAutoDownloadAndDownloaded(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	n := fleetNode("laptop", "laptop", 32, 0, false, 200, 100, false, nil, []string{"mock"})
	n.Hardware.UnifiedMemory = true
	n.Hardware.VRAMFreeGB = 32
	if got := eng.Runnable([]node.Node{n}); len(got) != 0 {
		t.Fatalf("auto_download=false without cached models must not expose models, got %d", len(got))
	}
	n.DownloadedModels = []string{"qwen2.5-3b-instruct"}
	models := eng.Runnable([]node.Node{n})
	m, ok := findModel(models, "qwen2.5-3b-instruct")
	if !ok || !m.Downloaded || !m.Runnable {
		t.Fatalf("cached model should be runnable without auto_download: %+v", m)
	}
	if _, ok := findModel(models, "qwen2.5-coder-7b-instruct"); ok {
		t.Fatal("non-cached model should stay blocked when auto_download=false")
	}
	// MaxDiskGB constraint blocks oversized downloads even with auto_download.
	n2 := fleetNode("tiny", "gpu_node", 64, 64, false, 900, 500, true, nil, []string{"mock"})
	n2.Hardware.MaxDiskGB = 5
	models = eng.Runnable([]node.Node{n2})
	if _, ok := findModel(models, "mistral-small-24b-instruct"); ok {
		t.Fatal("model exceeding max_disk_gb must not be runnable")
	}
	if _, ok := findModel(models, "qwen2.5-3b-instruct"); !ok {
		t.Fatal("small model under max_disk_gb should be runnable")
	}
}

func TestResolveCapabilitiesWithRequireTagsFailClosed(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	gpu := fleetNode("gpu", "gpu_node", 64, 24, false, 900, 1000, true, nil, []string{"llama-server", "vllm", "mock"})
	caps := eng.ResolveCapabilities([]node.Node{gpu})
	byName := map[string]CapabilityStatus{}
	for _, c := range caps {
		byName[c.Capability] = c
	}
	for _, required := range []string{"auto", "reasoning", "code", "fast", "vision", "embed"} {
		if _, ok := byName[required]; !ok {
			t.Errorf("missing builtin capability %s", required)
		}
	}
	// fast requires low_latency tag; GPU lacks it -> fail closed.
	if byName["fast"].Available {
		t.Fatalf("fast capability must be unavailable without low_latency tag: %+v", byName["fast"])
	}
	if len(byName["fast"].Remediation) == 0 || !strings.Contains(strings.Join(byName["fast"].Remediation, " "), "low_latency") {
		t.Errorf("expected remediation mentioning low_latency, got %v", byName["fast"].Remediation)
	}
	if !byName["reasoning"].Available || len(byName["reasoning"].Models) == 0 {
		t.Fatalf("reasoning capability should be available: %+v", byName["reasoning"])
	}
	// Add tag -> fast becomes available.
	gpu.Tags = append(gpu.Tags, "low_latency")
	caps = eng.ResolveCapabilities([]node.Node{gpu})
	for _, c := range caps {
		if c.Capability == "fast" && !c.Available {
			t.Fatalf("fast should be available after tagging: %+v", c)
		}
	}
}

func TestCustomCapabilityFromPolicyAndFilter(t *testing.T) {
	p := policy.DefaultPolicy()
	p.Capabilities["creative"] = policy.Capability{RequireTags: []string{"local", "approved"}, PreferRoles: []string{"gpu_node"}}
	eng := NewEngine(p)
	gpu := fleetNode("gpu", "gpu_node", 64, 24, false, 900, 1000, true, []string{"low_latency"}, []string{"llama-server", "mock"})
	caps := eng.ResolveCapabilities([]node.Node{gpu})
	found := false
	for _, c := range caps {
		if c.Capability == "creative" {
			found = true
		}
	}
	if !found {
		t.Fatal("custom policy capability missing from resolved capabilities")
	}
	models, tagged := eng.FilterRunnableByCapability([]node.Node{gpu}, "code")
	if len(models) == 0 || len(tagged) != 1 {
		t.Fatalf("expected code models on tagged node: %v %v", len(models), tagged)
	}
	// Guard capability is policy-defined but has no models for code etc; ensure
	// unrelated capability returns empty.
	models, _ = eng.FilterRunnableByCapability([]node.Node{gpu}, "nonexistent-cap")
	if len(models) != 0 {
		t.Fatalf("unknown capability must fail closed, got %v", models)
	}
}

func TestSnapshotCountsAndFleetSummary(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	nodeA := fleetNode("a", "gpu_node", 64, 24, false, 900, 1000, true, nil, []string{"mock"})
	q := fleetNode("q", "laptop", 16, 0, false, 100, 100, true, nil, []string{"mock"})
	q.State = node.StateQuarantined
	snap := eng.Snapshot([]node.Node{nodeA, q})
	if snap.SchemaVersion != 1 || snap.Counts.Nodes != 2 || snap.Counts.Approved != 1 {
		t.Fatalf("unexpected snapshot counts: %+v", snap.Counts)
	}
	if snap.Counts.Total != len(BuiltinModels()) {
		t.Fatalf("total models mismatch: %d vs %d", snap.Counts.Total, len(BuiltinModels()))
	}
	if snap.Counts.Runnable != len(snap.Runnable) || snap.Counts.Runnable == 0 {
		t.Fatalf("runnable count mismatch: %+v", snap.Counts)
	}
	if len(snap.Fleet) != 2 {
		t.Fatalf("fleet summary missing nodes: %+v", snap.Fleet)
	}
}
