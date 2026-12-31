package catalog

import (
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestDistributedPlacementRequiresSingleCompatibleRuntimeAndDisk(t *testing.T) {
	eng := NewEngine(policy.DefaultPolicy())
	// Two nodes with disjoint distributed runtimes (node-a only exo, node-b only vllm)
	// must NOT be combined into one distributed placement claiming vllm.
	nodes := []node.Node{
		{
			ID: "node-a", State: node.StateApproved, Role: "high_ram_island",
			Runtimes: []string{"exo"},
			Hardware: node.Hardware{
				RAMTotalGB: 32, RAMFreeGB: 30, VRAMTotalGB: 30, VRAMFreeGB: 30, UnifiedMemory: true,
				MemoryBandwidthGBs: 500, DiskFreeGB: 300, DiskBudgetGB: 200, MaxDiskGB: 200, AutoDownload: true,
			},
			Links: []node.Link{{PeerID: "node-b", Kind: "10gbe", ThroughputGbps: 10, RTTMs: 0.3}},
		},
		{
			ID: "node-b", State: node.StateApproved, Role: "high_ram_island",
			Runtimes: []string{"vllm"},
			Hardware: node.Hardware{
				RAMTotalGB: 32, RAMFreeGB: 30, VRAMTotalGB: 30, VRAMFreeGB: 30, UnifiedMemory: true,
				MemoryBandwidthGBs: 500, DiskFreeGB: 300, DiskBudgetGB: 200, MaxDiskGB: 200, AutoDownload: true,
			},
			Links: []node.Link{{PeerID: "node-a", Kind: "10gbe", ThroughputGbps: 10, RTTMs: 0.3}},
		},
	}
	snap := eng.Snapshot(nodes)
	for _, rm := range snap.Runnable {
		if rm.ID == "qwen2.5-72b-instruct" && rm.Runnable {
			t.Fatalf("expected disjoint-runtime nodes NOT to form distributed placement, got %+v", rm)
		}
	}

	// Same runtime ("vllm") works when both pass disk guardrails, and fails if one has AutoDownload=false.
	nodes[0].Runtimes = []string{"vllm"}
	nodes[0].Hardware.AutoDownload = false
	snapNoDisk := eng.Snapshot(nodes)
	for _, rm := range snapNoDisk.Runnable {
		if rm.ID == "qwen2.5-72b-instruct" && rm.Runnable {
			t.Fatalf("expected auto_download=false node to be excluded from distributed placement, got %+v", rm)
		}
	}
}

func TestPlanSidecarsSkipsDisabledModelInAutoLoop(t *testing.T) {
	nodes := []node.Node{{
		ID: "gpu-1", State: node.StateApproved, Role: "gpu_node",
		Hardware: node.Hardware{OS: "linux", Arch: "amd64", RAMTotalGB: 32, RAMFreeGB: 24, VRAMTotalGB: 24, VRAMFreeGB: 22, MemoryBandwidthGBs: 900},
	}}
	cfg := policy.DefaultSidecars()
	cfg.Enabled, cfg.Image = true, true
	ovr := &policy.OverridesConfig{
		Models: map[string]policy.ModelOverride{
			"flux-schnell-4bit": {Strategy: "disabled"},
		},
	}
	plan := PlanSidecars(nodes, cfg, ovr)
	if len(plan.Placements) != 1 || plan.Placements[0].ModelID != "sdxl-turbo" {
		t.Fatalf("expected disabled flux-schnell-4bit skipped in auto loop and fallback to sdxl-turbo, got %+v", plan)
	}
}
