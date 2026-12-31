package planner

import (
	"testing"

	"github.com/teempai/inference-mesh/internal/policy"
)

func TestPlanHybridDPPlusTPIsland(t *testing.T) {
	nodes := []Node{
		{ID: "node-large", Role: "high_ram_island", MemoryGB: 460, BandwidthGBs: 800},
		{ID: "node-a", Role: "high_ram_island", MemoryGB: 230, BandwidthGBs: 540, Links: fastPair("node-a", "node-b")},
		{ID: "node-b", Role: "high_ram_island", MemoryGB: 230, BandwidthGBs: 540, Links: fastPair("node-b", "node-a")},
	}
	m := Model{ID: "frontier-400b", RequiredMemoryGB: 400, HeadDim: 128, NumHeads: 64}
	p := Plan(m, nodes)
	if p.Strategy != "hybrid_dp_tp" {
		t.Fatalf("expected hybrid_dp_tp strategy, got %+v", p)
	}
	if p.Replicas != 2 || len(p.ReplicaGroups) != 2 {
		t.Fatalf("expected 2 replicas (1 single + 1 TP=2 island), got replicas=%d groups=%+v", p.Replicas, p.ReplicaGroups)
	}
	if p.ReplicaGroups[0].Strategy != "single" || p.ReplicaGroups[0].PrimaryNode != "node-large" {
		t.Fatalf("expected first replica to be single node-large, got %+v", p.ReplicaGroups[0])
	}
	if p.ReplicaGroups[1].Strategy != "tp" || p.ReplicaGroups[1].TPShards != 2 || len(p.ReplicaGroups[1].Nodes) != 2 {
		t.Fatalf("expected second replica to be TP=2 across 256GB pair, got %+v", p.ReplicaGroups[1])
	}
}

func TestPlanAsymmetricDensePPFallback(t *testing.T) {
	wired := func(peers ...string) []Link {
		out := make([]Link, 0, len(peers))
		for _, peer := range peers {
			out = append(out, Link{PeerID: peer, Kind: "10gbe", ThroughputGbps: 10, RTTMs: 0.4})
		}
		return out
	}
	nodes := []Node{
		{ID: "node-large", Role: "high_ram_island", MemoryGB: 480, BandwidthGBs: 800, Links: wired("node-a", "node-b")},
		{ID: "node-a", Role: "high_ram_island", MemoryGB: 240, BandwidthGBs: 540, Links: wired("node-large", "node-b")},
		{ID: "node-b", Role: "high_ram_island", MemoryGB: 240, BandwidthGBs: 540, Links: wired("node-large", "node-a")},
	}
	// 640GB dense model fits across minimal 2-stage asymmetric PP (480+240=720 >= 640),
	// leaving node-b free for other work.
	m2 := Model{ID: "dense-640b", RequiredMemoryGB: 640, MoE: false, NumLayers: 80, HeadDim: 128, NumHeads: 64}
	p2 := Plan(m2, nodes)
	if p2.Strategy != "pp" || len(p2.LayerSplits) != 2 || p2.LayerSplits[0].Layers+p2.LayerSplits[1].Layers != 80 {
		t.Fatalf("expected minimal 2-stage asymmetric pp for 640GB dense, got %+v", p2)
	}

	// 800GB dense model exceeds any 2 nodes (720GB) and spans all 3 nodes
	// proportionally (480:240:240 => 40 + 20 + 20 = 80 layers).
	m := Model{ID: "dense-800b", RequiredMemoryGB: 800, MoE: false, NumLayers: 80, HeadDim: 128, NumHeads: 64}
	p := Plan(m, nodes)
	if p.Strategy != "pp" {
		t.Fatalf("expected asymmetric pp fallback, got %+v", p)
	}
	if len(p.LayerSplits) != 3 {
		t.Fatalf("expected 3 pipeline stages, got %+v", p.LayerSplits)
	}
	totalLayers := 0
	for _, st := range p.LayerSplits {
		totalLayers += st.Layers
		if st.Layers <= 0 || st.EndLayer-st.StartLayer != st.Layers {
			t.Fatalf("invalid stage %+v", st)
		}
	}
	if totalLayers != 80 {
		t.Fatalf("expected total 80 layers, got %d (%+v)", totalLayers, p.LayerSplits)
	}
	if p.LayerSplits[0].NodeID != "node-large" || p.LayerSplits[0].Layers != 40 {
		t.Fatalf("expected node-large to receive 40 layers (50%%), got %+v", p.LayerSplits[0])
	}
}

func TestPlanManualOverridesPrecedence(t *testing.T) {
	nodes := []Node{
		{ID: "node-large", Role: "high_ram_island", MemoryGB: 480, BandwidthGBs: 800},
		{ID: "node-a", Role: "high_ram_island", MemoryGB: 240, BandwidthGBs: 540},
		{ID: "node-b", Role: "high_ram_island", MemoryGB: 240, BandwidthGBs: 540},
	}
	m := Model{ID: "custom-model", RequiredMemoryGB: 400, NumLayers: 80}

	// Explicit manual replica override even without fast link metadata.
	p := PlanWithOptions(m, nodes, PlanOptions{
		Override: &policy.ModelOverride{
			Replicas: [][]string{{"node-large"}, {"node-a", "node-b"}},
			Runtime:  "exo",
		},
	})
	if !p.ManualOverride || p.Strategy != "hybrid_dp_tp" || p.Replicas != 2 || p.Runtime != "exo" {
		t.Fatalf("manual replica override not honored: %+v", p)
	}

	// Disabled model override.
	dis := PlanWithOptions(m, nodes, PlanOptions{
		Override: &policy.ModelOverride{Strategy: "disabled"},
	})
	if !dis.ManualOverride || dis.Strategy != "none" {
		t.Fatalf("expected disabled override to return none, got %+v", dis)
	}

	// Custom PP layer splits override.
	pp := PlanWithOptions(Model{ID: "dense-640b", RequiredMemoryGB: 640, NumLayers: 80}, nodes, PlanOptions{
		Override: &policy.ModelOverride{
			Strategy:    "pp",
			Nodes:       []string{"node-large", "node-a", "node-b"},
			LayerSplits: []int{44, 18, 18},
		},
	})
	if !pp.ManualOverride || pp.Strategy != "pp" || len(pp.LayerSplits) != 3 || pp.LayerSplits[0].Layers != 44 {
		t.Fatalf("custom PP override failed: %+v", pp)
	}
}
