package planner

import (
	"errors"
	"testing"
)

func fastPair(a, b string) []Link {
	return []Link{
		{PeerID: b, Kind: "rdma", ThroughputGbps: 40, RTTMs: 0.2},
		{PeerID: a, Kind: "rdma", ThroughputGbps: 40, RTTMs: 0.2},
	}
}

func TestPlanPrefersDPWhenFitsOneNode(t *testing.T) {
	nodes := []Node{
		{ID: "gpu-a", Role: "gpu_node", MemoryGB: 24, BandwidthGBs: 900},
		{ID: "gpu-b", Role: "gpu_node", MemoryGB: 24, BandwidthGBs: 900},
		{ID: "mac-1", Role: "high_ram_island", MemoryGB: 64, BandwidthGBs: 200},
	}
	m := Model{ID: "small-8b", RequiredMemoryGB: 12}
	p := Plan(m, nodes)
	if p.Strategy != "dp" || p.Replicas != 3 || len(p.Nodes) != 3 {
		t.Fatalf("expected dp across 3 nodes, got %+v", p)
	}
	if !p.LocalOnly || !p.PreferAffinity {
		t.Fatalf("expected local-only affinity preference: %+v", p)
	}
}

func TestPlanSingleReplicaWhenOnlyOneFits(t *testing.T) {
	nodes := []Node{
		{ID: "mac-1", Role: "high_ram_island", MemoryGB: 64, BandwidthGBs: 200},
		{ID: "gpu-a", Role: "gpu_node", MemoryGB: 16, BandwidthGBs: 900},
	}
	p := Plan(Model{ID: "40b", RequiredMemoryGB: 40}, nodes)
	if p.Strategy != "single" || len(p.Nodes) != 1 || p.Nodes[0] != "mac-1" {
		t.Fatalf("expected single placement on mac-1, got %+v", p)
	}
}

func TestPlanSelectsTPIslandWhenModelSpansNodes(t *testing.T) {
	nodes := []Node{
		{ID: "mac-1", Role: "high_ram_island", MemoryGB: 64, BandwidthGBs: 200, Links: fastPair("mac-1", "mac-2")},
		{ID: "mac-2", Role: "high_ram_island", MemoryGB: 64, BandwidthGBs: 200, Links: fastPair("mac-2", "mac-1")},
	}
	m := Model{ID: "giant-120b", RequiredMemoryGB: 100, HeadDim: 128, NumHeads: 64}
	p := Plan(m, nodes)
	if p.Strategy != "tp" || p.TPShards != 2 || len(p.Nodes) != 2 {
		t.Fatalf("expected 2-shard TP, got %+v", p)
	}
	if !p.LocalOnly {
		t.Fatal("TP placement must be local-only")
	}
}

func TestPlanTPDivisibilityGuard(t *testing.T) {
	nodes := []Node{
		{ID: "mac-1", MemoryGB: 64, BandwidthGBs: 200, Links: fastPair("mac-1", "mac-2")},
		{ID: "mac-2", MemoryGB: 64, BandwidthGBs: 200, Links: fastPair("mac-2", "mac-1")},
	}
	m := Model{ID: "odd-model", RequiredMemoryGB: 100, HeadDim: 127, NumHeads: 63}
	p := Plan(m, nodes)
	if p.Strategy != "none" {
		t.Fatalf("expected none due to divisibility, got %+v", p)
	}
	if p.Reason == "" {
		t.Fatal("expected reason")
	}
	if err := ValidateTPDivisibility(m, 2); !errors.Is(err, ErrTPIndivisible) {
		t.Fatalf("expected ErrTPIndivisible, got %v", err)
	}
	if err := ValidateTPDivisibility(Model{HeadDim: 128, NumHeads: 64}, 2); err != nil {
		t.Fatalf("expected divisible model valid: %v", err)
	}
}

func TestPlanExcludesTransientLaptopsFromPrimaryShards(t *testing.T) {
	nodes := []Node{
		{ID: "laptop-1", Role: "laptop", MemoryGB: 128, BandwidthGBs: 100, Transient: true},
		{ID: "mac-1", MemoryGB: 32, BandwidthGBs: 200},
	}
	p := Plan(Model{ID: "big", RequiredMemoryGB: 100}, nodes)
	if p.Strategy != "none" {
		t.Fatalf("transient laptop must not hold primary shards: %+v", p)
	}
	if len(p.Nodes) != 0 {
		t.Fatalf("expected no nodes, got %v", p.Nodes)
	}
}

func TestPlanSlowLinkIsNotTPIsland(t *testing.T) {
	nodes := []Node{
		{ID: "a", MemoryGB: 64, BandwidthGBs: 200, Links: []Link{{PeerID: "b", Kind: "wifi", ThroughputGbps: 0.5}}},
		{ID: "b", MemoryGB: 64, BandwidthGBs: 200, Links: []Link{{PeerID: "a", Kind: "wifi", ThroughputGbps: 0.5}}},
	}
	p := Plan(Model{ID: "big", RequiredMemoryGB: 100}, nodes)
	if p.Strategy != "none" {
		t.Fatalf("slow link must not be used for TP: %+v", p)
	}
}

func TestPlanMoEFallsBackToEP(t *testing.T) {
	nodes := []Node{
		{ID: "a", MemoryGB: 32, BandwidthGBs: 200},
		{ID: "b", MemoryGB: 32, BandwidthGBs: 200},
	}
	m := Model{ID: "mixtral", RequiredMemoryGB: 60, MoE: true, TotalExperts: 8, ActiveExperts: 2}
	p := Plan(m, nodes)
	if p.Strategy != "ep" || len(p.Nodes) != 2 {
		t.Fatalf("expected ep fallback for MoE, got %+v", p)
	}
}

func TestElasticDegradeLocalOnly(t *testing.T) {
	nodes := []Node{
		{ID: "gpu-a", MemoryGB: 24, BandwidthGBs: 900},
		{ID: "gpu-b", MemoryGB: 24, BandwidthGBs: 900},
	}
	m := Model{ID: "small", RequiredMemoryGB: 12}
	p := ElasticDegrade(m, nodes, map[string]bool{"gpu-a": true})
	if !p.Degraded || p.Strategy != "single" || len(p.Nodes) != 1 || p.Nodes[0] != "gpu-b" {
		t.Fatalf("expected degraded single on gpu-b, got %+v", p)
	}
	if !p.LocalOnly {
		t.Fatal("degradation must remain local-only")
	}
	all := ElasticDegrade(m, nodes, map[string]bool{"gpu-a": true, "gpu-b": true})
	if all.Strategy != "none" {
		t.Fatalf("expected no capacity after all nodes drop, got %+v", all)
	}
}

func TestPlanFleetDeterministic(t *testing.T) {
	nodes := []Node{{ID: "n1", MemoryGB: 24, BandwidthGBs: 500}}
	models := []Model{
		{ID: "z-model", RequiredMemoryGB: 8},
		{ID: "a-model", RequiredMemoryGB: 8},
		{ID: "too-big", RequiredMemoryGB: 100},
	}
	res := PlanFleet(models, nodes)
	if len(res.Placements) != 2 || len(res.Unplaced) != 1 {
		t.Fatalf("unexpected plan: %+v", res)
	}
	if res.Placements[0].ModelID != "a-model" {
		t.Fatalf("expected deterministic sort, got %+v", res.Placements)
	}
}
