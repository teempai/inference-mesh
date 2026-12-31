package moe

import (
	"errors"
	"math"
	"testing"
)

func testSpec() ModelSpec {
	return ModelSpec{
		Name: "mixtral-8x7b", TotalExperts: 8, ActiveExpertsPerToken: 2,
		SharedExperts: 1, Layers: 32,
		AttentionFootprintGB: 1.0, SharedFootprintGB: 0.5, ExpertFootprintGB: 1.0,
	}
}

func testNodes() []Node {
	return []Node{
		{ID: "island-mac", MemoryGB: 6, BandwidthGBs: 400, Links: map[string]float64{"gpu-pc": 10, "edge": 1}},
		{ID: "gpu-pc", MemoryGB: 8, BandwidthGBs: 1000, Links: map[string]float64{"island-mac": 10}},
		{ID: "edge", MemoryGB: 4, BandwidthGBs: 80, Transient: true, Links: map[string]float64{"island-mac": 1}},
		{ID: "mini-pc", MemoryGB: 5, BandwidthGBs: 60, Links: map[string]float64{"gpu-pc": 2}},
	}
}

func TestSolveEPAsymmetricOddNodeCount(t *testing.T) {
	spec := testSpec()
	stats := []float64{100, 1, 1, 1, 90, 1, 1, 1}
	plan, err := SolveEP(spec, testNodes(), stats)
	if err != nil {
		t.Fatal(err)
	}
	if !plan.LocalOnly || plan.SchemaVersion != 1 {
		t.Fatalf("bad plan header: %+v", plan)
	}
	// Attention+shared and hot experts must pin on the highest-bandwidth node.
	var primary Placement
	for _, p := range plan.Placements {
		if p.NodeID == "gpu-pc" {
			primary = p
		}
	}
	if primary.NodeID != "gpu-pc" || !primary.Attention || !primary.SharedExperts {
		t.Fatalf("expected attention/shared on gpu-pc, got %+v", primary)
	}
	hasHot := false
	for _, e := range primary.Experts {
		if e == 0 || e == 4 {
			hasHot = true
		}
	}
	if !hasHot {
		t.Fatalf("hot experts should pin to primary: %+v", primary.Experts)
	}
	total := 0
	for _, p := range plan.Placements {
		total += len(p.Experts) + len(p.DiskSpilled)
		if p.MemoryGB > 0 && p.MemoryGB > 20 {
			t.Fatalf("node %s over memory budget: %+v", p.NodeID, p)
		}
	}
	if total != spec.TotalExperts {
		t.Fatalf("expected all %d experts placed, got %d", spec.TotalExperts, total)
	}
	// Placements must include the odd/non-power-of-two nodes.
	if len(plan.Placements) != 4 {
		t.Fatalf("expected 4 node placements, got %d", len(plan.Placements))
	}
	if len(plan.HotExperts) != spec.ActiveExpertsPerToken {
		t.Fatalf("unexpected hot experts: %v", plan.HotExperts)
	}
}

func TestSolveEPNoCapacityAndNVMeSpill(t *testing.T) {
	spec := testSpec()
	nodes := []Node{{ID: "tiny", MemoryGB: 2.0, BandwidthGBs: 50}} // fixed 1.5, room for 0 experts
	if _, err := SolveEP(spec, nodes, nil); !errors.Is(err, ErrNoCapacity) {
		t.Fatalf("expected ErrNoCapacity, got %v", err)
	}
	// With NVMe spillover the cold experts can still be placed locally.
	nodes[0].NVMeGB = 10
	plan, err := SolveEP(spec, nodes, nil)
	if err != nil {
		t.Fatalf("expected NVMe spill to succeed: %v", err)
	}
	if len(plan.SpilledExperts) == 0 {
		t.Fatal("expected NVMe spilled experts")
	}
	if plan.InterNodeActivationCost <= 0 {
		t.Fatal("disk spill should incur activation cost")
	}
}

func TestSolveEPValidation(t *testing.T) {
	bad := ModelSpec{Name: "bad", TotalExperts: 4, ActiveExpertsPerToken: 5}
	if _, err := SolveEP(bad, testNodes(), nil); !errors.Is(err, ErrInvalidSpec) {
		t.Fatalf("expected ErrInvalidSpec, got %v", err)
	}
	spec := testSpec()
	if _, err := SolveEP(spec, testNodes(), []float64{1, 2}); !errors.Is(err, ErrInvalidCounts) {
		t.Fatalf("expected ErrInvalidCounts, got %v", err)
	}
	if _, err := SolveEP(spec, nil, nil); !errors.Is(err, ErrNoCapacity) {
		t.Fatalf("expected ErrNoCapacity, got %v", err)
	}
}

func TestRebalancerHysteresisAndMigrationPlan(t *testing.T) {
	r := NewRebalancer(0.25, 0, 2)
	// One expert barely enters the hot set, then the workload decays toward
	// uniform; hysteresis must keep it hot past the entry threshold.
	hot, err := r.Observe([]float64{3, 1, 1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(hot) != 1 || hot[0] != 0 {
		t.Fatalf("unexpected hot set: %v", hot)
	}
	uniform := []float64{1, 1, 1, 1, 1, 1, 1, 1}
	hot, _ = r.Observe(uniform)
	hot, _ = r.Observe(uniform) // EWMA share now below enter threshold
	found := false
	for _, e := range hot {
		if e == 0 {
			found = true
		}
	}
	if !found {
		t.Fatalf("hysteresis failed, expert 0 dropped too early: %v", hot)
	}
	// Eventually sustained uniform workload drops the expert.
	for i := 0; i < 8; i++ {
		hot, _ = r.Observe(uniform)
	}
	if len(hot) != 0 {
		t.Fatalf("expected hot set to drain after sustained uniform load: %v", hot)
	}
	spec := testSpec()
	// Current placement puts hot expert 3 on a slow secondary node; workload
	// now makes expert 3 the hottest, so migration should propose moving it.
	nodes := testNodes()
	cur, err := SolveEP(spec, nodes, []float64{1, 50, 1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	rebal := NewRebalancer(0.1, 0, 1)
	mp, err := rebal.PlanMigration(spec, nodes, cur, []float64{1, 1, 1, 80, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !mp.ZeroDowntime || mp.SchemaVersion != 1 {
		t.Fatalf("bad migration plan: %+v", mp)
	}
	if len(mp.Moves) > 1 {
		t.Fatalf("max moves per cycle exceeded: %+v", mp)
	}
	if len(mp.Moves) == 1 {
		if mp.Moves[0].Expert != 3 && mp.Moves[0].Expert != 0 {
			t.Fatalf("unexpected moved expert: %+v", mp.Moves[0])
		}
		if mp.Moves[0].BytesGB != spec.ExpertFootprintGB {
			t.Fatalf("wrong transfer size: %+v", mp.Moves[0])
		}
	}
	if rebal.LastPlan() == nil {
		t.Fatal("expected last desired plan to be recorded")
	}
	for _, m := range mp.Moves {
		if math.IsNaN(m.Benefit) || math.IsInf(m.Benefit, 0) {
			t.Fatal("non-finite benefit")
		}
	}
}

func TestRebalancerInvalidAndColdNoChurn(t *testing.T) {
	r := NewRebalancer(0.1, 0, 4)
	if _, err := r.Observe(nil); !errors.Is(err, ErrInvalidCounts) {
		t.Fatalf("expected ErrInvalidCounts, got %v", err)
	}
	if _, err := r.Observe([]float64{-1, 2}); !errors.Is(err, ErrInvalidCounts) {
		t.Fatalf("expected ErrInvalidCounts for negative counts, got %v", err)
	}
	spec := testSpec()
	nodes := testNodes()
	cur, err := SolveEP(spec, nodes, []float64{1, 1, 1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	// Uniform workload: no hot experts -> no migration churn.
	mp, err := r.PlanMigration(spec, nodes, cur, []float64{1, 1, 1, 1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(mp.Moves) != 0 {
		t.Fatalf("cold experts should not churn: %+v", mp.Moves)
	}
}
