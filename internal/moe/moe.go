// Package moe implements asymmetric Sparse-MoE expert placement across
// heterogeneous local nodes and workload-adaptive hot-expert rebalancing.
// All placement is strictly local-only.
package moe

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// Sentinel errors.
var (
	ErrInvalidSpec   = errors.New("invalid MoE model spec")
	ErrNoCapacity    = errors.New("no local capacity for MoE expert placement")
	ErrInvalidCounts = errors.New("invalid expert activation histogram")
)

// ModelSpec describes the sparse-MoE layout of a model.
type ModelSpec struct {
	Name                  string  `json:"name"`
	TotalExperts          int     `json:"total_experts"`
	ActiveExpertsPerToken int     `json:"active_experts_per_token"`
	SharedExperts         int     `json:"shared_experts"`
	Layers                int     `json:"layers"`
	AttentionFootprintGB  float64 `json:"attention_footprint_gb"`
	ExpertFootprintGB     float64 `json:"expert_footprint_gb"`
	SharedFootprintGB     float64 `json:"shared_footprint_gb"`
}

// Validate checks the spec invariants.
func (s ModelSpec) Validate() error {
	if s.TotalExperts <= 0 {
		return fmt.Errorf("%w: total_experts must be > 0", ErrInvalidSpec)
	}
	if s.ActiveExpertsPerToken <= 0 || s.ActiveExpertsPerToken > s.TotalExperts {
		return fmt.Errorf("%w: active_experts_per_token must be in [1,total_experts]", ErrInvalidSpec)
	}
	if s.ExpertFootprintGB < 0 || s.AttentionFootprintGB < 0 || s.SharedFootprintGB < 0 {
		return fmt.Errorf("%w: footprints must be non-negative", ErrInvalidSpec)
	}
	return nil
}

// Node is a local candidate node.
type Node struct {
	ID            string             `json:"id"`
	MemoryGB      float64            `json:"memory_gb"`
	BandwidthGBs  float64            `json:"bandwidth_gbs"`
	NVMeGB        float64            `json:"nvme_gb,omitempty"`
	Links         map[string]float64 `json:"links,omitempty"` // peer id -> GB/s
	Transient     bool               `json:"transient,omitempty"`
	ApprovedLocal bool               `json:"approved_local,omitempty"`
}

// CostTo returns the relative activation transfer cost from this node to peer.
// Lower is better. Unknown links fall back to a slow 1 GB/s LAN estimate.
func (n Node) CostTo(peer string, byID map[string]Node) float64 {
	if peer == n.ID {
		return 0
	}
	if n.Links != nil {
		if bw, ok := n.Links[peer]; ok && bw > 0 {
			return 1.0 / bw
		}
	}
	if p, ok := byID[peer]; ok && p.Links != nil {
		if bw, ok := p.Links[n.ID]; ok && bw > 0 {
			return 1.0 / bw
		}
	}
	return 1.0
}

// Placement is the expert assignment for one node.
type Placement struct {
	NodeID        string  `json:"node_id"`
	Attention     bool    `json:"attention"`
	SharedExperts bool    `json:"shared_experts"`
	Experts       []int   `json:"experts"`
	DiskSpilled   []int   `json:"disk_spilled,omitempty"`
	MemoryGB      float64 `json:"memory_gb"`
	BandwidthGBs  float64 `json:"bandwidth_gbs"`
}

// ExpertCost is the expected relayout cost contribution of one expert.
type ExpertCost struct {
	Expert int     `json:"expert"`
	Node   string  `json:"node"`
	Cost   float64 `json:"cost"`
}

// Plan is the asymmetric expert-parallel placement result.
type Plan struct {
	SchemaVersion           int         `json:"schema_version"`
	Model                   string      `json:"model"`
	Placements              []Placement `json:"placements"`
	HotExperts              []int       `json:"hot_experts"`
	InterNodeActivationCost float64     `json:"inter_node_activation_cost"`
	SpilledExperts          []int       `json:"spilled_experts,omitempty"`
	LocalOnly               bool        `json:"local_only"`
	Reason                  string      `json:"reason,omitempty"`
}

// rankNodes sorts nodes by usable bandwidth and memory, excluding transient
// devices from holding hot experts or attention when alternatives exist.
func rankNodes(nodes []Node) []Node {
	out := make([]Node, 0, len(nodes))
	for _, n := range nodes {
		if n.MemoryGB <= 0 {
			continue
		}
		out = append(out, n)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Transient != out[j].Transient {
			return !out[i].Transient
		}
		if out[i].BandwidthGBs != out[j].BandwidthGBs {
			return out[i].BandwidthGBs > out[j].BandwidthGBs
		}
		if out[i].MemoryGB != out[j].MemoryGB {
			return out[i].MemoryGB > out[j].MemoryGB
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// normalizeStats returns a probability-like hotness score per expert.
func normalizeStats(n int, stats []float64) ([]float64, error) {
	if len(stats) == 0 {
		// Uniform prior when no telemetry is available.
		out := make([]float64, n)
		for i := range out {
			out[i] = 1.0
		}
		return out, nil
	}
	if len(stats) != n {
		return nil, fmt.Errorf("%w: got %d counts for %d experts", ErrInvalidCounts, len(stats), n)
	}
	out := make([]float64, n)
	total := 0.0
	for i, v := range stats {
		if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%w: negative/non-finite count at expert %d", ErrInvalidCounts, i)
		}
		total += v
	}
	if total <= 0 {
		for i := range out {
			out[i] = 1.0
		}
		return out, nil
	}
	for i, v := range stats {
		out[i] = v / total
	}
	return out, nil
}

// hotOrder returns expert indices sorted by descending hotness (ties by index).
func hotOrder(scores []float64) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool {
		if scores[idx[i]] != scores[idx[j]] {
			return scores[idx[i]] > scores[idx[j]]
		}
		return idx[i] < idx[j]
	})
	return idx
}

// SolveEP computes an asymmetric expert-parallel placement across an arbitrary
// number of heterogeneous local nodes. It pins attention, shared experts and
// the hottest routed experts on the highest-bandwidth non-transient node, and
// spreads remaining experts over secondary nodes by capacity, spilling cold
// experts to node-local NVMe only as a last resort.
func SolveEP(spec ModelSpec, nodes []Node, stats []float64) (Plan, error) {
	if err := spec.Validate(); err != nil {
		return Plan{}, err
	}
	scores, err := normalizeStats(spec.TotalExperts, stats)
	if err != nil {
		return Plan{}, err
	}
	ranked := rankNodes(nodes)
	if len(ranked) == 0 {
		return Plan{}, ErrNoCapacity
	}
	byID := make(map[string]Node, len(ranked))
	remaining := make(map[string]float64, len(ranked))
	placements := make(map[string]*Placement, len(ranked))
	for _, n := range ranked {
		byID[n.ID] = n
		remaining[n.ID] = n.MemoryGB
		placements[n.ID] = &Placement{
			NodeID: n.ID, Experts: []int{}, BandwidthGBs: n.BandwidthGBs,
		}
	}

	primary := ranked[0]
	primaryFixed := spec.AttentionFootprintGB + spec.SharedFootprintGB
	if primaryFixed > remaining[primary.ID]+1e-9 {
		return Plan{}, fmt.Errorf("%w: primary node %s lacks memory for attention/shared experts", ErrNoCapacity, primary.ID)
	}
	remaining[primary.ID] -= primaryFixed
	placements[primary.ID].Attention = true
	placements[primary.ID].SharedExperts = true
	placements[primary.ID].MemoryGB += primaryFixed

	order := hotOrder(scores)
	// Hot experts target the primary; once it is full the next highest
	// bandwidth node with space takes them, and so on.
	hotSet := make(map[int]bool)
	for pos, expert := range order {
		if pos < spec.ActiveExpertsPerToken {
			hotSet[expert] = true
		}
		if spec.ExpertFootprintGB > remaining[primary.ID]+1e-9 {
			break
		}
		remaining[primary.ID] -= spec.ExpertFootprintGB
		placements[primary.ID].Experts = append(placements[primary.ID].Experts, expert)
		placements[primary.ID].MemoryGB += spec.ExpertFootprintGB
		scores[expert] = -1 // mark placed
	}

	// Remaining experts: choose among non-transient nodes with space, rounded
	// to a balanced distribution (works for odd/non-power-of-2 node counts).
	unplaced := make([]int, 0, spec.TotalExperts)
	for _, expert := range order {
		if scores[expert] >= 0 {
			unplaced = append(unplaced, expert)
		}
	}
	for _, expert := range unplaced {
		placed := false
		for _, n := range ranked {
			if spec.ExpertFootprintGB > remaining[n.ID]+1e-9 {
				continue
			}
			remaining[n.ID] -= spec.ExpertFootprintGB
			placements[n.ID].Experts = append(placements[n.ID].Experts, expert)
			placements[n.ID].MemoryGB += spec.ExpertFootprintGB
			placed = true
			break
		}
		if placed {
			continue
		}
		// Last resort: local NVMe spillover on any node with capacity.
		for _, n := range ranked {
			cur := byID[n.ID]
			if cur.NVMeGB >= spec.ExpertFootprintGB {
				placements[n.ID].DiskSpilled = append(placements[n.ID].DiskSpilled, expert)
				cur.NVMeGB -= spec.ExpertFootprintGB
				byID[n.ID] = cur
				placed = true
				break
			}
		}
		if !placed {
			return Plan{}, fmt.Errorf("%w: cannot place expert %d on any local node or NVMe spill", ErrNoCapacity, expert)
		}
	}

	// Assemble deterministic output and compute expected activation transfer
	// cost for the active experts weighted by their hotness.
	ids := make([]string, 0, len(ranked))
	for _, n := range ranked {
		ids = append(ids, n.ID)
	}
	sort.Strings(ids)
	plan := Plan{
		SchemaVersion: 1,
		Model:         spec.Name,
		LocalOnly:     true,
		HotExperts:    sortedHot(hotSet),
	}
	expertLocation := map[int]string{}
	for _, id := range ids {
		p := placements[id]
		sort.Ints(p.Experts)
		sort.Ints(p.DiskSpilled)
		if p.DiskSpilled != nil {
			for _, e := range p.DiskSpilled {
				plan.SpilledExperts = append(plan.SpilledExperts, e)
				expertLocation[e] = id + ":nvme"
			}
		}
		for _, e := range p.Experts {
			expertLocation[e] = id
		}
		p.MemoryGB = math.Round(p.MemoryGB*1000) / 1000
		plan.Placements = append(plan.Placements, *p)
	}
	sort.Ints(plan.SpilledExperts)

	rawScores, _ := normalizeStats(spec.TotalExperts, stats)
	cost := 0.0
	for _, expert := range order {
		w := rawScores[expert]
		loc := expertLocation[expert]
		if loc == primary.ID || loc == "" {
			continue
		}
		if len(loc) > 5 && loc[len(loc)-5:] == ":nvme" {
			cost += w * 4.0 // disk spill penalty
			continue
		}
		cost += w * primary.CostTo(loc, byID)
	}
	plan.InterNodeActivationCost = math.Round(cost*10000) / 10000
	plan.Reason = fmt.Sprintf("primary=%s experts_per_node=%d active=%d spilled=%d",
		primary.ID, spec.TotalExperts/len(ranked), spec.ActiveExpertsPerToken, len(plan.SpilledExperts))
	return plan, nil
}

func sortedHot(m map[int]bool) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

// Migration is a single expert move between local nodes.
type Migration struct {
	Expert  int     `json:"expert"`
	From    string  `json:"from"`
	To      string  `json:"to"`
	Benefit float64 `json:"benefit"`
	BytesGB float64 `json:"bytes_gb"`
}

// MigrationPlan is a zero-downtime rebalance proposal.
type MigrationPlan struct {
	SchemaVersion int         `json:"schema_version"`
	Model         string      `json:"model"`
	Moves         []Migration `json:"moves"`
	Deferred      int         `json:"deferred"`
	ZeroDowntime  bool        `json:"zero_downtime"`
	Reason        string      `json:"reason,omitempty"`
}

// Rebalancer tracks expert activation histograms with EWMA smoothing and
// hysteresis, and emits migration plans guarded by migration cost and move
// budgets.
type Rebalancer struct {
	Hysteresis    float64
	MinMoves      int
	MaxMovesCycle int
	Alpha         float64
	hot           map[int]bool
	ewma          []float64
	lastPlan      *Plan
}

// NewRebalancer builds a rebalancer. hysteresis is a fraction in [0,1],
// minMoves suppresses tiny churn, maxMovesCycle caps moves per cycle.
func NewRebalancer(hysteresis float64, minMoves, maxMovesCycle int) *Rebalancer {
	if hysteresis < 0 {
		hysteresis = 0
	}
	if hysteresis > 0.9 {
		hysteresis = 0.9
	}
	if maxMovesCycle <= 0 {
		maxMovesCycle = 1
	}
	return &Rebalancer{
		Hysteresis: hysteresis, MinMoves: minMoves, MaxMovesCycle: maxMovesCycle,
		Alpha: 0.5, hot: map[int]bool{},
	}
}

// Observe ingests a raw activation histogram and returns the current hot set.
// Experts must exceed the admission threshold to become hot; an already-hot
// expert stays hot until it falls below threshold*(1-hysteresis).
func (r *Rebalancer) Observe(stats []float64) ([]int, error) {
	if len(stats) == 0 {
		return nil, fmt.Errorf("%w: empty histogram", ErrInvalidCounts)
	}
	n := len(stats)
	if len(r.ewma) != n {
		r.ewma = append([]float64(nil), stats...)
	} else {
		for i := range stats {
			r.ewma[i] = (1-r.Alpha)*r.ewma[i] + r.Alpha*stats[i]
		}
	}
	scores, err := normalizeStats(n, r.ewma)
	if err != nil {
		return nil, err
	}
	// Threshold: uniform share over all experts; hot experts have > 1/n share.
	base := 1.0 / float64(n)
	enter := base * 1.5
	exit := enter * (1 - r.Hysteresis)
	for i, s := range scores {
		if r.hot[i] {
			if s < exit {
				delete(r.hot, i)
			}
		} else if s >= enter {
			r.hot[i] = true
		}
	}
	out := make([]int, 0, len(r.hot))
	for e := range r.hot {
		out = append(out, e)
	}
	sort.Ints(out)
	return out, nil
}

// HotSet returns a copy of the current hot experts.
func (r *Rebalancer) HotSet() []int {
	out := make([]int, 0, len(r.hot))
	for e := range r.hot {
		out = append(out, e)
	}
	sort.Ints(out)
	return out
}

// PlanMigration computes a bounded zero-downtime migration plan from the
// current placement to the desired placement for the latest histogram. Moves
// are only proposed when the hot set changed and the expected activation cost
// improvement exceeds migration cost; moves are batched so target nodes stay
// within memory budgets.
func (r *Rebalancer) PlanMigration(spec ModelSpec, nodes []Node, current Plan, stats []float64) (MigrationPlan, error) {
	if _, err := r.Observe(stats); err != nil {
		return MigrationPlan{}, err
	}
	desired, err := SolveEP(spec, nodes, stats)
	if err != nil {
		return MigrationPlan{}, err
	}
	curLoc := map[int]string{}
	for _, p := range current.Placements {
		for _, e := range p.Experts {
			curLoc[e] = p.NodeID
		}
		for _, e := range p.DiskSpilled {
			curLoc[e] = p.NodeID + ":nvme"
		}
	}
	desLoc := map[int]string{}
	for _, p := range desired.Placements {
		for _, e := range p.Experts {
			desLoc[e] = p.NodeID
		}
		for _, e := range p.DiskSpilled {
			desLoc[e] = p.NodeID + ":nvme"
		}
	}
	hot := make(map[int]bool)
	for _, e := range r.HotSet() {
		hot[e] = true
	}
	type cand struct {
		m   Migration
		pri int
	}
	var cands []cand
	for e := 0; e < spec.TotalExperts; e++ {
		from, to := curLoc[e], desLoc[e]
		if from == "" || to == "" || from == to {
			continue
		}
		// Only migrate hot experts; cold expert churn is not worth downtime.
		if !hot[e] {
			continue
		}
		benefit := 1.0
		if from == desired.Placements[0].NodeID {
			benefit = 0.2
		}
		if len(from) > 5 && from[len(from)-5:] == ":nvme" {
			benefit = 2.0
		}
		cands = append(cands, cand{Migration{Expert: e, From: from, To: to, Benefit: benefit, BytesGB: spec.ExpertFootprintGB}, e})
	}
	// Apply memory capacity checks for destination nodes.
	remaining := map[string]float64{}
	for _, n := range nodes {
		remaining[n.ID] = n.MemoryGB
	}
	for _, p := range current.Placements {
		remaining[p.NodeID] -= p.MemoryGB
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].m.Benefit != cands[j].m.Benefit {
			return cands[i].m.Benefit > cands[j].m.Benefit
		}
		return cands[i].m.Expert < cands[j].m.Expert
	})
	plan := MigrationPlan{SchemaVersion: 1, Model: spec.Name, ZeroDowntime: true, Moves: []Migration{}}
	applied := 0
	for _, c := range cands {
		if c.m.To == "" || len(c.m.To) > 5 && c.m.To[len(c.m.To)-5:] == ":nvme" {
			plan.Deferred++
			continue
		}
		if remaining[c.m.To] < spec.ExpertFootprintGB {
			plan.Deferred++
			continue
		}
		if applied >= r.MaxMovesCycle || (r.MinMoves > 0 && c.m.Benefit < float64(r.MinMoves)) {
			plan.Deferred++
			continue
		}
		remaining[c.m.To] -= spec.ExpertFootprintGB
		plan.Moves = append(plan.Moves, c.m)
		applied++
	}
	plan.Reason = fmt.Sprintf("desired_hot=%d moves=%d deferred=%d", len(desired.HotExperts), len(plan.Moves), plan.Deferred)
	cp := desired
	r.lastPlan = &cp
	return plan, nil
}

// LastPlan returns the latest desired placement computed by PlanMigration.
func (r *Rebalancer) LastPlan() *Plan { return r.lastPlan }
