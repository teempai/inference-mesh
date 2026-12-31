// Package planner implements the physics-aware placement solver for
// inference-mesh. It supports single-node, data-parallel (DP),
// tensor-parallel (TP), hybrid DP + TP island layouts, sparse-MoE expert
// parallelism (EP), asymmetric dense pipeline parallelism (PP), and explicit
// operator overrides — strictly on local/private nodes.
package planner

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/teempai/inference-mesh/internal/policy"
)

// Link describes a pairwise interconnect between two local nodes.
type Link struct {
	PeerID         string  `json:"peer_id"`
	Kind           string  `json:"kind"` // rdma, 10gbe, 1gbe, wifi, mesh_vpn
	ThroughputGbps float64 `json:"throughput_gbps"`
	RTTMs          float64 `json:"rtt_ms"`
}

// Fast reports whether the link is suitable for tensor/expert parallelism.
func (l Link) Fast() bool {
	switch strings.ToLower(l.Kind) {
	case "rdma":
		return true
	case "10gbe":
		return l.ThroughputGbps >= 8
	}
	return false
}

// Wired reports whether the link has stable low-RTT wired connectivity
// suitable for asymmetric pipeline parallelism across heterogeneous nodes.
// High-RTT WAN links (>15ms) are excluded so models are never split across WAN.
func (l Link) Wired() bool {
	if l.RTTMs > 15 {
		return false
	}
	if l.Fast() {
		return true
	}
	switch strings.ToLower(l.Kind) {
	case "10gbe":
		return l.ThroughputGbps >= 1
	case "1gbe":
		return l.ThroughputGbps == 0 || l.ThroughputGbps >= 0.8
	case "mesh_vpn":
		return l.ThroughputGbps >= 1 && (l.RTTMs == 0 || l.RTTMs <= 15)
	}
	return false
}

// Node is a planner-facing node description.
type Node struct {
	ID           string   `json:"id"`
	Role         string   `json:"role"`
	MemoryGB     float64  `json:"memory_gb"`
	BandwidthGBs float64  `json:"bandwidth_gbs"`
	Transient    bool     `json:"transient"`
	GPUs         int      `json:"gpus,omitempty"`
	Runtimes     []string `json:"runtimes,omitempty"`
	Links        []Link   `json:"links,omitempty"`
}

// Model describes placement requirements for one model.
type Model struct {
	ID               string   `json:"id"`
	RequiredMemoryGB float64  `json:"required_memory_gb"`
	StrategyHint     string   `json:"strategy_hint,omitempty"`
	MoE              bool     `json:"moe,omitempty"`
	TotalExperts     int      `json:"total_experts,omitempty"`
	ActiveExperts    int      `json:"active_experts,omitempty"`
	HeadDim          int      `json:"head_dim,omitempty"`
	NumHeads         int      `json:"num_heads,omitempty"`
	NumLayers        int      `json:"num_layers,omitempty"`
	ContextLength    int      `json:"context_length,omitempty"`
	Capabilities     []string `json:"capabilities,omitempty"`
	Runtimes         []string `json:"runtimes,omitempty"`
}

// PipelineStage describes a contiguous transformer layer range assigned to one
// node in an asymmetric pipeline-parallel (PP) placement.
type PipelineStage struct {
	NodeID     string  `json:"node_id"`
	StartLayer int     `json:"start_layer"`
	EndLayer   int     `json:"end_layer"` // exclusive
	Layers     int     `json:"layers"`
	MemoryGB   float64 `json:"memory_gb"`
}

// ReplicaGroup describes one independently routable model replica (either a
// single node or a multi-node TP/EP/PP island).
type ReplicaGroup struct {
	ID              string             `json:"id"`
	Strategy        string             `json:"strategy"` // single, tp, ep, pp
	Nodes           []string           `json:"nodes"`
	PrimaryNode     string             `json:"primary_node"`
	TPShards        int                `json:"tp_shards,omitempty"`
	LayerSplits     []PipelineStage    `json:"layer_splits,omitempty"`
	MemoryPerNodeGB map[string]float64 `json:"memory_per_node_gb,omitempty"`
}

// Placement is a concrete local placement plan.
type Placement struct {
	ModelID         string             `json:"model_id"`
	Strategy        string             `json:"strategy"` // single, dp, tp, hybrid_dp_tp, ep, pp, none
	Nodes           []string           `json:"nodes"`
	PrimaryNode     string             `json:"primary_node,omitempty"`
	Replicas        int                `json:"replicas"`
	TPShards        int                `json:"tp_shards,omitempty"`
	MemoryPerNodeGB map[string]float64 `json:"memory_per_node_gb,omitempty"`
	Island          []string           `json:"island,omitempty"`
	ReplicaGroups   []ReplicaGroup     `json:"replica_groups,omitempty"`
	LayerSplits     []PipelineStage    `json:"layer_splits,omitempty"`
	Runtime         string             `json:"runtime,omitempty"`
	ManualOverride  bool               `json:"manual_override,omitempty"`
	Reason          string             `json:"reason,omitempty"`
	LocalOnly       bool               `json:"local_only"`
	Degraded        bool               `json:"degraded,omitempty"`
	PreferAffinity  bool               `json:"prefer_prefix_affinity"`
}

// PlanOptions controls optional planning behaviors and manual operator
// overrides. Zero values preserve conservative defaults.
type PlanOptions struct {
	AllowPipelineParallel  *bool
	AllowTransientSharding bool
	Override               *policy.ModelOverride
	NodeOverrides          map[string]policy.NodeOverride
}

// PlanResult bundles placements with deterministic diagnostics.
type PlanResult struct {
	SchemaVersion int         `json:"schema_version"`
	Placements    []Placement `json:"placements"`
	Unplaced      []Placement `json:"unplaced,omitempty"`
	LocalOnly     bool        `json:"local_only"`
}

// ErrNoLocalCapacity is returned when the local fleet cannot fit a model.
var ErrNoLocalCapacity = errors.New("no eligible local capacity")

// ErrTPIndivisible indicates a tensor-parallel placement violates head
// divisibility guards.
var ErrTPIndivisible = errors.New("tensor-parallel head/dimension divisibility failed")

// Plan fits one model onto the local fleet using automatic physics-aware
// defaults: hybrid DP + TP island packing, sparse-MoE EP fallback, and
// asymmetric dense PP fallback over wired local links.
func Plan(m Model, nodes []Node) Placement {
	return PlanWithOptions(m, nodes, PlanOptions{})
}

// PlanWithOptions fits one model onto the local fleet while respecting safety
// settings and explicit manual operator overrides.
func PlanWithOptions(m Model, nodes []Node, opts PlanOptions) Placement {
	allowPP := true
	if opts.AllowPipelineParallel != nil {
		allowPP = *opts.AllowPipelineParallel
	}

	// Apply node-level overrides and build eligibility sets.
	byID := make(map[string]Node, len(nodes))
	eligible := make([]Node, 0, len(nodes))
	shardable := make([]Node, 0, len(nodes))
	for _, n := range nodes {
		ov, hasOv := opts.NodeOverrides[n.ID]
		if hasOv && ov.Disabled {
			continue
		}
		if hasOv && ov.MaxMemoryGB > 0 && ov.MaxMemoryGB < n.MemoryGB {
			n.MemoryGB = ov.MaxMemoryGB
		}
		if hasOv && ov.Role != "" {
			n.Role = ov.Role
		}
		byID[n.ID] = n
		allowShard := !n.Transient || opts.AllowTransientSharding
		if hasOv && ov.AllowSharding != nil {
			allowShard = *ov.AllowSharding
		}
		if n.Transient && !opts.AllowTransientSharding && !(hasOv && ov.AllowSharding != nil && *ov.AllowSharding) {
			continue // never hold primary shards on transient devices unless explicitly opted in
		}
		eligible = append(eligible, n)
		if allowShard {
			shardable = append(shardable, n)
		}
	}

	sortNodes := func(list []Node) {
		sort.Slice(list, func(i, j int) bool {
			if list[i].BandwidthGBs != list[j].BandwidthGBs {
				return list[i].BandwidthGBs > list[j].BandwidthGBs
			}
			if list[i].MemoryGB != list[j].MemoryGB {
				return list[i].MemoryGB > list[j].MemoryGB
			}
			return list[i].ID < list[j].ID
		})
	}
	sortNodes(eligible)
	sortNodes(shardable)

	// 0. Honor explicit manual model overrides first.
	if opts.Override != nil && hasModelOverride(*opts.Override) {
		return planWithOverride(m, *opts.Override, byID, eligible, shardable, allowPP, opts)
	}

	if len(eligible) == 0 {
		return Placement{
			ModelID: m.ID, Strategy: "none", LocalOnly: true,
			Reason: "all candidate nodes are transient or no nodes are online",
		}
	}

	// 1. Hybrid DP + TP island packing:
	// First form single-node replicas for every node that fits the model alone.
	var groups []ReplicaGroup
	used := map[string]bool{}
	for _, n := range eligible {
		if n.MemoryGB >= m.RequiredMemoryGB && n.MemoryGB > 0 {
			used[n.ID] = true
			groups = append(groups, ReplicaGroup{
				ID:              fmt.Sprintf("replica-%d", len(groups)+1),
				Strategy:        "single",
				Nodes:           []string{n.ID},
				PrimaryNode:     n.ID,
				MemoryPerNodeGB: map[string]float64{n.ID: round2(m.RequiredMemoryGB)},
			})
		}
	}

	// Then greedily pack fast-interconnect TP islands from remaining unused
	// shardable nodes (e.g., 1× 512GB single + 1× [2× 256GB TP=2] => hybrid_dp_tp).
	tpIndivisibleHit := false
	for {
		rem := make([]Node, 0, len(shardable))
		for _, n := range shardable {
			if !used[n.ID] {
				rem = append(rem, n)
			}
		}
		if len(rem) < 2 {
			break
		}
		island := selectFastIsland(rem)
		if len(island) < 2 {
			break
		}
		grp, indivisible := tryPackTPIsland(m, island, len(groups)+1)
		if grp == nil {
			if indivisible {
				tpIndivisibleHit = true
			}
			break
		}
		for _, id := range grp.Nodes {
			used[id] = true
		}
		groups = append(groups, *grp)
	}

	if len(groups) > 0 {
		return buildPlacementFromGroups(m.ID, groups, "", false)
	}

	// 2. Sparse MoE fallback -> asymmetric EP (handled in detail by internal/moe).
	if m.MoE && m.TotalExperts > 0 && len(shardable) > 0 {
		if p, ok := planEP(m, shardable, ""); ok {
			return p
		}
	}

	// If a fast island existed with enough memory but failed explicit TP
	// head/dim divisibility even at 2 shards (e.g. odd HeadDim/NumHeads),
	// fail closed rather than silently bypassing divisibility guards.
	// Standard power-of-2 models that only failed TP because of heterogeneous
	// node sizes or odd node counts (e.g. 512+256+256) fall through to PP.
	if tpIndivisibleHit && ValidateTPDivisibility(m, 2) != nil {
		return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, Reason: ErrTPIndivisible.Error()}
	}

	// 3. Asymmetric Pipeline Parallelism (PP) fallback for large dense models
	// spanning heterogeneous wired nodes (e.g. 512GB + 256GB + 256GB).
	if !m.MoE && allowPP && len(shardable) >= 2 {
		if p, ok := planAsymmetricPP(m, shardable, nil, ""); ok {
			return p
		}
	}

	return Placement{
		ModelID: m.ID, Strategy: "none", LocalOnly: true,
		Reason: "required_memory_gb exceeds local fleet capacity without a fast-interconnect TP island or wired PP group",
	}
}

func hasModelOverride(ov policy.ModelOverride) bool {
	return ov.Strategy != "" || len(ov.Nodes) > 0 || len(ov.Replicas) > 0 || ov.Runtime != "" || len(ov.LayerSplits) > 0
}

func planWithOverride(m Model, ov policy.ModelOverride, byID map[string]Node, eligible, shardable []Node, allowPP bool, opts PlanOptions) Placement {
	strat := strings.ToLower(strings.TrimSpace(ov.Strategy))
	if strat == "disabled" {
		return Placement{
			ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true,
			Reason: "disabled by manual override",
		}
	}

	// Filter to explicitly pinned nodes if provided.
	if len(ov.Nodes) > 0 && len(ov.Replicas) == 0 {
		pinned := make([]Node, 0, len(ov.Nodes))
		for _, id := range ov.Nodes {
			n, ok := byID[id]
			if !ok {
				return Placement{
					ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
					Reason: fmt.Sprintf("manual override node %q is not online or disabled", id),
				}
			}
			pinned = append(pinned, n)
		}
		eligible = pinned
		shardable = pinned
	}

	// Explicit replica groups override (e.g. [["node-large"], ["node-a", "node-b"]]).
	if len(ov.Replicas) > 0 {
		groups := make([]ReplicaGroup, 0, len(ov.Replicas))
		seen := map[string]bool{}
		for idx, rep := range ov.Replicas {
			if len(rep) == 0 {
				continue
			}
			rnodes := make([]Node, 0, len(rep))
			for _, id := range rep {
				if seen[id] {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override duplicates node %q across replicas", id),
					}
				}
				n, ok := byID[id]
				if !ok {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override node %q is not online or disabled", id),
					}
				}
				seen[id] = true
				rnodes = append(rnodes, n)
			}
			if len(rnodes) == 1 {
				if rnodes[0].MemoryGB+1e-9 < m.RequiredMemoryGB {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override replica %d node %q has %.1fGB < required %.1fGB", idx+1, rnodes[0].ID, rnodes[0].MemoryGB, m.RequiredMemoryGB),
					}
				}
				groups = append(groups, ReplicaGroup{
					ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "single",
					Nodes: []string{rnodes[0].ID}, PrimaryNode: rnodes[0].ID,
					MemoryPerNodeGB: map[string]float64{rnodes[0].ID: round2(m.RequiredMemoryGB)},
				})
				continue
			}
			// Multi-node replica group: choose PP if explicitly requested or layer_splits given, else EP for MoE, else TP.
			if strat == "pp" || len(ov.LayerSplits) > 0 {
				p, ok := planAsymmetricPP(m, rnodes, ov.LayerSplits, ov.Runtime)
				if !ok {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override replica %d cannot satisfy PP memory/layer split", idx+1),
					}
				}
				g := p.ReplicaGroups[0]
				g.ID = fmt.Sprintf("replica-%d", len(groups)+1)
				groups = append(groups, g)
				continue
			}
			if strat == "ep" || (strat == "" && m.MoE) {
				p, ok := planEP(m, rnodes, ov.Runtime)
				if !ok {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override replica %d has insufficient aggregate memory for EP", idx+1),
					}
				}
				g := p.ReplicaGroups[0]
				g.ID = fmt.Sprintf("replica-%d", len(groups)+1)
				groups = append(groups, g)
				continue
			}
			if err := ValidateTPDivisibility(m, len(rnodes)); err != nil {
				return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: err.Error()}
			}
			perShard := m.RequiredMemoryGB / float64(len(rnodes))
			per := map[string]float64{}
			ids := make([]string, 0, len(rnodes))
			for _, n := range rnodes {
				if n.MemoryGB+1e-9 < perShard {
					return Placement{
						ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime,
						Reason: fmt.Sprintf("manual override TP replica %d node %q has %.1fGB < per-shard %.1fGB", idx+1, n.ID, n.MemoryGB, perShard),
					}
				}
				ids = append(ids, n.ID)
				per[n.ID] = round2(perShard)
			}
			groups = append(groups, ReplicaGroup{
				ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "tp",
				Nodes: ids, PrimaryNode: ids[0], TPShards: len(ids), MemoryPerNodeGB: per,
			})
		}
		if len(groups) == 0 {
			return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: "manual override specified empty replicas"}
		}
		return buildPlacementFromGroups(m.ID, groups, ov.Runtime, true)
	}

	// Strategy-pinned manual override.
	switch strat {
	case "single":
		for _, n := range eligible {
			if n.MemoryGB+1e-9 >= m.RequiredMemoryGB {
				grp := ReplicaGroup{
					ID: "replica-1", Strategy: "single", Nodes: []string{n.ID}, PrimaryNode: n.ID,
					MemoryPerNodeGB: map[string]float64{n.ID: round2(m.RequiredMemoryGB)},
				}
				return buildPlacementFromGroups(m.ID, []ReplicaGroup{grp}, ov.Runtime, true)
			}
		}
		return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: "manual single override: no candidate node fits required_memory_gb"}
	case "dp":
		var groups []ReplicaGroup
		for _, n := range eligible {
			if n.MemoryGB+1e-9 >= m.RequiredMemoryGB {
				groups = append(groups, ReplicaGroup{
					ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "single",
					Nodes: []string{n.ID}, PrimaryNode: n.ID,
					MemoryPerNodeGB: map[string]float64{n.ID: round2(m.RequiredMemoryGB)},
				})
			}
		}
		if len(groups) == 0 {
			return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: "manual dp override: no candidate node fits required_memory_gb"}
		}
		return buildPlacementFromGroups(m.ID, groups, ov.Runtime, true)
	case "tp":
		island := shardable
		if len(ov.Nodes) == 0 {
			island = selectFastIsland(shardable)
		}
		grp, indivisible := tryPackTPIsland(m, island, 1)
		if grp != nil {
			return buildPlacementFromGroups(m.ID, []ReplicaGroup{*grp}, ov.Runtime, true)
		}
		reason := "manual tp override: candidate nodes cannot form a valid TP island"
		if indivisible {
			reason = ErrTPIndivisible.Error()
		}
		return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: reason}
	case "ep":
		if p, ok := planEP(m, shardable, ov.Runtime); ok {
			p.ManualOverride = true
			return p
		}
		return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: "manual ep override: insufficient aggregate memory"}
	case "pp":
		if p, ok := planAsymmetricPP(m, shardable, ov.LayerSplits, ov.Runtime); ok {
			p.ManualOverride = true
			return p
		}
		return Placement{ModelID: m.ID, Strategy: "none", LocalOnly: true, ManualOverride: true, Runtime: ov.Runtime, Reason: "manual pp override: insufficient aggregate memory or invalid layer_splits"}
	default:
		// Runtime/node-pinned automatic planning preserving per-node sharding
		// and transient constraints.
		subOpts := PlanOptions{
			AllowPipelineParallel:  &allowPP,
			AllowTransientSharding: opts.AllowTransientSharding,
			NodeOverrides:          opts.NodeOverrides,
		}
		p := PlanWithOptions(m, eligible, subOpts)
		p.ManualOverride = true
		if ov.Runtime != "" {
			p.Runtime = ov.Runtime
		}
		return p
	}
}

func tryPackTPIsland(m Model, island []Node, replicaNum int) (*ReplicaGroup, bool) {
	if len(island) < 2 {
		return nil, false
	}
	if countIslandMemory(island)+1e-9 < m.RequiredMemoryGB {
		return nil, false
	}
	indivisible := false
	for shards := 2; shards <= len(island); shards++ {
		if err := ValidateTPDivisibility(m, shards); err != nil {
			indivisible = true
			continue
		}
		sub := island[:shards]
		perShard := m.RequiredMemoryGB / float64(shards)
		mem := 0.0
		allFit := true
		per := map[string]float64{}
		for _, n := range sub {
			if n.MemoryGB+1e-9 < perShard {
				allFit = false
				break
			}
			mem += n.MemoryGB
			per[n.ID] = round2(perShard)
		}
		if allFit && mem+1e-9 >= m.RequiredMemoryGB {
			ids := make([]string, 0, shards)
			for _, n := range sub {
				ids = append(ids, n.ID)
			}
			return &ReplicaGroup{
				ID:              fmt.Sprintf("replica-%d", replicaNum),
				Strategy:        "tp",
				Nodes:           ids,
				PrimaryNode:     ids[0],
				TPShards:        shards,
				MemoryPerNodeGB: per,
			}, false
		}
	}
	return nil, indivisible
}

func buildPlacementFromGroups(modelID string, groups []ReplicaGroup, runtime string, manual bool) Placement {
	allNodes := make([]string, 0)
	seen := map[string]bool{}
	per := map[string]float64{}
	maxTP := 0
	var firstIsland []string
	var firstSplits []PipelineStage
	singleCount := 0
	tpCount := 0
	epCount := 0
	ppCount := 0
	for _, g := range groups {
		switch g.Strategy {
		case "single":
			singleCount++
		case "tp":
			tpCount++
			if g.TPShards > maxTP {
				maxTP = g.TPShards
			}
			if len(firstIsland) == 0 {
				firstIsland = append([]string(nil), g.Nodes...)
			}
		case "ep":
			epCount++
			if len(firstIsland) == 0 {
				firstIsland = append([]string(nil), g.Nodes...)
			}
		case "pp":
			ppCount++
			if len(firstIsland) == 0 {
				firstIsland = append([]string(nil), g.Nodes...)
			}
			if len(firstSplits) == 0 {
				firstSplits = append([]PipelineStage(nil), g.LayerSplits...)
			}
		}
		for _, id := range g.Nodes {
			if !seen[id] {
				seen[id] = true
				allNodes = append(allNodes, id)
			}
		}
		for id, mem := range g.MemoryPerNodeGB {
			per[id] = round2(per[id] + mem)
		}
	}

	strategy := "single"
	switch {
	case len(groups) == 1:
		strategy = groups[0].Strategy
	case singleCount == len(groups):
		strategy = "dp"
	case tpCount > 0 && (singleCount > 0 || tpCount > 1):
		strategy = "hybrid_dp_tp"
	case epCount == len(groups):
		strategy = "ep"
	case ppCount == len(groups):
		strategy = "pp"
	default:
		strategy = "hybrid_dp_tp"
	}

	p := Placement{
		ModelID:         modelID,
		Strategy:        strategy,
		Nodes:           allNodes,
		PrimaryNode:     groups[0].PrimaryNode,
		Replicas:        len(groups),
		TPShards:        maxTP,
		MemoryPerNodeGB: per,
		Island:          firstIsland,
		ReplicaGroups:   groups,
		LayerSplits:     firstSplits,
		Runtime:         runtime,
		ManualOverride:  manual,
		LocalOnly:       true,
		PreferAffinity:  true,
	}
	if strategy == "tp" && len(groups) == 1 {
		p.Replicas = 1
	}
	if strategy == "hybrid_dp_tp" {
		p.Reason = fmt.Sprintf("hybrid DP + TP layout: %d total replicas (%d single-node, %d TP island)", len(groups), singleCount, tpCount)
	}
	return p
}

func planEP(m Model, nodes []Node, runtime string) (Placement, bool) {
	if len(nodes) == 0 {
		return Placement{}, false
	}
	// If peer link telemetry is present on these nodes, restrict EP placement
	// to a connected wired/low-RTT component so MoE experts are never split
	// across high-RTT WAN or Wi-Fi links.
	epNodes := nodes
	hasMeasuredLinks := false
	for _, n := range nodes {
		if len(n.Links) > 0 {
			hasMeasuredLinks = true
			break
		}
	}
	if hasMeasuredLinks && len(nodes) >= 2 {
		epNodes = selectWiredComponent(nodes)
		if len(epNodes) < 2 {
			return Placement{}, false
		}
	}
	aggMem := 0.0
	for _, n := range epNodes {
		if n.MemoryGB > 0 {
			aggMem += n.MemoryGB
		}
	}
	if aggMem+1e-9 < m.RequiredMemoryGB || len(epNodes) == 0 {
		return Placement{}, false
	}
	ids := make([]string, 0, len(epNodes))
	per := map[string]float64{}
	for _, n := range epNodes {
		if n.MemoryGB <= 0 {
			continue
		}
		ids = append(ids, n.ID)
		share := m.RequiredMemoryGB * (n.MemoryGB / aggMem)
		if share > n.MemoryGB {
			share = n.MemoryGB
		}
		per[n.ID] = round2(share)
	}
	grp := ReplicaGroup{
		ID: "replica-1", Strategy: "ep", Nodes: ids, PrimaryNode: ids[0], MemoryPerNodeGB: per,
	}
	return Placement{
		ModelID: m.ID, Strategy: "ep", Nodes: ids, PrimaryNode: ids[0],
		Replicas: 1, Island: ids, ReplicaGroups: []ReplicaGroup{grp},
		Runtime: runtime, LocalOnly: true, PreferAffinity: true,
		MemoryPerNodeGB: per,
	}, true
}

// planAsymmetricPP assigns contiguous transformer layer ranges proportionally
// to each wired local node's usable memory for large dense models.
func planAsymmetricPP(m Model, nodes []Node, customSplits []int, runtime string) (Placement, bool) {
	if len(nodes) < 2 {
		return Placement{}, false
	}
	var comp []Node
	if len(customSplits) > 0 {
		comp = append([]Node(nil), nodes...)
	} else {
		comp = selectWiredComponent(nodes)
	}
	if len(comp) < 2 {
		return Placement{}, false
	}
	// Pick minimal prefix (already ranked by bandwidth desc, memory desc) that
	// holds the required memory unless customSplits specifies exact stages.
	selected := comp
	if len(customSplits) == 0 {
		acc := 0.0
		selected = nil
		for _, n := range comp {
			if n.MemoryGB <= 0 {
				continue
			}
			selected = append(selected, n)
			acc += n.MemoryGB
			if len(selected) >= 2 && acc+1e-9 >= m.RequiredMemoryGB {
				break
			}
		}
		if len(selected) < 2 || acc+1e-9 < m.RequiredMemoryGB {
			return Placement{}, false
		}
	} else if len(customSplits) != len(selected) {
		return Placement{}, false
	}

	numLayers := m.NumLayers
	if numLayers <= 0 {
		numLayers = 80
	}
	if len(customSplits) > 0 {
		sum := 0
		for _, s := range customSplits {
			if s <= 0 {
				return Placement{}, false
			}
			sum += s
		}
		numLayers = sum
	}
	if numLayers < len(selected) {
		numLayers = len(selected)
	}

	layerCounts := customSplits
	if len(layerCounts) == 0 {
		layerCounts = proportionalLayerSplit(selected, numLayers)
	}

	stages := make([]PipelineStage, 0, len(selected))
	ids := make([]string, 0, len(selected))
	per := map[string]float64{}
	cursor := 0
	for i, n := range selected {
		cnt := layerCounts[i]
		stageMem := m.RequiredMemoryGB * (float64(cnt) / float64(numLayers))
		if stageMem > n.MemoryGB+0.25 {
			// Proportional rounding pushed a tight node slightly over capacity;
			// fail closed rather than OOMing the stage.
			return Placement{}, false
		}
		if stageMem > n.MemoryGB {
			stageMem = n.MemoryGB
		}
		stages = append(stages, PipelineStage{
			NodeID:     n.ID,
			StartLayer: cursor,
			EndLayer:   cursor + cnt,
			Layers:     cnt,
			MemoryGB:   round2(stageMem),
		})
		cursor += cnt
		ids = append(ids, n.ID)
		per[n.ID] = round2(stageMem)
	}

	grp := ReplicaGroup{
		ID: "replica-1", Strategy: "pp", Nodes: ids, PrimaryNode: ids[0],
		LayerSplits: stages, MemoryPerNodeGB: per,
	}
	return Placement{
		ModelID: m.ID, Strategy: "pp", Nodes: ids, PrimaryNode: ids[0],
		Replicas: 1, Island: ids, ReplicaGroups: []ReplicaGroup{grp},
		LayerSplits: stages, Runtime: runtime, LocalOnly: true, PreferAffinity: true,
		MemoryPerNodeGB: per,
		Reason:          fmt.Sprintf("asymmetric pipeline-parallel split (%d layers across %d wired local nodes)", numLayers, len(stages)),
	}, true
}

func proportionalLayerSplit(nodes []Node, totalLayers int) []int {
	counts := make([]int, len(nodes))
	totalMem := 0.0
	for _, n := range nodes {
		totalMem += n.MemoryGB
	}
	if totalMem <= 0 {
		base := totalLayers / len(nodes)
		rem := totalLayers % len(nodes)
		for i := range counts {
			counts[i] = base
			if i < rem {
				counts[i]++
			}
		}
		return counts
	}
	type frac struct {
		idx int
		rem float64
	}
	// Guarantee at least 1 layer per stage, then distribute remaining layers
	// by largest-remainder proportional to usable memory.
	assigned := 0
	fracs := make([]frac, len(nodes))
	for i, n := range nodes {
		exact := float64(totalLayers) * (n.MemoryGB / totalMem)
		floor := int(math.Floor(exact))
		if floor < 1 {
			floor = 1
		}
		counts[i] = floor
		assigned += floor
		fracs[i] = frac{idx: i, rem: exact - float64(floor)}
	}
	for assigned < totalLayers {
		sort.Slice(fracs, func(i, j int) bool {
			if fracs[i].rem != fracs[j].rem {
				return fracs[i].rem > fracs[j].rem
			}
			return fracs[i].idx < fracs[j].idx
		})
		counts[fracs[0].idx]++
		fracs[0].rem -= 1.0
		assigned++
	}
	for assigned > totalLayers {
		best := -1
		for i, c := range counts {
			if c > 1 && (best == -1 || c > counts[best]) {
				best = i
			}
		}
		if best == -1 {
			break
		}
		counts[best]--
		assigned--
	}
	return counts
}

// selectWiredComponent returns the largest connected component of nodes joined
// by wired links (RDMA/10GbE/1GbE/fast mesh VPN), preserving input ranking.
func selectWiredComponent(nodes []Node) []Node {
	adj := map[string]map[string]bool{}
	rank := map[string]int{}
	for i, n := range nodes {
		adj[n.ID] = map[string]bool{}
		rank[n.ID] = i
	}
	for _, n := range nodes {
		for _, l := range n.Links {
			if l.Wired() {
				if _, ok := adj[l.PeerID]; ok {
					adj[n.ID][l.PeerID] = true
					adj[l.PeerID][n.ID] = true
				}
			}
		}
	}
	visited := map[string]bool{}
	var best []Node
	byID := map[string]Node{}
	for _, n := range nodes {
		byID[n.ID] = n
	}
	for _, n := range nodes {
		if visited[n.ID] {
			continue
		}
		queue := []string{n.ID}
		visited[n.ID] = true
		var comp []Node
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			comp = append(comp, byID[cur])
			for peer := range adj[cur] {
				if !visited[peer] {
					visited[peer] = true
					queue = append(queue, peer)
				}
			}
		}
		sort.Slice(comp, func(i, j int) bool { return rank[comp[i].ID] < rank[comp[j].ID] })
		if len(comp) > len(best) || (len(comp) == len(best) && countIslandMemory(comp) > countIslandMemory(best)) {
			best = comp
		}
	}
	return best
}

// ValidateTPDivisibility guards against invalid tensor-parallel shard counts.
func ValidateTPDivisibility(m Model, shards int) error {
	if shards < 2 {
		return fmt.Errorf("%w: shards must be >=2", ErrTPIndivisible)
	}
	if m.HeadDim > 0 && m.HeadDim%shards != 0 {
		return fmt.Errorf("%w: head_dim %d not divisible by %d shards", ErrTPIndivisible, m.HeadDim, shards)
	}
	if m.NumHeads > 0 && m.NumHeads%shards != 0 {
		return fmt.Errorf("%w: num_heads %d not divisible by %d shards", ErrTPIndivisible, m.NumHeads, shards)
	}
	return nil
}

func countIslandMemory(island []Node) float64 {
	total := 0.0
	for _, n := range island {
		total += n.MemoryGB
	}
	return total
}

// selectFastIsland returns the largest deterministic clique of nodes linked
// pairwise by fast interconnects, sorted by bandwidth desc, memory desc, ID.
func selectFastIsland(nodes []Node) []Node {
	adj := map[string]map[string]bool{}
	for _, n := range nodes {
		adj[n.ID] = map[string]bool{}
	}
	for _, n := range nodes {
		for _, l := range n.Links {
			if l.Fast() {
				if _, ok := adj[n.ID]; ok {
					adj[n.ID][l.PeerID] = true
				}
			}
		}
	}
	fast := func(a, b string) bool {
		return adj[a][b] || adj[b][a]
	}
	var best []Node
	for _, start := range nodes {
		clique := []Node{start}
		for _, cand := range nodes {
			if cand.ID == start.ID {
				continue
			}
			ok := true
			for _, member := range clique {
				if !fast(member.ID, cand.ID) {
					ok = false
					break
				}
			}
			if ok {
				clique = append(clique, cand)
			}
		}
		if len(clique) > len(best) {
			best = clique
		}
	}
	return best
}

// PlanFleet plans all models deterministically.
func PlanFleet(models []Model, nodes []Node) PlanResult {
	return PlanFleetWithPolicy(models, nodes, nil)
}

// PlanFleetWithPolicy plans all models deterministically while honoring policy
// automation, safety, and manual overrides.
func PlanFleetWithPolicy(models []Model, nodes []Node, pol *policy.Policy) PlanResult {
	res := PlanResult{SchemaVersion: 1, LocalOnly: true}
	var nodeOvs map[string]policy.NodeOverride
	var allowPP *bool
	allowTransient := false
	if pol != nil {
		auto := pol.EffectiveAutomation()
		pp := auto.AllowPipelineParallel
		allowPP = &pp
		allowTransient = pol.EffectiveSafety().AllowBatteryNodesForSharding
		if pol.Overrides != nil {
			nodeOvs = pol.Overrides.Nodes
		}
	}
	for _, m := range models {
		opts := PlanOptions{
			AllowPipelineParallel:  allowPP,
			AllowTransientSharding: allowTransient,
			NodeOverrides:          nodeOvs,
		}
		if pol != nil {
			if ov, ok := pol.ModelOverrideFor(m.ID); ok {
				ovCopy := ov
				opts.Override = &ovCopy
			}
		}
		p := PlanWithOptions(m, nodes, opts)
		if p.Strategy == "none" {
			res.Unplaced = append(res.Unplaced, p)
		} else {
			res.Placements = append(res.Placements, p)
		}
	}
	sort.Slice(res.Placements, func(i, j int) bool { return res.Placements[i].ModelID < res.Placements[j].ModelID })
	sort.Slice(res.Unplaced, func(i, j int) bool { return res.Unplaced[i].ModelID < res.Unplaced[j].ModelID })
	return res
}

// ElasticDegrade re-plans after a set of nodes becomes unavailable (drain,
// sleep, owner-busy). It deterministically uses remaining local nodes only.
func ElasticDegrade(m Model, nodes []Node, unavailable map[string]bool) Placement {
	remaining := make([]Node, 0, len(nodes))
	for _, n := range nodes {
		if unavailable[n.ID] {
			continue
		}
		remaining = append(remaining, n)
	}
	p := Plan(m, remaining)
	p.Degraded = true
	return p
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}
