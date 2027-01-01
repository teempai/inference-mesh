// Package catalog maintains the built-in extensible model registry and
// computes in real time which models the live approved fleet can run, with
// placement strategy, memory/disk fit, bandwidth-based throughput estimates,
// and resolved logical capabilities.
package catalog

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

// Model is a built-in registry entry with quantization/runtime metadata.
type Model struct {
	ID             string   `json:"id"`
	Family         string   `json:"family"`
	ParamsB        float64  `json:"params_b"`
	ActiveParamsB  float64  `json:"active_params_b"`
	MoE            bool     `json:"moe"`
	Quantization   string   `json:"quantization"`
	WeightsGB      float64  `json:"weights_gb"`
	KVPer1KGB      float64  `json:"kv_per_1k_gb"`
	DefaultContext int      `json:"default_context"`
	MaxContext     int      `json:"max_context"`
	Roles          []string `json:"roles"`
	Capabilities   []string `json:"capabilities"`
	Runtimes       []string `json:"runtimes"`
	DiskGB         float64  `json:"disk_gb"`
	License        string   `json:"license"`
}

// RuntimeOverheadGB is reserved per model instance for runtime/CUDA graphs.
const RuntimeOverheadGB = 0.8

var allRuntimes = []string{"omlx", "vllm-mlx", "mlx-lm", "vllm", "sglang", "llama-server", "exo", "ollama", "mock"}

func defaultLicenseForFamily(family string) string {
	switch {
	case strings.HasPrefix(family, "llama"):
		return "llama-community"
	case strings.HasPrefix(family, "deepseek"):
		return "mit"
	default:
		return "apache-2.0"
	}
}

// BuiltinModels returns the curated built-in model registry.
func BuiltinModels() []Model {
	mk := func(id, family string, params, active float64, moe bool, quant string, weights, kv float64, ctx int, roles, caps []string, runtimes []string, disk float64) Model {
		if active == 0 {
			active = params
		}
		if disk == 0 {
			disk = math.Round((weights*1.05+0.05)*100) / 100
		}
		if runtimes == nil {
			runtimes = append([]string(nil), allRuntimes...)
		}
		return Model{
			ID: id, Family: family, ParamsB: params, ActiveParamsB: active, MoE: moe,
			Quantization: quant, WeightsGB: weights, KVPer1KGB: kv,
			DefaultContext: ctx, MaxContext: ctx, Roles: roles, Capabilities: caps,
			Runtimes: runtimes, DiskGB: disk, License: defaultLicenseForFamily(family),
		}
	}
	return []Model{
		mk("qwen2.5-0.5b-instruct", "qwen2.5", 0.5, 0, false, "q4_k_m", 0.45, 0.02, 8192, []string{"fast"}, []string{"fast", "auto"}, nil, 0.5),
		mk("llama3.2-1b-instruct", "llama3.2", 1.2, 0, false, "q4_k_m", 0.85, 0.03, 8192, []string{"fast"}, []string{"fast", "auto"}, nil, 0.95),
		mk("llama-guard-3-1b", "llama-guard", 1.0, 0, false, "q4_k_m", 0.9, 0.03, 8192, []string{"guard"}, []string{"guard"}, nil, 1.0),
		mk("qwen2.5-3b-instruct", "qwen2.5", 3.1, 0, false, "q4_k_m", 2.1, 0.06, 16384, []string{"fast", "reasoning"}, []string{"fast", "reasoning", "auto"}, nil, 2.3),
		mk("nomic-embed-text-v1.5", "nomic", 0.14, 0, false, "f16", 0.3, 0.0, 8192, []string{"embed"}, []string{"embed"}, []string{"mock", "llama-server", "omlx", "vllm", "mlx-lm", "ollama", "sglang"}, 0.4),
		mk("bge-m3", "bge", 0.57, 0, false, "f16", 1.2, 0.0, 8192, []string{"embed"}, []string{"embed"}, []string{"mock", "llama-server", "omlx", "vllm", "mlx-lm", "ollama", "sglang"}, 1.3),
		mk("qwen2.5-coder-7b-instruct", "qwen2.5-coder", 7.6, 0, false, "q4_k_m", 4.7, 0.12, 16384, []string{"code"}, []string{"code", "auto"}, nil, 5.0),
		mk("deepseek-r1-distill-qwen-7b", "deepseek-r1", 7.6, 0, false, "q4_k_m", 4.8, 0.14, 16384, []string{"reasoning"}, []string{"reasoning", "auto"}, nil, 5.1),
		mk("llama3.1-8b-instruct", "llama3.1", 8.0, 0, false, "q4_k_m", 4.9, 0.13, 16384, []string{"reasoning", "fast"}, []string{"reasoning", "code", "fast", "auto"}, nil, 5.2),
		mk("qwen2.5-vl-7b-instruct", "qwen2.5-vl", 7.6, 0, false, "q4_k_m", 5.0, 0.12, 16384, []string{"vision"}, []string{"vision", "auto"}, nil, 5.3),
		mk("mistral-nemo-12b-instruct", "mistral-nemo", 12.2, 0, false, "q4_k_m", 7.4, 0.17, 16384, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 7.8),
		mk("deepseek-v2-lite-chat", "deepseek-v2-lite", 16.0, 2.4, true, "q4_k_m", 9.0, 0.15, 16384, []string{"reasoning", "code", "fast"}, []string{"reasoning", "code", "fast", "auto"}, nil, 9.5),
		mk("qwen2.5-coder-14b-instruct", "qwen2.5-coder", 14.8, 0, false, "q4_k_m", 9.0, 0.2, 16384, []string{"code"}, []string{"code", "auto"}, nil, 9.5),
		mk("mistral-small-24b-instruct", "mistral-small", 24.0, 0, false, "q4_k_m", 14.2, 0.25, 16384, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 15.0),
		mk("qwen2.5-32b-instruct", "qwen2.5", 32.5, 0, false, "q4_k_m", 19.0, 0.32, 16384, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 20.0),
		mk("mixtral-8x7b-instruct", "mixtral", 46.7, 12.9, true, "q4_k_m", 26.0, 0.4, 16384, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 27.3),
		mk("llama3.3-70b-instruct", "llama3.3", 70.6, 0, false, "q4_k_m", 40.0, 0.32, 8192, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 42.0),
		mk("deepseek-r1-distill-llama-70b", "deepseek-r1", 70.6, 0, false, "q4_k_m", 40.0, 0.32, 8192, []string{"reasoning"}, []string{"reasoning", "auto"}, nil, 42.0),
		mk("qwen2.5-72b-instruct", "qwen2.5", 72.7, 0, false, "q4_k_m", 42.0, 0.35, 8192, []string{"reasoning", "code"}, []string{"reasoning", "code", "auto"}, nil, 44.1),
	}
}

// Engine computes runnable catalogs for a live fleet.
type Engine struct {
	Registry []Model
	Policy   *policy.Policy
}

// NewEngine creates a catalog engine with the built-in registry.
func NewEngine(p *policy.Policy) *Engine {
	if p == nil {
		p = policy.DefaultPolicy()
	}
	return &Engine{Registry: BuiltinModels(), Policy: p}
}

// Find returns a model from the registry.
func (e *Engine) Find(id string) (Model, bool) {
	for _, m := range e.Registry {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

// NodeSummary is a compact node view in catalog snapshots.
type NodeSummary struct {
	ID                 string   `json:"id"`
	State              string   `json:"state"`
	Role               string   `json:"role"`
	Tags               []string `json:"tags"`
	UsableMemoryGB     float64  `json:"usable_memory_gb"`
	MemoryBandwidthGBs float64  `json:"memory_bandwidth_gbs"`
	DiskFreeGB         float64  `json:"disk_free_gb"`
	Runtimes           []string `json:"runtimes"`
	LoadedModels       []string `json:"loaded_models"`
}

// RunnableModel is the detailed per-model fit report.
type RunnableModel struct {
	ID                string                  `json:"id"`
	Family            string                  `json:"family"`
	ParamsB           float64                 `json:"params_b"`
	ActiveParamsB     float64                 `json:"active_params_b"`
	MoE               bool                    `json:"moe"`
	Quantization      string                  `json:"quantization"`
	ContextLength     int                     `json:"context_length"`
	MaxContext        int                     `json:"max_context"`
	Roles             []string                `json:"roles"`
	Capabilities      []string                `json:"capabilities"`
	Runnable          bool                    `json:"runnable"`
	Placement         string                  `json:"placement"`
	EligibleNodes     []string                `json:"eligible_nodes"`
	Runtime           string                  `json:"runtime,omitempty"`
	RequiredMemoryGB  float64                 `json:"required_memory_gb"`
	EstimatedTokS     float64                 `json:"estimated_tok_s"`
	DiskRequirementGB float64                 `json:"disk_requirement_gb"`
	Downloaded        bool                    `json:"downloaded"`
	Loaded            bool                    `json:"loaded"`
	Replicas          int                     `json:"replicas"`
	ReplicaGroups     []planner.ReplicaGroup  `json:"replica_groups,omitempty"`
	LayerSplits       []planner.PipelineStage `json:"layer_splits,omitempty"`
	ManualOverride    bool                    `json:"manual_override,omitempty"`
	Reasons           []string                `json:"reasons,omitempty"`
	Remediation       []string                `json:"remediation,omitempty"`
}

// CatalogSnapshot is the full catalog response.
type CatalogSnapshot struct {
	SchemaVersion int             `json:"schema_version"`
	GeneratedAt   time.Time       `json:"generated_at"`
	Counts        CatalogCounts   `json:"counts"`
	Fleet         []NodeSummary   `json:"fleet"`
	Models        []RunnableModel `json:"models"`
	Runnable      []RunnableModel `json:"runnable"`
}

// CatalogCounts summarizes runnable/unrunnable models.
type CatalogCounts struct {
	Total      int `json:"total"`
	Runnable   int `json:"runnable"`
	Unrunnable int `json:"unrunnable"`
	Nodes      int `json:"nodes"`
	Approved   int `json:"approved"`
}

// CapabilityStatus is a resolved logical capability.
type CapabilityStatus struct {
	Capability  string   `json:"capability"`
	Available   bool     `json:"available"`
	Models      []string `json:"models"`
	Nodes       []string `json:"nodes"`
	RequireTags []string `json:"require_tags"`
	PreferRoles []string `json:"prefer_roles"`
	Remediation []string `json:"remediation,omitempty"`
}

type nodeFit struct {
	nodeID     string
	runtime    string
	tokS       float64
	downloaded bool
	loaded     bool
}

// Snapshot computes the entire catalog for the current fleet.
func (e *Engine) Snapshot(nodes []node.Node) CatalogSnapshot {
	snap := CatalogSnapshot{
		SchemaVersion: 1,
		GeneratedAt:   time.Now().UTC(),
		Fleet:         fleetSummary(nodes),
		Models:        make([]RunnableModel, 0, len(e.Registry)),
		Runnable:      []RunnableModel{},
	}
	approved := 0
	for _, n := range nodes {
		if n.State == node.StateApproved {
			approved++
		}
	}
	known := make(map[string]bool, len(e.Registry))
	for _, m := range e.Registry {
		known[m.ID] = true
		rm := e.fit(m, nodes)
		snap.Models = append(snap.Models, rm)
		if rm.Runnable {
			snap.Runnable = append(snap.Runnable, rm)
		}
	}
	// Dynamic live-model passthrough: automatically surface any model reported
	// as loaded or downloaded by an approved local engine (e.g. Ollama tags
	// like "qwen2.5:32b" or custom GGUF/MLX IDs) even if not in BuiltinModels.
	for _, rm := range e.dynamicLiveModels(nodes, known) {
		snap.Models = append(snap.Models, rm)
		if rm.Runnable {
			snap.Runnable = append(snap.Runnable, rm)
		}
	}
	snap.Counts = CatalogCounts{
		Total: len(snap.Models), Runnable: len(snap.Runnable),
		Unrunnable: len(snap.Models) - len(snap.Runnable),
		Nodes:      len(nodes), Approved: approved,
	}
	return snap
}

func (e *Engine) dynamicLiveModels(nodes []node.Node, known map[string]bool) []RunnableModel {
	type liveEntry struct {
		nodes      []node.Node
		loaded     bool
		downloaded bool
	}
	byID := map[string]*liveEntry{}
	for _, n := range nodes {
		if n.State != node.StateApproved {
			continue
		}
		if e.Policy != nil {
			if nov, ok := e.Policy.NodeOverrideFor(n.ID); ok && nov.Disabled {
				continue
			}
		}
		seenOnNode := map[string]bool{}
		for _, id := range n.LoadedModels {
			id = strings.TrimSpace(id)
			if id == "" || known[id] || seenOnNode[id] {
				continue
			}
			seenOnNode[id] = true
			ent := byID[id]
			if ent == nil {
				ent = &liveEntry{}
				byID[id] = ent
			}
			ent.nodes = append(ent.nodes, n)
			ent.loaded = true
		}
		for _, id := range n.DownloadedModels {
			id = strings.TrimSpace(id)
			if id == "" || known[id] {
				continue
			}
			ent := byID[id]
			if ent == nil {
				ent = &liveEntry{}
				byID[id] = ent
			}
			ent.downloaded = true
			if !seenOnNode[id] {
				seenOnNode[id] = true
				ent.nodes = append(ent.nodes, n)
			}
		}
	}
	if len(byID) == 0 {
		return nil
	}
	ids := make([]string, 0, len(byID))
	for id := range byID {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]RunnableModel, 0, len(ids))
	for _, id := range ids {
		if e.Policy != nil {
			if ov, ok := e.Policy.ModelOverrideFor(id); ok && strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
				continue
			}
		}
		ent := byID[id]
		sort.SliceStable(ent.nodes, func(i, j int) bool {
			if ent.nodes[i].Hardware.MemoryBandwidthGBs != ent.nodes[j].Hardware.MemoryBandwidthGBs {
				return ent.nodes[i].Hardware.MemoryBandwidthGBs > ent.nodes[j].Hardware.MemoryBandwidthGBs
			}
			return ent.nodes[i].ID < ent.nodes[j].ID
		})
		nodeIDs := make([]string, 0, len(ent.nodes))
		groups := make([]planner.ReplicaGroup, 0, len(ent.nodes))
		for _, n := range ent.nodes {
			nodeIDs = append(nodeIDs, n.ID)
			groups = append(groups, planner.ReplicaGroup{
				ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "single",
				Nodes: []string{n.ID}, PrimaryNode: n.ID,
			})
		}
		placement := "single"
		if len(nodeIDs) > 1 {
			placement = "dp"
		}
		rt := ""
		if len(ent.nodes[0].Runtimes) > 0 {
			rt = ent.nodes[0].Runtimes[0]
		}
		caps := inferCapabilitiesFromModelID(id)
		bw := ent.nodes[0].Hardware.MemoryBandwidthGBs
		if bw <= 0 {
			bw = 100
		}
		out = append(out, RunnableModel{
			ID:            id,
			Family:        "live",
			Quantization:  "runtime",
			ContextLength: 8192,
			MaxContext:    8192,
			Roles:         caps,
			Capabilities:  caps,
			Runnable:      true,
			Placement:     placement,
			EligibleNodes: nodeIDs,
			Runtime:       rt,
			EstimatedTokS: round2(math.Min(1500, bw*0.15)),
			Downloaded:    ent.downloaded,
			Loaded:        ent.loaded,
			Replicas:      len(nodeIDs),
			ReplicaGroups: groups,
		})
	}
	return out
}

func inferCapabilitiesFromModelID(id string) []string {
	l := strings.ToLower(id)
	switch {
	case strings.Contains(l, "embed"), strings.Contains(l, "bge"), strings.Contains(l, "nomic"), strings.Contains(l, "minilm"):
		return []string{"embed"}
	case strings.Contains(l, "guard"), strings.Contains(l, "shield"):
		return []string{"guard"}
	case strings.Contains(l, "-vl"), strings.Contains(l, "vision"), strings.Contains(l, "llava"), strings.Contains(l, "pixtral"):
		return []string{"vision", "auto"}
	case strings.Contains(l, "coder"), strings.Contains(l, "codestral"), strings.Contains(l, "starcoder"), strings.Contains(l, "devstral"):
		return []string{"code", "reasoning", "auto"}
	case strings.Contains(l, "0.5b"), strings.Contains(l, "1b"), strings.Contains(l, "1.5b"), strings.Contains(l, "2b"), strings.Contains(l, "3b"), strings.Contains(l, "4b"), strings.Contains(l, "mini"), strings.Contains(l, "nano"), strings.Contains(l, "flash"):
		return []string{"fast", "reasoning", "auto"}
	default:
		return []string{"reasoning", "auto"}
	}
}

// Runnable returns only runnable models.
func (e *Engine) Runnable(nodes []node.Node) []RunnableModel {
	snap := e.Snapshot(nodes)
	return snap.Runnable
}

func fleetSummary(nodes []node.Node) []NodeSummary {
	out := make([]NodeSummary, 0, len(nodes))
	sorted := append([]node.Node(nil), nodes...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].ID < sorted[j].ID })
	for _, n := range sorted {
		tags := append([]string{}, n.Tags...)
		runtimes := append([]string{}, n.Runtimes...)
		loaded := append([]string{}, n.LoadedModels...)
		out = append(out, NodeSummary{
			ID: n.ID, State: string(n.State), Role: n.Role, Tags: tags,
			UsableMemoryGB:     round2(n.UsableMemoryGB()),
			MemoryBandwidthGBs: n.Hardware.MemoryBandwidthGBs,
			DiskFreeGB:         n.Hardware.DiskFreeGB, Runtimes: runtimes, LoadedModels: loaded,
		})
	}
	return out
}

func (e *Engine) requiredMemory(m Model) float64 {
	kv := m.KVPer1KGB * float64(m.DefaultContext) / 1000.0
	return round2(m.WeightsGB + kv + RuntimeOverheadGB)
}

func (e *Engine) fit(m Model, nodes []node.Node) RunnableModel {
	required := e.requiredMemory(m)
	rm := RunnableModel{
		ID: m.ID, Family: m.Family, ParamsB: m.ParamsB, ActiveParamsB: m.ActiveParamsB,
		MoE: m.MoE, Quantization: m.Quantization, ContextLength: m.DefaultContext,
		MaxContext: m.MaxContext, Roles: append([]string{}, m.Roles...),
		Capabilities:     append([]string{}, m.Capabilities...),
		RequiredMemoryGB: required, DiskRequirementGB: m.DiskGB,
		Placement: "none", EligibleNodes: []string{},
	}
	if e.Policy != nil {
		if ov, ok := e.Policy.ModelOverrideFor(m.ID); ok && strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
			rm.ManualOverride = true
			rm.Reasons = []string{"disabled_by_manual_override"}
			return rm
		}
	}
	reasons := map[string]bool{}
	var fits []nodeFit
	approved := make([]node.Node, 0, len(nodes))
	for _, n := range nodes {
		if n.State != node.StateApproved {
			continue
		}
		if e.Policy != nil {
			if nov, ok := e.Policy.NodeOverrideFor(n.ID); ok {
				if nov.Disabled {
					continue
				}
				if nov.MaxMemoryGB > 0 && nov.MaxMemoryGB < n.UsableMemoryGB() {
					if n.Hardware.UnifiedMemory {
						n.Hardware.RAMFreeGB = nov.MaxMemoryGB
						n.Hardware.VRAMFreeGB = nov.MaxMemoryGB
					} else if n.Hardware.VRAMFreeGB > 0 {
						n.Hardware.VRAMFreeGB = nov.MaxMemoryGB
					} else {
						n.Hardware.RAMFreeGB = nov.MaxMemoryGB
					}
				}
			}
		}
		approved = append(approved, n)
		rt, ok := selectRuntime(m, n)
		if !ok {
			reasons["no_supported_runtime"] = true
			continue
		}
		if e.Policy != nil {
			if ov, has := e.Policy.ModelOverrideFor(m.ID); has && ov.Runtime != "" && n.HasRuntime(ov.Runtime) {
				rt = ov.Runtime
			} else if nov, has := e.Policy.NodeOverrideFor(n.ID); has && nov.PreferredRuntime != "" && n.HasRuntime(nov.PreferredRuntime) {
				rt = nov.PreferredRuntime
			}
		}
		usable := n.UsableMemoryGB()
		if required > usable {
			reasons["insufficient_memory"] = true
			continue
		}
		downloaded := n.HasModelDownloaded(m.ID)
		if !downloaded && !diskDownloadAllowed(n, m) {
			reasons["insufficient_disk_or_auto_download_disabled"] = true
			continue
		}
		loaded := n.IsModelLoaded(m.ID)
		tokS := estimateTokS(m, n)
		fits = append(fits, nodeFit{nodeID: n.ID, runtime: rt, tokS: tokS, downloaded: downloaded, loaded: loaded})
	}
	if len(fits) > 0 {
		sort.SliceStable(fits, func(i, j int) bool {
			if fits[i].tokS != fits[j].tokS {
				return fits[i].tokS > fits[j].tokS
			}
			return fits[i].nodeID < fits[j].nodeID
		})
		rm.Runnable = true
		rm.Runtime = fits[0].runtime
		rm.EstimatedTokS = fits[0].tokS
		used := map[string]bool{}
		rm.EligibleNodes = make([]string, 0, len(fits))
		groups := make([]planner.ReplicaGroup, 0, len(fits))
		for _, f := range fits {
			used[f.nodeID] = true
			rm.EligibleNodes = append(rm.EligibleNodes, f.nodeID)
			rm.Downloaded = rm.Downloaded || f.downloaded
			rm.Loaded = rm.Loaded || f.loaded
			groups = append(groups, planner.ReplicaGroup{
				ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "single",
				Nodes: []string{f.nodeID}, PrimaryNode: f.nodeID,
				MemoryPerNodeGB: map[string]float64{f.nodeID: required},
			})
		}
		// Check whether remaining approved nodes form additional fast-link TP islands
		// (hybrid DP + TP layout, e.g., 1× 512GB single + 1× [2× 256GB TP=2]).
		remaining := make([]node.Node, 0, len(approved))
		for _, n := range approved {
			if !used[n.ID] {
				remaining = append(remaining, n)
			}
		}
		tpCount := 0
		for len(remaining) >= 2 {
			agg, islandIDs, _, _, strat, ok := aggregateDistributed(m, remaining, required, false)
			if !ok || strat != "tp" || agg < required || len(islandIDs) < 2 {
				break
			}
			tpCount++
			perShard := round2(required / float64(len(islandIDs)))
			per := map[string]float64{}
			for _, id := range islandIDs {
				used[id] = true
				per[id] = perShard
				rm.EligibleNodes = append(rm.EligibleNodes, id)
			}
			groups = append(groups, planner.ReplicaGroup{
				ID: fmt.Sprintf("replica-%d", len(groups)+1), Strategy: "tp",
				Nodes: islandIDs, PrimaryNode: islandIDs[0], TPShards: len(islandIDs),
				MemoryPerNodeGB: per,
			})
			nextRem := remaining[:0]
			for _, n := range remaining {
				if !used[n.ID] {
					nextRem = append(nextRem, n)
				}
			}
			remaining = nextRem
		}
		rm.ReplicaGroups = groups
		rm.Replicas = len(groups)
		switch {
		case tpCount > 0:
			rm.Placement = "hybrid_dp_tp"
		case len(fits) == 1:
			rm.Placement = "single"
		default:
			rm.Placement = "dp"
		}
		return rm
	}

	// No single node fits: attempt distributed placement (TP, MoE EP, or wired dense PP).
	allowPP := true
	if e.Policy != nil {
		allowPP = e.Policy.EffectiveAutomation().AllowPipelineParallel
	}
	agg, aggNodes, bw, distributedRuntime, strat, ok := aggregateDistributed(m, approved, required, allowPP)
	if ok && agg >= required && len(aggNodes) > 0 {
		rm.Placement = strat
		rm.Runnable = true
		rm.Runtime = distributedRuntime
		rm.EligibleNodes = aggNodes
		rm.Replicas = 1
		rm.EstimatedTokS = estimateDistributedTokS(m, bw)
		if strat == "pp" {
			// Build proportional layer split metadata via planner and require
			// planner agreement before advertising PP as runnable.
			pnodes := make([]planner.Node, 0, len(aggNodes))
			byID := map[string]node.Node{}
			for _, n := range approved {
				byID[n.ID] = n
			}
			for _, id := range aggNodes {
				n := byID[id]
				links := make([]planner.Link, 0, len(n.Links))
				for _, l := range n.Links {
					links = append(links, planner.Link{PeerID: l.PeerID, Kind: l.Kind, ThroughputGbps: l.ThroughputGbps, RTTMs: l.RTTMs})
				}
				pnodes = append(pnodes, planner.Node{ID: n.ID, Role: n.Role, MemoryGB: n.UsableMemoryGB(), BandwidthGBs: n.Hardware.MemoryBandwidthGBs, Links: links})
			}
			p := planner.Plan(planner.Model{ID: m.ID, RequiredMemoryGB: required}, pnodes)
			if p.Strategy != "pp" || len(p.LayerSplits) < 2 {
				rm.Placement = "none"
				rm.Runnable = false
				rm.EligibleNodes = nil
				rm.Replicas = 0
				rm.Reasons = []string{"pipeline_parallel_validation_failed"}
				return rm
			}
			rm.LayerSplits = p.LayerSplits
			rm.ReplicaGroups = p.ReplicaGroups
		}
		for _, n := range approved {
			for _, id := range aggNodes {
				if n.ID == id {
					rm.Downloaded = rm.Downloaded || n.HasModelDownloaded(m.ID)
					rm.Loaded = rm.Loaded || n.IsModelLoaded(m.ID)
				}
			}
		}
		return rm
	}
	if len(approved) == 0 {
		reasons["no_approved_nodes"] = true
	}
	for r := range reasons {
		rm.Reasons = append(rm.Reasons, r)
	}
	sort.Strings(rm.Reasons)
	rm.Remediation = []string{
		"mesh status --json",
		"mesh catalog --runnable --json",
		"mesh approve <node> --tags local,approved --json",
		"mesh doctor --json",
	}
	return rm
}

func selectRuntime(m Model, n node.Node) (string, bool) {
	for _, rt := range m.Runtimes {
		if n.HasRuntime(rt) {
			return rt, true
		}
	}
	return "", false
}

func diskDownloadAllowed(n node.Node, m Model) bool {
	h := n.Hardware
	if !h.AutoDownload {
		return false
	}
	if h.DiskFreeGB < m.DiskGB+2.0 {
		return false
	}
	if h.MaxDiskGB > 0 && m.DiskGB > h.MaxDiskGB {
		return false
	}
	if h.DiskBudgetGB > 0 && m.DiskGB > h.DiskBudgetGB {
		return false
	}
	return true
}

func estimateTokS(m Model, n node.Node) float64 {
	activeWeight := m.WeightsGB
	if m.MoE && m.ParamsB > 0 && m.ActiveParamsB > 0 {
		activeWeight = m.WeightsGB * (m.ActiveParamsB / m.ParamsB)
	}
	if activeWeight < 0.1 {
		activeWeight = 0.1
	}
	bw := n.Hardware.MemoryBandwidthGBs
	if bw <= 0 {
		bw = 50
	}
	eff := 0.55
	switch {
	case n.HasRuntime("omlx"), n.HasRuntime("mlx-lm"), n.HasRuntime("vllm-mlx"):
		eff = 0.62
	case n.HasRuntime("vllm"), n.HasRuntime("sglang"):
		eff = 0.6
	}
	tokS := bw * eff / activeWeight
	if tokS > 3000 {
		tokS = 3000
	}
	return round2(tokS)
}

func estimateDistributedTokS(m Model, bandwidth float64) float64 {
	activeWeight := m.WeightsGB
	if m.MoE && m.ParamsB > 0 && m.ActiveParamsB > 0 {
		activeWeight = m.WeightsGB * (m.ActiveParamsB / m.ParamsB)
	}
	if activeWeight < 0.1 {
		activeWeight = 0.1
	}
	if bandwidth <= 0 {
		bandwidth = 50
	}
	return round2(math.Min(3000, bandwidth*0.45/activeWeight))
}

var distributedRuntimes = map[string]bool{
	"exo": true, "vllm": true, "sglang": true, "llama-server": true, "mlx-lm": true, "vllm-mlx": true, "mock": true,
}

// aggregateDistributed finds a local fast-interconnect TP island, a sparse-MoE
// EP island, or (when allowPP is true) a wired heterogeneous PP group whose
// aggregate memory can hold the model. Every selected node must support the
// same distributed runtime and satisfy per-node disk/auto-download guardrails.
func aggregateDistributed(m Model, approved []node.Node, required float64, allowPP bool) (float64, []string, float64, string, string, bool) {
	if len(approved) < 2 {
		return 0, nil, 0, "", "", false
	}
	runtimes := make([]string, 0, len(m.Runtimes))
	seenRT := map[string]bool{}
	if m.MoE {
		for _, rt := range m.Runtimes {
			if rt == "exo" && distributedRuntimes[rt] && !seenRT[rt] {
				runtimes = append(runtimes, rt)
				seenRT[rt] = true
			}
		}
	}
	for _, rt := range m.Runtimes {
		if distributedRuntimes[rt] && !seenRT[rt] {
			runtimes = append(runtimes, rt)
			seenRT[rt] = true
		}
	}
	for _, runtimeName := range runtimes {
		if tot, ids, bw, strat, ok := aggregateDistributedForRuntime(m, approved, required, allowPP, runtimeName); ok {
			return tot, ids, bw, runtimeName, strat, true
		}
	}
	return 0, nil, 0, "", "", false
}

func aggregateDistributedForRuntime(m Model, approved []node.Node, required float64, allowPP bool, runtimeName string) (float64, []string, float64, string, bool) {
	candidates := make([]node.Node, 0, len(approved))
	for _, n := range approved {
		if !n.HasRuntime(runtimeName) {
			continue
		}
		if !n.HasModelDownloaded(m.ID) && !diskDownloadAllowed(n, m) {
			continue
		}
		if !m.MoE && (strings.Contains(strings.ToLower(n.Role), "laptop") || strings.Contains(strings.ToLower(n.Role), "transient") || n.Hardware.OnBattery) {
			continue
		}
		candidates = append(candidates, n)
	}
	if len(candidates) < 2 {
		return 0, nil, 0, "", false
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].UsableMemoryGB() != candidates[j].UsableMemoryGB() {
			return candidates[i].UsableMemoryGB() > candidates[j].UsableMemoryGB()
		}
		return candidates[i].ID < candidates[j].ID
	})
	if m.MoE {
		epNodes := candidates
		hasMeasuredLinks := false
		for _, n := range candidates {
			if len(n.Links) > 0 {
				hasMeasuredLinks = true
				break
			}
		}
		if hasMeasuredLinks {
			epNodes = wiredComponentNodes(candidates)
			if len(epNodes) < 2 {
				return 0, nil, 0, "", false
			}
		}
		var total float64
		var ids []string
		maxBW := 0.0
		for _, n := range epNodes {
			total += n.UsableMemoryGB()
			ids = append(ids, n.ID)
			if n.Hardware.MemoryBandwidthGBs > maxBW {
				maxBW = n.Hardware.MemoryBandwidthGBs
			}
		}
		return round2(total), ids, maxBW, "ep", true
	}
	// 1. Try symmetric TP island on fast interconnects (every shard fits required/k).
	island := []node.Node{candidates[0]}
	total := candidates[0].UsableMemoryGB()
	maxBW := candidates[0].Hardware.MemoryBandwidthGBs
	for _, cand := range candidates[1:] {
		if !hasFastLink(island, cand) {
			continue
		}
		island = append(island, cand)
		total += cand.UsableMemoryGB()
		if cand.Hardware.MemoryBandwidthGBs > maxBW {
			maxBW = cand.Hardware.MemoryBandwidthGBs
		}
	}
	if len(island) >= 2 && total+1e-9 >= required {
		for shards := 2; shards <= len(island); shards++ {
			sub := island[:shards]
			perShard := required / float64(shards)
			allFit := true
			subTotal := 0.0
			for _, n := range sub {
				if n.UsableMemoryGB()+1e-9 < perShard {
					allFit = false
					break
				}
				subTotal += n.UsableMemoryGB()
			}
			if allFit && subTotal+1e-9 >= required {
				ids := make([]string, 0, shards)
				for _, n := range sub {
					ids = append(ids, n.ID)
				}
				return round2(subTotal), ids, maxBW, "tp", true
			}
		}
	}
	// 2. Asymmetric Pipeline Parallelism fallback for large dense models over wired links.
	if allowPP {
		wired := wiredComponentNodes(candidates)
		if len(wired) >= 2 {
			wTotal := 0.0
			wBW := 0.0
			ids := make([]string, 0, len(wired))
			for _, n := range wired {
				wTotal += n.UsableMemoryGB()
				if n.Hardware.MemoryBandwidthGBs > wBW {
					wBW = n.Hardware.MemoryBandwidthGBs
				}
				ids = append(ids, n.ID)
			}
			if wTotal+1e-9 >= required {
				return round2(wTotal), ids, wBW, "pp", true
			}
		}
	}
	return 0, nil, 0, "", false
}

func isWiredNodeLink(l node.Link) bool {
	if l.RTTMs > 15 {
		return false
	}
	if l.IsFastInterconnect() {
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

func wiredComponentNodes(candidates []node.Node) []node.Node {
	adj := map[string]map[string]bool{}
	byID := map[string]node.Node{}
	rank := map[string]int{}
	for i, n := range candidates {
		adj[n.ID] = map[string]bool{}
		byID[n.ID] = n
		rank[n.ID] = i
	}
	for _, n := range candidates {
		for _, l := range n.Links {
			if isWiredNodeLink(l) {
				if _, ok := adj[l.PeerID]; ok {
					adj[n.ID][l.PeerID] = true
					adj[l.PeerID][n.ID] = true
				}
			}
		}
	}
	visited := map[string]bool{}
	var best []node.Node
	for _, n := range candidates {
		if visited[n.ID] {
			continue
		}
		queue := []string{n.ID}
		visited[n.ID] = true
		var comp []node.Node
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
		if len(comp) > len(best) {
			best = comp
		}
	}
	return best
}

func hasFastLink(island []node.Node, cand node.Node) bool {
	for _, n := range island {
		linked := false
		for _, l := range n.Links {
			if l.PeerID == cand.ID && l.IsFastInterconnect() {
				linked = true
				break
			}
		}
		for _, l := range cand.Links {
			if l.PeerID == n.ID && l.IsFastInterconnect() {
				linked = true
				break
			}
		}
		if !linked {
			return false
		}
	}
	return true
}

// CapabilityNames returns the resolved capability list: built-ins plus
// policy-defined custom capabilities.
func (e *Engine) CapabilityNames() []string {
	seen := map[string]bool{}
	var names []string
	for _, n := range []string{"auto", "reasoning", "code", "fast", "vision", "embed", "guard"} {
		seen[n] = true
		names = append(names, n)
	}
	if e.Policy != nil {
		for n := range e.Policy.Capabilities {
			if !seen[n] {
				seen[n] = true
				names = append(names, n)
			}
		}
	}
	sort.Strings(names)
	return names
}

// modelSupportsCapability reports whether a model satisfies a capability.
func modelSupportsCapability(m Model, capability string) bool {
	if capability == "auto" {
		return true
	}
	for _, c := range m.Capabilities {
		if c == capability {
			return true
		}
	}
	for _, r := range m.Roles {
		if r == capability {
			return true
		}
	}
	return false
}

// ResolveCapabilities computes capability availability for the live fleet,
// applying policy require_tags fail-closed.
func (e *Engine) ResolveCapabilities(nodes []node.Node) []CapabilityStatus {
	out := make([]CapabilityStatus, 0)
	for _, capName := range e.CapabilityNames() {
		requireTags := []string{"approved", "local"}
		preferRoles := []string(nil)
		if e.Policy != nil {
			requireTags = e.Policy.RequireTags(capName)
			preferRoles = e.Policy.PreferRoles(capName)
		}
		// Override default policy-only builtin guard requirements if undefined in policy.
		if e.Policy != nil {
			if _, defined := e.Policy.Capabilities[capName]; !defined && capName != "auto" && capName != "reasoning" && capName != "code" && capName != "fast" && capName != "vision" && capName != "embed" {
				requireTags = []string{"approved", "local"}
			}
		}
		tagged := make([]node.Node, 0, len(nodes))
		for _, n := range nodes {
			if n.State != node.StateApproved {
				continue
			}
			if !n.HasTags(requireTags) {
				continue
			}
			tagged = append(tagged, n)
		}
		cs := CapabilityStatus{
			Capability: capName, RequireTags: requireTags,
			PreferRoles: append([]string{}, preferRoles...),
			Models:      []string{}, Nodes: []string{},
		}
		modelIDs := map[string]bool{}
		nodeIDs := map[string]bool{}
		for _, m := range e.Registry {
			if !modelSupportsCapability(m, capName) {
				continue
			}
			rm := e.fit(m, tagged)
			if !rm.Runnable {
				continue
			}
			cs.Models = append(cs.Models, m.ID)
			modelIDs[m.ID] = true
			for _, nid := range rm.EligibleNodes {
				if !nodeIDs[nid] {
					nodeIDs[nid] = true
					cs.Nodes = append(cs.Nodes, nid)
				}
			}
		}
		cs.Available = len(cs.Models) > 0
		// Sort models by preferred role coverage then ID for deterministic output.
		sort.SliceStable(cs.Models, func(i, j int) bool {
			mi, _ := e.Find(cs.Models[i])
			mj, _ := e.Find(cs.Models[j])
			pi := e.roleScore(mi, tagged, preferRoles)
			pj := e.roleScore(mj, tagged, preferRoles)
			if pi != pj {
				return pi > pj
			}
			return cs.Models[i] < cs.Models[j]
		})
		sort.Strings(cs.Nodes)
		if !cs.Available {
			cs.Remediation = []string{
				fmt.Sprintf("mesh approve <node> --tags %s --json", strings.Join(requireTags, ",")),
				"mesh catalog --runnable --json",
				"mesh doctor --json",
			}
			if len(tagged) == 0 {
				cs.Remediation = append(cs.Remediation, "mesh status --json")
			}
		}
		out = append(out, cs)
	}
	return out
}

func (e *Engine) roleScore(m Model, nodes []node.Node, preferRoles []string) int {
	if len(preferRoles) == 0 {
		return 0
	}
	best := 0
	for idx, role := range preferRoles {
		score := len(preferRoles) - idx
		for _, n := range nodes {
			if n.Role == role && n.State == node.StateApproved {
				if score > best {
					best = score
				}
			}
		}
	}
	return best
}

// FilterRunnableByCapability returns runnable models satisfying capability and
// the nodes that can serve them under policy tags.
func (e *Engine) FilterRunnableByCapability(nodes []node.Node, capability string) ([]RunnableModel, []node.Node) {
	if capability == "" {
		capability = "auto"
	}
	requireTags := []string{"approved", "local"}
	if e.Policy != nil {
		requireTags = e.Policy.RequireTags(capability)
	}
	tagged := make([]node.Node, 0, len(nodes))
	for _, n := range nodes {
		if n.State == node.StateApproved && n.HasTags(requireTags) {
			tagged = append(tagged, n)
		}
	}
	var out []RunnableModel
	for _, m := range e.Registry {
		if !modelSupportsCapability(m, capability) {
			continue
		}
		rm := e.fit(m, tagged)
		if rm.Runnable {
			out = append(out, rm)
		}
	}
	prefer := []string(nil)
	if e.Policy != nil {
		prefer = e.Policy.PreferRoles(capability)
	}
	sort.SliceStable(out, func(i, j int) bool {
		mi, _ := e.Find(out[i].ID)
		mj, _ := e.Find(out[j].ID)
		pi := e.roleScore(mi, tagged, prefer)
		pj := e.roleScore(mj, tagged, prefer)
		if pi != pj {
			return pi > pj
		}
		return out[i].ID < out[j].ID
	})
	return out, tagged
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
