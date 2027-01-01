package runtime

import (
	"context"
	"crypto/tls"
	"fmt"
	"net"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

// ShardReconcileReport summarizes one leader-driven shard reconciliation pass.
type ShardReconcileReport struct {
	Skipped    bool     `json:"skipped,omitempty"`
	Reason     string   `json:"reason,omitempty"`
	Reconciled []string `json:"reconciled,omitempty"`
	Degraded   []string `json:"degraded,omitempty"`
	Stopped    []string `json:"stopped,omitempty"`
	Errors     []string `json:"errors,omitempty"`
}

type activeShard struct {
	NodeID   string
	Endpoint string
	ModelID  string
	Runtime  string
}

// ClusterShardReconciler periodically recomputes cluster-wide shard placement
// on the active leader, launches peer shard workers, cleans up orphaned
// workers after topology changes, and degrades gracefully when peers reject or
// fail a shard launch. Every peer retains its own local veto via
// /cluster/shard-worker.
type ClusterShardReconciler struct {
	NodeID          string
	Policy          *policy.Policy
	ClusterKey      string
	LocalSupervisor *Supervisor
	PeerEndpoints   map[string]string
	// TLSClientConfig, when set, is used for outbound authenticated peer
	// /cluster/shard-worker calls (cluster mTLS).
	TLSClientConfig *tls.Config

	mu     sync.Mutex
	active map[string][]activeShard
}

// SetPeerEndpoints updates the authenticated peer control-plane URLs used by
// the reconciler.
func (r *ClusterShardReconciler) SetPeerEndpoints(peers map[string]string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.PeerEndpoints = make(map[string]string, len(peers))
	for k, v := range peers {
		if k != "" && v != "" {
			r.PeerEndpoints[k] = v
		}
	}
}

func shardedStrategy(strategy string) bool {
	switch strategy {
	case "pp", "tp", "hybrid_dp_tp", "ep":
		return true
	}
	return false
}

// ReconcileClusterShards performs one leader-only reconciliation pass. Non-
// leaders and policies without automation.auto_reconfigure_shards are skipped
// without error so every node can safely run the loop.
func (r *ClusterShardReconciler) ReconcileClusterShards(ctx context.Context, isLeader bool, nodes []planner.Node, models []planner.Model) (ShardReconcileReport, error) {
	report := ShardReconcileReport{}
	if !isLeader {
		report.Skipped = true
		report.Reason = "not_cluster_leader"
		return report, nil
	}
	if r.Policy == nil || !r.Policy.EffectiveAutomation().AutoReconfigureShards {
		report.Skipped = true
		report.Reason = "auto_reconfigure_shards_disabled"
		return report, nil
	}
	if r.NodeID == "" {
		report.Skipped = true
		report.Reason = "missing_node_id"
		return report, nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	peers := make(map[string]string, len(r.PeerEndpoints))
	for k, v := range r.PeerEndpoints {
		peers[k] = v
	}
	coord := NewShardCoordinator(r.ClusterKey, peers)
	coord.Policy = r.Policy
	if r.TLSClientConfig != nil {
		coord.TLSClientConfig = r.TLSClientConfig.Clone()
	}

	byID := make(map[string]planner.Node, len(nodes))
	for _, n := range nodes {
		byID[n.ID] = n
	}
	modelByID := make(map[string]planner.Model, len(models))
	for _, m := range models {
		modelByID[m.ID] = m
	}

	planRes := planner.PlanFleetWithPolicy(models, nodes, r.Policy)
	desired := map[string][]activeShard{}
	for _, pl := range planRes.Placements {
		if !shardedStrategy(pl.Strategy) || len(pl.Nodes) < 2 {
			continue
		}
		launch, err := coord.BuildPlan(pl, pl.ModelID, pl.Runtime)
		if err == nil {
			var executed ShardLaunchPlan
			executed, err = coord.ExecuteShardPlan(ctx, launch, r.LocalSupervisor)
			if err == nil {
				report.Reconciled = append(report.Reconciled, pl.ModelID)
				for _, pw := range executed.PeerWorkers {
					if !pw.Started {
						continue
					}
					rt := pw.Request.Runtime
					desired[pl.ModelID] = append(desired[pl.ModelID], activeShard{
						NodeID: pw.NodeID, Endpoint: pw.PeerEndpoint,
						ModelID: pw.Request.ModelID, Runtime: rt,
					})
				}
				continue
			}
		}
		// Peer veto, unhealthy participant, or launch failure: fail closed for
		// the sharded placement and degrade onto locally survivable capacity.
		report.Errors = append(report.Errors, fmt.Sprintf("model %s: %v", pl.ModelID, err))
		if fallback := r.gracefulDegrade(ctx, pl.ModelID, byID, modelByID); fallback != "" {
			report.Degraded = append(report.Degraded, pl.ModelID+"->"+fallback)
		}
	}

	// Stop orphaned peer workers for models/nodes no longer in the desired plan.
	modelIDs := make([]string, 0, len(r.active))
	for id := range r.active {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)
	for _, modelID := range modelIDs {
		wanted := map[string]bool{}
		for _, s := range desired[modelID] {
			wanted[s.NodeID+"|"+s.Endpoint+"|"+s.Runtime] = true
		}
		for _, old := range r.active[modelID] {
			if wanted[old.NodeID+"|"+old.Endpoint+"|"+old.Runtime] {
				continue
			}
			if old.Endpoint == "" {
				continue
			}
			if err := coord.StopPeerWorker(ctx, old.Endpoint, old.ModelID, old.Runtime); err != nil {
				report.Errors = append(report.Errors, fmt.Sprintf("stop orphan worker %s on %s: %v", old.ModelID, old.NodeID, err))
				continue
			}
			report.Stopped = append(report.Stopped, old.ModelID)
		}
	}
	r.active = desired
	sort.Strings(report.Errors)
	return report, nil
}

// gracefulDegrade selects a strictly smaller locally runnable model that fits
// surviving local memory while respecting operator overrides/vetoes, then
// launches it through the local supervisor. If no smaller model fits it asks
// ElasticDegradeForPolicy whether the failed target itself can survive on
// local-only capacity. It returns the launched fallback model ID, or "" when
// no fallback was launched or launch failed (fail closed, never report a
// fallback that did not actually start).
func (r *ClusterShardReconciler) gracefulDegrade(ctx context.Context, modelID string, byID map[string]planner.Node, models map[string]planner.Model) string {
	target, ok := models[modelID]
	if !ok {
		return ""
	}
	local, ok := byID[r.NodeID]
	if !ok {
		return ""
	}
	// Local veto / override awareness: a disabled local node cannot host a
	// fallback, and max_memory_gb tightens the surviving memory envelope.
	fitMemory := local.MemoryGB
	var nodeOv policy.NodeOverride
	if r.Policy != nil && r.Policy.Overrides != nil {
		if ov, exists := r.Policy.Overrides.Nodes[r.NodeID]; exists {
			nodeOv = ov
			if ov.Disabled {
				return ""
			}
			if ov.MaxMemoryGB > 0 && ov.MaxMemoryGB < fitMemory {
				fitMemory = ov.MaxMemoryGB
			}
		}
	}
	local.Role = effectiveNodeRole(local.Role, nodeOv)
	if local.Transient && !(r.Policy != nil && r.Policy.EffectiveSafety().AllowBatteryNodesForSharding) &&
		!(nodeOv.AllowSharding != nil && *nodeOv.AllowSharding) {
		return ""
	}
	if fitMemory <= 0 {
		return ""
	}
	bestID := ""
	bestMem := 0.0
	for _, m := range models {
		if m.ID == target.ID || m.RequiredMemoryGB <= 0 {
			continue
		}
		// Strictly smaller than the failed placement target.
		if m.RequiredMemoryGB >= target.RequiredMemoryGB {
			continue
		}
		if m.RequiredMemoryGB > fitMemory+1e-9 {
			continue
		}
		if r.Policy != nil {
			if ov, exists := r.Policy.ModelOverrideFor(m.ID); exists && strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
				continue
			}
		}
		if bestID == "" || m.RequiredMemoryGB > bestMem {
			bestID, bestMem = m.ID, m.RequiredMemoryGB
		}
	}
	if bestID == "" {
		// No strictly smaller model fits. Ask policy-aware elastic planning
		// whether the original target can still survive as a local-only
		// placement; only launch when the plan actually selects this node.
		if target.RequiredMemoryGB > fitMemory+1e-9 {
			return ""
		}
		dp := ElasticDegradeForPolicy(target, []planner.Node{local}, nil, r.Policy)
		if dp.Strategy == "" || dp.Strategy == "none" {
			return ""
		}
		selected := false
		for _, nid := range dp.Nodes {
			if nid == r.NodeID {
				selected = true
				break
			}
		}
		if !selected && dp.PrimaryNode != r.NodeID {
			return ""
		}
		bestID, bestMem = target.ID, target.RequiredMemoryGB
	}
	return r.launchLocalFallback(ctx, bestID, local, bestMem)
}

// launchLocalFallback performs a real bounded local launch for a degraded
// model. It resolves a compatible runtime against local.Runtimes, resolves the
// persisted/catalog local model artifact path, allocates an ephemeral free
// loopback port, and propagates EnsureModel failures as "no fallback".
func (r *ClusterShardReconciler) launchLocalFallback(ctx context.Context, modelID string, local planner.Node, memGB float64) string {
	if r.LocalSupervisor == nil {
		return ""
	}
	rt := ""
	if chosen, ok := planRuntimeForModel(modelID, local, r.Policy); ok {
		rt = chosen
	}
	if !runtimeCompatible(rt, local.Runtimes) {
		rt = ""
		for _, candidate := range local.Runtimes {
			cr := strings.ToLower(strings.TrimSpace(candidate))
			if isManagedRuntime(cr) {
				if chosen, ok := planRuntimeForModel(modelID, local, r.Policy); ok && chosen != cr && modelOverrideRuntime(r.Policy, modelID) != "" {
					continue
				}
				rt = cr
				break
			}
		}
	}
	if rt == "" || !runtimeCompatible(rt, local.Runtimes) {
		return ""
	}
	modelPath := ""
	if art, err := catalog.ResolveArtifactPath(modelID, rt, catalog.DefaultModelsDir()); err == nil && art.Resolved && art.LocalPath != "" {
		modelPath = art.LocalPath
	} else if runtimeRequiresModelPath(rt) {
		return ""
	}
	port, err := allocateFreeLoopbackPort()
	if err != nil {
		return ""
	}
	launchCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	_, _, err = r.LocalSupervisor.EnsureModel(launchCtx, LaunchSpec{
		ModelID: modelID, ModelPath: modelPath, Runtime: rt, Strategy: "single",
		Host: "127.0.0.1", Port: port,
		EstimatedMemoryGB: memGB, EstimatedVRAMGB: memGB, EstimatedRAMGB: memGB,
	})
	if err != nil {
		return ""
	}
	return modelID
}

func allocateFreeLoopbackPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	addr, ok := ln.Addr().(*net.TCPAddr)
	if !ok || addr.Port <= 0 {
		return 0, fmt.Errorf("failed to allocate free loopback port")
	}
	return addr.Port, nil
}

func runtimeCompatible(rt string, localRuntimes []string) bool {
	rt = strings.ToLower(strings.TrimSpace(rt))
	if !isManagedRuntime(rt) {
		return false
	}
	if len(localRuntimes) == 0 {
		return false
	}
	for _, candidate := range localRuntimes {
		if strings.EqualFold(strings.TrimSpace(candidate), rt) {
			return true
		}
	}
	return false
}

func isManagedRuntime(rt string) bool {
	switch strings.ToLower(strings.TrimSpace(rt)) {
	case "llama-server", "omlx", "vllm-mlx", "mlx-lm", "vllm", "sglang", "exo":
		return true
	}
	return false
}

func runtimeRequiresModelPath(rt string) bool {
	switch strings.ToLower(strings.TrimSpace(rt)) {
	case "llama-server", "omlx", "vllm-mlx", "mlx-lm", "vllm", "sglang":
		return true
	}
	return false
}

func modelOverrideRuntime(pol *policy.Policy, modelID string) string {
	if pol == nil {
		return ""
	}
	if ov, ok := pol.ModelOverrideFor(modelID); ok {
		return strings.TrimSpace(ov.Runtime)
	}
	return ""
}

func effectiveNodeRole(role string, ov policy.NodeOverride) string {
	if ov.Role != "" {
		return ov.Role
	}
	return role
}

func ElasticDegradeForPolicy(m planner.Model, nodes []planner.Node, unavailable map[string]bool, pol *policy.Policy) planner.Placement {
	if pol == nil {
		return planner.ElasticDegrade(m, nodes, unavailable)
	}
	opts := planner.PlanOptions{NodeOverrides: pol.Overrides.Nodes}
	if pol.Overrides != nil {
		if ov, ok := pol.ModelOverrideFor(m.ID); ok {
			opts.Override = &ov
		}
	}
	return planner.PlanWithOptions(m, nodes, opts)
}

func firstPlannerRuntime(rs []string) string {
	for _, rt := range rs {
		switch strings.ToLower(strings.TrimSpace(rt)) {
		case "llama-server", "omlx", "vllm-mlx", "mlx-lm", "vllm", "sglang", "exo":
			return strings.ToLower(strings.TrimSpace(rt))
		}
	}
	return ""
}

func planRuntimeForModel(modelID string, n planner.Node, pol *policy.Policy) (string, bool) {
	if pol != nil {
		if ov, ok := pol.ModelOverrideFor(modelID); ok && ov.Runtime != "" {
			return strings.ToLower(strings.TrimSpace(ov.Runtime)), true
		}
		if pol.Overrides != nil {
			if ov, ok := pol.Overrides.Nodes[n.ID]; ok && ov.PreferredRuntime != "" {
				return strings.ToLower(strings.TrimSpace(ov.PreferredRuntime)), true
			}
		}
	}
	if rt := firstPlannerRuntime(n.Runtimes); rt != "" {
		return rt, true
	}
	return "", false
}
