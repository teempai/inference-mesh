package cli

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/cluster"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
	"github.com/teempai/inference-mesh/internal/telemetry"
)

// cmdProbeLinks benchmarks RTT and sustained TCP throughput against all paired
// peers in cluster.json / MESH_CLUSTER_PEERS, classifies links (rdma, 10gbe,
// 1gbe, wifi, mesh_vpn), and persists measured links onto the local node.
func cmdProbeLinks(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("node")
	spec.bools = append(spec.bools, "save")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	stateP := statePath(streams, p)
	cfgPath := discovery.ClusterConfigPath(stateP)
	cfg, _, err := discovery.LoadClusterConfig(cfgPath)
	if err != nil {
		return 0, nil, internalErr("probe-links", err)
	}
	clusterKey := strings.TrimSpace(streams.Getenv("MESH_CLUSTER_KEY"))
	if clusterKey == "" {
		clusterKey = strings.TrimSpace(cfg.ClusterKey)
	}
	peers := map[string]string{}
	for pid, ep := range cfg.Peers {
		peers[pid] = ep
	}
	if raw := strings.TrimSpace(streams.Getenv("MESH_CLUSTER_PEERS")); raw != "" {
		for _, entry := range strings.Split(raw, ",") {
			parts := strings.SplitN(strings.TrimSpace(entry), "=", 2)
			if len(parts) == 2 && strings.TrimSpace(parts[0]) != "" && strings.TrimSpace(parts[1]) != "" {
				peers[strings.TrimSpace(parts[0])] = strings.TrimSpace(parts[1])
			}
		}
	}

	results := make([]cluster.LinkProbeResult, 0, len(peers))
	var links []node.Link
	var probeTLS *tls.Config
	if resolveClusterTLSEnabled(streams.Getenv, cfg) {
		if ctls, cerr := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(stateP), cfg.NodeID); cerr == nil {
			probeTLS = ctls.ClientTLSConfig("", cfg.CAFingerprint)
		}
	}
	for pid, ep := range peers {
		var link node.Link
		var perr error
		if probeTLS != nil {
			link, perr = cluster.ProbePeerLinkTLS(ctx, pid, ep, clusterKey, cluster.DefaultLinkProbeBurstBytes, probeTLS)
		} else {
			link, perr = cluster.ProbePeerLink(ctx, pid, ep, clusterKey, cluster.DefaultLinkProbeBurstBytes)
		}
		res := cluster.LinkProbeResult{
			PeerID:     pid,
			Endpoint:   ep,
			MeasuredAt: time.Now().UTC(),
		}
		if perr != nil {
			res.Error = perr.Error()
		} else {
			res.Kind = link.Kind
			res.ThroughputGbps = link.ThroughputGbps
			res.RTTMs = link.RTTMs
			links = append(links, link)
		}
		results = append(results, res)
	}

	saved := false
	saveNote := ""
	targetNode := strings.TrimSpace(p.vals["node"])
	if targetNode == "" {
		targetNode = cfg.NodeID
	}
	if p.bools["save"] {
		switch {
		case len(links) == 0:
			saveNote = "no peer links succeeded; nothing saved to state"
		case targetNode == "":
			saveNote = "no local node_id configured; pass --node <id> to persist measured links"
		default:
			if serr := node.WithStateFileLock(stateP, func() error {
				mgr, _, lerr := loadManager(stateP)
				if lerr != nil {
					return lerr
				}
				if err := mgr.SetLinks(targetNode, links); err != nil {
					return err
				}
				if err := mgr.SaveState(stateP); err != nil {
					return err
				}
				saved = true
				return nil
			}); serr != nil {
				saveNote = fmt.Sprintf("links measured but not persisted for %q: %v (enroll the node first or pass --node <enrolled-id>)", targetNode, serr)
			}
		}
	}

	out := map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"peer_count":     len(peers),
		"links":          results,
		"saved":          saved,
		"target_node":    targetNode,
	}
	if saveNote != "" {
		out["save_note"] = saveNote
	}
	return ExitOK, out, nil
}

// newLoadShardCoordinator constructs the CLI load-path shard coordinator and
// wires cluster mTLS when MESH_CLUSTER_TLS is enabled or cluster.json has
// tls_enabled=true, matching the daemon reconciler outbound TLS path.
func newLoadShardCoordinator(stateP string, cfg discovery.ClusterConfig, clusterKey string, streams IO) *runrt.ShardCoordinator {
	coord := runrt.NewShardCoordinator(clusterKey, cfg.Peers)
	if resolveClusterTLSEnabled(streams.Getenv, cfg) {
		if ctls, err := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(stateP), cfg.NodeID); err == nil {
			coord.TLSClientConfig = ctls.ClientTLSConfig("", cfg.CAFingerprint)
		}
	}
	return coord
}

// cmdPull resolves an engine-native model artifact, checks node disk/download
// guardrails fail-closed, and either previews (--dry-run) or pulls via local
// Ollama HTTP API.
func cmdPull(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("runtime", "node", "ollama-url")
	spec.bools = append(spec.bools, "dry-run")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) != 1 {
		return 0, nil, usageErr("pull", "pull requires <model-id>")
	}
	modelID := strings.TrimSpace(p.positional[0])
	if modelID == "" || strings.HasPrefix(modelID, "-") {
		return 0, nil, usageErr("pull", "invalid model id")
	}
	stateP := statePath(streams, p)
	mgr, _, err := loadManager(stateP)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	rt := strings.ToLower(strings.TrimSpace(p.vals["runtime"]))
	if rt == "" {
		rt = "ollama"
	}
	art, nativeRef, known := catalog.ResolveArtifact(modelID, rt)

	// Enforce target node disk budget & auto_download guardrail when a node is known.
	nodeID := strings.TrimSpace(p.vals["node"])
	var targetNode node.Node
	hasNode := false
	if nodeID != "" {
		targetNode, hasNode = mgr.Get(nodeID)
		if !hasNode {
			return 0, nil, mapNodeError(nodeID, node.ErrNotFound)
		}
	} else if approved := mgr.ApprovedOnline(); len(approved) > 0 {
		targetNode = approved[0]
		hasNode = true
	}
	if hasNode {
		if berr := catalog.CheckDiskBudget(targetNode, art.DiskGB); berr != nil {
			if errors.Is(berr, catalog.ErrDiskBudgetExceeded) {
				return 0, nil, newErr(ExitPolicy, "DISK_BUDGET_EXCEEDED", "pull", berr.Error(),
					"Enable auto_download and ensure sufficient free disk / max_disk_gb on the target node before pulling.")
			}
			return 0, nil, policyErr("pull", berr)
		}
	}

	out := map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"model_id":       modelID,
		"runtime":        rt,
		"native_ref":     nativeRef,
		"known_catalog":  known,
		"artifact":       art,
		"dry_run":        p.bools["dry-run"],
		"pulled":         false,
	}
	if hasNode {
		out["node_id"] = targetNode.ID
	}
	if p.bools["dry-run"] {
		return ExitOK, out, nil
	}

	resolvedArt, rerr := catalog.ResolveArtifactPath(modelID, rt, catalog.DefaultModelsDir())
	if rerr != nil {
		return 0, nil, newErr(ExitUsage, "ARTIFACT_UNRESOLVED", "pull", rerr.Error(),
			"Choose a catalog model ID or pass a supported --runtime (ollama, llama-server, omlx, vllm-mlx, mlx-lm, vllm, sglang).")
	}
	ollamaURL := strings.TrimSpace(p.vals["ollama-url"])
	if ollamaURL == "" {
		ollamaURL = strings.TrimSpace(streams.Getenv("MESH_OLLAMA_URL"))
	}
	if ollamaURL == "" {
		ollamaURL = "http://127.0.0.1:11434"
	}
	var maxBytes int64
	if hasNode {
		limitGB := 0.0
		if targetNode.Hardware.DiskBudgetGB > 0 {
			limitGB = targetNode.Hardware.DiskBudgetGB
		}
		if targetNode.Hardware.MaxDiskGB > 0 && (limitGB == 0 || targetNode.Hardware.MaxDiskGB < limitGB) {
			limitGB = targetNode.Hardware.MaxDiskGB
		}
		if targetNode.Hardware.DiskFreeGB > 2.0 {
			avail := targetNode.Hardware.DiskFreeGB - 2.0
			if limitGB == 0 || avail < limitGB {
				limitGB = avail
			}
		}
		if limitGB > 0 {
			maxBytes = int64(limitGB * 1024 * 1024 * 1024)
		}
	}
	if err := catalog.DownloadArtifact(ctx, resolvedArt, catalog.DownloadOptions{
		OllamaURL: ollamaURL,
		MaxBytes:  maxBytes,
	}); err != nil {
		if errors.Is(err, catalog.ErrChecksumMismatch) {
			return 0, nil, newErr(ExitPolicy, "CHECKSUM_MISMATCH", "pull", err.Error(),
				"Retry the pull or inspect upstream model provenance before installing.")
		}
		if errors.Is(err, catalog.ErrDiskBudgetExceeded) {
			return 0, nil, newErr(ExitPolicy, "DISK_BUDGET_EXCEEDED", "pull", err.Error(),
				"Free local disk space or raise disk_budget_gb on the target node.")
		}
		if rt == "ollama" {
			return 0, nil, newErr(ExitMissingDep, "OLLAMA_UNREACHABLE", "pull", err.Error(),
				"Start local Ollama (`ollama serve`) or pass `--runtime llama-server` to download the GGUF directly.")
		}
		return 0, nil, newErr(ExitInternal, "PULL_FAILED", "pull", err.Error(),
			"Verify network connectivity to HuggingFace and local disk space, or run `mesh pull --dry-run`.")
	}
	out["pulled"] = true
	out["verified"] = strings.TrimSpace(resolvedArt.SHA256) != ""
	if resolvedArt.VerificationStatus != "" {
		out["verification_status"] = resolvedArt.VerificationStatus
	} else {
		out["verification_status"] = "unverified"
	}
	if resolvedArt.Revision != "" {
		out["revision"] = resolvedArt.Revision
	}
	if resolvedArt.SHA256 != "" {
		out["sha256"] = resolvedArt.SHA256
	}
	if resolvedArt.Publisher != "" {
		out["publisher"] = resolvedArt.Publisher
	}
	if resolvedArt.LocalPath != "" {
		out["local_path"] = resolvedArt.LocalPath
	}
	if hasNode {
		if cur, ok := mgr.Get(targetNode.ID); ok {
			dl := mergeUniqueStrings(cur.DownloadedModels, []string{modelID})
			_ = mgr.SetDownloadedModels(cur.ID, dl)
			_, _ = mgr.Heartbeat(cur.ID, cur.Hardware, cur.Runtimes)
			if resolvedArt.LocalPath != "" {
				_ = mgr.SetModelPath(cur.ID, modelID, resolvedArt.LocalPath)
			}
			_ = mgr.SaveState(stateP)
		}
	}
	return ExitOK, out, nil
}

// cmdLoad computes the optimal local/distributed placement for a model,
// resolves its engine-native artifact, builds the exact single-node or
// multi-node shard launch plan (llama.cpp rpc-server + llama-server --rpc,
// exo, or vllm-mlx), and optionally executes it across paired peers when
// --execute is set and policy safety gates permit.
func cmdLoad(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("runtime")
	spec.bools = append(spec.bools, "dry-run", "execute")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) != 1 {
		return 0, nil, usageErr("load", "load requires <model-id>")
	}
	modelID := strings.TrimSpace(p.positional[0])
	pol, _, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	stateP := statePath(streams, p)
	mgr, _, err := loadManager(stateP)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	eng := catalog.NewEngine(pol)
	nodes := mgr.ApprovedOnline()
	pnodes := plannerNodes(nodes)

	var pModel planner.Model
	if mod, ok := eng.Find(modelID); ok {
		kv := mod.KVPer1KGB * float64(mod.DefaultContext) / 1000.0
		pModel = planner.Model{
			ID:               mod.ID,
			RequiredMemoryGB: mod.WeightsGB + kv + catalog.RuntimeOverheadGB,
			MoE:              mod.MoE,
			ContextLength:    mod.DefaultContext,
			Capabilities:     mod.Capabilities,
		}
	} else {
		pModel = planner.Model{ID: modelID, RequiredMemoryGB: 8.0, ContextLength: 8192}
	}

	opts := planner.PlanOptions{
		AllowTransientSharding: pol.EffectiveSafety().AllowBatteryNodesForSharding,
	}
	pp := pol.EffectiveAutomation().AllowPipelineParallel
	opts.AllowPipelineParallel = &pp
	if pol.Overrides != nil {
		opts.NodeOverrides = pol.Overrides.Nodes
		if ov, ok := pol.ModelOverrideFor(modelID); ok {
			ovCopy := ov
			opts.Override = &ovCopy
		}
	}
	placement := planner.PlanWithOptions(pModel, pnodes, opts)
	if placement.Strategy == "none" {
		return 0, nil, newErr(ExitNoCapacity, "NO_LOCAL_CAPACITY", "load",
			fmt.Sprintf("cannot place %q on approved local fleet: %s", modelID, placement.Reason),
			"Approve more local nodes, connect peers with wired LAN links, or override placement via `mesh override set`.")
	}

	chosenRT := strings.TrimSpace(p.vals["runtime"])
	if chosenRT == "" {
		chosenRT = placement.Runtime
	}
	_, nativeRef, _ := catalog.ResolveArtifact(modelID, chosenRT)

	cfg, _, _ := discovery.LoadClusterConfig(discovery.ClusterConfigPath(stateP))
	clusterKey := strings.TrimSpace(streams.Getenv("MESH_CLUSTER_KEY"))
	if clusterKey == "" {
		clusterKey = strings.TrimSpace(cfg.ClusterKey)
	}
	coord := newLoadShardCoordinator(stateP, cfg, clusterKey, streams)
	launchPlan, err := coord.BuildPlan(placement, nativeRef, chosenRT)
	if err != nil {
		return 0, nil, internalErr("load", err)
	}

	execute := p.bools["execute"] && !p.bools["dry-run"]
	if execute {
		for _, targetID := range placement.Nodes {
			_, _ = catalog.PersistModelArtifactPath(mgr, targetID, modelID, chosenRT, catalog.DefaultModelsDir())
		}
		if len(placement.Nodes) > 0 {
			_ = mgr.SaveState(stateP)
		}
		if !pol.EffectiveAutomation().AutoLaunchEngines {
			return 0, nil, newErr(ExitPolicy, "AUTO_LAUNCH_DISABLED", "load",
				runrt.ErrAutoLaunchDisabled.Error(),
				"Set automation.auto_launch_engines=true (and auto_reconfigure_shards=true for multi-node splits) in policy.json, or run `mesh load --dry-run` to copy the launch commands.")
		}
		tel := telemetry.ProbeLocal()
		supCfg := runrt.SupervisorConfigFromPolicyAndHardware(pol, node.Hardware{
			CPU: tel.CPU, RAMTotalGB: tel.RAMTotalGB, RAMFreeGB: tel.RAMFreeGB,
			VRAMTotalGB: tel.VRAMTotalGB, VRAMFreeGB: tel.VRAMFreeGB, UnifiedMemory: tel.UnifiedMemory,
			OnBattery: tel.OnBattery, LidClosed: tel.LidClosed,
		})
		sup := runrt.NewSupervisor(supCfg)
		execPlan, eerr := coord.Execute(ctx, launchPlan, sup)
		if eerr != nil {
			return 0, nil, newErr(ExitInternal, "SHARD_LAUNCH_FAILED", "load", eerr.Error(),
				"Check that all participating peers have auto_launch_engines=true and auto_reconfigure_shards=true, and that the engine binary is on PATH.")
		}
		// Apply operator pin/priority intent to the launched primary model so
		// LRU eviction never evicts pinned/P0 overrides.
		if ov, ok := pol.ModelOverrideFor(modelID); ok {
			if ov.Pinned || strings.EqualFold(ov.Priority, "p0") {
				sup.PinP0Override(modelID)
				sup.PinP0Override(execPlan.NativeModel)
			} else if ov.Priority != "" {
				sup.SetModelPriority(modelID, strings.ToLower(strings.TrimSpace(ov.Priority)))
				sup.SetModelPriority(execPlan.NativeModel, strings.ToLower(strings.TrimSpace(ov.Priority)))
			}
		}
		launchPlan = execPlan
	}

	return ExitOK, map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"dry_run":        !execute,
		"placement":      placement,
		"launch_plan":    launchPlan,
	}, nil
}
