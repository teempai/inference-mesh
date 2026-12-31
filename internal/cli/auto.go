package cli

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
	"github.com/teempai/inference-mesh/internal/telemetry"
)

// autoEnrollLocalEngines probes loopback-only local engines and, when apply is
// true, registers them in state.json while respecting safety guardrails (remote
// peers always still require explicit approval).
func autoEnrollLocalEngines(ctx context.Context, mgr *node.Manager, pol *policy.Policy, apply bool) ([]runrt.DiscoveredEngine, []string, error) {
	discovered := runrt.DiscoverLocalEndpoints(ctx)
	if pol != nil && pol.EffectiveSidecars().Enabled {
		discovered = append(discovered, runrt.DiscoverLocalSidecars(ctx)...)
	}
	if !apply {
		return discovered, nil, nil
	}
	safety := pol.EffectiveSafety()
	tel := telemetry.ProbeLocal()
	hn, _ := os.Hostname()
	if hn == "" {
		hn = "local"
	}
	hn = sanitizeNodeIDFragment(hn)

	var enrolled []string
	for _, eng := range discovered {
		if !eng.Running {
			continue
		}
		id := fmt.Sprintf("%s-%s", hn, sanitizeNodeIDFragment(eng.Runtime))
		if existing, exists := mgr.Get(id); exists {
			// Refresh live loaded/downloaded models and hardware telemetry on
			// already-discovered local nodes so newly pulled/loaded models
			// appear automatically without restarting mesh.
			existing.LoadedModels = append([]string(nil), eng.LoadedModels...)
			if len(eng.LoadedModels) > 0 {
				existing.DownloadedModels = mergeUniqueStrings(existing.DownloadedModels, eng.LoadedModels)
			}
			existing.Hardware.RAMFreeGB = tel.RAMFreeGB
			existing.Hardware.VRAMFreeGB = tel.VRAMFreeGB
			existing.Hardware.DiskFreeGB = tel.DiskFreeGB
			existing.Hardware.OnBattery = tel.OnBattery
			existing.Hardware.LidClosed = tel.LidClosed
			_, _ = mgr.Heartbeat(id, existing.Hardware, existing.Runtimes)
			_ = mgr.SetLoadedModels(id, existing.LoadedModels)
			_ = mgr.SetDownloadedModels(id, existing.DownloadedModels)
			continue
		}
		hw := node.Hardware{
			CPU:                tel.CPU,
			Arch:               runtime.GOARCH,
			OS:                 runtime.GOOS,
			RAMTotalGB:         tel.RAMTotalGB,
			RAMFreeGB:          tel.RAMFreeGB,
			VRAMTotalGB:        tel.VRAMTotalGB,
			VRAMFreeGB:         tel.VRAMFreeGB,
			UnifiedMemory:      tel.UnifiedMemory,
			MemoryBandwidthGBs: tel.MemoryBandwidthGBs,
			DiskTotalGB:        tel.DiskTotalGB,
			DiskFreeGB:         tel.DiskFreeGB,
			DiskBudgetGB:       tel.DiskFreeGB * 0.8,
			OnBattery:          tel.OnBattery,
			LidClosed:          tel.LidClosed,
			AutoDownload:       false,
		}
		role := "gpu_node"
		if hw.RAMTotalGB >= 128 && hw.UnifiedMemory {
			role = "high_ram_island"
		} else if hw.OnBattery {
			role = "edge"
		}
		n := node.Node{
			ID:               id,
			Name:             fmt.Sprintf("auto-discovered %s", eng.Runtime),
			Address:          eng.Address,
			Role:             role,
			Runtimes:         []string{eng.Runtime},
			DownloadedModels: append([]string(nil), eng.LoadedModels...),
			LoadedModels:     append([]string(nil), eng.LoadedModels...),
			Hardware:         hw,
		}
		if _, err := mgr.Enroll(n); err != nil {
			continue
		}
		if safety.AutoApproveLocalSelf && policy.ValidateEndpoint(eng.Address) == nil {
			tags := []string{"local", "approved", "low_latency"}
			switch eng.Runtime {
			case "kokoro-fastapi":
				tags = append(tags, "tts")
			case "speaches":
				tags = append(tags, "tts", "stt")
			case "flux-server":
				tags = append(tags, "image")
			}
			_, _ = mgr.Approve(id, tags)
		}
		enrolled = append(enrolled, id)
	}
	return discovered, enrolled, nil
}

// localHostNodeID derives the default state.json node ID for the local host
// hardware profile. It is independent of any discovered engine port so the
// host is represented exactly once even when zero inference engines run.
func localHostNodeID() string {
	hn, _ := os.Hostname()
	return "host-" + sanitizeNodeIDFragment(hn)
}

// autoEnrollHostNode ensures the local daemon's own host hardware profile is
// enrolled in state.json even when zero inference engines are running yet.
// Existing host nodes have hardware telemetry/runtimes refreshed without
// clobbering measured links, artifact paths, or admin approval/revocation
// decisions. When no preferredID is supplied the stable "host-<hostname>" ID
// is used; the daemon passes its cluster node ID so link measurements persist
// onto the same record via mgr.SetLinks(nodeID, measured).
func autoEnrollHostNode(ctx context.Context, mgr *node.Manager, pol *policy.Policy, apply bool, preferredID ...string) (string, error) {
	if mgr == nil {
		return "", fmt.Errorf("node manager unavailable")
	}
	id := localHostNodeID()
	for _, cand := range preferredID {
		if c := strings.TrimSpace(cand); c != "" {
			id = c
			break
		}
	}
	if ctx != nil && ctx.Err() != nil {
		return "", ctx.Err()
	}
	discovered := runrt.DiscoverLocalEndpoints(ctx)
	if ctx != nil && ctx.Err() != nil {
		return "", ctx.Err()
	}
	runtimes := make([]string, 0, len(discovered))
	for _, eng := range discovered {
		if rt := strings.TrimSpace(eng.Runtime); rt != "" {
			runtimes = append(runtimes, rt)
		}
	}
	if !apply {
		return id, nil
	}
	if ctx != nil && ctx.Err() != nil {
		return "", ctx.Err()
	}
	tel := telemetry.ProbeLocal()
	if ctx != nil && ctx.Err() != nil {
		return "", ctx.Err()
	}
	hw := node.Hardware{
		CPU:                tel.CPU,
		Arch:               runtime.GOARCH,
		OS:                 runtime.GOOS,
		RAMTotalGB:         tel.RAMTotalGB,
		RAMFreeGB:          tel.RAMFreeGB,
		VRAMTotalGB:        tel.VRAMTotalGB,
		VRAMFreeGB:         tel.VRAMFreeGB,
		UnifiedMemory:      tel.UnifiedMemory,
		MemoryBandwidthGBs: tel.MemoryBandwidthGBs,
		DiskTotalGB:        tel.DiskTotalGB,
		DiskFreeGB:         tel.DiskFreeGB,
		DiskBudgetGB:       tel.DiskFreeGB * 0.8,
		AutoDownload:       tel.AutoDownload,
		OnBattery:          tel.OnBattery,
		LidClosed:          tel.LidClosed,
	}
	role := "gpu_node"
	if hw.RAMTotalGB >= 128 && hw.UnifiedMemory {
		role = "high_ram_island"
	} else if hw.OnBattery {
		role = "edge"
	}
	safety := pol.EffectiveSafety()
	if existing, exists := mgr.Get(id); exists {
		// Refresh telemetry but preserve measured links, persisted model
		// artifact paths, loaded/downloaded models, and approval state.
		merged := mergeUniqueStrings(existing.Runtimes, runtimes)
		if _, err := mgr.Heartbeat(id, hw, merged); err != nil {
			return id, err
		}
		if existing.State == node.StateQuarantined && existing.QuarantineReason != "revoked" && safety.AutoApproveLocalSelf {
			_, _ = mgr.Approve(id, mergeUniqueStrings(existing.Tags, []string{"local", "approved", "low_latency"}))
		}
		return id, nil
	}
	n := node.Node{
		ID:               id,
		Name:             "local host",
		Role:             role,
		Runtimes:         runtimes,
		DownloadedModels: []string{},
		LoadedModels:     []string{},
		Hardware:         hw,
	}
	if _, err := mgr.Enroll(n); err != nil {
		return id, err
	}
	if safety.AutoApproveLocalSelf {
		_, _ = mgr.Approve(id, []string{"local", "approved", "low_latency"})
	}
	return id, nil
}

func mergeUniqueStrings(a, b []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(a)+len(b))
	for _, s := range append(append([]string(nil), a...), b...) {
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

// buildSupervisorLaunchSpecs derives managed engine launch specs from the
// current policy-guided placement plan for local auto-supervision.
func buildSupervisorLaunchSpecs(pol *policy.Policy, mgr *node.Manager) []runrt.LaunchSpec {
	if pol == nil || !pol.EffectiveAutomation().AutoLaunchEngines {
		return nil
	}
	planData, _, _ := computePlan(pol, mgr, false)
	rawPlacements, _ := planData["placements"].([]planner.Placement)
	var specs []runrt.LaunchSpec
	portCursor := 18100
	for _, pl := range rawPlacements {
		rt := pl.Runtime
		if rt == "" {
			safety := pol.EffectiveSafety()
			if len(safety.AllowedManagedRuntimes) > 0 {
				rt = safety.AllowedManagedRuntimes[0]
			}
		}
		if rt == "" || rt == "mock" {
			continue
		}
		var splits []int
		for _, st := range pl.LayerSplits {
			splits = append(splits, st.Layers)
		}
		memGB := 0.0
		for _, rm := range catalog.NewEngine(pol).Snapshot(mgr.List()).Runnable {
			if rm.ID == pl.ModelID {
				memGB = rm.RequiredMemoryGB
				break
			}
		}
		modelPath := ""
		if art, aerr := catalog.ResolveArtifactPath(pl.ModelID, rt, catalog.DefaultModelsDir()); aerr == nil {
			modelPath = art.EngineModelArg()
			for _, n := range mgr.List() {
				if n.IsModelLoaded(pl.ModelID) || n.HasRuntime(rt) {
					_, _ = catalog.PersistModelArtifactPath(mgr, n.ID, pl.ModelID, rt, catalog.DefaultModelsDir())
					break
				}
			}
		}
		pinned := false
		priority := ""
		if ov, ok := pol.ModelOverrideFor(pl.ModelID); ok {
			pinned = ov.Pinned || strings.EqualFold(ov.Priority, "p0")
			priority = strings.ToLower(strings.TrimSpace(ov.Priority))
		}
		specs = append(specs, runrt.LaunchSpec{
			ModelID:           pl.ModelID,
			ModelPath:         modelPath,
			Runtime:           rt,
			Strategy:          pl.Strategy,
			Host:              "127.0.0.1",
			Port:              portCursor,
			TPShards:          pl.TPShards,
			PPStages:          len(pl.LayerSplits),
			LayerSplits:       splits,
			EstimatedMemoryGB: memGB,
			EstimatedVRAMGB:   memGB,
			EstimatedRAMGB:    memGB,
			Pinned:            pinned,
			Priority:          priority,
		})
		portCursor++
		if len(specs) >= pol.EffectiveSafety().MaxManagedProcesses {
			break
		}
	}
	return specs
}

func sanitizeNodeIDFragment(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "node"
	}
	return out
}

func cmdAuto(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec()
	spec.bools = append(spec.bools, "apply", "launch", "moe")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("auto", "auto takes no positional arguments")
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	stateP := statePath(streams, p)
	applyChanges := p.bools["apply"]
	wantLaunch := p.bools["launch"]

	var (
		discovered []runrt.DiscoveredEngine
		enrolled   []string
		planData   map[string]any
	)
	lockErr := node.WithStateFileLock(stateP, func() error {
		mgr, _, err := loadManager(stateP)
		if err != nil {
			return err
		}
		discovered, enrolled, err = autoEnrollLocalEngines(ctx, mgr, pol, applyChanges)
		if err != nil {
			return err
		}
		_, hostExisted := mgr.Get(localHostNodeID())
		hostID, herr := autoEnrollHostNode(ctx, mgr, pol, applyChanges)
		if herr != nil {
			return herr
		}
		if applyChanges {
			if !hostExisted && hostID != "" {
				enrolled = append(enrolled, hostID)
			}
			if err := mgr.SaveState(stateP); err != nil {
				return err
			}
		}
		planData, _, _ = computePlan(pol, mgr, p.bools["moe"])
		return nil
	})
	if lockErr != nil {
		return 0, nil, internalErr("auto", lockErr)
	}

	autoCfg := pol.EffectiveAutomation()
	safetyCfg := pol.EffectiveSafety()
	if wantLaunch && !autoCfg.AutoLaunchEngines {
		return 0, nil, newErr(ExitPolicy, "AUTO_LAUNCH_DISABLED", "auto",
			"engine auto-launch is disabled by policy.automation.auto_launch_engines",
			"Set automation.auto_launch_engines=true in your policy file to opt in to managed local engine launches, or start your local engines manually.")
	}

	return ExitOK, map[string]any{
		"schema_version":     1,
		"local_only":         true,
		"applied":            applyChanges,
		"policy_path":        polPath,
		"state_path":         stateP,
		"discovered_engines": discovered,
		"enrolled_nodes":     enrolled,
		"automation":         autoCfg,
		"safety":             safetyCfg,
		"overrides":          pol.Overrides,
		"plan":               planData,
	}, nil
}

func cmdOverride(args []string, streams IO) (int, any, *CLIError) {
	if len(args) == 0 {
		return 0, nil, usageErr("override", "override requires a subcommand: list, set, or clear")
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "list":
		p, cerr := parseFlags(rest, commonSpec())
		if cerr != nil {
			return 0, nil, cerr
		}
		pol, polPath, cerr := resolvePolicy(streams, p)
		if cerr != nil {
			return 0, nil, cerr
		}
		return ExitOK, map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"policy_path":    polPath,
			"overrides":      pol.Overrides,
		}, nil

	case "set":
		spec := commonSpec("model", "node", "strategy", "nodes", "replicas", "runtime", "layer-splits", "draft-model", "draft-node", "cascade-target", "priority", "role", "allow-sharding", "max-memory-gb", "preferred-runtime")
		spec.bools = append(spec.bools, "disable-cascade", "disable-specdec", "disabled", "pinned")
		p, cerr := parseFlags(rest, spec)
		if cerr != nil {
			return 0, nil, cerr
		}
		modelID := strings.TrimSpace(p.vals["model"])
		nodeID := strings.TrimSpace(p.vals["node"])
		if (modelID == "" && nodeID == "") || (modelID != "" && nodeID != "") {
			return 0, nil, usageErr("override", "override set requires exactly one of --model <id> or --node <id>")
		}
		pol, polPath, cerr := resolvePolicy(streams, p)
		if cerr != nil {
			return 0, nil, cerr
		}
		if polPath == "" {
			polPath = "policy.json"
		}
		if pol.Overrides == nil {
			pol.Overrides = &policy.OverridesConfig{
				Models: map[string]policy.ModelOverride{},
				Nodes:  map[string]policy.NodeOverride{},
			}
		}
		if pol.Overrides.Models == nil {
			pol.Overrides.Models = map[string]policy.ModelOverride{}
		}
		if pol.Overrides.Nodes == nil {
			pol.Overrides.Nodes = map[string]policy.NodeOverride{}
		}
		if modelID != "" {
			ov := pol.Overrides.Models[modelID]
			if v := strings.TrimSpace(p.vals["strategy"]); v != "" {
				ov.Strategy = v
			}
			if v := strings.TrimSpace(p.vals["nodes"]); v != "" {
				ov.Nodes = splitCSV(v)
			}
			if v := strings.TrimSpace(p.vals["replicas"]); v != "" {
				var reps [][]string
				for _, grp := range strings.Split(v, ";") {
					ids := splitCSV(grp)
					if len(ids) > 0 {
						reps = append(reps, ids)
					}
				}
				ov.Replicas = reps
			}
			if v := strings.TrimSpace(p.vals["runtime"]); v != "" {
				ov.Runtime = v
			}
			if v := strings.TrimSpace(p.vals["layer-splits"]); v != "" {
				var splits []int
				for _, tok := range splitCSV(v) {
					n, err := strconv.Atoi(tok)
					if err != nil || n <= 0 {
						return 0, nil, usageErr("override", fmt.Sprintf("invalid --layer-splits entry %q", tok))
					}
					splits = append(splits, n)
				}
				ov.LayerSplits = splits
			}
			if v := strings.TrimSpace(p.vals["draft-model"]); v != "" {
				ov.DraftModel = v
			}
			if v := strings.TrimSpace(p.vals["draft-node"]); v != "" {
				ov.DraftNode = v
			}
			if v := strings.TrimSpace(p.vals["cascade-target"]); v != "" {
				ov.CascadeTarget = v
			}
			if p.bools["disable-cascade"] {
				ov.DisableCascade = true
			}
			if p.bools["disable-specdec"] {
				ov.DisableSpecDec = true
			}
			if v := strings.ToLower(strings.TrimSpace(p.vals["priority"])); v != "" {
				switch v {
				case "p0", "p1", "p2", "p3":
					ov.Priority = v
				default:
					return 0, nil, usageErr("override", "priority must be one of p0, p1, p2, p3")
				}
			}
			if p.bools["pinned"] {
				ov.Pinned = true
			}
			pol.Overrides.Models[modelID] = ov
		} else {
			ov := pol.Overrides.Nodes[nodeID]
			if v := strings.TrimSpace(p.vals["role"]); v != "" {
				ov.Role = v
			}
			if p.bools["disabled"] {
				ov.Disabled = true
			}
			if v := strings.TrimSpace(p.vals["allow-sharding"]); v != "" {
				b, err := strconv.ParseBool(v)
				if err != nil {
					return 0, nil, usageErr("override", "--allow-sharding must be true or false")
				}
				ov.AllowSharding = &b
			}
			if v := strings.TrimSpace(p.vals["max-memory-gb"]); v != "" {
				f, err := strconv.ParseFloat(v, 64)
				if err != nil || f < 0 {
					return 0, nil, usageErr("override", "--max-memory-gb must be a non-negative number")
				}
				ov.MaxMemoryGB = f
			}
			if v := strings.TrimSpace(p.vals["preferred-runtime"]); v != "" {
				ov.PreferredRuntime = v
			}
			pol.Overrides.Nodes[nodeID] = ov
		}
		if err := pol.Validate(); err != nil {
			return 0, nil, newErr(ExitUsage, "OVERRIDE_INVALID", "override", err.Error(), "Check valid strategies (single, dp, tp, hybrid_dp_tp, ep, pp, disabled) and runtime names.")
		}
		if err := policy.SavePolicy(polPath, pol); err != nil {
			return 0, nil, internalErr("override", err)
		}
		return ExitOK, map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"policy_path":    polPath,
			"overrides":      pol.Overrides,
		}, nil

	case "clear":
		spec := commonSpec("model", "node")
		spec.bools = append(spec.bools, "all")
		p, cerr := parseFlags(rest, spec)
		if cerr != nil {
			return 0, nil, cerr
		}
		pol, polPath, cerr := resolvePolicy(streams, p)
		if cerr != nil {
			return 0, nil, cerr
		}
		if polPath == "" {
			return ExitOK, map[string]any{"schema_version": 1, "local_only": true, "cleared": false, "overrides": pol.Overrides}, nil
		}
		if pol.Overrides == nil {
			pol.Overrides = &policy.OverridesConfig{}
		}
		switch {
		case p.bools["all"]:
			pol.Overrides.Models = map[string]policy.ModelOverride{}
			pol.Overrides.Nodes = map[string]policy.NodeOverride{}
		case strings.TrimSpace(p.vals["model"]) != "":
			delete(pol.Overrides.Models, strings.TrimSpace(p.vals["model"]))
		case strings.TrimSpace(p.vals["node"]) != "":
			delete(pol.Overrides.Nodes, strings.TrimSpace(p.vals["node"]))
		default:
			return 0, nil, usageErr("override", "override clear requires --model <id>, --node <id>, or --all")
		}
		if err := policy.SavePolicy(polPath, pol); err != nil {
			return 0, nil, internalErr("override", err)
		}
		return ExitOK, map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"policy_path":    polPath,
			"cleared":        true,
			"overrides":      pol.Overrides,
		}, nil

	default:
		return 0, nil, usageErr("override", fmt.Sprintf("unknown override subcommand %q (want list, set, clear)", sub))
	}
}
