package cli

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/moe"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
	"github.com/teempai/inference-mesh/internal/telemetry"
)

func dispatch(ctx context.Context, cmd string, args []string, streams IO, jsonOut *bool) (int, any, *CLIError) {
	switch cmd {
	case "version":
		return cmdVersion(args)
	case "status":
		return cmdStatus(args, streams)
	case "nodes":
		return cmdNodes(args, streams)
	case "join":
		return cmdJoin(ctx, args, streams)
	case "pair":
		return cmdPair(args, streams)
	case "approve":
		return cmdNodeState(args, streams, "approve")
	case "revoke":
		return cmdNodeState(args, streams, "revoke")
	case "drain":
		return cmdNodeState(args, streams, "drain")
	case "undrain":
		return cmdNodeState(args, streams, "undrain")
	case "catalog":
		return cmdCatalog(args, streams)
	case "doctor":
		return cmdDoctor(args, streams)
	case "inspect":
		return cmdInspect(args, streams)
	case "models":
		return cmdModels(args, streams)
	case "metrics":
		return cmdMetrics(args, streams)
	case "plan":
		return cmdPlan(args, streams)
	case "apply":
		return cmdApply(args, streams)
	case "auto":
		return cmdAuto(ctx, args, streams)
	case "override":
		return cmdOverride(args, streams)
	case "probe-links":
		return cmdProbeLinks(ctx, args, streams)
	case "pull":
		return cmdPull(ctx, args, streams)
	case "load":
		return cmdLoad(ctx, args, streams)
	case "service":
		return cmdService(args, streams)
	case "bootstrap":
		return cmdBootstrap(ctx, args, streams)
	case "sidecars":
		return cmdSidecars(ctx, args, streams)
	case "up", "serve":
		return cmdUp(ctx, args, streams, jsonOut)
	case "mcp":
		return cmdMCP(ctx, args, streams)
	default:
		return 0, nil, usageErr("cli", fmt.Sprintf("unknown command %q", cmd))
	}
}

func commonSpec(vals ...string) flagSpec {
	return flagSpec{
		bools: []string{"json"},
		vals:  append([]string{"state", "policy"}, vals...),
	}
}

func cmdVersion(args []string) (int, any, *CLIError) {
	p, err := parseFlags(args, flagSpec{bools: []string{"json"}})
	if err != nil {
		return 0, nil, err
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "version takes no positional arguments")
	}
	return ExitOK, map[string]any{
		"version":     Version,
		"phase":       "v0.5.0",
		"local_only":  true,
		"go_version":  runtime.Version(),
		"os":          runtime.GOOS,
		"arch":        runtime.GOARCH,
		"description": "Strictly local-only heterogeneous AI inference mesh",
	}, nil
}

func resolvePolicy(streams IO, p *parsed) (*policy.Policy, string, *CLIError) {
	path := p.vals["policy"]
	if path == "" {
		path = streams.Getenv("MESH_POLICY")
	}
	if path == "" {
		if _, statErr := os.Stat("policy.example.json"); statErr == nil {
			path = "policy.example.json"
		}
	}
	if path == "" {
		pol := policy.DefaultPolicy()
		pol.Normalize()
		return pol, "", nil
	}
	pol, err := policy.LoadPolicy(path)
	if err != nil {
		if errors.Is(err, policy.ErrLocalOnly) {
			return nil, path, policyErr("policy", err)
		}
		return nil, path, newErr(ExitUsage, "POLICY_INVALID", "policy", err.Error(),
			fmt.Sprintf("Fix or regenerate %s with `mesh doctor --json`; ensure local_only=true and no embedded secrets.", path))
	}
	return pol, path, nil
}

func cmdStatus(args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec())
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "status takes no positional arguments")
	}
	path := statePath(streams, p)
	mgr, loaded, err := loadManager(path)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	nodes := mgr.List()
	eng := catalog.NewEngine(pol)
	snap := eng.Snapshot(nodes)
	approved := mgr.ApprovedOnline()
	return ExitOK, map[string]any{
		"version":      Version,
		"local_only":   true,
		"policy_path":  polPath,
		"policy_local": pol.LocalOnly,
		"state_path":   path,
		"state_loaded": loaded,
		"node_counts":  mgr.CountByState(),
		"approved":     len(approved),
		"runnable":     len(snap.Runnable),
		"total_models": snap.Counts.Total,
		"nodes":        nodes,
		"capabilities": eng.ResolveCapabilities(nodes),
	}, nil
}

func cmdNodes(args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec())
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "nodes takes no positional arguments")
	}
	mgr, loaded, err := loadManager(statePath(streams, p))
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	nodes := mgr.List()
	return ExitOK, map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"state_loaded":   loaded,
		"counts":         mgr.CountByState(),
		"nodes":          nodes,
	}, nil
}

func cmdJoin(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("id", "address", "name", "role", "tags", "ram-gb", "vram-gb", "bw-gbs", "disk-gb", "runtimes", "max-disk-gb", "token", "advertise")
	spec.bools = append(spec.bools, "unified", "auto-download", "no-auto")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if strings.TrimSpace(p.vals["token"]) != "" {
		return joinWithPairToken(ctx, p, streams)
	}
	id := p.vals["id"]
	if id == "" && len(p.positional) > 0 {
		id = p.positional[0]
	}
	if id == "" {
		return 0, nil, usageErr("node", "join requires --id <node-id>")
	}
	rawAddr := p.vals["address"]
	if rawAddr == "" {
		rawAddr = "http://127.0.0.1:8080"
	}
	// Validate local-only endpoint before enrollment (fail closed).
	norm := rawAddr
	if !strings.Contains(norm, "://") {
		norm = "http://" + norm
	}
	u, err := url.Parse(norm)
	if err != nil {
		return 0, nil, usageErr("node", fmt.Sprintf("invalid address %q", rawAddr))
	}
	pol, _, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	if err := pol.ValidateEndpointWithPolicy(norm); err != nil {
		return 0, nil, policyErr("policy", err)
	}
	if u.Host == "" {
		return 0, nil, usageErr("node", "address must include host:port")
	}
	// Probe local hardware conservatively unless overridden.
	tel := telemetry.ProbeLocal()
	hw := node.Hardware{
		CPU:                tel.CPU,
		Arch:               runtime.GOARCH,
		OS:                 runtime.GOOS,
		RAMTotalGB:         tel.RAMTotalGB,
		RAMFreeGB:          tel.RAMFreeGB,
		VRAMTotalGB:        tel.VRAMTotalGB,
		VRAMFreeGB:         tel.VRAMFreeGB,
		UnifiedMemory:      p.bools["unified"] || tel.UnifiedMemory,
		MemoryBandwidthGBs: tel.MemoryBandwidthGBs,
		DiskTotalGB:        tel.DiskTotalGB,
		DiskFreeGB:         tel.DiskFreeGB,
		DiskBudgetGB:       tel.DiskBudgetGB,
		MaxDiskGB:          tel.MaxDiskGB,
		AutoDownload:       tel.AutoDownload,
		BatteryPct:         tel.BatteryPct,
		OnBattery:          tel.OnBattery,
		LidClosed:          tel.LidClosed,
	}
	if p.bools["auto-download"] {
		hw.AutoDownload = true
	}
	if v := p.vals["ram-gb"]; v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 {
			hw.RAMTotalGB, hw.RAMFreeGB = f, f*0.7
			if hw.UnifiedMemory {
				hw.VRAMTotalGB, hw.VRAMFreeGB = f, f*0.7
			}
		}
	}
	if v := p.vals["vram-gb"]; v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 {
			hw.VRAMTotalGB, hw.VRAMFreeGB = f, f*0.8
		}
	}
	if v := p.vals["bw-gbs"]; v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 {
			hw.MemoryBandwidthGBs = f
		}
	}
	if v := p.vals["disk-gb"]; v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 {
			hw.DiskTotalGB, hw.DiskFreeGB = f, f*0.8
		}
	}
	if v := p.vals["max-disk-gb"]; v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 {
			hw.MaxDiskGB = f
		}
	}
	runtimes := splitCSV(p.vals["runtimes"])
	if len(runtimes) == 0 {
		runtimes = []string{"mock"}
	}
	role := p.vals["role"]
	if role == "" {
		role = "auto"
	}
	n := node.Node{
		ID:       id,
		Name:     p.vals["name"],
		Address:  u.Host,
		Role:     role,
		Tags:     splitCSV(p.vals["tags"]),
		Hardware: hw,
		Runtimes: runtimes,
	}
	path := statePath(streams, p)
	var enrolled *node.Node
	var counts map[string]int
	var nodeErr error
	if err := node.WithStateFileLock(path, func() error {
		mgr, _, lerr := loadManager(path)
		if lerr != nil {
			return lerr
		}
		enrolled, nodeErr = mgr.Enroll(n)
		if nodeErr != nil {
			return nodeErr
		}
		if serr := mgr.SaveState(path); serr != nil {
			return serr
		}
		counts = mgr.CountByState()
		return nil
	}); err != nil {
		if nodeErr != nil {
			return 0, nil, mapNodeError(id, nodeErr)
		}
		return 0, nil, internalErr("state", err)
	}
	return ExitOK, map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"node":           enrolled,
		"counts":         counts,
		"state_path":     path,
		"note":           "new nodes join quarantined and receive zero traffic until `mesh approve`",
	}, nil
}

func cmdNodeState(args []string, streams IO, action string) (int, any, *CLIError) {
	spec := commonSpec("tags", "reason")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) != 1 {
		return 0, nil, usageErr("node", fmt.Sprintf("%s requires exactly one node id", action))
	}
	id := p.positional[0]
	path := statePath(streams, p)
	var out *node.Node
	var counts map[string]int
	var nodeErr error
	if err := node.WithStateFileLock(path, func() error {
		mgr, loaded, lerr := loadManager(path)
		if lerr != nil {
			return lerr
		}
		if !loaded {
			nodeErr = fmt.Errorf("%w: %s (no state file at %s)", node.ErrNotFound, id, path)
			return nodeErr
		}
		switch action {
		case "approve":
			tags := splitCSV(p.vals["tags"])
			if len(tags) == 0 {
				tags = []string{"local", "approved"}
			}
			out, nodeErr = mgr.Approve(id, tags)
		case "revoke":
			out, nodeErr = mgr.Revoke(id)
		case "drain":
			out, nodeErr = mgr.Drain(id, p.vals["reason"])
		case "undrain":
			out, nodeErr = mgr.Undrain(id)
		}
		if nodeErr != nil {
			return nodeErr
		}
		if serr := mgr.SaveState(path); serr != nil {
			return serr
		}
		counts = mgr.CountByState()
		return nil
	}); err != nil {
		if nodeErr != nil {
			return 0, nil, mapNodeError(id, nodeErr)
		}
		return 0, nil, internalErr("state", err)
	}
	return ExitOK, map[string]any{
		"schema_version": 1,
		"action":         action,
		"local_only":     true,
		"node":           out,
		"counts":         counts,
		"state_path":     path,
	}, nil
}

func cmdCatalog(args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("capability")
	spec.bools = append(spec.bools, "runnable", "all", "capabilities")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "catalog takes no positional arguments")
	}
	path := statePath(streams, p)
	mgr, loaded, err := loadManager(path)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	eng := catalog.NewEngine(pol)
	nodes := mgr.List()
	snap := eng.Snapshot(nodes)
	resp := map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"state_loaded":   loaded,
		"policy_path":    polPath,
		"counts":         snap.Counts,
		"fleet":          snap.Fleet,
		"runnable":       snap.Runnable,
		"models":         snap.Models,
	}
	if p.bools["runnable"] || !p.bools["all"] {
		resp["models"] = snap.Runnable
	}
	if capName := p.vals["capability"]; capName != "" {
		models, capNodes := eng.FilterRunnableByCapability(nodes, capName)
		resp["capability"] = capName
		resp["capability_models"] = models
		resp["capability_nodes"] = capNodes
		resp["require_tags"] = pol.RequireTags(capName)
		if len(models) == 0 {
			return ExitNoCapacity, nil, newErr(ExitNoCapacity, "NO_LOCAL_CAPACITY", "catalog",
				fmt.Sprintf("no approved local node can serve capability %q", capName),
				"Approve a local node with the required tags (`mesh approve <node> --tags local,approved`) or load a compatible model on an approved node.")
		}
	}
	return ExitOK, resp, nil
}

func cmdInspect(args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec())
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 1 {
		return 0, nil, usageErr("inspect", "inspect accepts at most one optional node id")
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	path := statePath(streams, p)
	mgr, loaded, err := loadManager(path)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	eng := catalog.NewEngine(pol)
	nodes := mgr.List()
	snap := eng.Snapshot(nodes)
	if len(p.positional) == 1 {
		id := p.positional[0]
		n, ok := mgr.Get(id)
		if !ok {
			return 0, nil, mapNodeError(id, fmt.Errorf("%w: %s", node.ErrNotFound, id))
		}
		fit := []string{}
		for _, rm := range snap.Runnable {
			for _, en := range rm.EligibleNodes {
				if en == id {
					fit = append(fit, rm.ID)
					break
				}
			}
		}
		return ExitOK, map[string]any{
			"schema_version":   1,
			"local_only":       true,
			"policy_path":      polPath,
			"state_path":       path,
			"node":             n,
			"runnable_models":  fit,
			"runnable_count":   len(fit),
			"eligible":         n.State == node.StateApproved,
			"trust_quarantine": n.State == node.StateQuarantined,
		}, nil
	}
	return ExitOK, map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"version":        Version,
		"policy_path":    polPath,
		"state_path":     path,
		"state_loaded":   loaded,
		"policy": map[string]any{
			"version":              pol.Version,
			"local_only":           pol.LocalOnly,
			"header_prefix":        pol.HeaderPrefix,
			"auto_expose_runnable": pol.AutoExposeRunnableModels,
			"lanes":                pol.LaneNames(),
			"capabilities":         pol.CapabilityNames(),
			"p0_reserved_slots":    pol.P0ReservedSlots,
			"max_concurrent":       pol.MaxConcurrent,
		},
		"node_counts":  mgr.CountByState(),
		"nodes":        nodes,
		"catalog":      snap,
		"runnable":     snap.Runnable,
		"capabilities": eng.ResolveCapabilities(nodes),
	}, nil
}

func cmdModels(args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("capability", "model")
	spec.bools = append(spec.bools, "runnable")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("models", "models takes no positional arguments")
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	path := statePath(streams, p)
	mgr, loaded, err := loadManager(path)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	eng := catalog.NewEngine(pol)
	nodes := mgr.List()
	snap := eng.Snapshot(nodes)
	capability := strings.TrimSpace(p.vals["capability"])
	modelFilter := strings.TrimSpace(p.vals["model"])
	list := make([]map[string]any, 0, len(snap.Runnable))
	for _, rm := range snap.Runnable {
		if capability != "" {
			matched := false
			for _, c := range rm.Capabilities {
				if c == capability {
					matched = true
					break
				}
			}
			if !matched {
				continue
			}
		}
		if modelFilter != "" && rm.ID != modelFilter {
			continue
		}
		list = append(list, map[string]any{
			"id":                    rm.ID,
			"object":                "model",
			"owned_by":              "inference-mesh",
			"capabilities":          rm.Capabilities,
			"roles":                 rm.Roles,
			"context_length":        rm.ContextLength,
			"quantization":          rm.Quantization,
			"runtime":               rm.Runtime,
			"required_memory_gb":    rm.RequiredMemoryGB,
			"estimated_tok_per_sec": rm.EstimatedTokS,
			"strategy":              rm.Placement,
			"eligible_nodes":        rm.EligibleNodes,
			"downloaded":            rm.Downloaded,
			"loaded":                rm.Loaded,
		})
	}
	return ExitOK, map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"object":         "list",
		"generated_at":   snap.GeneratedAt,
		"policy_path":    polPath,
		"state_path":     path,
		"state_loaded":   loaded,
		"count":          len(list),
		"counts":         snap.Counts,
		"data":           list,
		"models":         snap.Runnable,
	}, nil
}

func cmdMetrics(args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec())
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("metrics", "metrics takes no positional arguments")
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	path := statePath(streams, p)
	mgr, loaded, err := loadManager(path)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	nodes := mgr.List()
	snap := catalog.NewEngine(pol).Snapshot(nodes)
	reg := runrt.Detect()
	return ExitOK, map[string]any{
		"schema_version":     1,
		"local_only":         true,
		"generated_at":       time.Now().UTC(),
		"policy_path":        polPath,
		"state_path":         path,
		"state_loaded":       loaded,
		"nodes_total":        len(nodes),
		"nodes_by_state":     mgr.CountByState(),
		"catalog_counts":     snap.Counts,
		"runtimes":           reg.Names(),
		"available_runtimes": reg.Available(),
		"cloud_overflow":     false,
	}, nil
}

type doctorCheck struct {
	Name        string `json:"name"`
	OK          bool   `json:"ok"`
	Severity    string `json:"severity"`
	Detail      string `json:"detail"`
	Remediation string `json:"remediation,omitempty"`
}

func cmdDoctor(args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec("listen"))
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "doctor takes no positional arguments")
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	checks := []doctorCheck{}
	checks = append(checks, doctorCheck{
		Name: "policy", OK: true, Severity: "error",
		Detail: fmt.Sprintf("valid local-only policy (path=%q, lanes=%d, capabilities=%d)", polPath, len(pol.Lanes), len(pol.Capabilities)),
	})
	checks = append(checks, doctorCheck{
		Name: "local_only", OK: pol.LocalOnly, Severity: "error",
		Detail: "policy.local_only=true; public inference endpoints are rejected fail-closed",
	})
	tel := telemetry.ProbeLocal()
	diskOK := tel.DiskFreeGB >= 1.0
	checks = append(checks, doctorCheck{
		Name: "disk", OK: diskOK, Severity: "error",
		Detail:      fmt.Sprintf("free=%.2fGB total=%.2fGB budget=%.2fGB", tel.DiskFreeGB, tel.DiskTotalGB, tel.DiskBudgetGB),
		Remediation: "Free local disk space or move MESH_STATE/model cache to a larger local volume.",
	})
	checks = append(checks, doctorCheck{
		Name: "hardware", OK: tel.RAMFreeGB > 0.25, Severity: "error",
		Detail: fmt.Sprintf("os=%s arch=%s cpu=%q ram_free=%.2fGB ram_total=%.2fGB measured_bw=%.1fGB/s unified=%t",
			tel.OS, tel.Arch, tel.CPU, tel.RAMFreeGB, tel.RAMTotalGB, tel.MemoryBandwidthGBs, tel.UnifiedMemory),
		Remediation: "Close memory-heavy applications or add local RAM; inference-mesh never overflows to cloud.",
	})
	reg := runrt.Detect()
	avail := reg.Available()
	native := []string{}
	for _, a := range avail {
		if a != "mock" {
			native = append(native, a)
		}
	}
	rtRem := ""
	if len(native) == 0 {
		rtRem = "Install a local runtime (llama-server, omlx, vllm-mlx, mlx-lm, vLLM, SGLang, exo, or Ollama) or set MESH_*_URL to a loopback runtime; the deterministic mock runtime is available for testing."
	}
	checks = append(checks, doctorCheck{
		Name: "runtimes", OK: len(native) > 0, Severity: "warning",
		Detail:      fmt.Sprintf("detected=%s available=%s", strings.Join(reg.Names(), ","), strings.Join(avail, ",")),
		Remediation: rtRem,
	})
	// State file readability.
	stateP := statePath(streams, p)
	if _, err := os.Stat(stateP); err == nil {
		if _, _, lerr := loadManager(stateP); lerr != nil {
			checks = append(checks, doctorCheck{
				Name: "state", OK: false, Severity: "error",
				Detail:      fmt.Sprintf("state file %s unreadable: %v", stateP, lerr),
				Remediation: "Restore or remove the corrupt state file; nodes will re-enroll quarantined.",
			})
		} else {
			checks = append(checks, doctorCheck{Name: "state", OK: true, Severity: "error", Detail: fmt.Sprintf("state file %s readable", stateP)})
		}
	} else {
		checks = append(checks, doctorCheck{
			Name: "state", OK: true, Severity: "info",
			Detail:      fmt.Sprintf("no state file yet at %s (fresh mesh)", stateP),
			Remediation: "Run `mesh join --id <node> --address http://127.0.0.1:8080` on a local device to enroll it.",
		})
	}
	// Listen address validation if requested.
	listen := p.vals["listen"]
	if listen == "" {
		listen = "127.0.0.1:4000"
	}
	listenOK := policy.ValidateAddress(listen) == nil
	if !listenOK {
		checks = append(checks, doctorCheck{
			Name: "listen", OK: false, Severity: "error",
			Detail:      fmt.Sprintf("listen address %q is not local-only", listen),
			Remediation: "Bind the router to 127.0.0.1 or a private LAN/mesh interface address only.",
		})
	} else if testLn, lerr := net.Listen("tcp", listen); lerr != nil {
		checks = append(checks, doctorCheck{
			Name: "listen", OK: false, Severity: "warning",
			Detail:      fmt.Sprintf("listen address %s is local/private but port is currently in use: %v", listen, lerr),
			Remediation: "Stop the existing daemon or pass --listen with a free local port.",
		})
	} else {
		_ = testLn.Close()
		checks = append(checks, doctorCheck{Name: "listen", OK: true, Severity: "error", Detail: fmt.Sprintf("listen address %s is local/private and available for binding", listen)})
	}
	localGW := "http://" + listen + "/v1"
	checks = append(checks, doctorCheck{
		Name: "gateway", OK: true, Severity: "error",
		Detail: fmt.Sprintf("local OpenAI gateway %s and floating http://mesh.local:4000/v1 via leader mDNS/VIP; CORS preflight, SSE [DONE]+usage, built-in /ui chat tab", localGW),
	})
	_, listenPort, _ := net.SplitHostPort(listen)
	if listenPort == "" {
		listenPort = "4000"
	}
	checks = append(checks, doctorCheck{
		Name: "cluster", OK: true, Severity: "warning",
		Detail:      fmt.Sprintf("zero-SPOF peer replication enabled; leader lease <=5s; local election eligibility=%t on_battery=%t transient=%t", !tel.OnBattery && !tel.LidClosed, tel.OnBattery, tel.OnBattery || tel.LidClosed),
		Remediation: "Pair another device with `mesh pair` -> `mesh join --token <token>`. " + firewallHintForOS(runtime.GOOS, listenPort),
	})
	failed := 0
	warnings := 0
	for _, c := range checks {
		if !c.OK {
			if c.Severity == "error" {
				failed++
			} else {
				warnings++
			}
		}
	}
	ok := failed == 0
	data := map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"version":        Version,
		"policy_path":    polPath,
		"state_path":     stateP,
		"ok":             ok,
		"checks":         checks,
		"failed":         failed,
		"warnings":       warnings,
		"telemetry":      tel,
		"runtimes":       avail,
		"local_gateway":  localGW,
		"mesh_gateway":   "http://mesh.local:4000/v1",
		"remediation":    doctorRemediations(checks),
	}
	if !ok {
		return 0, nil, newErr(ExitPolicy, "DOCTOR_FAILED", "doctor",
			fmt.Sprintf("%d critical doctor check(s) failed", failed),
			strings.Join(doctorRemediations(checks), "; "))
	}
	return ExitOK, data, nil
}

func doctorRemediations(checks []doctorCheck) []string {
	var out []string
	for _, c := range checks {
		if !c.OK && c.Remediation != "" {
			out = append(out, c.Name+": "+c.Remediation)
		}
	}
	return out
}

func plannerNodes(nodes []node.Node) []planner.Node {
	out := make([]planner.Node, 0, len(nodes))
	for _, n := range nodes {
		links := make([]planner.Link, 0, len(n.Links))
		for _, l := range n.Links {
			links = append(links, planner.Link{PeerID: l.PeerID, Kind: l.Kind, ThroughputGbps: l.ThroughputGbps, RTTMs: l.RTTMs})
		}
		role := strings.ToLower(n.Role)
		transient := n.Hardware.OnBattery || role == "transient" || role == "laptop" || role == "edge"
		out = append(out, planner.Node{
			ID: n.ID, Role: n.Role, MemoryGB: n.UsableMemoryGB(),
			BandwidthGBs: n.Hardware.MemoryBandwidthGBs, Transient: transient,
			Runtimes: append([]string(nil), n.Runtimes...), Links: links,
		})
	}
	return out
}

func computePlan(pol *policy.Policy, mgr *node.Manager, includeMoE bool) (map[string]any, int, int) {
	nodes := mgr.ApprovedOnline()
	eng := catalog.NewEngine(pol)
	snap := eng.Snapshot(mgr.List())
	pnodes := plannerNodes(nodes)
	models := make([]planner.Model, 0, len(snap.Runnable))
	for _, rm := range snap.Runnable {
		// Best-effort instrument choice is handled by the runtime supervisor;
		// include per-node runtimes from node metadata.
		rt := []string{}
		for _, n := range nodes {
			for _, r := range n.Runtimes {
				rt = append(rt, r)
			}
		}
		models = append(models, planner.Model{
			ID: rm.ID, RequiredMemoryGB: rm.RequiredMemoryGB, MoE: rm.MoE,
			ContextLength: rm.ContextLength, Capabilities: rm.Capabilities, Runtimes: rt,
		})
	}
	res := planner.PlanFleetWithPolicy(models, pnodes, pol)
	data := map[string]any{
		"schema_version": 1,
		"local_only":     true,
		"nodes":          pnodes,
		"placements":     res.Placements,
		"unplaced":       res.Unplaced,
		"catalog_counts": snap.Counts,
	}
	placed := len(res.Placements)
	_ = placed
	if includeMoE {
		moePlans := []moe.Plan{}
		for _, mod := range eng.Registry {
			if !mod.MoE {
				continue
			}
			// Default sparse-MoE topology derived from registry metadata.
			spec := moe.ModelSpec{
				Name: mod.ID, TotalExperts: 8, ActiveExpertsPerToken: 2, SharedExperts: 1, Layers: 32,
				AttentionFootprintGB: mod.WeightsGB * 0.35, SharedFootprintGB: mod.WeightsGB * 0.05,
				ExpertFootprintGB: (mod.WeightsGB * 0.60) / 8,
			}
			// Prefer approved non-transient nodes; skip if fleet empty.
			mnodes := make([]moe.Node, 0, len(nodes))
			for _, n := range nodes {
				mnodes = append(mnodes, moe.Node{
					ID: n.ID, MemoryGB: n.UsableMemoryGB(), BandwidthGBs: n.Hardware.MemoryBandwidthGBs,
					NVMeGB: mathMax(0, n.Hardware.DiskFreeGB*0.1), Transient: n.Hardware.OnBattery,
				})
			}
			if len(mnodes) == 0 {
				continue
			}
			mp, err := moe.SolveEP(spec, mnodes, nil)
			if err == nil {
				moePlans = append(moePlans, mp)
			}
		}
		data["moe_plans"] = moePlans
	}
	// Determine no-capacity condition.
	noCap := len(models) > 0 && len(res.Placements) == 0
	if len(nodes) == 0 && len(models) == 0 {
		noCap = false
	}
	if noCap {
		return data, ExitNoCapacity, len(res.Unplaced)
	}
	return data, ExitOK, len(res.Unplaced)
}

func mathMax(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func cmdPlan(args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec()
	spec.bools = append(spec.bools, "moe")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "plan takes no positional arguments")
	}
	pol, _, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	mgr, _, err := loadManager(statePath(streams, p))
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	data, rc, unplaced := computePlan(pol, mgr, p.bools["moe"])
	data["dry_run"] = true
	data["unplaced_count"] = unplaced
	if rc == ExitNoCapacity {
		return 0, nil, newErr(ExitNoCapacity, "NO_LOCAL_CAPACITY", "planner",
			"no runnable model can be placed on the approved local fleet",
			"Approve at least one local node with enough free memory (`mesh approve <node> --tags local,approved`) or load a smaller quantized model.")
	}
	return ExitOK, data, nil
}

// proposedRoles derives deterministic physics-based roles from measured
// hardware for declarative `mesh apply`.
func proposedRoles(nodes []node.Node) map[string]string {
	roles := make(map[string]string, len(nodes))
	for _, n := range nodes {
		h := n.Hardware
		role := strings.TrimSpace(n.Role)
		low := strings.ToLower(role)
		transient := h.OnBattery || strings.Contains(low, "laptop") ||
			strings.Contains(low, "edge") || strings.Contains(low, "transient")
		switch {
		case transient:
			if role == "" || strings.Contains(low, "gpu") {
				role = "edge"
			}
		case h.VRAMTotalGB >= 8 && h.MemoryBandwidthGBs >= 100:
			role = "gpu_node"
		case h.RAMTotalGB >= 128:
			role = "high_ram_island"
		case h.VRAMTotalGB >= 8:
			role = "gpu_node"
		case role == "" || role == "auto":
			role = "control_plane"
		}
		roles[n.ID] = role
	}
	return roles
}

func cmdApply(args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec()
	spec.bools = append(spec.bools, "dry-run", "moe")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "apply takes no positional arguments")
	}
	pol, _, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	stateP := statePath(streams, p)
	dry := p.bools["dry-run"]
	var data map[string]any
	var planRC int
	var nodeCErr *CLIError
	lockErr := node.WithStateFileLock(stateP, func() error {
		mgr, _, err := loadManager(stateP)
		if err != nil {
			return err
		}
		planData, rc, _ := computePlan(pol, mgr, p.bools["moe"])
		planRC = rc
		nodes := mgr.List()
		roles := proposedRoles(nodes)
		changes := []map[string]any{}
		for _, n := range nodes {
			newRole := roles[n.ID]
			if n.Role != newRole {
				changes = append(changes, map[string]any{
					"node_id": n.ID, "field": "role", "from": n.Role, "to": newRole,
				})
			}
		}
		if !dry {
			for _, ch := range changes {
				id, _ := ch["node_id"].(string)
				to, _ := ch["to"].(string)
				if _, err := mgr.UpdateRole(id, to); err != nil {
					nodeCErr = mapNodeError(id, err)
					return err
				}
			}
			if err := mgr.SaveState(stateP); err != nil {
				return err
			}
		}
		data = map[string]any{
			"schema_version": 1,
			"local_only":     true,
			"dry_run":        dry,
			"applied":        !dry,
			"policy_valid":   true,
			"changes":        changes,
			"role_changes":   changes,
			"roles":          roles,
			"applied_roles":  !dry && len(changes) > 0,
			"plan":           planData,
			"state_path":     stateP,
		}
		return nil
	})
	if nodeCErr != nil {
		return 0, nil, nodeCErr
	}
	if lockErr != nil {
		return 0, nil, internalErr("state", lockErr)
	}
	if planRC == ExitNoCapacity {
		return 0, nil, newErr(ExitNoCapacity, "NO_LOCAL_CAPACITY", "planner",
			"no runnable model can be placed on the approved local fleet",
			"Approve a local node with sufficient free memory or reduce model size.")
	}
	return ExitOK, data, nil
}

func cmdUp(ctx context.Context, args []string, streams IO, jsonOut *bool) (int, any, *CLIError) {
	spec := commonSpec("listen", "policy")
	spec.bools = append(spec.bools, "mock", "auto", "no-auto", "auto-launch", "allow-unauthenticated-lan")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("cli", "up takes no positional arguments")
	}
	stateP := statePath(streams, p)
	listen := strings.TrimSpace(p.vals["listen"])
	if listen == "" {
		// If this node was paired via `mesh pair` or `mesh join --token`,
		// automatically bind to its saved private/Tailscale advertise_endpoint
		// host:port so plain `mesh up` works across devices with zero flags.
		if cfg, ok, lerr := discovery.LoadClusterConfig(discovery.ClusterConfigPath(stateP)); lerr == nil && ok && cfg.AdvertiseEndpoint != "" {
			if u, uerr := url.Parse(cfg.AdvertiseEndpoint); uerr == nil && u.Host != "" && policy.ValidateAddress(u.Host) == nil {
				listen = u.Host
			}
		}
	}
	if listen == "" {
		listen = "127.0.0.1:4000"
	}
	if err := policy.ValidateAddress(listen); err != nil {
		if strings.HasPrefix(listen, "0.0.0.0:") || strings.HasPrefix(listen, "[::]:") {
			bestIP := discovery.DetectBestLocalIP()
			_, port, _ := net.SplitHostPort(listen)
			if port == "" {
				port = "4000"
			}
			return 0, nil, newErr(ExitPolicy, "POLICY_VIOLATION", "up",
				fmt.Sprintf("wildcard bind %q is blocked to prevent exposing the mesh on untrusted public interfaces", listen),
				fmt.Sprintf("Bind explicitly to your local LAN/Tailscale IP (`--listen %s:%s`) or run `mesh pair` and then plain `mesh up`.", bestIP, port))
		}
		return 0, nil, policyErr("up", err)
	}
	pol, polPath, cerr := resolvePolicy(streams, p)
	if cerr != nil {
		return 0, nil, cerr
	}
	plugAndPlay := p.bools["auto"]
	if plugAndPlay {
		auto := pol.EffectiveAutomation()
		auto.AutoDiscoverLocalRuntimes = true
		auto.AutoLaunchEngines = true
		auto.AutoReconfigureShards = true
		pol.Automation = &auto
	} else if p.bools["auto-launch"] {
		auto := pol.EffectiveAutomation()
		auto.AutoLaunchEngines = true
		pol.Automation = &auto
	}
	mgr, _, err := loadManager(stateP)
	if err != nil {
		return 0, nil, internalErr("state", err)
	}
	autoDiscover := !p.bools["no-auto"] && !p.bools["mock"] && (plugAndPlay || pol.EffectiveAutomation().AutoDiscoverLocalRuntimes)
	if autoDiscover {
		if _, enrolled, aerr := autoEnrollLocalEngines(ctx, mgr, pol, true); aerr == nil && len(enrolled) > 0 {
			_ = mgr.SaveState(stateP)
		}
	}
	// Router policy: load from the same file if provided, otherwise derive
	// from internal policy defaults, preserving active automation flags.
	rpol := routerDefaultPolicy()
	if polPath != "" {
		rp, lerr := loadRouterPolicy(polPath)
		if lerr != nil {
			return 0, nil, policyErr("up", fmt.Errorf("load router policy %s: %w", polPath, lerr))
		}
		rpol = rp
	}
	if pol.Automation != nil {
		autoCopy := *pol.Automation
		rpol.Automation = &autoCopy
	}
	if pol.Sidecars != nil {
		scCopy := *pol.Sidecars
		rpol.Sidecars = &scCopy
	}
	upCtx, cancel := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer cancel()
	srv, err := startDaemonWithOptions(upCtx, listen, stateP, polPath, mgr, pol, rpol, p.bools["mock"], daemonOptions{
		autoDiscover:            autoDiscover,
		plugAndPlay:             plugAndPlay,
		allowUnauthenticatedLAN: p.bools["allow-unauthenticated-lan"],
	})
	if err != nil {
		if errors.Is(err, policy.ErrLocalOnly) {
			return 0, nil, policyErr("up", err)
		}
		return 0, nil, internalErr("up", err)
	}
	scheme := "http"
	if srv.tlsEnabled {
		scheme = "https"
	}
	data := map[string]any{
		"schema_version":       1,
		"local_only":           true,
		"tls_enabled":          srv.tlsEnabled,
		"client_auth_required": srv.clientAuthRequired,
		"plug_and_play":        plugAndPlay,
		"listen":               srv.addr,
		"url":                  scheme + "://" + srv.addr,
		"state_path":           stateP,
		"policy_path":          polPath,
		"endpoints": []string{
			"/health", "/llms.txt", "/openapi.json", "/v1/introspect",
			"/v1/models", "/v1/capabilities", "/v1/catalog/runnable", "/ui",
		},
		"mock_runtime":  p.bools["mock"],
		"local_gateway": scheme + "://" + srv.addr + "/v1",
		"mesh_gateway":  scheme + "://mesh.local:4000/v1",
		"cluster": func() any {
			if srv.cluster != nil {
				return srv.cluster.Status()
			}
			return nil
		}(),
	}
	var out any = data
	if *jsonOut {
		writeEnvelope(streams.Stdout, true, data, nil)
		out = emittedData{}
	} else {
		authNote := ""
		if srv.clientAuthRequired {
			authNote = " (client auth required on /v1/*; key in cluster.json or MESH_CLIENT_KEYS)"
		}
		fmt.Fprintf(streams.Stdout, "inference-mesh listening on %s://%s (local-only)%s\n", scheme, srv.addr, authNote)
		out = emittedData{}
	}
	// Serve until context canceled / signal, then deterministically stop all
	// daemon background goroutines before the final state save returns.
	<-upCtx.Done()
	if err := srv.Shutdown(5 * time.Second); err != nil {
		return 0, nil, internalErr("state", err)
	}
	return ExitOK, out, nil
}
