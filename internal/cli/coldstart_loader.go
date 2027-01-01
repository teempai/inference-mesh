package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
	"github.com/teempai/inference-mesh/internal/runtime"
)

// daemonColdStartLoader is the production router.ColdStartLoader wired into
// the daemon router. It converts an on-demand request for a runnable-but-
// unloaded catalog model into a policy-checked, budget-checked, singleflighted
// local load: resolving/persisting the model artifact path, launching the
// engine through the supervisor (which enforces auto_launch_engines and
// crash-loop protection), and waiting a bounded time for readiness.
type daemonColdStartLoader struct {
	NodeID      string
	Manager     *node.Manager
	Store       *stateStore
	Policy      *policy.Policy
	Supervisor  *runtime.Supervisor
	ModelsDir   string
	OllamaURL   string
	LoadTimeout time.Duration
	Progress    *catalog.PullProgressTracker
	// OnDestroy/Probe hooks are optional seams for tests.
	Probe func(ctx context.Context, addr string) bool
	// Pull provisions a gated local artifact when auto_download is enabled and
	// the disk budget permits it. It defaults to real engine-native download
	// via catalog.DownloadArtifact; tests may override.
	Pull func(ctx context.Context, nodeID string, art catalog.ResolvedArtifactPath, mod catalog.Model) error

	mu       sync.Mutex
	inflight map[string]*daemonColdStartCall
}

type daemonColdStartCall struct {
	done chan struct{}
	res  router.ColdStartLoadResult
	err  error
}

// EnsureModelLoaded singleflights concurrent cold starts for the same model at
// the daemon-loader boundary as well as at the router boundary. Waiters honor
// their own context cancellation while the leader performs pull+launch.
func (l *daemonColdStartLoader) EnsureModelLoaded(ctx context.Context, modelID string) (router.ColdStartLoadResult, error) {
	modelID = strings.TrimSpace(modelID)
	l.mu.Lock()
	if l.inflight == nil {
		l.inflight = map[string]*daemonColdStartCall{}
	}
	if call, ok := l.inflight[modelID]; ok {
		l.mu.Unlock()
		select {
		case <-call.done:
			return call.res, call.err
		case <-ctx.Done():
			return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
				Code: "cold_start_timeout", Message: "cold start wait canceled before completion",
				Status: http.StatusServiceUnavailable, Retryable: true, Err: router.ErrColdStartTimeout,
				Remediation: []string{"retry request", "mesh status --json"},
			}
		}
	}
	call := &daemonColdStartCall{done: make(chan struct{})}
	l.inflight[modelID] = call
	l.mu.Unlock()
	res, err := l.ensureModelLoaded(ctx, modelID)
	call.res, call.err = res, err
	l.mu.Lock()
	if l.inflight[modelID] == call {
		delete(l.inflight, modelID)
	}
	l.mu.Unlock()
	close(call.done)
	return res, err
}

func (l *daemonColdStartLoader) ensureModelLoaded(ctx context.Context, modelID string) (router.ColdStartLoadResult, error) {
	modelID = strings.TrimSpace(modelID)
	pol := l.Policy
	if pol == nil {
		pol = policy.DefaultPolicy()
	}
	if l.Supervisor == nil || l.Manager == nil {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "cold_start_unavailable", Message: "daemon supervisor/node manager unavailable",
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"restart the mesh daemon with `mesh up --foreground`", "mesh doctor --json"},
		}
	}
	if !pol.EffectiveAutomation().AutoLaunchEngines {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "auto_load_disabled", Message: router.ErrColdStartDisabled.Error(),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartDisabled,
			Remediation: []string{"set automation.auto_launch_engines=true in policy.json", fmt.Sprintf("mesh load %s --execute", modelID)},
		}
	}
	if strings.HasPrefix(modelID, "sidecar:") {
		return l.ensureSidecarLoaded(ctx, strings.TrimSpace(strings.TrimPrefix(modelID, "sidecar:")), "", pol)
	}
	if scSpec, ok := catalog.LookupSidecar(modelID); ok {
		return l.ensureSidecarLoaded(ctx, scSpec.Kind, scSpec.ID, pol)
	}
	eng := catalog.NewEngine(pol)
	mod, ok := eng.Find(modelID)
	if !ok {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "model_not_in_catalog", Message: fmt.Sprintf("model %q is not a known catalog model", modelID),
			Status: http.StatusNotFound, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh catalog --json", "mesh load " + modelID + " --dry-run"},
		}
	}
	n, exists := l.Manager.Get(l.NodeID)
	if !exists {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "local_node_missing", Message: fmt.Sprintf("local node %q is not enrolled", l.NodeID),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh auto --apply --json", "mesh status --json"},
		}
	}
	if n.IsModelLoaded(modelID) {
		return router.ColdStartLoadResult{ModelID: modelID, Loaded: true, AlreadyLoaded: true,
			Message: "model already reported loaded by local node"}, nil
	}
	// Respect local node revocation/quarantine decisions; never cold-start on a
	// node an operator explicitly revoked.
	if n.State == node.StateQuarantined && strings.EqualFold(strings.TrimSpace(n.QuarantineReason), "revoked") {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "local_node_revoked", Message: fmt.Sprintf("local node %q is revoked", n.ID),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh approve " + n.ID + " --tags local,approved", "mesh status --json"},
		}
	}

	// Select a runtime supported by both the model and the local node (falling
	// back to the policy allowed managed runtimes if node discovery is empty).
	safety := pol.EffectiveSafety()
	rt := chooseColdStartRuntime(mod.Runtimes, n.Runtimes, safety.AllowedManagedRuntimes)
	if rt == "" {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "no_managed_runtime", Message: fmt.Sprintf("no allowed managed runtime available for model %q on node %q", modelID, n.ID),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"start/install a supported engine (llama-server, omlx, vllm-mlx, mlx-lm, vllm, sglang, exo)", "mesh doctor --json", "mesh bootstrap --json"},
		}
	}

	// Fit check against local usable memory (VRAM for discrete, RAM for unified).
	required := mod.WeightsGB + mod.KVPer1KGB*float64(mod.DefaultContext)/1000.0 + catalog.RuntimeOverheadGB
	if usable := n.UsableMemoryGB(); usable > 0 && required > usable+0.01 {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "insufficient_memory", Message: fmt.Sprintf("model %q requires %.1f GB but node %q only has %.1f GB usable", modelID, required, n.ID, usable),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartVRAMBudget,
			Remediation: []string{"mesh catalog --runnable --json", "mesh plan --json", "mesh override set --model " + modelID + " --strategy pp"},
		}
	}

	modelsDir := l.ModelsDir
	if strings.TrimSpace(modelsDir) == "" {
		modelsDir = catalog.DefaultModelsDir()
	}
	art, aerr := catalog.ResolveArtifactPath(modelID, rt, modelsDir)
	if aerr != nil {
		return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
			Code: "artifact_path_unresolved", Message: fmt.Sprintf("cannot resolve local artifact path for %q/%s: %v", modelID, rt, aerr),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh load " + modelID + " --dry-run", "mesh doctor --json"},
		}
	}
	pulled := false
	if !art.Exists && !n.HasModelDownloaded(modelID) {
		// Gated pull: requires target node Hardware.AutoDownload + disk budget.
		if berr := catalog.CheckDiskBudget(n, mod.DiskGB); berr != nil {
			code := "pull_blocked"
			if errors.Is(berr, catalog.ErrDiskBudgetExceeded) {
				code = "insufficient_disk_budget"
			}
			return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
				Code: code, Message: fmt.Sprintf("cannot pull model %q on node %q: %v", modelID, n.ID, berr),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartPullBlocked,
				Remediation: []string{"enable hardware.auto_download on the node and free disk space", "mesh pull " + modelID + " --dry-run", fmt.Sprintf("mesh approve %s --tags local,approved", n.ID)},
			}
		}
		pull := l.Pull
		if pull == nil {
			pull = func(pctx context.Context, _ string, a catalog.ResolvedArtifactPath, m catalog.Model) error {
				maxBytes := int64((m.DiskGB + 1.5) * 1024 * 1024 * 1024)
				if n.Hardware.DiskBudgetGB > 0 {
					budgetBytes := int64(n.Hardware.DiskBudgetGB * 1024 * 1024 * 1024)
					if budgetBytes < maxBytes {
						maxBytes = budgetBytes
					}
				}
				return catalog.DownloadArtifact(pctx, a, catalog.DownloadOptions{
					OllamaURL: l.OllamaURL,
					MaxBytes:  maxBytes,
					OnProgress: func(p catalog.PullProgress) {
						if l.Progress != nil {
							l.Progress.Update(p)
						}
					},
				})
			}
		}
		if l.Progress != nil {
			l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "pulling", Message: "downloading model weights"})
		}
		if perr := pull(ctx, n.ID, art, mod); perr != nil {
			if l.Progress != nil {
				l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "failed", Message: perr.Error()})
			}
			return router.ColdStartLoadResult{ModelID: modelID}, &router.ColdStartError{
				Code: "pull_failed", Message: fmt.Sprintf("gated pull of %q failed: %v", modelID, perr),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
				Remediation: []string{"mesh pull " + modelID + " --runtime " + rt, "mesh doctor --json"},
			}
		}
		pulled = true
		art.Exists = true
	}

	// Persist the resolved local artifact path onto the node record so the
	// router and subsequent loads observe the same path.
	persist := func(m *node.Manager) error {
		_, perr := catalog.PersistModelArtifactPath(m, n.ID, modelID, rt, modelsDir)
		return perr
	}
	if l.Store != nil {
		_ = l.Store.mutate(l.Manager, func() error { return persist(l.Manager) })
	} else {
		_ = persist(l.Manager)
	}

	if l.Progress != nil {
		l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "loading", Message: "loading model into memory"})
	}

	// Ollama is managed as an existing local daemon; warm the pulled tag via
	// /api/generate instead of spawning a duplicate subprocess.
	if rt == "ollama" {
		ollamaURL := strings.TrimSpace(l.OllamaURL)
		if ollamaURL == "" {
			ollamaURL = "http://127.0.0.1:11434"
		}
		if werr := catalog.WarmOllamaModel(ctx, ollamaURL, art.NativeRef); werr != nil {
			if l.Progress != nil {
				l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "failed", Message: werr.Error()})
			}
			return router.ColdStartLoadResult{ModelID: modelID, Pulled: pulled}, &router.ColdStartError{
				Code: "engine_launch_failed", Message: fmt.Sprintf("failed to warm Ollama model %q: %v", art.NativeRef, werr),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
				Remediation: []string{"ensure `ollama serve` is running on 127.0.0.1:11434", "mesh doctor --json"},
			}
		}
	} else {
		modelArg := art.EngineModelArg()
		if art.Resolved && art.LocalPath != "" {
			modelArg = art.LocalPath
		}

		port := coldStartPort(n.ID, modelID)
		host := "127.0.0.1"
		spec := runtime.LaunchSpec{
			ModelID: modelID, ModelPath: modelArg, Runtime: rt, Strategy: "single",
			Host: host, Port: port, ContextLength: mod.DefaultContext,
			EstimatedMemoryGB: required, EstimatedVRAMGB: required, EstimatedRAMGB: required,
		}
		if ov, ok := pol.ModelOverrideFor(modelID); ok {
			spec.Pinned = ov.Pinned
			spec.Priority = ov.Priority
		}
		if _, _, eerr := l.Supervisor.EnsureModel(ctx, spec); eerr != nil {
			if l.Progress != nil {
				l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "failed", Message: eerr.Error()})
			}
			return router.ColdStartLoadResult{ModelID: modelID, Pulled: pulled}, &router.ColdStartError{
				Code: "engine_launch_failed", Message: fmt.Sprintf("failed to launch %s for %q: %v", rt, modelID, eerr),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
				Remediation: []string{"ensure the engine binary is installed and on PATH", "mesh doctor --json", "mesh load " + modelID + " --dry-run"},
			}
		}
		// Bounded readiness wait for the newly launched local engine.
		addr := fmt.Sprintf("%s:%d", host, port)
		probe := l.Probe
		if probe == nil {
			probe = probeLocalEngineReady
		}
		waitDur := l.LoadTimeout
		if waitDur <= 0 {
			waitDur = 120 * time.Second
		}
		deadline := time.NewTimer(waitDur)
		defer deadline.Stop()
		tick := time.NewTicker(50 * time.Millisecond)
		defer tick.Stop()
		for {
			if probe(ctx, addr) {
				break
			}
			select {
			case <-ctx.Done():
				if l.Progress != nil {
					l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "failed", Message: "readiness wait canceled"})
				}
				return router.ColdStartLoadResult{ModelID: modelID, Pulled: pulled}, &router.ColdStartError{
					Code: "cold_start_timeout", Message: fmt.Sprintf("engine for %q did not become ready before request deadline", modelID),
					Status: http.StatusServiceUnavailable, Retryable: true, Err: router.ErrColdStartTimeout,
					Remediation: []string{"mesh status --json", "mesh doctor --json"},
				}
			case <-deadline.C:
				if l.Progress != nil {
					l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "failed", Message: "engine readiness timed out"})
				}
				return router.ColdStartLoadResult{ModelID: modelID, Pulled: pulled}, &router.ColdStartError{
					Code: "cold_start_timeout", Message: fmt.Sprintf("engine for %q did not become ready within %s", modelID, waitDur),
					Status: http.StatusServiceUnavailable, Retryable: true, Err: router.ErrColdStartTimeout,
					Remediation: []string{"mesh status --json", fmt.Sprintf("mesh load %s --execute", modelID)},
				}
			case <-tick.C:
			}
		}
	}
	if l.Progress != nil {
		l.Progress.Update(catalog.PullProgress{ModelID: modelID, Runtime: rt, Phase: "ready", Percent: 100, Message: "ready"})
	}
	// Update node loaded/downloaded state so router snapshots converge.
	if l.Store != nil {
		_ = l.Store.mutate(l.Manager, func() error {
			if cur, ok := l.Manager.Get(n.ID); ok {
				loaded := mergeUniqueStrings(cur.LoadedModels, []string{modelID})
				dl := mergeUniqueStrings(cur.DownloadedModels, []string{modelID})
				_, herr := l.Manager.Heartbeat(n.ID, cur.Hardware, cur.Runtimes)
				if herr != nil {
					return herr
				}
				_ = l.Manager.SetLoadedModels(n.ID, loaded)
				_ = l.Manager.SetDownloadedModels(n.ID, dl)
			}
			return nil
		})
	} else if cur, ok := l.Manager.Get(n.ID); ok {
		_, _ = l.Manager.Heartbeat(n.ID, cur.Hardware, cur.Runtimes)
		_ = l.Manager.SetLoadedModels(n.ID, mergeUniqueStrings(cur.LoadedModels, []string{modelID}))
		_ = l.Manager.SetDownloadedModels(n.ID, mergeUniqueStrings(cur.DownloadedModels, []string{modelID}))
	}
	msg := "model loaded on demand"
	if pulled {
		msg = "model gated-pulled and loaded on demand"
	}
	return router.ColdStartLoadResult{
		ModelID: modelID, Loaded: true, Pulled: pulled, Message: msg,
		Remediation: []string{"mesh status --json"},
	}, nil
}

func chooseColdStartRuntime(modelRTs, nodeRTs, allowed []string) string {
	allowedSet := map[string]bool{}
	for _, r := range allowed {
		allowedSet[strings.ToLower(strings.TrimSpace(r))] = true
	}
	has := func(list []string, rt string) bool {
		for _, x := range list {
			if strings.EqualFold(strings.TrimSpace(x), rt) {
				return true
			}
		}
		return false
	}
	candidates := modelRTs
	if len(candidates) == 0 {
		candidates = nodeRTs
	}
	for _, rt := range candidates {
		lr := strings.ToLower(strings.TrimSpace(rt))
		if lr == "" || lr == "mock" || lr == "rpc-server" {
			continue
		}
		if lr == "llama-server" || lr == "omlx" || lr == "vllm-mlx" || lr == "mlx-lm" || lr == "vllm" || lr == "sglang" || lr == "exo" || lr == "ollama" {
			if len(nodeRTs) > 0 && !has(nodeRTs, lr) {
				continue
			}
			if lr != "ollama" && len(allowedSet) > 0 && !allowedSet[lr] {
				continue
			}
			return lr
		}
	}
	// If node has no discovered runtimes, prefer the first allowed managed
	// runtime compatible with the model.
	if len(nodeRTs) == 0 {
		for _, rt := range candidates {
			lr := strings.ToLower(strings.TrimSpace(rt))
			if lr == "llama-server" || lr == "omlx" || lr == "vllm-mlx" || lr == "mlx-lm" || lr == "vllm" || lr == "sglang" || lr == "exo" {
				if len(allowedSet) == 0 || allowedSet[lr] {
					return lr
				}
			}
		}
	}
	return ""
}

func coldStartPort(nodeID, modelID string) int {
	var h uint32 = 2166136261
	for _, r := range nodeID + "\x00" + modelID {
		h ^= uint32(r)
		h *= 16777619
	}
	return 18200 + int(h%2000)
}

func probeLocalEngineReady(ctx context.Context, addr string) bool {
	client := &http.Client{Timeout: 300 * time.Millisecond, Transport: &http.Transport{
		Proxy:       nil,
		DialContext: policy.LocalOnlyDialContext(nil),
	}}
	for _, path := range []string{"/health", "/v1/models"} {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+addr+path, nil)
		if err != nil {
			continue
		}
		resp, err := client.Do(req)
		if err != nil {
			continue
		}
		ok := resp.StatusCode >= 200 && resp.StatusCode < 300
		if ok && path == "/v1/models" {
			var body struct {
				Data []map[string]any `json:"data"`
			}
			ok = json.NewDecoder(resp.Body).Decode(&body) == nil
		}
		_ = resp.Body.Close()
		if ok {
			return true
		}
	}
	return false
}

func (l *daemonColdStartLoader) ensureSidecarLoaded(ctx context.Context, kind, requestedModel string, pol *policy.Policy) (router.ColdStartLoadResult, error) {
	kind = strings.ToLower(strings.TrimSpace(kind))
	scCfg := pol.EffectiveSidecars()
	if !scCfg.KindEnabled(kind) {
		return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
			Code: "sidecar_disabled", Message: fmt.Sprintf("sidecar modality %q is disabled in policy.sidecars", kind),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartDisabled,
			Remediation: []string{fmt.Sprintf("mesh sidecars enable --%s --apply", kind), "mesh sidecars enable --all --apply"},
		}
	}
	n, exists := l.Manager.Get(l.NodeID)
	if !exists {
		return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
			Code: "local_node_missing", Message: fmt.Sprintf("local node %q is not enrolled", l.NodeID),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh auto --apply --json", "mesh status --json"},
		}
	}
	if n.State != node.StateApproved {
		return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
			Code: "local_node_not_approved", Message: fmt.Sprintf("local node %q is not approved (state=%s)", n.ID, n.State),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh approve " + n.ID + " --tags local,approved", "mesh status --json"},
		}
	}
	if pol.Overrides != nil {
		if no, ok := pol.Overrides.Nodes[n.ID]; ok && no.Disabled {
			return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
				Code: "local_node_disabled", Message: fmt.Sprintf("local node %q is disabled by policy override", n.ID),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
				Remediation: []string{"mesh override list --json"},
			}
		}
	}

	// Never auto-approve or launch onto an existing quarantined/non-approved
	// sidecar node record (regardless of quarantine reason).
	sidecarNodeID := "local-sidecar-" + kind
	if existing, ok := l.Manager.Get(sidecarNodeID); ok && existing.State != node.StateApproved {
		return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
			Code: "local_node_quarantined", Message: fmt.Sprintf("sidecar node %q is not approved (state=%s)", sidecarNodeID, existing.State),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"mesh approve " + sidecarNodeID + " --tags local,approved," + kind},
		}
	}

	// Resolve sidecar model, runtime, port, and pinning policy from PlanSidecars
	// across the fleet, and require that the placement targets this local node
	// (respecting manual node overrides and disabled-model overrides).
	var chosenSpec catalog.SidecarSpec
	var chosenRT string
	var chosenPort int
	var pinned bool
	if requestedModel != "" {
		if ov, ok := pol.ModelOverrideFor(requestedModel); ok && strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
			return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
				Code: "model_disabled", Message: fmt.Sprintf("sidecar model %q is disabled by policy override", requestedModel),
				Status: http.StatusForbidden, Err: router.ErrColdStartDisabled,
				Remediation: []string{"mesh override list --json"},
			}
		}
		if ov, ok := pol.ModelOverrideFor(requestedModel); ok && len(ov.Nodes) > 0 && ov.Nodes[0] != n.ID {
			return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
				Code: "sidecar_pinned_other_node", Message: fmt.Sprintf("sidecar model %q is pinned to node %q, not local node %q", requestedModel, ov.Nodes[0], n.ID),
				Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
				Remediation: []string{"mesh sidecars plan --json", "mesh override list --json"},
			}
		}
	}
	plan := catalog.PlanSidecars(l.Manager.List(), scCfg, pol.Overrides)
	for _, pl := range plan.Placements {
		if pl.Kind != kind {
			continue
		}
		if pl.NodeID != n.ID {
			continue
		}
		if requestedModel == "" || strings.EqualFold(pl.ModelID, requestedModel) {
			if sp, ok := catalog.LookupSidecar(pl.ModelID); ok {
				chosenSpec = sp
				chosenRT = pl.Runtime
				chosenPort = pl.DefaultPort
				pinned = pl.Pinned
				break
			}
		}
	}
	if chosenSpec.ID == "" && requestedModel != "" {
		// Allow explicitly requested built-in sidecar if it fits this local node
		// and isn't pinned elsewhere or disabled.
		if sp, ok := catalog.LookupSidecar(requestedModel); ok && sp.Kind == kind {
			if !sp.RequiresGPU || n.Hardware.VRAMTotalGB > 0 || n.Hardware.UnifiedMemory {
				chosenSpec = sp
				chosenRT = sp.PreferredEngine
				chosenPort = sp.DefaultPort
				if kind == catalog.SidecarImage {
					pinned = scCfg.PinImageEnabled()
				} else {
					pinned = scCfg.PinSidecarsEnabled()
				}
			}
		}
	}
	if chosenSpec.ID == "" {
		return router.ColdStartLoadResult{ModelID: requestedModel}, &router.ColdStartError{
			Code: "sidecar_unavailable", Message: fmt.Sprintf("no %s sidecar model fits local node %q", kind, n.ID),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartVRAMBudget,
			Remediation: []string{"mesh sidecars plan --json", "mesh doctor --json"},
		}
	}
	if ov, ok := pol.ModelOverrideFor(chosenSpec.ID); ok {
		if strings.EqualFold(strings.TrimSpace(ov.Strategy), "disabled") {
			return router.ColdStartLoadResult{ModelID: chosenSpec.ID}, &router.ColdStartError{
				Code: "model_disabled", Message: fmt.Sprintf("sidecar model %q is disabled by policy override", chosenSpec.ID),
				Status: http.StatusForbidden, Err: router.ErrColdStartDisabled,
				Remediation: []string{"mesh override list --json"},
			}
		}
		if ov.Runtime != "" {
			chosenRT = ov.Runtime
		}
		if ov.Pinned {
			pinned = true
		}
	}
	if chosenRT == "" {
		chosenRT = chosenSpec.PreferredEngine
	}
	if chosenPort <= 0 {
		chosenPort = chosenSpec.DefaultPort
	}
	if chosenPort < 1024 || chosenPort > 65535 {
		chosenPort = 18500
	}

	// If already running under Supervisor, ensure the sidecar node record exists and return.
	for _, mp := range l.Supervisor.Status().Processes {
		if strings.EqualFold(mp.ModelID, chosenSpec.ID) && mp.State == "running" {
			l.registerLocalSidecarNode(sidecarNodeID, kind, chosenSpec.ID, chosenRT, mp.Address, n.Hardware)
			return router.ColdStartLoadResult{
				ModelID: chosenSpec.ID, Loaded: true, AlreadyLoaded: true,
				Message: "sidecar already running locally",
			}, nil
		}
	}

	prio := "p2"
	if pinned {
		prio = "p0"
	}
	if ov, ok := pol.ModelOverrideFor(chosenSpec.ID); ok && strings.TrimSpace(ov.Priority) != "" {
		prio = strings.TrimSpace(ov.Priority)
	}

	host := "127.0.0.1"
	spec := runtime.LaunchSpec{
		ModelID:           chosenSpec.ID,
		Runtime:           chosenRT,
		Strategy:          "single",
		Host:              host,
		Port:              chosenPort,
		EstimatedMemoryGB: chosenSpec.RequiredMemGB,
		EstimatedVRAMGB:   chosenSpec.RequiredMemGB,
		EstimatedRAMGB:    chosenSpec.RequiredMemGB,
		Pinned:            pinned,
		Priority:          prio,
	}
	mp, _, eerr := l.Supervisor.EnsureModel(ctx, spec)
	if eerr != nil {
		return router.ColdStartLoadResult{ModelID: chosenSpec.ID}, &router.ColdStartError{
			Code: "engine_launch_failed", Message: fmt.Sprintf("failed to launch %s sidecar %q: %v", chosenRT, chosenSpec.ID, eerr),
			Status: http.StatusServiceUnavailable, Err: router.ErrColdStartFailed,
			Remediation: []string{"ensure the sidecar runtime binary is installed or run it locally", "mesh sidecars status --json"},
		}
	}

	addr := fmt.Sprintf("%s:%d", host, chosenPort)
	probe := l.Probe
	if probe == nil {
		probe = probeLocalEngineReady
	}
	waitDur := l.LoadTimeout
	if waitDur <= 0 {
		waitDur = 120 * time.Second
	}
	deadline := time.NewTimer(waitDur)
	defer deadline.Stop()
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for {
		if probe(ctx, addr) {
			break
		}
		select {
		case <-ctx.Done():
			return router.ColdStartLoadResult{ModelID: chosenSpec.ID}, &router.ColdStartError{
				Code: "cold_start_timeout", Message: fmt.Sprintf("sidecar %q did not become ready before request deadline", chosenSpec.ID),
				Status: http.StatusServiceUnavailable, Retryable: true, Err: router.ErrColdStartTimeout,
				Remediation: []string{"mesh sidecars status --json"},
			}
		case <-deadline.C:
			return router.ColdStartLoadResult{ModelID: chosenSpec.ID}, &router.ColdStartError{
				Code: "cold_start_timeout", Message: fmt.Sprintf("sidecar %q did not become ready within %s", chosenSpec.ID, waitDur),
				Status: http.StatusServiceUnavailable, Retryable: true, Err: router.ErrColdStartTimeout,
				Remediation: []string{"mesh sidecars status --json"},
			}
		case <-tick.C:
		}
	}

	l.registerLocalSidecarNode(sidecarNodeID, kind, chosenSpec.ID, chosenRT, mp.Address, n.Hardware)
	return router.ColdStartLoadResult{
		ModelID: chosenSpec.ID, Loaded: true,
		Message: fmt.Sprintf("%s sidecar loaded on demand", kind),
	}, nil
}

func (l *daemonColdStartLoader) registerLocalSidecarNode(sidecarNodeID, kind, modelID, rt, addrURL string, hw node.Hardware) {
	addr := strings.TrimPrefix(strings.TrimPrefix(strings.TrimSpace(addrURL), "http://"), "https://")
	if addr == "" {
		return
	}
	update := func() error {
		if cur, ok := l.Manager.Get(sidecarNodeID); ok {
			if cur.State != node.StateApproved {
				return nil
			}
			cur.Address = addr
			cur.Runtimes = mergeUniqueStrings(cur.Runtimes, []string{rt})
			cur.LoadedModels = mergeUniqueStrings(cur.LoadedModels, []string{modelID})
			_, _ = l.Manager.Enroll(cur)
			_ = l.Manager.SetLoadedModels(sidecarNodeID, cur.LoadedModels)
			return nil
		}
		if l.Policy != nil && !l.Policy.EffectiveSafety().AutoApproveLocalSelf {
			return nil
		}
		_, err := l.Manager.Enroll(node.Node{
			ID:           sidecarNodeID,
			Name:         sidecarNodeID,
			Address:      addr,
			Role:         "sidecar",
			Hardware:     hw,
			Runtimes:     []string{rt},
			LoadedModels: []string{modelID},
		})
		if err != nil {
			return err
		}
		_, err = l.Manager.Approve(sidecarNodeID, []string{"local", "approved", kind})
		return err
	}
	if l.Store != nil {
		_ = l.Store.mutate(l.Manager, update)
	} else {
		_ = update()
	}
}
