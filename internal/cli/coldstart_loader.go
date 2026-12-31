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
			Remediation: []string{"start/install a supported engine (llama-server, vllm-mlx, mlx-lm, vllm, sglang, exo)", "mesh doctor --json", "mesh bootstrap --json"},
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

		port := coldStartPort(n.ID)
		host := "127.0.0.1"
		spec := runtime.LaunchSpec{
			ModelID: modelID, ModelPath: modelArg, Runtime: rt, Strategy: "single",
			Host: host, Port: port, ContextLength: mod.DefaultContext,
			EstimatedMemoryGB: required, EstimatedVRAMGB: required, EstimatedRAMGB: required,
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
		if lr == "llama-server" || lr == "vllm-mlx" || lr == "mlx-lm" || lr == "vllm" || lr == "sglang" || lr == "exo" || lr == "ollama" {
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
			if lr == "llama-server" || lr == "vllm-mlx" || lr == "mlx-lm" || lr == "vllm" || lr == "sglang" || lr == "exo" {
				if len(allowedSet) == 0 || allowedSet[lr] {
					return lr
				}
			}
		}
	}
	return ""
}

func coldStartPort(nodeID string) int {
	var h uint32 = 2166136261
	for _, r := range nodeID {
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
		ok := resp.StatusCode >= 200 && resp.StatusCode < 500
		if path == "/v1/models" && resp.StatusCode >= 200 && resp.StatusCode < 300 {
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
