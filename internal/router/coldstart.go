package router

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// DefaultColdStartTimeout bounds how long a router request waits for an
// on-demand cold start before failing closed with a retryable timeout error.
const DefaultColdStartTimeout = 120 * time.Second

// Cold-start failure sentinels. Loaders can return these directly (optionally
// wrapped) or return a *ColdStartError carrying richer remediation text.
var (
	ErrColdStartDisabled    = errors.New("on-demand auto-load is disabled by policy.automation.auto_launch_engines")
	ErrColdStartTimeout     = errors.New("on-demand model readiness timed out")
	ErrColdStartFailed      = errors.New("on-demand model load failed")
	ErrColdStartDiskBudget  = errors.New("insufficient local disk budget for on-demand model pull")
	ErrColdStartVRAMBudget  = errors.New("insufficient local VRAM/RAM budget for on-demand model load")
	ErrColdStartPullBlocked = errors.New("model artifact is not local and auto_download is disabled or blocked")
)

// ColdStartLoadResult is returned by a ColdStartLoader after trying to make a
// runnable-but-unloaded catalog model ready on the cluster.
type ColdStartLoadResult struct {
	ModelID       string   `json:"model_id"`
	Loaded        bool     `json:"loaded"`
	Pulled        bool     `json:"pulled,omitempty"`
	AlreadyLoaded bool     `json:"already_loaded,omitempty"`
	Message       string   `json:"message,omitempty"`
	Remediation   []string `json:"remediation,omitempty"`
}

// ColdStartLoader is an optional daemon hook wired into router.Config. The
// router invokes it when a request targets a model that is runnable on cluster
// hardware (catalog runnable:true) but not yet loaded. Implementations should
// enforce local-only safety, gated pull (auto_download + disk budget), and
// engine launch policy.
type ColdStartLoader interface {
	EnsureModelLoaded(ctx context.Context, modelID string) (ColdStartLoadResult, error)
}

// ColdStartLoaderFunc adapts a function to ColdStartLoader.
type ColdStartLoaderFunc func(ctx context.Context, modelID string) (ColdStartLoadResult, error)

// EnsureModelLoaded implements ColdStartLoader.
func (f ColdStartLoaderFunc) EnsureModelLoaded(ctx context.Context, modelID string) (ColdStartLoadResult, error) {
	return f(ctx, modelID)
}

// ColdStartError lets a loader return an actionable, machine-readable
// fail-closed error without coupling the router to daemon internals.
type ColdStartError struct {
	Code        string   `json:"code"`
	Message     string   `json:"message"`
	Remediation []string `json:"remediation,omitempty"`
	Status      int      `json:"status,omitempty"`
	Retryable   bool     `json:"retryable,omitempty"`
	Err         error    `json:"-"`
}

// Error implements error.
func (e *ColdStartError) Error() string {
	if e == nil {
		return ""
	}
	if e.Message != "" {
		return e.Message
	}
	if e.Err != nil {
		return e.Err.Error()
	}
	if e.Code != "" {
		return e.Code
	}
	return ErrColdStartFailed.Error()
}

// Unwrap supports errors.Is/As classification.
func (e *ColdStartError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

type coldStartCall struct {
	done chan struct{}
	res  ColdStartLoadResult
	err  error
}

// ensureColdStart deduplicates concurrent cold-start requests for the same
// model via a singleflight call. The loader runs detached from any single
// request context (bounded by the configured readiness timeout) so one client
// disconnecting does not poison other waiters; each waiter still observes its
// own context cancellation and timeout.
func (s *Server) ensureColdStart(ctx context.Context, modelID string) (ColdStartLoadResult, error) {
	if s.coldStart == nil {
		return ColdStartLoadResult{}, ErrColdStartDisabled
	}
	timeout := s.coldStartTimeout
	if timeout <= 0 {
		timeout = DefaultColdStartTimeout
	}

	s.coldStartMu.Lock()
	if call, ok := s.coldStartInFlight[modelID]; ok {
		s.coldStartMu.Unlock()
		return awaitColdStart(ctx, call, timeout)
	}
	call := &coldStartCall{done: make(chan struct{})}
	s.coldStartInFlight[modelID] = call
	s.coldStartMu.Unlock()

	go func() {
		lctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		res, err := s.coldStart.EnsureModelLoaded(lctx, modelID)
		if res.ModelID == "" {
			res.ModelID = modelID
		}
		if err == nil && !res.Loaded {
			err = fmt.Errorf("%w: loader reported model %q not loaded", ErrColdStartFailed, modelID)
		}
		call.res = res
		call.err = err
		s.coldStartMu.Lock()
		if s.coldStartInFlight[modelID] == call {
			delete(s.coldStartInFlight, modelID)
		}
		s.coldStartMu.Unlock()
		close(call.done)
	}()
	return awaitColdStart(ctx, call, timeout)
}

func awaitColdStart(ctx context.Context, call *coldStartCall, timeout time.Duration) (ColdStartLoadResult, error) {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-call.done:
		return call.res, call.err
	case <-ctx.Done():
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return ColdStartLoadResult{}, fmt.Errorf("%w after %s: %v", ErrColdStartTimeout, timeout, ctx.Err())
		}
		return ColdStartLoadResult{}, ctx.Err()
	case <-timer.C:
		return ColdStartLoadResult{}, fmt.Errorf("%w after %s", ErrColdStartTimeout, timeout)
	}
}

// maybeColdStartAutoLoad checks whether a request targets a runnable catalog
// model that is not loaded, and if so invokes the configured on-demand loader
// (singleflighted per model) before routing continues. It returns true when it
// has already written a fail-closed error response.
func (s *Server) maybeColdStartAutoLoad(w http.ResponseWriter, r *http.Request, snap *FleetSnapshot, model, laneName, endpoint string, start time.Time) bool {
	model = strings.TrimSpace(model)
	if model == "" || model == "auto" {
		return false
	}
	rm, found := findRunnableModel(*snap, model)
	if !found || rm.Loaded {
		return false
	}
	// Preserve backwards-compatible routing when no loader hook is wired (for
	// example standalone router tests or embedders that manage upstreams
	// themselves). The daemon always wires a loader when cold start is managed.
	if s.coldStart == nil {
		return false
	}

	details := map[string]any{
		"model":               model,
		"lane":                laneName,
		"local_only":          true,
		"runnable":            true,
		"loaded":              false,
		"downloaded":          rm.Downloaded,
		"required_memory_gb":  rm.RequiredMemoryGB,
		"disk_requirement_gb": rm.DiskRequirementGB,
	}

	if !s.Policy().EffectiveAutomation().AutoLaunchEngines {
		s.metrics.bumpError("no_capacity")
		s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: s.Policy().Lanes[laneName].DefaultCapability, Status: http.StatusServiceUnavailable, LatencyMs: time.Since(start).Milliseconds()})
		WriteError(w, http.StatusServiceUnavailable, ErrorPayload{
			Code:      "auto_load_disabled",
			Message:   fmt.Sprintf("model %q is runnable on cluster hardware but not loaded, and policy.automation.auto_launch_engines is false", model),
			Component: "router-coldstart",
			Remediation: []string{
				"set policy.automation.auto_launch_engines=true to allow on-demand cold-start loads",
				fmt.Sprintf("mesh load %s --execute", model),
				"mesh load " + model + " --dry-run",
				"mesh status --json",
			},
			Details: details,
		})
		return true
	}

	res, err := s.ensureColdStart(r.Context(), model)
	if err != nil {
		status, payload := coldStartErrorPayload(model, err, res, details)
		s.metrics.bumpError("no_capacity")
		s.metrics.record(RequestRecord{At: time.Now().UTC(), Lane: laneName, Capability: s.Policy().Lanes[laneName].DefaultCapability, Status: status, LatencyMs: time.Since(start).Milliseconds()})
		WriteError(w, status, payload)
		return true
	}
	*snap = s.provider.Snapshot()
	return false
}

func findRunnableModel(snap FleetSnapshot, modelID string) (RunnableModel, bool) {
	for _, m := range snap.Runnable {
		if m.ID == modelID {
			return m, true
		}
	}
	return RunnableModel{}, false
}

func coldStartErrorPayload(modelID string, err error, res ColdStartLoadResult, details map[string]any) (int, ErrorPayload) {
	status := http.StatusServiceUnavailable
	code := "cold_start_failed"
	component := "router-coldstart"
	message := fmt.Sprintf("on-demand load for model %q failed: %v", modelID, err)
	remediation := []string{
		fmt.Sprintf("mesh load %s --execute", modelID),
		fmt.Sprintf("mesh load %s --dry-run", modelID),
		"mesh doctor --json",
	}
	retryable := false

	var cse *ColdStartError
	var customRemediation []string
	if errors.As(err, &cse) {
		if cse.Status >= 400 {
			status = cse.Status
		}
		if cse.Code != "" {
			code = cse.Code
		}
		if cse.Message != "" {
			message = cse.Message
		}
		if len(cse.Remediation) > 0 {
			customRemediation = append([]string(nil), cse.Remediation...)
		}
		retryable = cse.Retryable
	}

	switch {
	case errors.Is(err, ErrColdStartDisabled):
		status = http.StatusServiceUnavailable
		code = "auto_load_disabled"
		message = fmt.Sprintf("model %q is runnable on cluster hardware but not loaded, and on-demand auto-load is disabled", modelID)
		remediation = []string{
			"set policy.automation.auto_launch_engines=true to allow on-demand cold-start loads",
			fmt.Sprintf("mesh load %s --execute", modelID),
			"mesh status --json",
		}
	case errors.Is(err, ErrColdStartTimeout) || errors.Is(err, context.DeadlineExceeded):
		status = http.StatusGatewayTimeout
		code = "cold_start_timeout"
		message = fmt.Sprintf("on-demand readiness timeout waiting for model %q: %v", modelID, err)
		retryable = true
		remediation = []string{
			"retry with a larger deadline or increase policy.scheduler.default_timeout_s",
			"mesh status --json",
			fmt.Sprintf("mesh load %s --execute", modelID),
			"mesh inspect --json",
		}
	case errors.Is(err, ErrColdStartDiskBudget):
		status = http.StatusInsufficientStorage
		code = "cold_start_disk_budget_exhausted"
		message = fmt.Sprintf("cannot cold-start model %q: %v", modelID, err)
		remediation = []string{
			"free local disk space or raise safety disk_budget_gb/max_disk_gb on the target node",
			"set policy.automation.auto_download=true and automation.auto_pull=true only when disk budget allows",
			"mesh pull " + modelID + " --dry-run",
			"mesh nodes --json",
		}
	case errors.Is(err, ErrColdStartVRAMBudget):
		status = http.StatusServiceUnavailable
		code = "cold_start_vram_budget_exhausted"
		message = fmt.Sprintf("cannot cold-start model %q: %v", modelID, err)
		remediation = []string{
			"free VRAM/RAM by stopping idle models or lower context length",
			"approve additional local nodes or enable sharding across peers",
			"mesh load " + modelID + " --dry-run",
			"mesh status --json",
		}
	case errors.Is(err, ErrColdStartPullBlocked):
		status = http.StatusConflict
		code = "cold_start_auto_download_disabled"
		message = fmt.Sprintf("cannot cold-start model %q: %v", modelID, err)
		remediation = []string{
			"pull the model explicitly with `mesh pull " + modelID + "`",
			"or enable policy.automation.auto_download=true with sufficient disk_budget_gb",
			"mesh doctor --json",
		}
	case errors.Is(err, context.Canceled):
		status = http.StatusRequestTimeout
		code = "cold_start_canceled"
		message = fmt.Sprintf("request canceled while waiting for model %q cold start", modelID)
		retryable = true
	}

	// Loader-provided remediation augments/replaces defaults when present.
	if len(customRemediation) > 0 {
		remediation = customRemediation
	}
	if len(res.Remediation) > 0 {
		remediation = append([]string(nil), res.Remediation...)
	}
	details = cloneDetails(details)
	details["auto_launch_engines"] = true
	if res.Pulled {
		details["pulled"] = true
	}
	if res.AlreadyLoaded {
		details["already_loaded"] = true
	}
	if res.Message != "" {
		details["loader_message"] = res.Message
	}
	return status, ErrorPayload{
		Code:        code,
		Message:     message,
		Component:   component,
		Remediation: remediation,
		Details:     details,
		Retryable:   retryable,
	}
}

func cloneDetails(in map[string]any) map[string]any {
	out := make(map[string]any, len(in)+4)
	for k, v := range in {
		out[k] = v
	}
	return out
}
