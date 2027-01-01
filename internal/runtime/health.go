package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// Active health probing and proactive drain errors.
var (
	ErrDrainTimeout = errors.New("graceful drain timed out with active requests")
)

// HardwarePowerState is the live battery/lid snapshot used to proactively
// drain local engines before a laptop sleeps or unplugs.
type HardwarePowerState struct {
	OnBattery  bool
	LidClosed  bool
	BatteryPct float64
}

// HealthProbeTarget identifies one managed or discovered engine endpoint to
// probe. Endpoint must be local-only (loopback, private LAN, or Tailscale).
type HealthProbeTarget struct {
	NodeID   string `json:"node_id,omitempty"`
	ModelID  string `json:"model_id,omitempty"`
	Runtime  string `json:"runtime,omitempty"`
	Endpoint string `json:"endpoint"`
	PID      int    `json:"pid,omitempty"`
	Local    bool   `json:"local,omitempty"`
}

// EngineHealth is the latest active health probe result for one engine.
type EngineHealth struct {
	NodeID      string    `json:"node_id,omitempty"`
	ModelID     string    `json:"model_id,omitempty"`
	Runtime     string    `json:"runtime,omitempty"`
	Endpoint    string    `json:"endpoint,omitempty"`
	Healthy     bool      `json:"healthy"`
	State       string    `json:"state"`
	Reason      string    `json:"reason,omitempty"`
	Failures    int       `json:"failures,omitempty"`
	StatusCode  int       `json:"status_code,omitempty"`
	FreeVRAMGB  float64   `json:"free_vram_gb,omitempty"`
	LatencyMs   int64     `json:"latency_ms,omitempty"`
	CheckedAt   time.Time `json:"checked_at,omitempty"`
	ManualDrain bool      `json:"manual_drain,omitempty"`
}

// ProactiveDrainCallback is invoked when the active health probe transitions
// an engine to draining/unhealthy so the daemon/router can stop new traffic.
type ProactiveDrainCallback func(EngineHealth)

// ProbeBackends actively probes each target over HTTP (/health with /v1/models
// fallback), checks PID liveness, detects OOM responses and low free VRAM,
// and proactively marks managed engines draining/unhealthy in the supervisor.
func (s *Supervisor) ProbeBackends(ctx context.Context, targets []HealthProbeTarget) []EngineHealth {
	if s == nil {
		return nil
	}
	cfg := s.probeConfig()
	hw, hasHW := HardwarePowerState{}, false
	if cfg.HardwareHealth != nil {
		hw = cfg.HardwareHealth()
		hasHW = true
	}
	// Managed engines are included automatically so every supervised process
	// is checked even when the caller only passes discovered endpoints.
	seen := map[string]bool{}
	all := make([]HealthProbeTarget, 0, len(targets)+4)
	for _, t := range targets {
		key := strings.TrimSpace(t.Endpoint) + "|" + strings.TrimSpace(t.ModelID)
		if !seen[key] {
			seen[key] = true
			all = append(all, t)
		}
	}
	s.mu.Lock()
	for id, mp := range s.procs {
		key := strings.TrimSpace(mp.Address) + "|" + id
		if seen[key] {
			continue
		}
		seen[key] = true
		all = append(all, HealthProbeTarget{
			ModelID: id, Runtime: mp.Runtime, Endpoint: mp.Address, PID: mp.PID, Local: true,
		})
	}
	s.mu.Unlock()

	results := make([]EngineHealth, 0, len(all))
	for _, target := range all {
		res := s.probeOne(ctx, cfg, target, hw, hasHW)
		results = append(results, res)
		s.recordHealthResult(res)
	}
	sort.Slice(results, func(i, j int) bool {
		if results[i].ModelID != results[j].ModelID {
			return results[i].ModelID < results[j].ModelID
		}
		return results[i].Endpoint < results[j].Endpoint
	})
	return results
}

// ProbeEngineHealth proactively probes all currently managed supervisor
// processes (HTTP health endpoint, PID liveness, free VRAM, and battery/lid).
func (s *Supervisor) ProbeEngineHealth(ctx context.Context) []EngineHealth {
	return s.ProbeBackends(ctx, nil)
}

// StartHealthProbe starts the periodic active health probe loop. targetsFn is
// called each cycle and should return discovered local/LAN engine endpoints.
// The loop stops when ctx is canceled or the supervisor is Closed.
func (s *Supervisor) StartHealthProbe(ctx context.Context, targetsFn func() []HealthProbeTarget, onDrain ProactiveDrainCallback) {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.healthStarted {
		s.mu.Unlock()
		return
	}
	s.healthStarted = true
	s.mu.Unlock()

	cfg := s.probeConfig()
	run := func() {
		var extra []HealthProbeTarget
		if targetsFn != nil {
			extra = targetsFn()
		}
		results := s.ProbeBackends(ctx, extra)
		if onDrain != nil {
			for _, r := range results {
				if !r.Healthy && (r.State == string(HealthStateDraining) || r.State == string(HealthStateUnhealthy)) {
					onDrain(r)
				}
			}
		}
	}
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		run()
		t := time.NewTicker(cfg.Interval)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-s.stopCh:
				return
			case <-t.C:
				run()
			}
		}
	}()
}

func (s *Supervisor) probeConfig() ProbeConfig {
	cfg := ProbeConfig{
		Interval:       s.cfg.HealthProbeInterval,
		Timeout:        s.cfg.HealthProbeTimeout,
		FailThreshold:  s.cfg.HealthFailThreshold,
		MinFreeVRAMGB:  s.cfg.MinFreeVRAMGB,
		HardwareHealth: s.cfg.HardwareHealth,
		PIDAlive:       s.cfg.HealthPIDAlive,
	}
	if cfg.Interval <= 0 {
		cfg.Interval = 5 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = time.Second
	}
	if cfg.FailThreshold <= 0 {
		cfg.FailThreshold = 1
	}
	return cfg
}

// ProbeConfig is the resolved active health probing configuration.
type ProbeConfig struct {
	Interval       time.Duration
	Timeout        time.Duration
	FailThreshold  int
	MinFreeVRAMGB  float64
	HardwareHealth func() HardwarePowerState
	// PIDAlive optionally overrides the process liveness check (tests).
	PIDAlive func(int) bool
}

// EngineHealthState values.
type EngineHealthState string

const (
	HealthStateHealthy   EngineHealthState = "healthy"
	HealthStateDraining  EngineHealthState = "draining"
	HealthStateUnhealthy EngineHealthState = "unhealthy"
)

// Health of a model (latest probe result); returns false when unknown.
func (s *Supervisor) Health(modelID string) (EngineHealth, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	h, ok := s.health[modelID]
	return h, ok
}

// IsDraining reports whether a managed engine is currently marked draining or
// unhealthy and should not receive new user traffic.
func (s *Supervisor) IsDraining(modelID string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if mp, ok := s.procs[modelID]; ok && (mp.Draining || mp.State == "draining" || mp.State == "unhealthy") {
		return true
	}
	if h, ok := s.health[modelID]; ok && !h.Healthy {
		return true
	}
	return false
}

func (s *Supervisor) probeOne(ctx context.Context, cfg ProbeConfig, target HealthProbeTarget, hw HardwarePowerState, hasHW bool) EngineHealth {
	res := EngineHealth{
		NodeID: target.NodeID, ModelID: target.ModelID, Runtime: target.Runtime,
		Endpoint: target.Endpoint, CheckedAt: time.Now().UTC(), State: string(HealthStateHealthy),
	}
	if target.ModelID == "" {
		res.ModelID = target.Endpoint
	}
	// Battery/lid state proactively drains local workloads before user traffic
	// reaches a node that is about to sleep.
	if target.Local || target.PID > 0 {
		if hasHW && hw.LidClosed {
			res.Healthy = false
			res.State = string(HealthStateDraining)
			res.Reason = "lid_closed"
			return res
		}
		if hasHW && hw.OnBattery {
			res.Healthy = false
			res.State = string(HealthStateDraining)
			res.Reason = "on_battery"
			return res
		}
	}
	// PID liveness check for managed process targets.
	if target.PID > 0 {
		alive := processAlive
		if cfg.PIDAlive != nil {
			alive = cfg.PIDAlive
		}
		if !alive(target.PID) {
			res.Healthy = false
			res.State = string(HealthStateUnhealthy)
			res.Reason = "pid_not_running"
			return res
		}
	}
	endpoint := strings.TrimSpace(target.Endpoint)
	if endpoint == "" {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = "missing_endpoint"
		return res
	}
	if !strings.Contains(endpoint, "://") {
		endpoint = "http://" + endpoint
	}
	endpoint = strings.TrimRight(endpoint, "/")
	if err := policy.ValidateEndpoint(endpoint); err != nil {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = "endpoint_rejected: " + err.Error()
		return res
	}
	client := &http.Client{
		Timeout: cfg.Timeout,
		Transport: &http.Transport{
			Proxy:                 nil,
			DisableKeepAlives:     true,
			DialContext:           policy.LocalOnlyDialContext(&net.Dialer{Timeout: cfg.Timeout}),
			ResponseHeaderTimeout: cfg.Timeout,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	pctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	start := time.Now()
	status, body, err := probeHTTP(pctx, client, endpoint+"/health")
	if err == nil && (status == http.StatusNotFound || status == http.StatusMethodNotAllowed) {
		status, body, err = probeHTTP(pctx, client, endpoint+"/v1/models")
	}
	res.LatencyMs = time.Since(start).Milliseconds()
	res.StatusCode = status
	if err != nil {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = "health_probe_failed: " + err.Error()
		return res
	}
	if status == http.StatusInsufficientStorage || status == 507 {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = "oom"
		return res
	}
	lower := strings.ToLower(string(body))
	if strings.Contains(lower, "out of memory") || strings.Contains(lower, "cuda error: oom") || strings.Contains(lower, `"oom"`) || strings.Contains(lower, `"state":"oom"`) {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = "oom"
		return res
	}
	if status < 200 || status >= 300 {
		res.Healthy = false
		res.State = string(HealthStateUnhealthy)
		res.Reason = fmt.Sprintf("health_status_%d", status)
		return res
	}
	if strings.Contains(lower, `"status":"unhealthy"`) || strings.Contains(lower, `"healthy":false`) {
		res.Healthy = false
		res.State = string(HealthStateDraining)
		res.Reason = "engine_reported_unhealthy"
		return res
	}
	if v, ok := parseFreeVRAMGB(body); ok {
		res.FreeVRAMGB = v
		if cfg.MinFreeVRAMGB > 0 && v < cfg.MinFreeVRAMGB {
			res.Healthy = false
			res.State = string(HealthStateDraining)
			res.Reason = fmt.Sprintf("low_free_vram: %.2fGB < %.2fGB", v, cfg.MinFreeVRAMGB)
			return res
		}
	}
	res.Healthy = true
	return res
}

func probeHTTP(ctx context.Context, client *http.Client, url string) (int, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, rerr := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if rerr != nil {
		return resp.StatusCode, body, rerr
	}
	return resp.StatusCode, body, nil
}

func parseFreeVRAMGB(body []byte) (float64, bool) {
	var obj map[string]any
	if err := json.Unmarshal(body, &obj); err != nil {
		return 0, false
	}
	for _, key := range []string{"free_vram_gb", "vram_free_gb", "available_vram_gb", "free_vram"} {
		if v, ok := numericValue(obj[key]); ok {
			return v, true
		}
	}
	return 0, false
}

func numericValue(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}

func (s *Supervisor) recordHealthResult(res EngineHealth) {
	s.mu.Lock()
	defer s.mu.Unlock()
	key := res.ModelID
	if key == "" {
		key = res.Endpoint
	} else if res.Endpoint != "" {
		// Isolate discovered external endpoints that happen to share a ModelID
		// with a managed process so they cannot overwrite or clear the managed
		// process's health or drain state.
		if mp, ok := s.procs[key]; ok && mp.Address != "" {
			if !strings.EqualFold(strings.TrimRight(mp.Address, "/"), strings.TrimRight(res.Endpoint, "/")) {
				key = strings.TrimRight(res.Endpoint, "/") + "|" + res.ModelID
			}
		}
	}
	if s.healthFailures == nil {
		s.healthFailures = map[string]int{}
	}
	prev, hadPrev := s.health[key]
	if prev.ManualDrain {
		res.ManualDrain = true
	}
	if res.Healthy {
		if hadPrev && prev.ManualDrain {
			// Manual/operator drain is sticky until explicit UndrainModel.
			return
		}
		delete(s.health, key)
		delete(s.healthFailures, key)
		if mp, ok := s.procs[key]; ok {
			if mp.Draining || mp.State == "draining" || mp.State == "unhealthy" {
				// The engine recovered from a probe-induced drain; only clear
				// automatic drains (manual drain keeps ManualDrain=true above).
				mp.Draining = false
				mp.DrainReason = ""
				mp.State = "running"
				s.notifyActiveChangedLocked()
			}
		}
		return
	}
	failures := s.healthFailures[key] + 1
	if prev.Failures+1 > failures {
		failures = prev.Failures + 1
	}
	s.healthFailures[key] = failures
	res.Failures = failures
	res.CheckedAt = time.Now().UTC()
	// Fail closed once consecutive probe failures reach HealthFailThreshold
	// (default 1) so traffic is diverted proactively before hitting a dead engine.
	if res.Failures >= s.cfg.HealthFailThreshold {
		s.health[key] = res
		if mp, ok := s.procs[key]; ok {
			mp.State = res.State
			mp.Draining = true
			mp.DrainReason = res.Reason
			s.notifyActiveChangedLocked()
		}
	}
}

// MarkDraining marks a managed model draining so no new requests are routed
// to it. Active requests are allowed to finish (see DrainGraceful/WaitInFlight).
func (s *Supervisor) MarkDraining(modelID, reason string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	mp, ok := s.procs[modelID]
	if !ok {
		return false
	}
	mp.Draining = true
	mp.State = "draining"
	mp.DrainReason = reason
	h := s.health[modelID]
	h.ModelID = modelID
	h.Healthy = false
	h.State = string(HealthStateDraining)
	h.Reason = reason
	h.ManualDrain = true
	h.CheckedAt = time.Now().UTC()
	s.health[modelID] = h
	s.notifyActiveChangedLocked()
	return true
}

// UndrainModel clears a draining/unhealthy marker so the model can accept
// traffic again after an operator check or successful health probe.
func (s *Supervisor) UndrainModel(modelID string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	mp, ok := s.procs[modelID]
	if !ok {
		return false
	}
	mp.Draining = false
	mp.DrainReason = ""
	if mp.State == "draining" || mp.State == "unhealthy" {
		mp.State = "running"
	}
	delete(s.health, modelID)
	s.notifyActiveChangedLocked()
	return true
}

func (s *Supervisor) notifyActiveChangedLocked() {
	close(s.activeChanged)
	s.activeChanged = make(chan struct{})
}
