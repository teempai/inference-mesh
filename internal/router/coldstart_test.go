package router

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

func coldStartTestSnapshot(loaded bool) FleetSnapshot {
	n := NodeView{
		ID: "node-a", URL: "http://127.0.0.1:8101", State: "approved",
		Tags: []string{"local", "approved", "low_latency"}, Roles: []string{"gpu_node"},
		Capabilities: []string{"fast", "reasoning", "code", "auto"},
		Models:       []string{"cold-model", "always-loaded"},
		Healthy:      true,
	}
	return FleetSnapshot{
		Nodes: []NodeView{n},
		Runnable: []RunnableModel{
			{
				ID: "cold-model", Capabilities: []string{"reasoning", "code", "auto"},
				RequiredMemoryGB: 8, EstimatedTokPerSec: 90, Strategy: "single",
				EligibleNodes: []string{"node-a"}, DiskRequirementGB: 5,
				Downloaded: true, Loaded: loaded,
			},
			{
				ID: "always-loaded", Capabilities: []string{"reasoning", "fast", "auto"},
				RequiredMemoryGB: 4, EstimatedTokPerSec: 120, Strategy: "single",
				EligibleNodes: []string{"node-a"}, DiskRequirementGB: 3,
				Downloaded: true, Loaded: true,
			},
		},
		GeneratedAt: time.Unix(1700000000, 0).UTC(),
	}
}

func coldStartPolicy(autoLaunch bool) *Policy {
	p := DefaultPolicy()
	p.Automation = &policy.AutomationConfig{AutoLaunchEngines: autoLaunch}
	return p
}

func doColdStartRequest(s *Server, model string) *httptest.ResponseRecorder {
	body := `{"model":"` + model + `","messages":[{"role":"user","content":"hello"}]}`
	req := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	return rec
}

func decodeErrorPayload(t *testing.T, rec *httptest.ResponseRecorder) ErrorPayload {
	t.Helper()
	var env ErrorEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
		t.Fatalf("decode error envelope: %v body=%s", err, rec.Body.String())
	}
	return env.Error
}

func TestColdStartAutoLoadSingleflightConcurrentDedup(t *testing.T) {
	up := &mockUpstream{}
	prov := NewStaticProvider(coldStartTestSnapshot(false))
	var calls atomic.Int32
	loader := ColdStartLoaderFunc(func(ctx context.Context, modelID string) (ColdStartLoadResult, error) {
		calls.Add(1)
		// Hold the single load long enough for every concurrent request to join.
		select {
		case <-time.After(150 * time.Millisecond):
		case <-ctx.Done():
			return ColdStartLoadResult{ModelID: modelID}, ctx.Err()
		}
		prov.Set(coldStartTestSnapshot(true))
		return ColdStartLoadResult{ModelID: modelID, Loaded: true}, nil
	})
	s, err := NewServer(Config{
		Policy:           coldStartPolicy(true),
		Provider:         prov,
		Upstream:         up,
		ColdStartLoader:  loader,
		ColdStartTimeout: 2 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}

	const n = 8
	start := make(chan struct{})
	var ready sync.WaitGroup
	ready.Add(n)
	recs := make([]*httptest.ResponseRecorder, n)
	var wg sync.WaitGroup
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func(idx int) {
			defer wg.Done()
			ready.Done()
			<-start
			recs[idx] = doColdStartRequest(s, "cold-model")
		}(i)
	}
	ready.Wait()
	close(start)
	wg.Wait()

	for i, rec := range recs {
		if rec.Code != http.StatusOK {
			t.Fatalf("request %d: expected 200 after cold start, got %d body=%s", i, rec.Code, rec.Body.String())
		}
		if !strings.Contains(rec.Body.String(), `"content":"ok"`) {
			t.Fatalf("request %d: expected upstream response body, got %s", i, rec.Body.String())
		}
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("expected exactly 1 deduplicated loader call, got %d", got)
	}
	if got := up.callCount(); got != n {
		t.Fatalf("expected %d upstream inference calls, got %d", n, got)
	}
	// Snapshot refresh after successful load must expose loaded:true.
	snap := prov.Snapshot()
	rm, ok := findRunnableModel(snap, "cold-model")
	if !ok || !rm.Loaded {
		t.Fatalf("expected refreshed snapshot loaded=true, got ok=%v model=%+v", ok, rm)
	}
}

func TestColdStartAutoLoadDisabledFailClosed(t *testing.T) {
	up := &mockUpstream{}
	prov := NewStaticProvider(coldStartTestSnapshot(false))
	var calls atomic.Int32
	loader := ColdStartLoaderFunc(func(_ context.Context, modelID string) (ColdStartLoadResult, error) {
		calls.Add(1)
		return ColdStartLoadResult{ModelID: modelID, Loaded: true}, nil
	})
	s, err := NewServer(Config{
		Policy:          coldStartPolicy(false),
		Provider:        prov,
		Upstream:        up,
		ColdStartLoader: loader,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	rec := doColdStartRequest(s, "cold-model")
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 fail-closed when auto-load disabled, got %d body=%s", rec.Code, rec.Body.String())
	}
	payload := decodeErrorPayload(t, rec)
	if payload.Code != "auto_load_disabled" {
		t.Fatalf("expected auto_load_disabled code, got %q", payload.Code)
	}
	if len(payload.Remediation) == 0 || !strings.Contains(strings.Join(payload.Remediation, " "), "auto_launch_engines") {
		t.Fatalf("expected actionable auto_launch_engines remediation, got %v", payload.Remediation)
	}
	if payload.Details["local_only"] != true || payload.Details["model"] != "cold-model" {
		t.Fatalf("expected local_only/model details, got %+v", payload.Details)
	}
	if calls.Load() != 0 || up.callCount() != 0 {
		t.Fatalf("disabled auto-load must never call loader or upstream: loader=%d upstream=%d", calls.Load(), up.callCount())
	}
}

func TestColdStartOnDemandTimeoutFailClosed(t *testing.T) {
	up := &mockUpstream{}
	prov := NewStaticProvider(coldStartTestSnapshot(false))
	var calls atomic.Int32
	loader := ColdStartLoaderFunc(func(ctx context.Context, modelID string) (ColdStartLoadResult, error) {
		calls.Add(1)
		<-ctx.Done()
		return ColdStartLoadResult{ModelID: modelID}, ctx.Err()
	})
	s, err := NewServer(Config{
		Policy:           coldStartPolicy(true),
		Provider:         prov,
		Upstream:         up,
		ColdStartLoader:  loader,
		ColdStartTimeout: 80 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	started := time.Now()
	rec := doColdStartRequest(s, "cold-model")
	if elapsed := time.Since(started); elapsed > 2*time.Second {
		t.Fatalf("bounded cold-start timeout not honored: elapsed=%s", elapsed)
	}
	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 timeout fail-closed, got %d body=%s", rec.Code, rec.Body.String())
	}
	payload := decodeErrorPayload(t, rec)
	if payload.Code != "cold_start_timeout" || !payload.Retryable {
		t.Fatalf("expected retryable cold_start_timeout, got %+v", payload)
	}
	if len(payload.Remediation) == 0 {
		t.Fatalf("expected timeout remediation")
	}
	if calls.Load() != 1 || up.callCount() != 0 {
		t.Fatalf("expected 1 loader call and 0 upstream calls, got loader=%d upstream=%d", calls.Load(), up.callCount())
	}
}

func TestColdStartAutoLoadBudgetErrorsFailClosed(t *testing.T) {
	cases := []struct {
		name         string
		err          error
		wantStatus   int
		wantCode     string
		wantRemedial string
	}{
		{
			name:         "disk_budget",
			err:          ErrColdStartDiskBudget,
			wantStatus:   http.StatusInsufficientStorage,
			wantCode:     "cold_start_disk_budget_exhausted",
			wantRemedial: "disk",
		},
		{
			name:         "vram_budget",
			err:          ErrColdStartVRAMBudget,
			wantStatus:   http.StatusServiceUnavailable,
			wantCode:     "cold_start_vram_budget_exhausted",
			wantRemedial: "VRAM",
		},
		{
			name:         "auto_download_blocked",
			err:          ErrColdStartPullBlocked,
			wantStatus:   http.StatusConflict,
			wantCode:     "cold_start_auto_download_disabled",
			wantRemedial: "mesh pull",
		},
		{
			name:         "generic_failure",
			err:          errors.New("engine binary unavailable"),
			wantStatus:   http.StatusServiceUnavailable,
			wantCode:     "cold_start_failed",
			wantRemedial: "mesh load",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			up := &mockUpstream{}
			prov := NewStaticProvider(coldStartTestSnapshot(false))
			loader := ColdStartLoaderFunc(func(_ context.Context, modelID string) (ColdStartLoadResult, error) {
				return ColdStartLoadResult{ModelID: modelID, Loaded: false}, tc.err
			})
			s, err := NewServer(Config{
				Policy:          coldStartPolicy(true),
				Provider:        prov,
				Upstream:        up,
				ColdStartLoader: loader,
			})
			if err != nil {
				t.Fatalf("NewServer: %v", err)
			}
			rec := doColdStartRequest(s, "cold-model")
			if rec.Code != tc.wantStatus {
				t.Fatalf("expected status %d, got %d body=%s", tc.wantStatus, rec.Code, rec.Body.String())
			}
			payload := decodeErrorPayload(t, rec)
			if payload.Code != tc.wantCode {
				t.Fatalf("expected code %q, got %q", tc.wantCode, payload.Code)
			}
			if len(payload.Remediation) == 0 || !strings.Contains(strings.Join(payload.Remediation, " "), tc.wantRemedial) {
				t.Fatalf("expected remediation containing %q, got %v", tc.wantRemedial, payload.Remediation)
			}
			if up.callCount() != 0 {
				t.Fatalf("budget failure must fail closed before upstream, got %d calls", up.callCount())
			}
		})
	}
}

func TestColdStartAutoLoadCustomErrorRemediation(t *testing.T) {
	up := &mockUpstream{}
	prov := NewStaticProvider(coldStartTestSnapshot(false))
	loader := ColdStartLoaderFunc(func(_ context.Context, modelID string) (ColdStartLoadResult, error) {
		return ColdStartLoadResult{ModelID: modelID, Remediation: []string{"free space under /models", "retry cold-model"}},
			&ColdStartError{Code: "cold_start_disk_budget_exhausted", Err: ErrColdStartDiskBudget}
	})
	s, err := NewServer(Config{
		Policy:          coldStartPolicy(true),
		Provider:        prov,
		Upstream:        up,
		ColdStartLoader: loader,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	rec := doColdStartRequest(s, "cold-model")
	if rec.Code != http.StatusInsufficientStorage {
		t.Fatalf("expected 507, got %d body=%s", rec.Code, rec.Body.String())
	}
	payload := decodeErrorPayload(t, rec)
	if got := strings.Join(payload.Remediation, " "); !strings.Contains(got, "free space under /models") {
		t.Fatalf("expected loader remediation to win, got %v", payload.Remediation)
	}
}

func TestColdStartOnDemandSkippedWhenAlreadyLoadedOrNoLoader(t *testing.T) {
	// Loaded model: loader hook must never fire.
	up := &mockUpstream{}
	prov := NewStaticProvider(coldStartTestSnapshot(true))
	var calls atomic.Int32
	loader := ColdStartLoaderFunc(func(_ context.Context, modelID string) (ColdStartLoadResult, error) {
		calls.Add(1)
		return ColdStartLoadResult{ModelID: modelID, Loaded: true}, nil
	})
	s, err := NewServer(Config{
		Policy:          coldStartPolicy(true),
		Provider:        prov,
		Upstream:        up,
		ColdStartLoader: loader,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	rec := doColdStartRequest(s, "cold-model")
	if rec.Code != http.StatusOK || calls.Load() != 0 {
		t.Fatalf("loaded model must skip loader: code=%d calls=%d body=%s", rec.Code, calls.Load(), rec.Body.String())
	}

	// No loader wired (legacy/embedding behavior): request routes normally.
	prov2 := NewStaticProvider(coldStartTestSnapshot(false))
	up2 := &mockUpstream{}
	s2, err := NewServer(Config{Policy: coldStartPolicy(true), Provider: prov2, Upstream: up2})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	rec2 := doColdStartRequest(s2, "cold-model")
	if rec2.Code != http.StatusOK || up2.callCount() != 1 {
		t.Fatalf("legacy nil-loader path must route without cold start: code=%d calls=%d body=%s", rec2.Code, up2.callCount(), rec2.Body.String())
	}
}

func TestSelectAutoModelPriority(t *testing.T) {
	// 1. Empty cluster prefers smallest fast starter (<= 8 GB).
	empty := []RunnableModel{
		{ID: "big-70b", RequiredMemoryGB: 44.0},
		{ID: "mid-32b", RequiredMemoryGB: 20.0},
		{ID: "fast-3b", RequiredMemoryGB: 2.5},
		{ID: "fast-7b", RequiredMemoryGB: 5.5},
	}
	if got := selectAutoModel(empty); got != "fast-3b" {
		t.Fatalf("expected smallest fast starter fast-3b, got %q", got)
	}
	// 2. Downloaded model wins over unloaded starter.
	empty[1].Downloaded = true
	if got := selectAutoModel(empty); got != "mid-32b" {
		t.Fatalf("expected downloaded mid-32b, got %q", got)
	}
	// 3. Loaded model always wins immediately.
	empty[0].Loaded = true
	if got := selectAutoModel(empty); got != "big-70b" {
		t.Fatalf("expected loaded big-70b, got %q", got)
	}
}
