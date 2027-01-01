package router

import (
	"bytes"
	"context"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

func TestCircuitBreakerHalfOpenReleasePreventsWedge(t *testing.T) {
	cb := NewCircuitBreaker()
	cb.Threshold = 1
	cb.Cooldown = 10 * time.Millisecond
	cb.HalfOpenMax = 1

	cb.RecordFailure("n1")
	if cb.State("n1") != CircuitOpen {
		t.Fatalf("expected open circuit, got %s", cb.State("n1"))
	}
	time.Sleep(15 * time.Millisecond)

	// Acquire half-open probe slot, then simulate canceled request releasing it.
	if !cb.Allow("n1") {
		t.Fatal("expected first half-open probe to be allowed")
	}
	if cb.Allow("n1") {
		t.Fatal("expected second concurrent half-open probe to be blocked")
	}
	cb.ReleaseProbe("n1")

	// After release, another probe must be allowed (circuit is NOT permanently wedged).
	if !cb.Allow("n1") {
		t.Fatal("expected half-open probe to be allowed again after ReleaseProbe")
	}
	cb.RecordSuccess("n1")
	if cb.State("n1") != CircuitClosed {
		t.Fatalf("expected closed circuit after probe success, got %s", cb.State("n1"))
	}
}

func TestSchedulerSupersededWaiterAndP0PreemptsP1(t *testing.T) {
	pol := DefaultPolicy()
	pol.Scheduler.MaxConcurrent = 1
	pol.Scheduler.P0ReservedSlots = 0
	pol.Scheduler.YieldP2WhenHighActive = false
	sched := NewScheduler(pol)

	// 1. P0 preempts P1 when no P2/P3 active slots exist.
	l1, err := sched.Acquire(context.Background(), 1, "interactive", "")
	if err != nil {
		t.Fatalf("acquire P1 failed: %v", err)
	}
	l0, err := sched.Acquire(context.Background(), 0, "realtime", "")
	if err != nil {
		t.Fatalf("expected P0 to preempt P1, got %v", err)
	}
	if l1.CancelReason() != "preempted" {
		t.Fatalf("expected P1 lease preempted, got %q", l1.CancelReason())
	}
	l1.Release()

	// 2. Superseded queued waiter must return ErrSuperseded (never nil).
	waiterErr := make(chan error, 1)
	go func() {
		_, aerr := sched.Acquire(context.Background(), 2, "background", "same-key")
		waiterErr <- aerr
	}()
	time.Sleep(25 * time.Millisecond)
	go func() {
		lNew, aerr := sched.Acquire(context.Background(), 2, "background", "same-key")
		if aerr == nil && lNew != nil {
			lNew.Release()
		}
	}()
	select {
	case err := <-waiterErr:
		if !errors.Is(err, ErrSuperseded) {
			t.Fatalf("expected ErrSuperseded for superseded queued waiter, got %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for superseded queued waiter")
	}
	l0.Release()
}

func TestCascadeForceRespectsPolicyAndLaneAllowlist(t *testing.T) {
	pol := DefaultPolicy()
	auto := pol.EffectiveAutomation()
	auto.CascadeAuto = false
	pol.Automation = &auto
	lane := pol.Lanes["interactive"]
	lane.AllowedCapabilities = []string{"fast"}
	pol.Lanes["interactive"] = lane
	fastCap := pol.Capabilities["fast"]
	fastCap.CascadeEnabled = true
	fastCap.CascadeEscalationCapability = "reasoning"
	pol.Capabilities["fast"] = fastCap

	snap := FleetSnapshot{
		Nodes: []NodeView{
			{ID: "n-fast", URL: "http://127.0.0.1:18081", State: "approved", Healthy: true, Tags: []string{"local", "approved", "low_latency"}, Capabilities: []string{"fast"}, BandwidthGBs: 900},
			{ID: "n-big", URL: "http://127.0.0.1:18082", State: "approved", Healthy: true, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning"}, BandwidthGBs: 500},
		},
	}

	gotCap, dec := evaluateLocalCascade(pol, "interactive", lane, "fast", fastCap, "fast", false, snap, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "hi"}}}, "/v1/chat/completions", "force")
	if gotCap != "fast" || dec.UseCascade {
		t.Fatalf("X-Mesh-Cascade: force bypassed cascade_auto=false: cap=%q dec=%+v", gotCap, dec)
	}

	// Even with cascade_auto=true, force must never bypass lane.AllowedCapabilities.
	auto.CascadeAuto = true
	pol.Automation = &auto
	gotCap2, dec2 := evaluateLocalCascade(pol, "interactive", lane, "fast", fastCap, "fast", false, snap, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "hi"}}}, "/v1/chat/completions", "force")
	if gotCap2 != "fast" || dec2.UseCascade {
		t.Fatalf("X-Mesh-Cascade: force bypassed lane allowed_capabilities: cap=%q dec=%+v", gotCap2, dec2)
	}
}

func TestSTTMultipartModelRespectsDisabledOverride(t *testing.T) {
	pol := DefaultPolicy()
	sc := policy.DefaultSidecars()
	sc.Enabled, sc.STT = true, true
	pol.Sidecars = &sc
	pol.Overrides = &policy.OverridesConfig{
		Models: map[string]policy.ModelOverride{
			"whisper-large-v3-turbo": {Strategy: "disabled"},
		},
	}
	prov := NewStaticProvider(FleetSnapshot{
		Nodes: []NodeView{{
			ID: "stt-box", URL: "http://127.0.0.1:18001", State: "approved", Healthy: true,
			Tags: []string{"local", "approved", "stt"}, Runtime: "speaches",
			Models: []string{"whisper-large-v3-turbo"},
		}},
	})
	srv, err := NewServer(Config{Policy: pol, Provider: prov})
	if err != nil {
		t.Fatal(err)
	}

	var mpBuf bytes.Buffer
	mw := multipart.NewWriter(&mpBuf)
	fw, _ := mw.CreateFormFile("file", "clip.wav")
	_, _ = io.WriteString(fw, "RIFF-WAV")
	_ = mw.WriteField("model", "whisper-large-v3-turbo")
	_ = mw.Close()

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &mpBuf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), "model_disabled") {
		t.Fatalf("expected 403 model_disabled for disabled STT multipart model, got %d %s", rec.Code, rec.Body.String())
	}

	// Regression W3-02: 35 dummy parts before model= must NOT bypass disabled override.
	var mpBuf2 bytes.Buffer
	mw2 := multipart.NewWriter(&mpBuf2)
	fw2, _ := mw2.CreateFormFile("file", "clip.wav")
	_, _ = io.WriteString(fw2, "RIFF-WAV")
	for i := 0; i < 35; i++ {
		_ = mw2.WriteField("dummy", "x")
	}
	_ = mw2.WriteField("model", "whisper-large-v3-turbo")
	_ = mw2.Close()
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &mpBuf2)
	req2.Header.Set("Content-Type", mw2.FormDataContentType())
	srv.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusForbidden || !strings.Contains(rec2.Body.String(), "model_disabled") {
		t.Fatalf("expected 403 model_disabled after 35 dummy parts, got %d %s", rec2.Code, rec2.Body.String())
	}
}

func TestNullJSONBodyDoesNotPanicWithEnforcedParams(t *testing.T) {
	srv, err := NewServer(Config{Policy: DefaultPolicy(), Provider: NewStaticProvider(FleetSnapshot{})})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader("null"))
	req.Header.Set("Content-Type", "application/json")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "invalid_json") {
		t.Fatalf("expected 400 invalid_json for null JSON body, got %d %s", rec.Code, rec.Body.String())
	}
}
