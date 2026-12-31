package runtime

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func probePort(t *testing.T, rawURL string) int {
	t.Helper()
	u, err := url.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}
	p, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestActiveHealthProbeOOMLowVRAMAndRecovery(t *testing.T) {
	var mode atomic.Int32 // 0=healthy, 1=oom, 2=low vram
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			switch mode.Load() {
			case 1:
				w.WriteHeader(http.StatusInsufficientStorage)
				_, _ = w.Write([]byte(`{"status":"error","error":"out of memory"}`))
			case 2:
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"status":"ok","free_vram_gb":1.0}`))
			default:
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"status":"ok","free_vram_gb":8.0}`))
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:          true,
		AutoReconfigure:     true,
		BindLoopbackOnly:    true,
		AllowedRuntimes:     []string{"llama-server"},
		MaxProcesses:        2,
		Runner:              runner,
		MinFreeVRAMGB:       2.0,
		HealthProbeTimeout:  400 * time.Millisecond,
		HealthFailThreshold: 1,
		HealthPIDAlive:      func(int) bool { return true },
	})
	defer sup.Close(ctx)
	port := probePort(t, srv.URL)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m-health", Runtime: "llama-server", Port: port}); err != nil {
		t.Fatalf("launch: %v", err)
	}

	res := sup.ProbeEngineHealth(ctx)
	if len(res) != 1 || !res[0].Healthy || res[0].FreeVRAMGB != 8.0 {
		t.Fatalf("expected healthy probe with free VRAM, got %+v", res)
	}
	if sup.IsDraining("m-health") || !sup.BeginRequest("m-health") {
		t.Fatal("healthy engine must accept traffic")
	}
	sup.EndRequest("m-health")

	mode.Store(1)
	res = sup.ProbeEngineHealth(ctx)
	if len(res) != 1 || res[0].Healthy || res[0].State != string(HealthStateUnhealthy) || res[0].Reason != "oom" {
		t.Fatalf("expected OOM unhealthy probe, got %+v", res)
	}
	if !sup.IsDraining("m-health") {
		t.Fatal("OOMing engine must be proactively marked draining/unhealthy")
	}
	if sup.BeginRequest("m-health") {
		t.Fatal("draining engine must reject new requests proactively")
	}
	if st := sup.Status(); st.Health == nil || st.Health[0].Reason != "oom" {
		t.Fatalf("status missing health record: %+v", st)
	}

	mode.Store(2)
	res = sup.ProbeEngineHealth(ctx)
	if len(res) != 1 || res[0].Healthy || res[0].Reason == "" || res[0].State != string(HealthStateDraining) {
		t.Fatalf("expected low free VRAM drain, got %+v", res)
	}
	if !sup.IsDraining("m-health") {
		t.Fatal("low-VRAM engine must be draining")
	}

	mode.Store(0)
	res = sup.ProbeEngineHealth(ctx)
	if len(res) != 1 || !res[0].Healthy {
		t.Fatalf("expected healthy recovery, got %+v", res)
	}
	if sup.IsDraining("m-health") || !sup.BeginRequest("m-health") {
		t.Fatal("recovered engine should clear automatic drain and accept traffic")
	}
	sup.EndRequest("m-health")
}

func TestActiveHealthProbePIDBatteryAndLowFreeVRAM(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","free_vram_gb":0.25}`))
	}))
	defer srv.Close()

	onBattery := false
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:         true,
		BindLoopbackOnly:   true,
		HealthProbeTimeout: 300 * time.Millisecond,
		MinFreeVRAMGB:      1.0,
		HardwareHealth:     func() HardwarePowerState { return HardwarePowerState{OnBattery: onBattery} },
	})
	ctx := context.Background()
	target := HealthProbeTarget{ModelID: "discovered", Endpoint: srv.URL, Local: true, PID: 424242}

	// Dead PID must fail closed before any user traffic.
	res := sup.ProbeBackends(ctx, []HealthProbeTarget{target})
	if len(res) != 1 || res[0].Healthy || res[0].Reason != "pid_not_running" {
		t.Fatalf("expected pid_not_running unhealthy, got %+v", res)
	}

	// Live PID with low free VRAM drains proactively.
	target.PID = 0
	res = sup.ProbeBackends(ctx, []HealthProbeTarget{target})
	if len(res) != 1 || res[0].Healthy || res[0].Reason == "" {
		t.Fatalf("expected low free VRAM drain, got %+v", res)
	}

	// Battery unplug proactively drains even before the engine fails.
	onBattery = true
	target.PID = 123
	sup.cfg.HealthPIDAlive = func(int) bool { return true }
	res = sup.ProbeBackends(ctx, []HealthProbeTarget{target})
	if len(res) != 1 || res[0].Healthy || res[0].Reason != "on_battery" || res[0].State != string(HealthStateDraining) {
		t.Fatalf("expected on_battery drain, got %+v", res)
	}
}

func TestProactiveDrainLoopInvokesCallback(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"loading failed"}`))
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:          true,
		BindLoopbackOnly:    true,
		HealthProbeInterval: 10 * time.Millisecond,
		HealthProbeTimeout:  150 * time.Millisecond,
		HealthFailThreshold: 1,
	})
	defer sup.Close(ctx)
	got := make(chan EngineHealth, 4)
	sup.StartHealthProbe(ctx, func() []HealthProbeTarget {
		return []HealthProbeTarget{{ModelID: "node-a", Endpoint: srv.URL, Local: true}}
	}, func(h EngineHealth) {
		select {
		case got <- h:
		default:
		}
	})
	select {
	case h := <-got:
		if h.Healthy || h.ModelID != "node-a" {
			t.Fatalf("unexpected proactive drain callback: %+v", h)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for proactive drain callback")
	}
}

func TestGracefulDrainActiveStreamsWaitAndStopRouting(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:        true,
		AutoReconfigure:   true,
		BindLoopbackOnly:  true,
		AllowedRuntimes:   []string{"llama-server"},
		MaxProcesses:      2,
		Runner:            runner,
		DrainGraceTimeout: time.Second,
	})
	defer sup.Close(ctx)
	mp, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m-drain", Runtime: "llama-server", Port: 19101})
	if err != nil {
		t.Fatal(err)
	}
	if !sup.BeginRequest("m-drain") {
		t.Fatal("BeginRequest failed")
	}
	if sup.ActiveStreams("m-drain") != 1 {
		t.Fatalf("expected 1 active stream, got %d", sup.ActiveStreams("m-drain"))
	}

	done := make(chan error, 1)
	start := time.Now()
	go func() {
		done <- sup.DrainGraceful(ctx, "m-drain", 800*time.Millisecond)
	}()

	waitFor(t, 500*time.Millisecond, func() bool { return sup.IsDraining("m-drain") })
	if sup.BeginRequest("m-drain") {
		t.Fatal("draining model must stop accepting new requests immediately")
	}
	time.Sleep(40 * time.Millisecond)
	select {
	case err := <-done:
		t.Fatalf("drain returned before active stream completed: %v", err)
	default:
	}
	sup.EndRequest("m-drain")
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("graceful drain failed: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("graceful drain did not complete after active stream finished")
	}
	if time.Since(start) < 40*time.Millisecond {
		t.Fatal("drain did not wait for active stream")
	}
	if _, _, ok := sup.ModelUsage("m-drain"); ok {
		t.Fatal("model should be stopped after graceful drain")
	}
	if h := handleByPID(runner, mp.PID); h == nil || !h.stopped {
		t.Fatal("drained engine process was not stopped")
	}
}

func TestGracefulDrainBoundedTimeoutForceStops(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  true,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server"},
		MaxProcesses:     2,
		Runner:           runner,
	})
	defer sup.Close(ctx)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m-stuck", Runtime: "llama-server", Port: 19102}); err != nil {
		t.Fatal(err)
	}
	if !sup.BeginRequest("m-stuck") {
		t.Fatal("BeginRequest failed")
	}
	err := sup.DrainGraceful(ctx, "m-stuck", 50*time.Millisecond)
	if !errors.Is(err, ErrDrainTimeout) {
		t.Fatalf("expected ErrDrainTimeout, got %v", err)
	}
	if _, _, ok := sup.ModelUsage("m-stuck"); ok {
		t.Fatal("worker must be force-stopped after bounded grace")
	}
}

func TestWaitDrainReshardReconcileWaitsActiveStream(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:        true,
		AutoReconfigure:   true,
		BindLoopbackOnly:  true,
		AllowedRuntimes:   []string{"llama-server"},
		MaxProcesses:      3,
		Runner:            runner,
		DrainGraceTimeout: 600 * time.Millisecond,
	})
	defer sup.Close(ctx)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m-reshard", Runtime: "llama-server", Port: 19103}); err != nil {
		t.Fatal(err)
	}
	if !sup.BeginRequest("m-reshard") {
		t.Fatal("BeginRequest failed")
	}
	done := make(chan ReconcileReport, 1)
	go func() {
		done <- sup.ReconcilePlan(ctx, nil)
	}()
	waitFor(t, 400*time.Millisecond, func() bool { return sup.IsDraining("m-reshard") })
	select {
	case rep := <-done:
		t.Fatalf("reconcile returned while stream active: %+v", rep)
	default:
	}
	sup.EndRequest("m-reshard")
	select {
	case rep := <-done:
		if len(rep.Stopped) != 1 || rep.Stopped[0] != "m-reshard" {
			t.Fatalf("expected graceful stop in reconcile report, got %+v", rep)
		}
	case <-time.After(time.Second):
		t.Fatal("reconcile did not finish after stream ended")
	}

	// Concurrent Begin/End during a drain wait must remain race-free.
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m-race", Runtime: "llama-server", Port: 19104}); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 30; j++ {
				if sup.BeginRequest("m-race") {
					_ = sup.ActiveStreams("m-race")
					sup.EndRequest("m-race")
				}
				_ = sup.Status()
			}
		}()
	}
	wg.Wait()
	if err := sup.WaitInFlight(ctx, "m-race", 100*time.Millisecond); err != nil {
		t.Fatalf("WaitInFlight on idle model: %v", err)
	}
}

func TestWaitInFlightStoppedNoRecursionAndManualDrainStickyAcrossHealthyProbes(t *testing.T) {
	sup := NewSupervisor(SupervisorConfig{AutoLaunch: true, BindLoopbackOnly: true, Runner: &fakeRunner{}})
	spec := LaunchSpec{ModelID: "m1", Runtime: "llama-server", Strategy: "single", Host: "127.0.0.1", Port: 18444}
	if _, _, err := sup.EnsureModel(context.Background(), spec); err != nil {
		t.Fatal(err)
	}
	// Start an in-flight request BEFORE draining.
	sup.BeginRequest("m1")
	defer sup.EndRequest("m1")

	// W4-2: Manual drain must stay sticky across multiple consecutive healthy probes.
	sup.MarkDraining("m1", "operator_maintenance")
	for i := 0; i < 3; i++ {
		sup.recordHealthResult(EngineHealth{ModelID: "m1", Healthy: true, State: string(HealthStateHealthy)})
	}
	if !sup.IsDraining("m1") {
		t.Fatal("manual drain was cleared by repeated healthy probes")
	}

	// W4-1: WaitInFlight on a stopped supervisor (closed stopCh) with active requests must return ErrDrainTimeout, not stack overflow.
	close(sup.stopCh)
	err := sup.WaitInFlight(context.Background(), "m1", time.Second)
	if !errors.Is(err, ErrDrainTimeout) {
		t.Fatalf("expected ErrDrainTimeout when supervisor stopped with active request, got %v", err)
	}
}
