package runtime

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

type crashHandle struct {
	pid     int
	mu      sync.Mutex
	stopped bool
	done    chan error
	once    sync.Once
}

func (h *crashHandle) PID() int { return h.pid }

func (h *crashHandle) Wait() error { return <-h.done }

func (h *crashHandle) Stop(context.Context) error {
	h.mu.Lock()
	h.stopped = true
	h.mu.Unlock()
	h.once.Do(func() {
		select {
		case h.done <- nil:
		default:
		}
	})
	return nil
}

func (h *crashHandle) crash(err error) {
	h.once.Do(func() {
		select {
		case h.done <- err:
		default:
		}
	})
}

type crashRunner struct {
	mu      sync.Mutex
	nextPID int
	handles []*crashHandle
	started chan *crashHandle
}

func newCrashRunner() *crashRunner {
	return &crashRunner{started: make(chan *crashHandle, 128)}
}

func (r *crashRunner) Start(_ context.Context, _ string, _ []string, _ []string) (ProcessHandle, error) {
	r.mu.Lock()
	r.nextPID++
	h := &crashHandle{pid: 2000 + r.nextPID, done: make(chan error, 1)}
	r.handles = append(r.handles, h)
	r.mu.Unlock()
	select {
	case r.started <- h:
	default:
	}
	return h, nil
}

func (r *crashRunner) waitStart(t *testing.T, timeout time.Duration) *crashHandle {
	t.Helper()
	select {
	case h := <-r.started:
		return h
	case <-time.After(timeout):
		t.Fatal("timed out waiting for engine process start")
		return nil
	}
}

func waitFor(t *testing.T, timeout time.Duration, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatal("condition not satisfied before timeout")
}

func TestSupervisorWatchdogAutoRestartsAndOpensCrashLoopBreaker(t *testing.T) {
	ctx := context.Background()
	runner := newCrashRunner()
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:         true,
		AutoReconfigure:    true,
		BindLoopbackOnly:   true,
		AllowedRuntimes:    []string{"llama-server"},
		MaxProcesses:       2,
		Runner:             runner,
		CrashBackoffBase:   4 * time.Millisecond,
		CrashBackoffMax:    16 * time.Millisecond,
		CrashLoopThreshold: 3,
		CrashLoopWindow:    2 * time.Second,
		CrashLoopCooldown:  5 * time.Second,
	})
	defer sup.Close(ctx)
	spec := LaunchSpec{ModelID: "m1", Runtime: "llama-server", Strategy: "single", Port: 18101}

	if _, _, err := sup.EnsureModel(ctx, spec); err != nil {
		t.Fatalf("initial launch failed: %v", err)
	}
	h1 := runner.waitStart(t, time.Second)
	h1.crash(errors.New("simulated segfault"))
	h2 := runner.waitStart(t, time.Second)
	waitFor(t, 2*time.Second, func() bool {
		st := sup.Status()
		return len(st.Processes) == 1 && st.Processes[0].Restarts == 1 && st.TotalRestarts == 1
	})

	h2.crash(errors.New("simulated oom"))
	h3 := runner.waitStart(t, time.Second)
	waitFor(t, 2*time.Second, func() bool {
		st := sup.Status()
		return len(st.Processes) == 1 && st.Processes[0].Restarts == 2 && st.TotalRestarts == 2
	})

	h3.crash(errors.New("simulated repeated crash"))
	select {
	case ev := <-sup.ReplanEvents():
		if ev.ModelID != "m1" || ev.Reason != "crash_loop_circuit_open" {
			t.Fatalf("unexpected replan event: %+v", ev)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for crash-loop replan event")
	}
	waitFor(t, 2*time.Second, func() bool {
		st := sup.Status()
		for _, cl := range st.CrashLoops {
			if cl.ModelID == "m1" && cl.CircuitOpen && cl.Crashes >= 3 {
				return true
			}
		}
		return false
	})
	st := sup.Status()
	if st.RunningCount != 0 {
		t.Fatalf("expected crashed model stopped while circuit open, got %d running", st.RunningCount)
	}
	if _, _, err := sup.EnsureModel(ctx, spec); !errors.Is(err, ErrCrashLoopOpen) {
		t.Fatalf("expected ErrCrashLoopOpen while breaker open, got %v", err)
	}
	sup.ResetCrashLoop("m1")
	if _, _, err := sup.EnsureModel(ctx, spec); err != nil {
		t.Fatalf("expected relaunch after reset, got %v", err)
	}
	_ = runner.waitStart(t, time.Second)
}

func TestSupervisorWatchdogBackoffExpandsWithJitter(t *testing.T) {
	sup := NewSupervisor(SupervisorConfig{
		CrashBackoffBase:   10 * time.Millisecond,
		CrashBackoffMax:    100 * time.Millisecond,
		CrashLoopThreshold: 10,
		CrashLoopWindow:    time.Minute,
	})
	sup.mu.Lock()
	defer sup.mu.Unlock()
	d1 := sup.computeBackoffLocked(1)
	d2 := sup.computeBackoffLocked(2)
	d3 := sup.computeBackoffLocked(3)
	d4 := sup.computeBackoffLocked(4)
	if d1 < 8*time.Millisecond || d1 > 12*time.Millisecond {
		t.Fatalf("attempt 1 backoff out of jitter bounds: %v", d1)
	}
	if d2 <= d1 || d3 <= d2 || d4 <= d3 {
		t.Fatalf("expected exponential growth: %v %v %v %v", d1, d2, d3, d4)
	}
	if d4 > 120*time.Millisecond {
		t.Fatalf("backoff exceeded jittered max: %v", d4)
	}
}

func TestSupervisorWatchdogConcurrentCrashesRaceFree(t *testing.T) {
	ctx := context.Background()
	runner := newCrashRunner()
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:         true,
		AutoReconfigure:    true,
		BindLoopbackOnly:   true,
		AllowedRuntimes:    []string{"llama-server"},
		MaxProcesses:       4,
		Runner:             runner,
		CrashBackoffBase:   2 * time.Millisecond,
		CrashBackoffMax:    8 * time.Millisecond,
		CrashLoopThreshold: 10,
		CrashLoopWindow:    5 * time.Second,
	})
	defer sup.Close(ctx)
	models := []string{"m1", "m2", "m3"}
	initial := make([]*crashHandle, 0, len(models))
	for i, id := range models {
		if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: id, Runtime: "llama-server", Port: 18201 + i}); err != nil {
			t.Fatalf("launch %s: %v", id, err)
		}
		initial = append(initial, runner.waitStart(t, time.Second))
	}
	var wg sync.WaitGroup
	for i, id := range models {
		wg.Add(1)
		go func(i int, id string) {
			defer wg.Done()
			initial[i].crash(errors.New("concurrent crash " + id))
			for j := 0; j < 5; j++ {
				_ = sup.Status()
				sup.MarkUsed(id)
				sup.BeginRequest(id)
				sup.EndRequest(id)
			}
		}(i, id)
	}
	wg.Wait()
	waitFor(t, 3*time.Second, func() bool {
		st := sup.Status()
		return st.RunningCount == len(models) && st.TotalRestarts >= len(models)
	})
}

func handleByPID(runner *fakeRunner, pid int) *fakeHandle {
	runner.mu.Lock()
	defer runner.mu.Unlock()
	for _, h := range runner.handles {
		if h.pid == pid {
			return h
		}
	}
	return nil
}

func TestSupervisorLRUEvictionOrder(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  true,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server", "exo"},
		MaxProcesses:     4,
		VRAMBudgetGB:     20,
		RAMBudgetGB:      64,
		Runner:           runner,
	})
	defer sup.Close(ctx)
	m1, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server", Port: 18301, EstimatedMemoryGB: 8})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(8 * time.Millisecond)
	m2, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m2", Runtime: "llama-server", Port: 18302, EstimatedMemoryGB: 8})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(8 * time.Millisecond)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m3", Runtime: "llama-server", Port: 18303, EstimatedMemoryGB: 12}); err != nil {
		t.Fatalf("m3 launch should evict LRU m1: %v", err)
	}
	st := sup.Status()
	if st.RunningCount != 2 {
		t.Fatalf("expected 2 running after eviction, got %d", st.RunningCount)
	}
	present := map[string]bool{}
	for _, p := range st.Processes {
		present[p.ModelID] = true
	}
	if present["m1"] || !present["m2"] || !present["m3"] {
		t.Fatalf("expected LRU m1 evicted, got %+v", present)
	}
	if st.EvictionCount != 1 || st.VRAMUsedGB != 20 {
		t.Fatalf("unexpected status: %+v", st)
	}
	if h := handleByPID(runner, m1.PID); h == nil || !h.stopped {
		t.Fatal("expected evicted m1 process to be stopped")
	}
	if h := handleByPID(runner, m2.PID); h == nil || h.stopped {
		t.Fatal("expected surviving m2 process to stay running")
	}
}

func TestSupervisorEvictionProtectsActiveStreams(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  true,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server"},
		MaxProcesses:     4,
		VRAMBudgetGB:     16,
		Runner:           runner,
	})
	defer sup.Close(ctx)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server", Port: 18401, EstimatedMemoryGB: 8}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m2", Runtime: "llama-server", Port: 18402, EstimatedMemoryGB: 8}); err != nil {
		t.Fatal(err)
	}
	// m1 has an active stream and is made older than m2 so plain LRU would
	// pick m1; active-stream protection must force eviction of m2 instead.
	if !sup.BeginRequest("m1") {
		t.Fatal("BeginRequest(m1) failed")
	}
	time.Sleep(8 * time.Millisecond)
	sup.MarkUsed("m2")
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m3", Runtime: "llama-server", Port: 18403, EstimatedMemoryGB: 8}); err != nil {
		t.Fatalf("launch m3: %v", err)
	}
	if _, active, ok := sup.ModelUsage("m1"); !ok || active != 1 {
		t.Fatalf("expected active m1 protected, got ok=%v active=%d", ok, active)
	}
	if _, _, ok := sup.ModelUsage("m2"); ok {
		t.Fatal("expected idle m2 evicted while m1 active")
	}

	// Once m1 goes idle, a new launch evicts the least recently used idle
	// model (m3, since EndRequest refreshed m1's LastUsed).
	sup.EndRequest("m1")
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m4", Runtime: "llama-server", Port: 18404, EstimatedMemoryGB: 8}); err != nil {
		t.Fatalf("launch m4: %v", err)
	}
	if _, _, ok := sup.ModelUsage("m3"); ok {
		t.Fatal("expected m3 evicted after m1 became idle")
	}
	if _, _, ok := sup.ModelUsage("m1"); !ok {
		t.Fatal("expected m1 still present")
	}

	// If every resident model has an active stream, fail closed without
	// killing live work.
	if !sup.BeginRequest("m1") || !sup.BeginRequest("m4") {
		t.Fatal("failed to begin requests")
	}
	beforeStarts := len(runner.handles)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m5", Runtime: "llama-server", Port: 18405, EstimatedMemoryGB: 8}); !errors.Is(err, ErrMemoryBudgetExceeded) {
		t.Fatalf("expected ErrMemoryBudgetExceeded, got %v", err)
	}
	if len(runner.handles) != beforeStarts {
		t.Fatal("failed launch must not start a process")
	}
	if _, _, ok := sup.ModelUsage("m1"); !ok {
		t.Fatal("active m1 must not be evicted")
	}
	if _, _, ok := sup.ModelUsage("m4"); !ok {
		t.Fatal("active m4 must not be evicted")
	}
}

func TestSupervisorEvictionProtectsPinnedP0(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name  string
		setup func(t *testing.T, sup *Supervisor, spec LaunchSpec)
	}{
		{
			name: "spec pinned flag",
			setup: func(t *testing.T, sup *Supervisor, spec LaunchSpec) {
				if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server", Port: 18501, EstimatedMemoryGB: 8, Pinned: true}); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "p0 priority",
			setup: func(t *testing.T, sup *Supervisor, spec LaunchSpec) {
				if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server", Port: 18501, EstimatedMemoryGB: 8, Priority: "p0"}); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "pin p0 override method",
			setup: func(t *testing.T, sup *Supervisor, spec LaunchSpec) {
				if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server", Port: 18501, EstimatedMemoryGB: 8}); err != nil {
					t.Fatal(err)
				}
				sup.PinP0Override("m1")
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeRunner{}
			sup := NewSupervisor(SupervisorConfig{
				AutoLaunch:       true,
				AutoReconfigure:  true,
				BindLoopbackOnly: true,
				AllowedRuntimes:  []string{"llama-server"},
				MaxProcesses:     4,
				VRAMBudgetGB:     16,
				Runner:           runner,
			})
			defer sup.Close(ctx)
			// m1 is protected; m2 is idle.
			tc.setup(t, sup, LaunchSpec{})
			time.Sleep(5 * time.Millisecond)
			if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m2", Runtime: "llama-server", Port: 18502, EstimatedMemoryGB: 8}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(5 * time.Millisecond)
			if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m3", Runtime: "llama-server", Port: 18503, EstimatedMemoryGB: 8}); err != nil {
				t.Fatalf("launch m3 should evict m2: %v", err)
			}
			if _, _, ok := sup.ModelUsage("m1"); !ok {
				t.Fatal("pinned/P0 m1 must never be evicted")
			}
			if _, _, ok := sup.ModelUsage("m2"); ok {
				t.Fatal("expected unprotected m2 evicted")
			}
			if _, _, ok := sup.ModelUsage("m3"); !ok {
				t.Fatal("expected m3 running")
			}
		})
	}
}

func TestSupervisorEvictionFailsClosedWhenSingleModelExceedsBudget(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  true,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server"},
		MaxProcesses:     2,
		VRAMBudgetGB:     8,
		Runner:           runner,
	})
	defer sup.Close(ctx)
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "huge", Runtime: "llama-server", Port: 18601, EstimatedMemoryGB: 16}); !errors.Is(err, ErrMemoryBudgetExceeded) {
		t.Fatalf("expected ErrMemoryBudgetExceeded, got %v", err)
	}
	if sup.Status().RunningCount != 0 || len(runner.handles) != 0 {
		t.Fatal("oversized model must not start")
	}
}
