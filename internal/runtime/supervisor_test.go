package runtime

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
)

type fakeHandle struct {
	pid     int
	ctx     context.Context
	mu      sync.Mutex
	stopped bool
	done    chan struct{}
}

func (f *fakeHandle) PID() int { return f.pid }
func (f *fakeHandle) Wait() error {
	if f.done == nil {
		return nil
	}
	if f.ctx != nil {
		select {
		case <-f.done:
		case <-f.ctx.Done():
		}
		return nil
	}
	<-f.done
	return nil
}
func (f *fakeHandle) Stop(context.Context) error {
	f.mu.Lock()
	if !f.stopped {
		f.stopped = true
		if f.done != nil {
			close(f.done)
		}
	}
	f.mu.Unlock()
	return nil
}

type fakeRunner struct {
	mu      sync.Mutex
	nextPID int
	started []string
	handles []*fakeHandle
}

func (r *fakeRunner) Start(ctx context.Context, binary string, args []string, _ []string) (ProcessHandle, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.nextPID++
	h := &fakeHandle{pid: 1000 + r.nextPID, ctx: ctx, done: make(chan struct{})}
	r.started = append(r.started, binary+" "+strings.Join(args, " "))
	r.handles = append(r.handles, h)
	return h, nil
}

func TestBuildLaunchCommandValidatesAndRejectsInjection(t *testing.T) {
	bin, args, _, err := BuildLaunchCommand(LaunchSpec{
		ModelID: "qwen2.5-32b-instruct", Runtime: "vllm-mlx", Strategy: "tp",
		Host: "127.0.0.1", Port: 8000, TPShards: 2, ContextLength: 16384,
	})
	if err != nil || bin != "vllm-mlx" {
		t.Fatalf("unexpected vllm-mlx build: bin=%q err=%v", bin, err)
	}
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--tensor-parallel-size 2") || !strings.Contains(joined, "--host 127.0.0.1") {
		t.Fatalf("missing TP/host args: %q", joined)
	}

	// oMLX launch uses the parent container directory of ModelPath for --model-dir.
	bin, args, _, err = BuildLaunchCommand(LaunchSpec{
		ModelID:   "qwen2.5-32b-instruct",
		ModelPath: "/tmp/models/mlx/mlx-community/Qwen2.5-32B-Instruct-4bit",
		Runtime:   "omlx",
		Strategy:  "single",
		Host:      "127.0.0.1",
		Port:      8000,
	})
	if err != nil || bin != "omlx" {
		t.Fatalf("unexpected omlx build: bin=%q err=%v", bin, err)
	}
	omlxJoined := strings.Join(args, " ")
	if !strings.Contains(omlxJoined, "serve --model-dir /tmp/models/mlx/mlx-community") || !strings.Contains(omlxJoined, "--host 127.0.0.1 --port 8000") {
		t.Fatalf("unexpected omlx args: %q", omlxJoined)
	}

	// PP layer splits for llama-server.
	bin, args, _, err = BuildLaunchCommand(LaunchSpec{
		ModelID: "dense-640b", Runtime: "llama-server", Strategy: "pp",
		Host: "127.0.0.1", Port: 8081, LayerSplits: []int{40, 20, 20},
	})
	if err != nil || bin != "llama-server" || !strings.Contains(strings.Join(args, " "), "--tensor-split 40,20,20") {
		t.Fatalf("unexpected llama-server PP args: %q err=%v", args, err)
	}

	// Reject flag injection and public hosts.
	if _, _, _, err := BuildLaunchCommand(LaunchSpec{ModelID: "--evil-flag", Runtime: "llama-server"}); err == nil {
		t.Fatal("expected flag injection in model_id to be rejected")
	}
	if _, _, _, err := BuildLaunchCommand(LaunchSpec{ModelID: "m1", Runtime: "exo", Host: "8.8.8.8", Port: 52415}); err == nil {
		t.Fatal("expected public host to be rejected")
	}
	if _, _, _, err := BuildLaunchCommand(LaunchSpec{ModelID: "m1;rm -rf /", Runtime: "exo"}); err == nil {
		t.Fatal("expected shell metacharacters to be rejected")
	}
}

func TestScrubbedEnvDropsSecrets(t *testing.T) {
	t.Setenv("MESH_ADMIN_KEY", "admin-test-val")
	t.Setenv("MESH_CLUSTER_KEY", "cluster-test-val")
	env := ScrubbedEnv(map[string]string{"OLLAMA_HOST": "127.0.0.1:11434"})
	for _, entry := range env {
		if strings.HasPrefix(entry, "MESH_ADMIN_KEY=") || strings.HasPrefix(entry, "MESH_CLUSTER_KEY=") {
			t.Fatalf("secret leaked into child env: %s", entry)
		}
	}
}

func TestSupervisorSafetyGatesAndReconcile(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}

	// Disabled by default -> fail closed.
	locked := NewSupervisor(SupervisorConfig{AutoLaunch: false, BindLoopbackOnly: true, Runner: runner})
	if _, _, err := locked.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "llama-server"}); !errors.Is(err, ErrAutoLaunchDisabled) {
		t.Fatalf("expected ErrAutoLaunchDisabled, got %v", err)
	}

	// Enabled with loopback-only + allowlist + max 2 processes.
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  false,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server", "exo"},
		MaxProcesses:     2,
		Runner:           runner,
	})
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "vllm"}); !errors.Is(err, ErrRuntimeNotAllowed) {
		t.Fatalf("expected ErrRuntimeNotAllowed, got %v", err)
	}
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "exo", Host: "10.0.0.10"}); !errors.Is(err, ErrNonLoopbackBind) {
		t.Fatalf("expected ErrNonLoopbackBind, got %v", err)
	}

	mp, reconf, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "exo", Strategy: "single", Port: 52415})
	if err != nil || reconf || mp.PID == 0 {
		t.Fatalf("expected clean start, got mp=%+v reconf=%v err=%v", mp, reconf, err)
	}
	// Changing strategy without AutoReconfigure must fail closed.
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{ModelID: "m1", Runtime: "exo", Strategy: "ep", Port: 52415}); !errors.Is(err, ErrAutoReconfigureDisabled) {
		t.Fatalf("expected ErrAutoReconfigureDisabled, got %v", err)
	}

	// Enable AutoReconfigure and test ReconcilePlan start/reconfigure/stop.
	sup2 := NewSupervisor(SupervisorConfig{
		AutoLaunch:       true,
		AutoReconfigure:  true,
		BindLoopbackOnly: true,
		AllowedRuntimes:  []string{"llama-server", "exo"},
		MaxProcesses:     2,
		Runner:           runner,
	})
	r1 := sup2.ReconcilePlan(ctx, []LaunchSpec{
		{ModelID: "m1", Runtime: "exo", Strategy: "single", Port: 52415},
		{ModelID: "m2", Runtime: "llama-server", Strategy: "single", Port: 8081},
	})
	if len(r1.Started) != 2 || sup2.Status().RunningCount != 2 {
		t.Fatalf("expected 2 started, got %+v", r1)
	}
	r2 := sup2.ReconcilePlan(ctx, []LaunchSpec{
		{ModelID: "m1", Runtime: "exo", Strategy: "ep", Port: 52415},
	})
	if len(r2.Reconfigured) != 1 || len(r2.Stopped) != 1 || sup2.Status().RunningCount != 1 {
		t.Fatalf("expected 1 reconfigured and 1 stopped, got %+v", r2)
	}
	sup2.StopAll(ctx)
	if sup2.Status().RunningCount != 0 {
		t.Fatalf("expected 0 running after StopAll")
	}
}
