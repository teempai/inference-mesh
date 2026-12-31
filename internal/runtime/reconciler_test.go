package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

func autoShardPolicy() *policy.Policy {
	p := policy.DefaultPolicy()
	a := p.EffectiveAutomation()
	a.AutoLaunchEngines = true
	a.AutoReconfigureShards = true
	p.Automation = &a
	return p
}

func TestReconcileClusterShardsLeaderPolicyGatesAndOrphanStop(t *testing.T) {
	ctx := context.Background()
	pol := autoShardPolicy()
	sup := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: &fakeRunner{}})
	rec := &ClusterShardReconciler{NodeID: "local", Policy: pol, ClusterKey: "k", LocalSupervisor: sup}

	rep, err := rec.ReconcileClusterShards(ctx, false, nil, nil)
	if err != nil || !rep.Skipped || rep.Reason != "not_cluster_leader" {
		t.Fatalf("non-leader must skip: %+v %v", rep, err)
	}
	rec.Policy = policy.DefaultPolicy()
	rep, err = rec.ReconcileClusterShards(ctx, true, nil, nil)
	if err != nil || !rep.Skipped || rep.Reason != "auto_reconfigure_shards_disabled" {
		t.Fatalf("disabled auto reconfigure must skip: %+v %v", rep, err)
	}

	stopped := make(chan string, 1)
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Cluster-Key") != "k" || r.URL.Path != "/cluster/shard-worker" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req ShardWorkerRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		stopped <- req.Action + ":" + req.ModelID
		_ = json.NewEncoder(w).Encode(ShardWorkerResponse{Accepted: true})
	}))
	defer peer.Close()
	rec.Policy = autoShardPolicy()
	rec.SetPeerEndpoints(map[string]string{"peer": peer.URL})
	rec.active = map[string][]activeShard{"old-model": {{NodeID: "peer", Endpoint: peer.URL, ModelID: "old-model", Runtime: "llama-server"}}}
	rep, err = rec.ReconcileClusterShards(ctx, true, nil, nil)
	if err != nil {
		t.Fatalf("reconcile error: %v", err)
	}
	select {
	case got := <-stopped:
		if got != "stop:old-model" {
			t.Fatalf("unexpected orphan stop %q", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("orphaned peer worker was not stopped via /cluster/shard-worker")
	}
	if len(rep.Stopped) != 1 || rep.Stopped[0] != "old-model" {
		t.Fatalf("expected stopped report, got %+v", rep)
	}
}

func TestGracefulDegradeLaunchesSmallerModelWithArtifactPathAndFreePort(t *testing.T) {
	ctx := context.Background()
	runner := &fakeRunner{}
	pol := autoShardPolicy()
	sup := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, AllowedRuntimes: []string{"llama-server"}, Runner: runner})
	rec := &ClusterShardReconciler{NodeID: "local", Policy: pol, LocalSupervisor: sup}
	byID := map[string]planner.Node{"local": {ID: "local", MemoryGB: 8, Runtimes: []string{"llama-server"}}}
	models := map[string]planner.Model{
		"dense-640b":            {ID: "dense-640b", RequiredMemoryGB: 400},
		"qwen2.5-0.5b-instruct": {ID: "qwen2.5-0.5b-instruct", RequiredMemoryGB: 1},
		"llama3.2-1b-instruct":  {ID: "llama3.2-1b-instruct", RequiredMemoryGB: 2},
	}
	got := rec.gracefulDegrade(ctx, "dense-640b", byID, models)
	if got != "llama3.2-1b-instruct" && got != "qwen2.5-0.5b-instruct" {
		t.Fatalf("expected smaller fallback launch, got %q", got)
	}
	st := sup.Status()
	if len(st.Processes) != 1 {
		t.Fatalf("expected fallback process launched, got %+v", st)
	}
	p := st.Processes[0]
	if p.ModelID != got || p.Spec.ModelPath == "" || p.Spec.Port < 1024 {
		t.Fatalf("fallback missing artifact path/free port: %+v", p)
	}
	sup.Close(ctx)
	// Failure to launch must never be reported as a successful degradation.
	bad := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, AllowedRuntimes: []string{"llama-server"}, Runner: &failingRunner{}})
	rec.LocalSupervisor = bad
	if got := rec.gracefulDegrade(ctx, "dense-640b", byID, models); got != "" {
		t.Fatalf("failed launch must return empty fallback, got %q", got)
	}
}

func TestGracefulDegradeElasticFallbackAndRuntimeIncompatibleFailClosed(t *testing.T) {
	ctx := context.Background()
	pol := autoShardPolicy()
	sup := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, AllowedRuntimes: []string{"llama-server"}, Runner: &fakeRunner{}})
	rec := &ClusterShardReconciler{NodeID: "local", Policy: pol, LocalSupervisor: sup}
	byID := map[string]planner.Node{"local": {ID: "local", MemoryGB: 8, Runtimes: []string{"llama-server"}}}
	models := map[string]planner.Model{"qwen2.5-0.5b-instruct": {ID: "qwen2.5-0.5b-instruct", RequiredMemoryGB: 1}}
	if got := rec.gracefulDegrade(ctx, "qwen2.5-0.5b-instruct", byID, models); got != "qwen2.5-0.5b-instruct" {
		t.Fatalf("expected elastic local fallback launch, got %q", got)
	}
	// Local runtimes do not include requested runtime -> fail closed.
	byID["local"] = planner.Node{ID: "local", MemoryGB: 8, Runtimes: []string{"exo"}}
	if got := rec.gracefulDegrade(ctx, "qwen2.5-0.5b-instruct", byID, models); got != "" {
		t.Fatalf("runtime-incompatible node must not launch fallback, got %q", got)
	}
	_ = errors.Is(context.DeadlineExceeded, context.DeadlineExceeded)
}

type failingRunner struct{}

func (failingRunner) Start(context.Context, string, []string, []string) (ProcessHandle, error) {
	return nil, errors.New("runtime binary unavailable")
}
