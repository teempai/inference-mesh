package runtime

import (
	"context"
	"testing"

	"github.com/teempai/inference-mesh/internal/policy"
)

func TestSupervisorEvictionClearsHealthUnpinAndMaxProcesses(t *testing.T) {
	ctx := context.Background()
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch: true, BindLoopbackOnly: true,
		AllowedRuntimes: []string{"llama-server", "flux-server"},
		MaxProcesses:    1,
		VRAMBudgetGB:    24, RAMBudgetGB: 32,
		Runner: &fakeRunner{},
	})

	specA := LaunchSpec{
		ModelID: "flux-schnell-4bit", Runtime: "flux-server", Host: "127.0.0.1", Port: 17860,
		EstimatedMemoryGB: 9, EstimatedVRAMGB: 9, EstimatedRAMGB: 9, Pinned: true, Priority: "p0",
	}
	if _, _, err := sup.EnsureModel(ctx, specA); err != nil {
		t.Fatalf("initial EnsureModel failed: %v", err)
	}
	// Record unhealthy status and unpin the running model.
	sup.mu.Lock()
	sup.health[specA.ModelID] = EngineHealth{ModelID: specA.ModelID, Healthy: false, State: string(HealthStateUnhealthy), Reason: "oom"}
	sup.mu.Unlock()
	specA.Pinned = false
	specA.Priority = "p2"
	if mp, _, err := sup.EnsureModel(ctx, specA); err != nil || mp.Pinned {
		t.Fatalf("expected EnsureModel to clear Pinned on unpin update, got mp=%+v err=%v", mp, err)
	}

	// Launching model B with MaxProcesses=1 must evict idle unpinned model A cleanly.
	specB := LaunchSpec{
		ModelID: "chat-14b", Runtime: "llama-server", Host: "127.0.0.1", Port: 18081,
		EstimatedMemoryGB: 16, EstimatedVRAMGB: 16, EstimatedRAMGB: 16,
	}
	if _, _, err := sup.EnsureModel(ctx, specB); err != nil {
		t.Fatalf("expected MaxProcesses=1 eviction to succeed, got %v", err)
	}

	// Reloading model A must clear stale unhealthy state so BeginRequest succeeds.
	if _, _, err := sup.EnsureModel(ctx, specA); err != nil {
		t.Fatalf("reload EnsureModel failed: %v", err)
	}
	if !sup.BeginRequest(specA.ModelID) {
		t.Fatal("expected BeginRequest to succeed after eviction+reload (stale health must be cleared)")
	}
	sup.EndRequest(specA.ModelID)
}

func TestHandleShardWorkerStopEnforcesPolicyAndShardScope(t *testing.T) {
	ctx := context.Background()
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch: true, BindLoopbackOnly: true,
		AllowedRuntimes: []string{"llama-server", "rpc-server"},
		Runner:          &fakeRunner{},
	})
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{
		ModelID: "local-chat-model", Runtime: "llama-server", Host: "127.0.0.1", Port: 18082,
	}); err != nil {
		t.Fatal(err)
	}

	pol := policy.DefaultPolicy() // auto_launch_engines=false, auto_reconfigure_shards=false
	resp := HandleShardWorker(ctx, "peer-1", sup, pol, ShardWorkerRequest{
		Action: "stop", ModelID: "local-chat-model", Runtime: "rpc-server",
	})
	if resp.Accepted {
		t.Fatalf("expected stop rejected when auto_reconfigure_shards=false, got %+v", resp)
	}
	if _, _, ok := sup.ModelUsage("local-chat-model"); !ok {
		t.Fatal("non-shard local model must not be stopped by remote shard-worker RPC")
	}

	// Even with automation enabled, stop must never stop raw non-shard model IDs.
	auto := pol.EffectiveAutomation()
	auto.AutoLaunchEngines = true
	auto.AutoReconfigureShards = true
	pol.Automation = &auto
	resp2 := HandleShardWorker(ctx, "peer-1", sup, pol, ShardWorkerRequest{
		Action: "stop", ModelID: "local-chat-model", Runtime: "rpc-server",
	})
	if !resp2.Accepted {
		t.Fatalf("expected valid shard-worker stop call accepted, got %+v", resp2)
	}
	if _, _, ok := sup.ModelUsage("local-chat-model"); !ok {
		t.Fatal("shard-worker stop must only stop shardWorkerKey, never raw local model ID")
	}
}

func TestHealthFailThresholdAboveOneAndCleanExitCleanup(t *testing.T) {
	ctx := context.Background()
	fr := &fakeRunner{}
	sup := NewSupervisor(SupervisorConfig{
		AutoLaunch: true, BindLoopbackOnly: true,
		AllowedRuntimes:     []string{"llama-server"},
		HealthFailThreshold: 2,
		RestartOnCleanExit:  false,
		Runner:              fr,
	})
	if _, _, err := sup.EnsureModel(ctx, LaunchSpec{
		ModelID: "m-thresh", Runtime: "llama-server", Host: "127.0.0.1", Port: 18091,
	}); err != nil {
		t.Fatal(err)
	}

	// Failure #1 (< threshold 2): must NOT drain yet.
	sup.recordHealthResult(EngineHealth{ModelID: "m-thresh", Healthy: false, State: string(HealthStateUnhealthy), Reason: "timeout"})
	if sup.IsDraining("m-thresh") {
		t.Fatal("expected single failure below threshold=2 not to drain")
	}
	// Failure #2 (== threshold 2): must accumulate and mark draining/unhealthy.
	sup.recordHealthResult(EngineHealth{ModelID: "m-thresh", Healthy: false, State: string(HealthStateUnhealthy), Reason: "timeout"})
	if !sup.IsDraining("m-thresh") {
		t.Fatal("expected second failure at threshold=2 to mark model draining")
	}
	if h, ok := sup.Health("m-thresh"); !ok || h.Failures != 2 {
		t.Fatalf("expected recorded failure count=2, got ok=%v h=%+v", ok, h)
	}

	// Discovered external endpoint sharing ModelID must not clear managed drain.
	sup.recordHealthResult(EngineHealth{ModelID: "m-thresh", Endpoint: "http://127.0.0.1:19999", Healthy: true, State: string(HealthStateHealthy)})
	if !sup.IsDraining("m-thresh") {
		t.Fatal("external discovered endpoint must not clear managed process drain state")
	}
}
