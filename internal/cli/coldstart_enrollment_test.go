package cli

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/catalog"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
	"github.com/teempai/inference-mesh/internal/runtime"
)

func TestAutoEnrollHostNodeZeroEngineRefreshPreservesLinksAndArtifactsNoReapprove(t *testing.T) {
	ctx := context.Background()
	pol := policyDefaultAuto()
	mgr := node.NewManager()
	id, err := autoEnrollHostNode(ctx, mgr, pol, true, "host-unit-test")
	if err != nil || id != "host-unit-test" {
		t.Fatalf("autoEnrollHostNode failed: id=%q err=%v", id, err)
	}
	if _, ok := mgr.Get(id); !ok {
		t.Fatal("host node not enrolled with zero engines")
	}
	if _, err := mgr.Approve(id, []string{"local", "approved"}); err != nil {
		t.Fatal(err)
	}
	if err := mgr.SetModelPath(id, "qwen2.5-0.5b-instruct", "/models/test.gguf"); err != nil {
		t.Fatal(err)
	}
	if err := mgr.SetLinks(id, []node.Link{{PeerID: "peer-a", Kind: "lan", RTTMs: 1.2, ThroughputGbps: 2.5}}); err != nil {
		t.Fatal(err)
	}
	if _, err := autoEnrollHostNode(ctx, mgr, pol, true, "host-unit-test"); err != nil {
		t.Fatal(err)
	}
	n, _ := mgr.Get(id)
	if path, ok := n.ResolveArtifactPath("qwen2.5-0.5b-instruct"); !ok || path == "" || len(n.Links) != 1 {
		t.Fatalf("telemetry refresh clobbered links/artifact path: %+v", n)
	}
	if _, err := mgr.Revoke(id); err != nil {
		t.Fatal(err)
	}
	if _, err := autoEnrollHostNode(ctx, mgr, pol, true, "host-unit-test"); err != nil {
		t.Fatal(err)
	}
	revoked, _ := mgr.Get(id)
	if revoked.State != node.StateQuarantined || !strings.EqualFold(revoked.QuarantineReason, "revoked") {
		t.Fatalf("revoked host node was re-approved: state=%s reason=%s", revoked.State, revoked.QuarantineReason)
	}
}

func policyDefaultAuto() *policy.Policy {
	p := policy.DefaultPolicy()
	a := p.EffectiveAutomation()
	a.AutoLaunchEngines = true
	p.Automation = &a
	return p
}

func newColdStartTestLoader(t *testing.T, pol *policy.Policy, modelID string, probe func(context.Context, string) bool) (*daemonColdStartLoader, *node.Manager, *runtime.Supervisor) {
	t.Helper()
	mgr := node.NewManager()
	_, _ = mgr.Enroll(node.Node{
		ID: "cold-node", Role: "gpu_node", Runtimes: []string{"llama-server"},
		Hardware: node.Hardware{RAMTotalGB: 64, RAMFreeGB: 48, VRAMTotalGB: 48, VRAMFreeGB: 48,
			DiskFreeGB: 200, DiskBudgetGB: 180, MaxDiskGB: 100, AutoDownload: true},
	})
	_, _ = mgr.Approve("cold-node", []string{"local", "approved"})
	sup := runtime.NewSupervisor(runtime.SupervisorConfig{AutoLaunch: true, AutoReconfigure: true,
		BindLoopbackOnly: true, AllowedRuntimes: []string{"llama-server"}, Runner: &cliFakeRunner{}})
	dir := t.TempDir()
	loader := &daemonColdStartLoader{
		NodeID: "cold-node", Manager: mgr, Policy: pol, Supervisor: sup, ModelsDir: dir, Probe: probe,
		Pull: func(_ context.Context, _ string, art catalog.ResolvedArtifactPath, _ catalog.Model) error {
			if art.LocalPath == "" {
				return errors.New("missing artifact path")
			}
			if err := os.MkdirAll(filepath.Dir(art.LocalPath), 0o755); err != nil {
				return err
			}
			if err := os.MkdirAll(filepath.Dir(art.LocalPath), 0o700); err != nil {
				return err
			}
			return os.WriteFile(art.LocalPath, []byte("dummy"), 0o600)
		},
	}
	return loader, mgr, sup
}

type cliFakeRunner struct{}

func (*cliFakeRunner) Start(context.Context, string, []string, []string) (runtime.ProcessHandle, error) {
	return cliFakeHandle{}, nil
}

type cliFakeHandle struct{}

func (cliFakeHandle) PID() int                   { return 4242 }
func (cliFakeHandle) Wait() error                { return nil }
func (cliFakeHandle) Stop(context.Context) error { return nil }

func TestDaemonColdStartLoaderGatingGatedPullArtifactPersistenceAndTimeout(t *testing.T) {
	ctx := context.Background()
	modelID := "qwen2.5-0.5b-instruct"

	// auto_launch_engines=false fails closed with actionable ColdStartError JSON.
	disabled, _, _ := newColdStartTestLoader(t, policy.DefaultPolicy(), modelID, func(context.Context, string) bool { return true })
	_, err := disabled.EnsureModelLoaded(ctx, modelID)
	var cse *router.ColdStartError
	if !errors.As(err, &cse) || cse.Code != "auto_load_disabled" {
		t.Fatalf("expected auto_load_disabled ColdStartError, got %v", err)
	}
	raw, _ := json.Marshal(cse)
	if !strings.Contains(string(raw), `"code":"auto_load_disabled"`) || !strings.Contains(string(raw), `"remediation"`) {
		t.Fatalf("cold-start error JSON not actionable: %s", raw)
	}

	// Enabled path: gated pull creates artifact, persists artifact path, launches.
	loader, mgr, sup := newColdStartTestLoader(t, policyDefaultAuto(), modelID, func(context.Context, string) bool { return true })
	res, err := loader.EnsureModelLoaded(ctx, modelID)
	if err != nil || !res.Loaded || !res.Pulled {
		t.Fatalf("expected gated pull + load, res=%+v err=%v", res, err)
	}
	if path, ok := mgr.ResolveArtifactPath("cold-node", modelID); !ok || path == "" {
		t.Fatalf("artifact path was not persisted in node state: %q %v", path, ok)
	}
	sup.Close(ctx)

	// Readiness timeout returns retryable cold_start_timeout ColdStartError.
	timeoutLoader, _, sup2 := newColdStartTestLoader(t, policyDefaultAuto(), modelID, func(context.Context, string) bool { return false })
	tctx, cancel := context.WithTimeout(ctx, 150*time.Millisecond)
	defer cancel()
	_, err = timeoutLoader.EnsureModelLoaded(tctx, modelID)
	if !errors.As(err, &cse) || cse.Code != "cold_start_timeout" || !errors.Is(err, router.ErrColdStartTimeout) {
		t.Fatalf("expected cold_start_timeout, got %v", err)
	}
	sup2.Close(ctx)

	// Disk budget blocks gated pull fail-closed.
	budgetLoader, bmgr, bsup := newColdStartTestLoader(t, policyDefaultAuto(), modelID, func(context.Context, string) bool { return true })
	bn, _ := bmgr.Get("cold-node")
	bn.Hardware.DiskBudgetGB = 0.001
	bn.Hardware.DiskFreeGB = 0.001
	_, _ = bmgr.Heartbeat("cold-node", bn.Hardware, bn.Runtimes)
	_, err = budgetLoader.EnsureModelLoaded(ctx, modelID)
	if !errors.As(err, &cse) || (cse.Code != "insufficient_disk_budget" && cse.Code != "pull_blocked") {
		t.Fatalf("expected disk budget ColdStartError, got %v", err)
	}
	bsup.Close(ctx)
	_ = time.Now()
}
