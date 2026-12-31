package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
)

func TestOverridePinPriorityRoundTripAndSpecPropagation(t *testing.T) {
	dir := t.TempDir()
	polFile := filepath.Join(dir, "policy.json")
	if err := policy.SavePolicy(polFile, policy.DefaultPolicy()); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	rc := Run(context.Background(), []string{"override", "set", "--policy", polFile, "--state", filepath.Join(dir, "state.json"), "--model", "qwen2.5-3b-instruct", "--priority", "p0", "--pinned", "--json"}, IO{Stdout: &out, Stderr: &errBuf, Getenv: func(string) string { return "" }})
	var env Envelope
	if err := json.Unmarshal(out.Bytes(), &env); err != nil || rc != ExitOK || !env.OK {
		t.Fatalf("override set failed: rc=%d err=%v env=%+v", rc, err, env)
	}
	pol, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatal(err)
	}
	ov, ok := pol.ModelOverrideFor("qwen2.5-3b-instruct")
	if !ok || !ov.Pinned || ov.Priority != "p0" {
		t.Fatalf("pin/priority not persisted: ok=%v ov=%+v", ok, ov)
	}

	mgr := node.NewManager()
	_, err = mgr.Enroll(node.Node{
		ID: "node-pin", Address: "127.0.0.1:8081", Role: "high_ram_island",
		Runtimes: []string{"llama-server"},
		Hardware: node.Hardware{
			CPU: "generic-cpu", RAMTotalGB: 64, RAMFreeGB: 48,
			VRAMTotalGB: 48, VRAMFreeGB: 48, UnifiedMemory: true,
			DiskFreeGB: 500, DiskBudgetGB: 400, MaxDiskGB: 500, AutoDownload: true,
		},
		DownloadedModels: []string{"qwen2.5-3b-instruct"},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = mgr.Approve("node-pin", []string{"local", "approved"})
	automation := pol.EffectiveAutomation()
	automation.AutoLaunchEngines = true
	pol.Automation = &automation
	safety := pol.EffectiveSafety()
	safety.MaxManagedProcesses = 100
	safety.AllowBatteryNodesForSharding = true
	pol.Safety = &safety
	specs := buildSupervisorLaunchSpecs(pol, mgr)
	var found *runrt.LaunchSpec
	for i := range specs {
		if specs[i].ModelID == "qwen2.5-3b-instruct" {
			found = &specs[i]
			break
		}
	}
	if found == nil {
		t.Fatalf("qwen2.5-3b-instruct not present in launch specs: %+v", specs)
	}
	if !found.Pinned || found.Priority != "p0" {
		t.Fatalf("expected pinned p0 launch spec, got %+v", *found)
	}
}
