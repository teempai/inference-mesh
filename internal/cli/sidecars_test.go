package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestMeshSidecarsCLIEndToEndAndManualOverridePreservation(t *testing.T) {
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")
	polFile := filepath.Join(dir, "policy.json")

	mgr := node.NewManager()
	if _, err := mgr.Enroll(node.Node{
		ID: "node-large", Address: "127.0.0.1:8000", Role: "high_ram_island",
		Hardware: node.Hardware{OS: "darwin", Arch: "arm64", RAMTotalGB: 256, RAMFreeGB: 200, VRAMTotalGB: 192, VRAMFreeGB: 192, UnifiedMemory: true, MemoryBandwidthGBs: 800},
		Runtimes: []string{"vllm-mlx"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.Approve("node-large", []string{"local", "approved"}); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.Enroll(node.Node{
		ID: "win-gpu", Address: "127.0.0.1:8081", Role: "gpu_node",
		Hardware: node.Hardware{OS: "windows", Arch: "amd64", RAMTotalGB: 32, RAMFreeGB: 24, VRAMTotalGB: 24, VRAMFreeGB: 22, MemoryBandwidthGBs: 936},
		Runtimes: []string{"llama-server"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.Approve("win-gpu", []string{"local", "approved"}); err != nil {
		t.Fatal(err)
	}
	if err := mgr.SaveState(stateFile); err != nil {
		t.Fatal(err)
	}

	// Seed policy with an existing manual override for kokoro-82m to verify it is preserved.
	pol := policy.DefaultPolicy()
	pol.Overrides.Models["kokoro-82m"] = policy.ModelOverride{Nodes: []string{"node-large"}, Runtime: "mlx-audio", Pinned: true}
	if err := savePolicyFile(polFile, pol); err != nil {
		t.Fatal(err)
	}

	// 1. Default status: disabled.
	var stOut bytes.Buffer
	rc := Run(context.Background(), []string{"sidecars", "status", "--state", stateFile, "--policy", polFile, "--json"}, IO{
		Stdout: &stOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK || !strings.Contains(stOut.String(), `"enabled":false`) {
		t.Fatalf("expected disabled sidecars by default, rc=%d out=%s", rc, stOut.String())
	}

	// 2. Enable --all --apply persists policy.sidecars + optimal pinned config while keeping manual override.
	var enOut bytes.Buffer
	rc = Run(context.Background(), []string{"sidecars", "enable", "--all", "--apply", "--state", stateFile, "--policy", polFile, "--json"}, IO{
		Stdout: &enOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK || !strings.Contains(enOut.String(), `"applied":true`) || !strings.Contains(enOut.String(), `"/v1/audio/speech"`) || !strings.Contains(enOut.String(), `"/v1/images/generations"`) {
		t.Fatalf("sidecars enable failed: rc=%d out=%s", rc, enOut.String())
	}

	reloaded, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatalf("reload saved policy: %v", err)
	}
	sc := reloaded.EffectiveSidecars()
	if !sc.Enabled || !sc.TTS || !sc.STT || !sc.Image {
		t.Fatalf("expected all sidecars enabled in saved policy, got %+v", sc)
	}
	if ov := reloaded.Overrides.Models["kokoro-82m"]; ov.Runtime != "mlx-audio" || len(ov.Nodes) != 1 || ov.Nodes[0] != "node-large" {
		t.Fatalf("manual override for kokoro-82m was clobbered: %+v", ov)
	}
	if ov := reloaded.Overrides.Models["flux-schnell-4bit"]; !ov.Pinned || len(ov.Nodes) != 1 || ov.Nodes[0] != "win-gpu" {
		t.Fatalf("expected flux-schnell-4bit auto-pinned on win-gpu, got %+v", ov)
	}

	// 3. Disable --image --apply disables only image while keeping tts/stt active.
	var disOut bytes.Buffer
	rc = Run(context.Background(), []string{"sidecars", "disable", "--image", "--apply", "--state", stateFile, "--policy", polFile, "--json"}, IO{
		Stdout: &disOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("sidecars disable --image failed: rc=%d out=%s", rc, disOut.String())
	}
	var disEnv struct {
		Data struct {
			Sidecars policy.SidecarsConfig `json:"sidecars"`
		} `json:"data"`
	}
	_ = json.Unmarshal(disOut.Bytes(), &disEnv)
	if !disEnv.Data.Sidecars.Enabled || !disEnv.Data.Sidecars.TTS || !disEnv.Data.Sidecars.STT || disEnv.Data.Sidecars.Image {
		t.Fatalf("expected only image disabled, got %+v", disEnv.Data.Sidecars)
	}
}
