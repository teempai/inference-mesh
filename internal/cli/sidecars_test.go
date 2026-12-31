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
	runrt "github.com/teempai/inference-mesh/internal/runtime"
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
	if ov := reloaded.Overrides.Models["whisper-large-v3-turbo"]; !ov.Pinned || ov.Priority != "p0" {
		t.Fatalf("expected STT sidecar auto-pinned p0 by default, got %+v", ov)
	}
	if ov := reloaded.Overrides.Models["flux-schnell-4bit"]; ov.Pinned || ov.Priority != "p2" || len(ov.Nodes) != 1 || ov.Nodes[0] != "win-gpu" {
		t.Fatalf("expected flux-schnell-4bit yieldable (unpinned p2) on win-gpu by default, got %+v", ov)
	}

	// 3. Disable --image --apply disables only image and cleans up yieldable auto-override while keeping tts/stt active.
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
	reloadedAfterDis, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := reloadedAfterDis.Overrides.Models["flux-schnell-4bit"]; exists {
		t.Fatalf("expected disabled image auto-override to be cleaned up")
	}

	// 4. Enable --image --pin-image --apply pins flux-schnell-4bit as p0.
	var pinOut bytes.Buffer
	rc = Run(context.Background(), []string{"sidecars", "enable", "--image", "--pin-image", "--apply", "--state", stateFile, "--policy", polFile, "--json"}, IO{
		Stdout: &pinOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("sidecars enable --image --pin-image failed: rc=%d out=%s", rc, pinOut.String())
	}
	reloadedPin, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatal(err)
	}
	if !reloadedPin.EffectiveSidecars().PinImageEnabled() {
		t.Fatalf("expected pin_image=true persisted")
	}
	if ov := reloadedPin.Overrides.Models["flux-schnell-4bit"]; !ov.Pinned || ov.Priority != "p0" {
		t.Fatalf("expected flux-schnell-4bit pinned p0 with --pin-image, got %+v", ov)
	}
}

func TestSidecarImageYieldsToLLMAndColdReloadsOnDemand(t *testing.T) {
	ctx := context.Background()
	pol := policy.DefaultPolicy()
	auto := pol.EffectiveAutomation()
	auto.AutoLaunchEngines = true
	pol.Automation = &auto
	sc := policy.DefaultSidecars()
	sc.Enabled, sc.TTS, sc.Image = true, true, true
	pol.Sidecars = &sc

	mgr := node.NewManager()
	if _, err := mgr.Enroll(node.Node{
		ID: "gpu-24", Address: "127.0.0.1:8081", Role: "gpu_node",
		Hardware: node.Hardware{
			OS: "linux", Arch: "amd64", RAMTotalGB: 32, RAMFreeGB: 28,
			VRAMTotalGB: 24, VRAMFreeGB: 24, MemoryBandwidthGBs: 900,
		},
		Runtimes: []string{"llama-server", "kokoro-fastapi", "flux-server"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.Approve("gpu-24", []string{"local", "approved"}); err != nil {
		t.Fatal(err)
	}

	runner := &csRunner{}
	sup := runrt.NewSupervisor(runrt.SupervisorConfig{
		AutoLaunch: true, BindLoopbackOnly: true,
		AllowedRuntimes: pol.EffectiveSafety().AllowedManagedRuntimes,
		VRAMBudgetGB:    24,
		RAMBudgetGB:     32,
		Runner:          runner,
	})
	loader := &daemonColdStartLoader{
		NodeID: "gpu-24", Manager: mgr, Policy: pol, Supervisor: sup,
		Probe: func(context.Context, string) bool { return true },
	}

	// 1. Load pinned TTS (0.6 GB) and unpinned yieldable ImageGen (9.0 GB).
	if res, err := loader.EnsureModelLoaded(ctx, "kokoro-82m"); err != nil || !res.Loaded {
		t.Fatalf("TTS cold-start failed: res=%+v err=%v", res, err)
	}
	if res, err := loader.EnsureModelLoaded(ctx, "flux-schnell-4bit"); err != nil || !res.Loaded {
		t.Fatalf("ImageGen cold-start failed: res=%+v err=%v", res, err)
	}

	// 2. Load a 16 GB chat LLM -> exceeds 24 GB with ImageGen (0.6 + 9.0 + 16.0 = 25.6),
	//    so unpinned ImageGen yields automatically while pinned TTS stays resident.
	if _, _, err := sup.EnsureModel(ctx, runrt.LaunchSpec{
		ModelID: "chat-llm-14b", Runtime: "llama-server", Host: "127.0.0.1", Port: 18414,
		EstimatedMemoryGB: 16, EstimatedVRAMGB: 16, EstimatedRAMGB: 16,
	}); err != nil {
		t.Fatalf("chat LLM load should evict unpinned ImageGen and succeed: %v", err)
	}
	if _, _, ok := sup.ModelUsage("flux-schnell-4bit"); ok {
		t.Fatal("expected unpinned ImageGen to yield VRAM to chat LLM")
	}
	if _, _, ok := sup.ModelUsage("kokoro-82m"); !ok {
		t.Fatal("expected pinned TTS sidecar to remain resident")
	}

	// 3. Requesting ImageGen again reloads it on demand (evicting idle chat LLM).
	if res, err := loader.EnsureModelLoaded(ctx, "sidecar:image"); err != nil || !res.Loaded || res.AlreadyLoaded {
		t.Fatalf("expected ImageGen cold reload after yielding: res=%+v err=%v", res, err)
	}
	if _, _, ok := sup.ModelUsage("flux-schnell-4bit"); !ok {
		t.Fatal("expected ImageGen running after cold reload")
	}

	// 4. When PinImage=true, ImageGen is protected from eviction.
	_ = sup.StopModel(ctx, "flux-schnell-4bit")
	pinImg := true
	sc.PinImage = &pinImg
	pol.Sidecars = &sc
	if res, err := loader.EnsureModelLoaded(ctx, "flux-schnell-4bit"); err != nil || !res.Loaded {
		t.Fatalf("pinned ImageGen cold-start failed: res=%+v err=%v", res, err)
	}
	if _, _, err := sup.EnsureModel(ctx, runrt.LaunchSpec{
		ModelID: "chat-llm-14b", Runtime: "llama-server", Host: "127.0.0.1", Port: 18414,
		EstimatedMemoryGB: 16, EstimatedVRAMGB: 16, EstimatedRAMGB: 16,
	}); err == nil {
		t.Fatal("expected pinned ImageGen to reject eviction when memory is insufficient")
	}
	if _, _, ok := sup.ModelUsage("flux-schnell-4bit"); !ok {
		t.Fatal("expected pinned ImageGen to remain resident")
	}
}
