package catalog

import (
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestPlanSidecarsDisabledByDefault(t *testing.T) {
	nodes := []node.Node{
		{ID: "gpu-1", State: node.StateApproved, Hardware: node.Hardware{VRAMTotalGB: 24, VRAMFreeGB: 22, RAMTotalGB: 32, RAMFreeGB: 24, MemoryBandwidthGBs: 900}},
	}
	plan := PlanSidecars(nodes, policy.DefaultSidecars(), nil)
	if plan.Enabled || len(plan.Placements) != 0 {
		t.Fatalf("expected disabled sidecars to produce 0 placements, got %+v", plan)
	}
}

func TestPlanSidecarsOptimalHeterogeneousPlacement(t *testing.T) {
	nodes := []node.Node{
		{
			ID: "node-large", State: node.StateApproved, Role: "high_ram_island",
			Hardware: node.Hardware{OS: "darwin", Arch: "arm64", RAMTotalGB: 512, RAMFreeGB: 400, VRAMTotalGB: 384, VRAMFreeGB: 384, UnifiedMemory: true, MemoryBandwidthGBs: 800},
		},
		{
			ID: "win-gpu", State: node.StateApproved, Role: "gpu_node",
			Hardware: node.Hardware{OS: "windows", Arch: "amd64", RAMTotalGB: 32, RAMFreeGB: 20, VRAMTotalGB: 24, VRAMFreeGB: 22, MemoryBandwidthGBs: 936},
		},
		{
			ID: "linux-hub", State: node.StateApproved, Role: "cpu_hub",
			Hardware: node.Hardware{OS: "linux", Arch: "amd64", RAMTotalGB: 64, RAMFreeGB: 50, VRAMTotalGB: 0, VRAMFreeGB: 0, MemoryBandwidthGBs: 60},
		},
	}
	cfg := policy.DefaultSidecars()
	cfg.Enabled = true
	cfg.TTS = true
	cfg.STT = true
	cfg.Image = true

	plan := PlanSidecars(nodes, cfg, nil)
	if len(plan.Placements) != 3 {
		t.Fatalf("expected 3 sidecar placements (image, stt, tts), got %+v (skipped=%v)", plan.Placements, plan.Skipped)
	}
	byKind := map[string]SidecarPlacement{}
	for _, p := range plan.Placements {
		byKind[p.Kind] = p
		if p.Strategy != "single" {
			t.Fatalf("sidecar %s must be single-node: %+v", p.Kind, p)
		}
		if (p.Kind == SidecarTTS || p.Kind == SidecarSTT) && !p.Pinned {
			t.Fatalf("voice sidecar %s must be pinned by default: %+v", p.Kind, p)
		}
		if p.Kind == SidecarImage && p.Pinned {
			t.Fatalf("image sidecar must be yieldable (unpinned) by default: %+v", p)
		}
	}
	// Verify explicit PinImage=true pins ImageGen.
	pinImg := true
	cfgPinImg := cfg
	cfgPinImg.PinImage = &pinImg
	planPinImg := PlanSidecars(nodes, cfgPinImg, nil)
	for _, p := range planPinImg.Placements {
		if p.Kind == SidecarImage && !p.Pinned {
			t.Fatalf("expected image sidecar pinned when PinImage=true: %+v", p)
		}
	}
	// ImageGen should prefer the high-bandwidth discrete GPU (win-gpu) with Flux.
	if byKind[SidecarImage].NodeID != "win-gpu" || byKind[SidecarImage].ModelID != "flux-schnell-4bit" {
		t.Fatalf("expected flux-schnell-4bit on win-gpu, got %+v", byKind[SidecarImage])
	}
	// TTS/STT should preserve the 512GB node-large primary LLM island.
	if byKind[SidecarTTS].NodeID == "node-large" {
		t.Fatalf("expected TTS to preserve primary node-large headroom, got %+v", byKind[SidecarTTS])
	}
	if byKind[SidecarSTT].ModelID != "whisper-large-v3-turbo" {
		t.Fatalf("expected whisper-large-v3-turbo when GPU node available, got %+v", byKind[SidecarSTT])
	}

	// Verify manual override takes precedence.
	ovr := &policy.OverridesConfig{
		Models: map[string]policy.ModelOverride{
			"kokoro-82m": {Nodes: []string{"node-large"}, Runtime: "mlx-audio", Pinned: true},
		},
	}
	planOvr := PlanSidecars(nodes, cfg, ovr)
	for _, p := range planOvr.Placements {
		if p.Kind == SidecarTTS && (p.NodeID != "node-large" || p.Runtime != "mlx-audio" || !p.Overridden) {
			t.Fatalf("expected manual override for kokoro-82m on node-large/mlx-audio, got %+v", p)
		}
	}
}

func TestPlanSidecarsCPUOnlyFallbackAndGracefulSkip(t *testing.T) {
	nodes := []node.Node{
		{ID: "cpu-only", State: node.StateApproved, Role: "edge", Hardware: node.Hardware{OS: "linux", Arch: "amd64", RAMTotalGB: 16, RAMFreeGB: 12}},
	}
	cfg := policy.DefaultSidecars()
	cfg.Enabled = true
	cfg.TTS = true
	cfg.STT = true
	cfg.Image = true

	plan := PlanSidecars(nodes, cfg, nil)
	byKind := map[string]SidecarPlacement{}
	for _, p := range plan.Placements {
		byKind[p.Kind] = p
	}
	if byKind[SidecarTTS].ModelID != "kokoro-82m" {
		t.Fatalf("expected kokoro-82m on CPU-only node, got %+v", byKind[SidecarTTS])
	}
	if byKind[SidecarSTT].ModelID != "whisper-small" {
		t.Fatalf("expected whisper-small fallback on CPU-only node, got %+v", byKind[SidecarSTT])
	}
	if plan.Skipped[SidecarImage] == "" {
		t.Fatalf("expected image sidecar gracefully skipped on 0-VRAM CPU-only node, got %+v", plan)
	}
}
