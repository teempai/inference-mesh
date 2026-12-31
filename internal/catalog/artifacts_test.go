package catalog

import (
	"errors"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
)

func TestResolveArtifactAcrossEngines(t *testing.T) {
	art, ref, known := ResolveArtifact("qwen2.5-32b-instruct", "ollama")
	if !known || ref != "qwen2.5:32b" || art.DiskGB != 20.0 {
		t.Fatalf("unexpected ollama artifact: art=%+v ref=%q known=%v", art, ref, known)
	}
	_, mlxRef, known := ResolveArtifact("qwen2.5-32b-instruct", "vllm-mlx")
	if !known || mlxRef != "mlx-community/Qwen2.5-32B-Instruct-4bit" {
		t.Fatalf("unexpected mlx ref: %q", mlxRef)
	}
	_, ggufRef, known := ResolveArtifact("qwen2.5-32b-instruct", "llama-server")
	if !known || ggufRef != "Qwen/Qwen2.5-32B-Instruct-GGUF:qwen2.5-32b-instruct-q4_k_m.gguf" {
		t.Fatalf("unexpected gguf ref: %q", ggufRef)
	}
	_, customRef, known := ResolveArtifact("my-custom-tag:latest", "ollama")
	if known || customRef != "my-custom-tag:latest" {
		t.Fatalf("custom model should pass through: ref=%q known=%v", customRef, known)
	}
}

func TestCheckDiskBudgetGuardrails(t *testing.T) {
	n := node.Node{
		ID: "disk-node",
		Hardware: node.Hardware{
			DiskFreeGB:   50,
			DiskBudgetGB: 40,
			MaxDiskGB:    25,
			AutoDownload: false,
		},
	}
	if err := CheckDiskBudget(n, 20); !errors.Is(err, ErrDiskBudgetExceeded) {
		t.Fatalf("expected error when auto_download=false, got %v", err)
	}
	n.Hardware.AutoDownload = true
	if err := CheckDiskBudget(n, 20); err != nil {
		t.Fatalf("expected 20GB to fit within 25GB cap, got %v", err)
	}
	if err := CheckDiskBudget(n, 30); !errors.Is(err, ErrDiskBudgetExceeded) {
		t.Fatalf("expected 30GB to exceed max_disk_gb=25, got %v", err)
	}
}
