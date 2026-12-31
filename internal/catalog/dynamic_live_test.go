package catalog

import (
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestDynamicLiveModelPassthrough(t *testing.T) {
	pol := policy.DefaultPolicy()
	pol.Overrides = &policy.OverridesConfig{
		Models: map[string]policy.ModelOverride{
			"blocked-model:latest": {Strategy: "disabled"},
		},
	}
	eng := NewEngine(pol)

	n := fleetNode("ollama-box", "gpu_node", 64, 24, false, 936, 500, false, []string{"low_latency"}, []string{"ollama"})
	n.LoadedModels = []string{
		"qwen2.5:32b",
		"qwen2.5-coder:14b",
		"nomic-embed-text:latest",
		"mlx-community/Qwen2.5-VL-7B-4bit",
		"blocked-model:latest",
	}
	runnable := eng.Runnable([]node.Node{n})

	check := func(id, wantCap string) {
		t.Helper()
		rm, ok := findModel(runnable, id)
		if !ok || !rm.Runnable || !rm.Loaded {
			t.Fatalf("expected live model %q runnable and loaded, got %+v", id, rm)
		}
		foundCap := false
		for _, c := range rm.Capabilities {
			if c == wantCap {
				foundCap = true
			}
		}
		if !foundCap {
			t.Fatalf("expected live model %q to infer capability %q, got %v", id, wantCap, rm.Capabilities)
		}
	}

	check("qwen2.5:32b", "reasoning")
	check("qwen2.5-coder:14b", "code")
	check("nomic-embed-text:latest", "embed")
	check("mlx-community/Qwen2.5-VL-7B-4bit", "vision")
	if _, ok := findModel(runnable, "blocked-model:latest"); ok {
		t.Fatal("disabled live model override must not be exposed")
	}
}
