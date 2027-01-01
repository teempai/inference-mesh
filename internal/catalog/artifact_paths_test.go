package catalog

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
)

func TestResolveArtifactPathPerRuntime(t *testing.T) {
	root := filepath.Join(t.TempDir(), "models")

	gguf, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "llama-server", root)
	if err != nil {
		t.Fatalf("llama-server resolve: %v", err)
	}
	wantGGUF := filepath.Join(root, "gguf", "Qwen", "Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	if !gguf.Resolved || gguf.Kind != ArtifactKindGGUFFile || gguf.LocalPath != wantGGUF {
		t.Fatalf("unexpected gguf resolution: %+v", gguf)
	}
	if gguf.EngineModelArg() != wantGGUF {
		t.Fatalf("engine arg should prefer resolved local path, got %q", gguf.EngineModelArg())
	}
	if gguf.Exists {
		t.Fatal("nonexistent path must report Exists=false")
	}

	rpc, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "rpc-server", root)
	if err != nil || rpc.LocalPath != wantGGUF {
		t.Fatalf("rpc-server should share gguf path: %+v %v", rpc, err)
	}

	mlx, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "vllm-mlx", root)
	if err != nil {
		t.Fatalf("vllm-mlx resolve: %v", err)
	}
	wantMLX := filepath.Join(root, "mlx", "mlx-community", "Qwen2.5-0.5B-Instruct-4bit")
	if !mlx.Resolved || mlx.Kind != ArtifactKindMLXSnapshot || mlx.LocalPath != wantMLX || mlx.Repo != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" {
		t.Fatalf("unexpected mlx resolution: %+v", mlx)
	}
	for _, rt := range []string{"omlx", "mlx-lm", "exo"} {
		got, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", rt, root)
		if err != nil || got.LocalPath != wantMLX || got.Kind != ArtifactKindMLXSnapshot {
			t.Fatalf("%s resolution mismatch: %+v %v", rt, got, err)
		}
	}

	hf, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "vllm", root)
	if err != nil {
		t.Fatalf("vllm resolve: %v", err)
	}
	wantHF := filepath.Join(root, "hf", "Qwen", "Qwen2.5-0.5B-Instruct")
	if !hf.Resolved || hf.Kind != ArtifactKindHFSnapshotDir || hf.LocalPath != wantHF {
		t.Fatalf("unexpected hf resolution: %+v", hf)
	}
	sg, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "sglang", root)
	if err != nil || sg.LocalPath != wantHF {
		t.Fatalf("sglang resolution mismatch: %+v %v", sg, err)
	}

	// Ollama manages its own store: no local path, native tag preserved.
	ol, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "ollama", root)
	if err != nil {
		t.Fatalf("ollama resolve: %v", err)
	}
	if ol.Resolved || ol.LocalPath != "" || ol.Kind != ArtifactKindOllamaTag || ol.NativeRef != "qwen2.5:0.5b" {
		t.Fatalf("unexpected ollama resolution: %+v", ol)
	}
	if ol.EngineModelArg() != "qwen2.5:0.5b" {
		t.Fatalf("ollama engine arg should be native tag, got %q", ol.EngineModelArg())
	}
}

func TestResolveArtifactPathCustomAndFailClosed(t *testing.T) {
	root := t.TempDir()
	// Set a real temp .gguf file so Exists=true.
	ggufFile := filepath.Join(root, "custom.gguf")
	if err := os.WriteFile(ggufFile, []byte("dummy"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := ResolveArtifactPath(ggufFile, "llama-server", root)
	if err != nil {
		t.Fatalf("custom abs path rejected: %v", err)
	}
	if !got.Resolved || got.Kind != ArtifactKindGGUFFile || got.LocalPath != filepath.Clean(ggufFile) || !got.Exists {
		t.Fatalf("unexpected custom path resolution: %+v", got)
	}
	rel, err := ResolveArtifactPath("./local-model.gguf", "llama-server", root)
	if err != nil || !rel.Resolved || rel.Kind != ArtifactKindGGUFFile {
		t.Fatalf("custom relative gguf rejected: %+v %v", rel, err)
	}
	// Bare unknown model ID for path-based runtime fails closed.
	if _, err := ResolveArtifactPath("my-custom-tag:latest", "llama-server", root); !errors.Is(err, ErrNoLocalArtifactPath) {
		t.Fatalf("expected ErrNoLocalArtifactPath, got %v", err)
	}
	// Known model requires models dir for path-based runtimes.
	if _, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "llama-server", ""); !errors.Is(err, ErrNoLocalArtifactPath) {
		t.Fatalf("expected missing modelsDir error, got %v", err)
	}
	// Unsupported runtime fails closed.
	if _, err := ResolveArtifactPath("qwen2.5-0.5b-instruct", "unknown-engine", root); err == nil || !strings.Contains(err.Error(), "unsupported runtime") {
		t.Fatalf("expected unsupported runtime error, got %v", err)
	}
	// Empty model id fails closed.
	if _, err := ResolveArtifactPath("", "llama-server", root); !errors.Is(err, ErrNoLocalArtifactPath) {
		t.Fatalf("expected empty model id error, got %v", err)
	}
}

func TestPersistModelArtifactPathStoresInNodeState(t *testing.T) {
	root := filepath.Join(t.TempDir(), "models")
	m := node.NewManager()
	n := node.Node{ID: "node-a", Name: "node-a", Address: "127.0.0.1:9001", Runtimes: []string{"llama-server"}}
	if _, err := m.Enroll(n); err != nil {
		t.Fatal(err)
	}
	rp, err := PersistModelArtifactPath(m, "node-a", "qwen2.5-0.5b-instruct", "llama-server", root)
	if err != nil {
		t.Fatalf("persist artifact path: %v", err)
	}
	stored, ok := m.ResolveArtifactPath("node-a", "qwen2.5-0.5b-instruct")
	if !ok || stored != rp.LocalPath {
		t.Fatalf("persisted path mismatch: stored=%q ok=%v want=%q", stored, ok, rp.LocalPath)
	}
	// Ollama tag resolves without persisting a filesystem path.
	if ol, err := PersistModelArtifactPath(m, "node-a", "qwen2.5-0.5b-instruct", "ollama", root); err != nil || ol.Resolved {
		t.Fatalf("ollama persist should be no-op: %+v %v", ol, err)
	}
	if got, _ := m.ResolveArtifactPath("node-a", "qwen2.5-0.5b-instruct"); got != rp.LocalPath {
		t.Fatalf("ollama resolution overwrote llama path: %q", got)
	}
	if _, err := PersistModelArtifactPath(nil, "node-a", "qwen2.5-0.5b-instruct", "llama-server", root); err == nil {
		t.Fatal("nil manager must fail")
	}
}

func TestDefaultModelsDirIsClean(t *testing.T) {
	dir := DefaultModelsDir()
	if dir != "" && !filepath.IsAbs(dir) {
		t.Fatalf("default models dir should be absolute or empty, got %q", dir)
	}
}
