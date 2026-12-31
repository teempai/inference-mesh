package node

import (
	"path/filepath"
	"testing"
)

func TestSetModelPathAndResolveArtifactPath(t *testing.T) {
	m := NewManager()
	if _, err := m.Enroll(testNode("node-a", "127.0.0.1:9001")); err != nil {
		t.Fatal(err)
	}
	if _, ok := m.ResolveArtifactPath("node-a", "qwen2.5-0.5b-instruct"); ok {
		t.Fatal("expected no artifact path before set")
	}
	if err := m.SetModelPath("node-a", " qwen2.5-0.5b-instruct ", "/models/gguf/qwen/qwen.gguf"); err != nil {
		t.Fatalf("set model path: %v", err)
	}
	got, ok := m.ResolveArtifactPath("node-a", "qwen2.5-0.5b-instruct")
	if !ok || got != filepath.Clean("/models/gguf/qwen/qwen.gguf") {
		t.Fatalf("unexpected path: %q ok=%v", got, ok)
	}
	n, _ := m.Get("node-a")
	if !n.HasLocalArtifactPath("qwen2.5-0.5b-instruct") {
		t.Fatal("node should report local artifact path")
	}
	// Clone must deep-copy ModelPaths.
	cp := n.Clone()
	cp.ModelPaths["qwen2.5-0.5b-instruct"] = "/tampered/path.gguf"
	again, _ := m.Get("node-a")
	if p, _ := again.ResolveArtifactPath("qwen2.5-0.5b-instruct"); p != filepath.Clean("/models/gguf/qwen/qwen.gguf") {
		t.Fatalf("clone mutated manager state: %q", p)
	}

	// Fail closed for empty values and unknown node.
	if err := m.SetModelPath("node-a", "", "/x.gguf"); err == nil {
		t.Fatal("empty model id must fail")
	}
	if err := m.SetModelPath("node-a", "m", "   "); err == nil {
		t.Fatal("empty path must fail")
	}
	if err := m.SetModelPath("missing", "m", "/x.gguf"); err == nil {
		t.Fatal("unknown node must fail")
	}
}

func TestModelPathsPersistInStateFile(t *testing.T) {
	m := NewManager()
	if _, err := m.Enroll(testNode("node-a", "127.0.0.1:9001")); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Enroll(testNode("node-b", "10.0.0.2:9001")); err != nil {
		t.Fatal(err)
	}
	paths := map[string]string{
		"qwen2.5-0.5b-instruct": "/models/gguf/Qwen/qwen.gguf",
		"llama3.2-1b-instruct":  "/models/gguf/Meta/llama.gguf",
	}
	if err := m.SetModelPaths("node-a", paths); err != nil {
		t.Fatal(err)
	}
	if err := m.SetModelPath("node-b", "llama3.2-1b-instruct", "/other/llama.gguf"); err != nil {
		t.Fatal(err)
	}
	statePath := filepath.Join(t.TempDir(), "state.json")
	if err := m.SaveState(statePath); err != nil {
		t.Fatalf("save state: %v", err)
	}
	loaded := NewManager()
	if err := loaded.LoadState(statePath); err != nil {
		t.Fatalf("load state: %v", err)
	}
	if got, ok := loaded.ResolveArtifactPath("node-a", "qwen2.5-0.5b-instruct"); !ok || got != filepath.Clean("/models/gguf/Qwen/qwen.gguf") {
		t.Fatalf("round-trip lost node-a path: %q ok=%v", got, ok)
	}
	if got, ok := loaded.ResolveArtifactPath("node-b", "llama3.2-1b-instruct"); !ok || got != filepath.Clean("/other/llama.gguf") {
		t.Fatalf("round-trip lost node-b path: %q ok=%v", got, ok)
	}
	if _, ok := loaded.ResolveArtifactPath("node-b", "qwen2.5-0.5b-instruct"); ok {
		t.Fatal("node-b should not inherit node-a paths")
	}
}
