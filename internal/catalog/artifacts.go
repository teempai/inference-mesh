package catalog

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/teempai/inference-mesh/internal/node"
)

// ErrDiskBudgetExceeded is returned when pulling a model would violate a
// node's auto_download, disk_free, disk_budget, or max_disk_gb guardrails.
var ErrDiskBudgetExceeded = errors.New("model pull exceeds node disk budget or auto-download policy")

// ErrNoLocalArtifactPath is returned when a local on-disk artifact path cannot
// be resolved for a model/runtime pair (e.g. unknown custom bare model ID or
// missing models directory).
var ErrNoLocalArtifactPath = errors.New("cannot resolve local model artifact path")

// Local artifact layout kinds persisted in node state.
const (
	ArtifactKindGGUFFile      = "gguf_file"
	ArtifactKindHFSnapshotDir = "hf_snapshot_dir"
	ArtifactKindMLXSnapshot   = "mlx_snapshot_dir"
	ArtifactKindOllamaTag     = "ollama_tag"
)

// ResolvedArtifactPath describes where a model's local on-disk artifact lives
// after a pull/download so managed engine launch specs can pass
// `-m <gguf-path>` for llama-server or an HF/MLX snapshot dir for
// vllm-mlx/mlx-lm/exo/vllm/sglang without manual path flags.
type ResolvedArtifactPath struct {
	ModelID   string `json:"model_id"`
	Runtime   string `json:"runtime"`
	Kind      string `json:"kind"`
	Repo      string `json:"repo,omitempty"`
	File      string `json:"file,omitempty"`
	LocalPath string `json:"local_path,omitempty"`
	NativeRef string `json:"native_ref"`
	Resolved  bool   `json:"resolved"`
	Exists    bool   `json:"exists,omitempty"`
}

// EngineModelArg returns the value that should be passed to the engine's model
// flag: the resolved local path when available, otherwise the native reference.
func (r ResolvedArtifactPath) EngineModelArg() string {
	if r.Resolved && r.LocalPath != "" {
		return r.LocalPath
	}
	return r.NativeRef
}

// DefaultModelsDir returns the default local artifact root
// (~/.inference-mesh/models).
func DefaultModelsDir() string {
	home, err := os.UserHomeDir()
	if err != nil || strings.TrimSpace(home) == "" {
		return ""
	}
	return filepath.Join(home, ".inference-mesh", "models")
}

// ResolveArtifactPath computes the deterministic local on-disk path for a
// catalog model on the target runtime. Layout:
//   - llama-server/rpc-server: <modelsDir>/gguf/<GGUFRepo>/<GGUFFile>
//   - vllm-mlx/mlx-lm/exo:     <modelsDir>/mlx/<MLXRepo>
//   - vllm/sglang:             <modelsDir>/hf/<HFRepo>
//   - ollama:                  no local path (managed by the Ollama store)
//
// Custom path-like model IDs (absolute/relative paths or *.gguf) pass through
// as resolved local artifacts. Unknown bare custom IDs fail closed with
// ErrNoLocalArtifactPath for path-based engines.
func ResolveArtifactPath(modelID, runtimeName, modelsDir string) (ResolvedArtifactPath, error) {
	id := strings.TrimSpace(modelID)
	rt := strings.ToLower(strings.TrimSpace(runtimeName))
	if id == "" {
		return ResolvedArtifactPath{}, fmt.Errorf("%w: empty model id", ErrNoLocalArtifactPath)
	}
	art, nativeRef, known := ResolveArtifact(id, rt)
	out := ResolvedArtifactPath{ModelID: id, Runtime: rt, NativeRef: nativeRef}

	if !known {
		if rt == "ollama" {
			out.Kind = ArtifactKindOllamaTag
			return out, nil
		}
		if looksLikeLocalPath(id) {
			kind := ArtifactKindMLXSnapshot
			switch rt {
			case "llama-server", "rpc-server":
				kind = ArtifactKindGGUFFile
			case "vllm", "sglang":
				kind = ArtifactKindHFSnapshotDir
			case "vllm-mlx", "mlx-lm", "exo":
				kind = ArtifactKindMLXSnapshot
			default:
				return out, fmt.Errorf("%w: runtime %q does not accept local artifact paths", ErrNoLocalArtifactPath, runtimeName)
			}
			p := expandLocalPath(id)
			out.Kind = kind
			out.LocalPath = filepath.Clean(p)
			out.Resolved = true
			out.Exists = pathExists(out.LocalPath)
			return out, nil
		}
		return out, fmt.Errorf("%w: model %q is not in the catalog and is not a local path", ErrNoLocalArtifactPath, modelID)
	}

	switch rt {
	case "ollama":
		out.Kind = ArtifactKindOllamaTag
		return out, nil
	case "llama-server", "rpc-server":
		if art.GGUFRepo == "" || art.GGUFFile == "" {
			return out, fmt.Errorf("%w: model %q has no GGUF artifact", ErrNoLocalArtifactPath, modelID)
		}
		root := strings.TrimSpace(modelsDir)
		if root == "" {
			return out, fmt.Errorf("%w: models directory is required for %s", ErrNoLocalArtifactPath, rt)
		}
		p := filepath.Join(root, "gguf", filepath.FromSlash(art.GGUFRepo), art.GGUFFile)
		out.Kind = ArtifactKindGGUFFile
		out.Repo = art.GGUFRepo
		out.File = art.GGUFFile
		out.LocalPath = filepath.Clean(p)
		out.Resolved = true
		out.Exists = pathExists(out.LocalPath)
		return out, nil
	case "vllm-mlx", "mlx-lm", "exo":
		if art.MLXRepo == "" {
			return out, fmt.Errorf("%w: model %q has no MLX artifact", ErrNoLocalArtifactPath, modelID)
		}
		root := strings.TrimSpace(modelsDir)
		if root == "" {
			return out, fmt.Errorf("%w: models directory is required for %s", ErrNoLocalArtifactPath, rt)
		}
		p := filepath.Join(root, "mlx", filepath.FromSlash(art.MLXRepo))
		out.Kind = ArtifactKindMLXSnapshot
		out.Repo = art.MLXRepo
		out.LocalPath = filepath.Clean(p)
		out.Resolved = true
		out.Exists = pathExists(out.LocalPath)
		return out, nil
	case "vllm", "sglang":
		if art.HFRepo == "" {
			return out, fmt.Errorf("%w: model %q has no HF artifact", ErrNoLocalArtifactPath, modelID)
		}
		root := strings.TrimSpace(modelsDir)
		if root == "" {
			return out, fmt.Errorf("%w: models directory is required for %s", ErrNoLocalArtifactPath, rt)
		}
		p := filepath.Join(root, "hf", filepath.FromSlash(art.HFRepo))
		out.Kind = ArtifactKindHFSnapshotDir
		out.Repo = art.HFRepo
		out.LocalPath = filepath.Clean(p)
		out.Resolved = true
		out.Exists = pathExists(out.LocalPath)
		return out, nil
	default:
		return out, fmt.Errorf("%w: unsupported runtime %q", ErrNoLocalArtifactPath, runtimeName)
	}
}

// PersistModelArtifactPath resolves the local artifact path for modelID on
// runtimeName and persists it in node state (node.ModelPaths) so subsequent
// engine launches can use it without manual path flags.
func PersistModelArtifactPath(mgr *node.Manager, nodeID, modelID, runtimeName, modelsDir string) (ResolvedArtifactPath, error) {
	if mgr == nil {
		return ResolvedArtifactPath{}, errors.New("nil node manager")
	}
	rp, err := ResolveArtifactPath(modelID, runtimeName, modelsDir)
	if err != nil {
		return rp, err
	}
	if !rp.Resolved || rp.LocalPath == "" {
		return rp, nil
	}
	if err := mgr.SetModelPath(nodeID, rp.ModelID, rp.LocalPath); err != nil {
		return rp, err
	}
	return rp, nil
}

func looksLikeLocalPath(id string) bool {
	if filepath.IsAbs(id) || strings.HasPrefix(id, "./") || strings.HasPrefix(id, "../") ||
		strings.HasPrefix(id, "~/") || strings.HasPrefix(id, ".\\") || strings.HasPrefix(id, "..\\") {
		return true
	}
	lower := strings.ToLower(id)
	if strings.HasSuffix(lower, ".gguf") {
		return true
	}
	if strings.ContainsAny(id, `/\`) {
		return true
	}
	return false
}

func expandLocalPath(p string) string {
	if strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

func pathExists(p string) bool {
	if p == "" {
		return false
	}
	_, err := os.Stat(p)
	return err == nil
}

// ModelArtifact maps a canonical catalog model ID to engine-native model
// identifiers across Ollama, llama.cpp (GGUF), MLX/exo, and vLLM/SGLang.
type ModelArtifact struct {
	ModelID   string  `json:"model_id"`
	OllamaTag string  `json:"ollama_tag,omitempty"`
	GGUFRepo  string  `json:"gguf_repo,omitempty"`
	GGUFFile  string  `json:"gguf_file,omitempty"`
	MLXRepo   string  `json:"mlx_repo,omitempty"`
	HFRepo    string  `json:"hf_repo,omitempty"`
	DiskGB    float64 `json:"disk_gb"`
}

var builtinArtifacts = map[string]ModelArtifact{
	"qwen2.5-0.5b-instruct":         {ModelID: "qwen2.5-0.5b-instruct", OllamaTag: "qwen2.5:0.5b", GGUFRepo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", GGUFFile: "qwen2.5-0.5b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-0.5B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-0.5B-Instruct", DiskGB: 0.5},
	"llama3.2-1b-instruct":          {ModelID: "llama3.2-1b-instruct", OllamaTag: "llama3.2:1b", GGUFRepo: "bartowski/Llama-3.2-1B-Instruct-GGUF", GGUFFile: "Llama-3.2-1B-Instruct-Q4_K_M.gguf", MLXRepo: "mlx-community/Llama-3.2-1B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.2-1B-Instruct", DiskGB: 0.95},
	"llama-guard-3-1b":              {ModelID: "llama-guard-3-1b", OllamaTag: "llama-guard3:1b", GGUFRepo: "bartowski/Llama-Guard-3-1B-GGUF", GGUFFile: "Llama-Guard-3-1B-Q4_K_M.gguf", MLXRepo: "mlx-community/Llama-Guard-3-1B-4bit", HFRepo: "meta-llama/Llama-Guard-3-1B", DiskGB: 1.0},
	"qwen2.5-3b-instruct":           {ModelID: "qwen2.5-3b-instruct", OllamaTag: "qwen2.5:3b", GGUFRepo: "Qwen/Qwen2.5-3B-Instruct-GGUF", GGUFFile: "qwen2.5-3b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-3B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-3B-Instruct", DiskGB: 2.3},
	"nomic-embed-text-v1.5":         {ModelID: "nomic-embed-text-v1.5", OllamaTag: "nomic-embed-text", GGUFRepo: "nomic-ai/nomic-embed-text-v1.5-GGUF", GGUFFile: "nomic-embed-text-v1.5.f16.gguf", MLXRepo: "mlx-community/nomic-embed-text-v1.5", HFRepo: "nomic-ai/nomic-embed-text-v1.5", DiskGB: 0.4},
	"bge-m3":                        {ModelID: "bge-m3", OllamaTag: "bge-m3", GGUFRepo: "BAAI/bge-m3-GGUF", GGUFFile: "bge-m3-f16.gguf", MLXRepo: "mlx-community/bge-m3", HFRepo: "BAAI/bge-m3", DiskGB: 1.3},
	"qwen2.5-coder-7b-instruct":     {ModelID: "qwen2.5-coder-7b-instruct", OllamaTag: "qwen2.5-coder:7b", GGUFRepo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", GGUFFile: "qwen2.5-coder-7b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-Coder-7B-Instruct", DiskGB: 5.0},
	"deepseek-r1-distill-qwen-7b":   {ModelID: "deepseek-r1-distill-qwen-7b", OllamaTag: "deepseek-r1:7b", GGUFRepo: "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF", GGUFFile: "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", MLXRepo: "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit", HFRepo: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", DiskGB: 5.1},
	"llama3.1-8b-instruct":          {ModelID: "llama3.1-8b-instruct", OllamaTag: "llama3.1:8b", GGUFRepo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", GGUFFile: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", MLXRepo: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.1-8B-Instruct", DiskGB: 5.2},
	"qwen2.5-vl-7b-instruct":        {ModelID: "qwen2.5-vl-7b-instruct", OllamaTag: "qwen2.5vl:7b", GGUFRepo: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF", GGUFFile: "qwen2.5-vl-7b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-VL-7B-Instruct", DiskGB: 5.3},
	"mistral-nemo-12b-instruct":     {ModelID: "mistral-nemo-12b-instruct", OllamaTag: "mistral-nemo:12b", GGUFRepo: "bartowski/Mistral-Nemo-Instruct-2407-GGUF", GGUFFile: "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf", MLXRepo: "mlx-community/Mistral-Nemo-Instruct-2407-4bit", HFRepo: "mistralai/Mistral-Nemo-Instruct-2407", DiskGB: 7.8},
	"deepseek-v2-lite-chat":         {ModelID: "deepseek-v2-lite-chat", OllamaTag: "deepseek-v2:16b", GGUFRepo: "bartowski/DeepSeek-V2-Lite-Chat-GGUF", GGUFFile: "DeepSeek-V2-Lite-Chat-Q4_K_M.gguf", MLXRepo: "mlx-community/DeepSeek-V2-Lite-Chat-4bit", HFRepo: "deepseek-ai/DeepSeek-V2-Lite-Chat", DiskGB: 9.5},
	"qwen2.5-coder-14b-instruct":    {ModelID: "qwen2.5-coder-14b-instruct", OllamaTag: "qwen2.5-coder:14b", GGUFRepo: "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", GGUFFile: "qwen2.5-coder-14b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-Coder-14B-Instruct", DiskGB: 9.5},
	"mistral-small-24b-instruct":    {ModelID: "mistral-small-24b-instruct", OllamaTag: "mistral-small:24b", GGUFRepo: "bartowski/Mistral-Small-24B-Instruct-2501-GGUF", GGUFFile: "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf", MLXRepo: "mlx-community/Mistral-Small-24B-Instruct-2501-4bit", HFRepo: "mistralai/Mistral-Small-24B-Instruct-2501", DiskGB: 15.0},
	"qwen2.5-32b-instruct":          {ModelID: "qwen2.5-32b-instruct", OllamaTag: "qwen2.5:32b", GGUFRepo: "Qwen/Qwen2.5-32B-Instruct-GGUF", GGUFFile: "qwen2.5-32b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-32B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-32B-Instruct", DiskGB: 20.0},
	"mixtral-8x7b-instruct":         {ModelID: "mixtral-8x7b-instruct", OllamaTag: "mixtral:8x7b", GGUFRepo: "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF", GGUFFile: "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf", MLXRepo: "mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit", HFRepo: "mistralai/Mixtral-8x7B-Instruct-v0.1", DiskGB: 27.3},
	"llama3.3-70b-instruct":         {ModelID: "llama3.3-70b-instruct", OllamaTag: "llama3.3:70b", GGUFRepo: "bartowski/Llama-3.3-70B-Instruct-GGUF", GGUFFile: "Llama-3.3-70B-Instruct-Q4_K_M.gguf", MLXRepo: "mlx-community/Llama-3.3-70B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.3-70B-Instruct", DiskGB: 42.0},
	"deepseek-r1-distill-llama-70b": {ModelID: "deepseek-r1-distill-llama-70b", OllamaTag: "deepseek-r1:70b", GGUFRepo: "bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF", GGUFFile: "DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf", MLXRepo: "mlx-community/DeepSeek-R1-Distill-Llama-70B-4bit", HFRepo: "deepseek-ai/DeepSeek-R1-Distill-Llama-70B", DiskGB: 42.0},
	"qwen2.5-72b-instruct":          {ModelID: "qwen2.5-72b-instruct", OllamaTag: "qwen2.5:72b", GGUFRepo: "Qwen/Qwen2.5-72B-Instruct-GGUF", GGUFFile: "qwen2.5-72b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-72B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-72B-Instruct", DiskGB: 44.1},
}

// ResolveArtifact maps modelID to its engine-native artifact reference for the
// target runtime. Unknown/custom IDs (such as a user's custom Ollama tag or
// local GGUF path) pass through cleanly as custom artifacts.
func ResolveArtifact(modelID, runtimeName string) (ModelArtifact, string, bool) {
	id := strings.TrimSpace(modelID)
	rt := strings.ToLower(strings.TrimSpace(runtimeName))
	art, known := builtinArtifacts[id]
	if !known {
		return ModelArtifact{ModelID: id}, id, false
	}
	switch rt {
	case "ollama":
		if art.OllamaTag != "" {
			return art, art.OllamaTag, true
		}
	case "llama-server", "rpc-server":
		if art.GGUFRepo != "" && art.GGUFFile != "" {
			return art, art.GGUFRepo + ":" + art.GGUFFile, true
		}
	case "vllm-mlx", "mlx-lm", "exo":
		if art.MLXRepo != "" {
			return art, art.MLXRepo, true
		}
	case "vllm", "sglang":
		if art.HFRepo != "" {
			return art, art.HFRepo, true
		}
	}
	return art, id, true
}

// CheckDiskBudget verifies fail-closed that pulling a model of diskGB onto n
// respects auto_download, free disk headroom (+2 GB safety buffer), max_disk_gb,
// and disk_budget_gb.
func CheckDiskBudget(n node.Node, diskGB float64) error {
	h := n.Hardware
	if !h.AutoDownload {
		return fmt.Errorf("%w: auto_download is disabled on node %q", ErrDiskBudgetExceeded, n.ID)
	}
	effectiveGB := diskGB
	if effectiveGB < 0 {
		effectiveGB = 0
	}
	if h.DiskFreeGB < effectiveGB+2.0 {
		return fmt.Errorf("%w: node %q has %.1f GB free < required %.1f GB (+2 GB safety headroom)", ErrDiskBudgetExceeded, n.ID, h.DiskFreeGB, effectiveGB)
	}
	if effectiveGB > 0 && h.MaxDiskGB > 0 && effectiveGB > h.MaxDiskGB {
		return fmt.Errorf("%w: model %.1f GB exceeds node %q max_disk_gb %.1f GB", ErrDiskBudgetExceeded, effectiveGB, n.ID, h.MaxDiskGB)
	}
	if effectiveGB > 0 && h.DiskBudgetGB > 0 && effectiveGB > h.DiskBudgetGB {
		return fmt.Errorf("%w: model %.1f GB exceeds node %q disk_budget_gb %.1f GB", ErrDiskBudgetExceeded, effectiveGB, n.ID, h.DiskBudgetGB)
	}
	return nil
}
