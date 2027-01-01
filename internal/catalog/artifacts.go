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
	ModelID            string `json:"model_id"`
	Runtime            string `json:"runtime"`
	Kind               string `json:"kind"`
	Repo               string `json:"repo,omitempty"`
	File               string `json:"file,omitempty"`
	Revision           string `json:"revision,omitempty"`
	SHA256             string `json:"sha256,omitempty"`
	ExpectedBytes      int64  `json:"expected_bytes,omitempty"`
	Publisher          string `json:"publisher,omitempty"`
	VerificationStatus string `json:"verification_status,omitempty"` // "pinned_sha256" or "unverified"
	LocalPath          string `json:"local_path,omitempty"`
	NativeRef          string `json:"native_ref"`
	Resolved           bool   `json:"resolved"`
	Exists             bool   `json:"exists,omitempty"`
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
//   - omlx/vllm-mlx/mlx-lm/exo: <modelsDir>/mlx/<MLXRepo>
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
			case "omlx", "vllm-mlx", "mlx-lm", "exo":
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
		out.Revision = art.GGUFRevision
		out.SHA256 = art.GGUFSHA256
		out.ExpectedBytes = art.GGUFSizeBytes
		out.Publisher = art.Publisher
		if out.Publisher == "" && strings.Contains(art.GGUFRepo, "/") {
			out.Publisher = strings.SplitN(art.GGUFRepo, "/", 2)[0]
		}
		if out.SHA256 != "" {
			out.VerificationStatus = "pinned_sha256"
		} else {
			out.VerificationStatus = "unverified"
		}
		out.LocalPath = filepath.Clean(p)
		out.Resolved = true
		out.Exists = pathExists(out.LocalPath)
		return out, nil
	case "omlx", "vllm-mlx", "mlx-lm", "exo":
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
	ModelID       string  `json:"model_id"`
	OllamaTag     string  `json:"ollama_tag,omitempty"`
	GGUFRepo      string  `json:"gguf_repo,omitempty"`
	GGUFFile      string  `json:"gguf_file,omitempty"`
	GGUFRevision  string  `json:"gguf_revision,omitempty"`
	GGUFSHA256    string  `json:"gguf_sha256,omitempty"`
	GGUFSizeBytes int64   `json:"gguf_size_bytes,omitempty"`
	Publisher     string  `json:"publisher,omitempty"`
	MLXRepo       string  `json:"mlx_repo,omitempty"`
	HFRepo        string  `json:"hf_repo,omitempty"`
	DiskGB        float64 `json:"disk_gb"`
}

var builtinArtifacts = map[string]ModelArtifact{
	"qwen2.5-0.5b-instruct": {
		ModelID: "qwen2.5-0.5b-instruct", OllamaTag: "qwen2.5:0.5b", Publisher: "Qwen",
		GGUFRepo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", GGUFFile: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
		GGUFRevision: "9217f5db79a29953eb74d5343926648285ec7e67", GGUFSHA256: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", GGUFSizeBytes: 491400032,
		MLXRepo: "mlx-community/Qwen2.5-0.5B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-0.5B-Instruct", DiskGB: 0.5,
	},
	"llama3.2-1b-instruct": {
		ModelID: "llama3.2-1b-instruct", OllamaTag: "llama3.2:1b", Publisher: "bartowski",
		GGUFRepo: "bartowski/Llama-3.2-1B-Instruct-GGUF", GGUFFile: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
		GGUFRevision: "067b946cf014b7c697f3654f621d577a3e3afd1c", GGUFSHA256: "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83", GGUFSizeBytes: 807694464,
		MLXRepo: "mlx-community/Llama-3.2-1B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.2-1B-Instruct", DiskGB: 0.95,
	},
	"llama-guard-3-1b": {ModelID: "llama-guard-3-1b", OllamaTag: "llama-guard3:1b", Publisher: "bartowski", GGUFRepo: "bartowski/Llama-Guard-3-1B-GGUF", GGUFFile: "Llama-Guard-3-1B-Q4_K_M.gguf", MLXRepo: "mlx-community/Llama-Guard-3-1B-4bit", HFRepo: "meta-llama/Llama-Guard-3-1B", DiskGB: 1.0},
	"qwen2.5-3b-instruct": {
		ModelID: "qwen2.5-3b-instruct", OllamaTag: "qwen2.5:3b", Publisher: "Qwen",
		GGUFRepo: "Qwen/Qwen2.5-3B-Instruct-GGUF", GGUFFile: "qwen2.5-3b-instruct-q4_k_m.gguf",
		GGUFRevision: "7dabda4d13d513e3e842b20f0d435c732f172cbe", GGUFSHA256: "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d", GGUFSizeBytes: 2104932768,
		MLXRepo: "mlx-community/Qwen2.5-3B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-3B-Instruct", DiskGB: 2.3,
	},
	"nomic-embed-text-v1.5": {
		ModelID: "nomic-embed-text-v1.5", OllamaTag: "nomic-embed-text", Publisher: "nomic-ai",
		GGUFRepo: "nomic-ai/nomic-embed-text-v1.5-GGUF", GGUFFile: "nomic-embed-text-v1.5.f16.gguf",
		GGUFRevision: "0188c9bf409793f810680a5a431e7b899c46104c", GGUFSHA256: "f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb", GGUFSizeBytes: 274290560,
		MLXRepo: "mlx-community/nomic-embed-text-v1.5", HFRepo: "nomic-ai/nomic-embed-text-v1.5", DiskGB: 0.4,
	},
	"bge-m3": {ModelID: "bge-m3", OllamaTag: "bge-m3", Publisher: "BAAI", GGUFRepo: "BAAI/bge-m3-GGUF", GGUFFile: "bge-m3-f16.gguf", MLXRepo: "mlx-community/bge-m3", HFRepo: "BAAI/bge-m3", DiskGB: 1.3},
	"qwen2.5-coder-7b-instruct": {
		ModelID: "qwen2.5-coder-7b-instruct", OllamaTag: "qwen2.5-coder:7b", Publisher: "Qwen",
		GGUFRepo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", GGUFFile: "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
		GGUFRevision: "13fb94bfda8c8cf22497dc57b78f391a9acb426a", GGUFSHA256: "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c", GGUFSizeBytes: 4683073536,
		MLXRepo: "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-Coder-7B-Instruct", DiskGB: 5.0,
	},
	"deepseek-r1-distill-qwen-7b": {
		ModelID: "deepseek-r1-distill-qwen-7b", OllamaTag: "deepseek-r1:7b", Publisher: "bartowski",
		GGUFRepo: "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF", GGUFFile: "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
		GGUFRevision: "361004151d4f4f6b446dc5e6d46fbf4422a80d5f", GGUFSHA256: "731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b", GGUFSizeBytes: 4683073504,
		MLXRepo: "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit", HFRepo: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", DiskGB: 5.1,
	},
	"llama3.1-8b-instruct": {
		ModelID: "llama3.1-8b-instruct", OllamaTag: "llama3.1:8b", Publisher: "bartowski",
		GGUFRepo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", GGUFFile: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
		GGUFRevision: "bf5b95e96dac0462e2a09145ec66cae9a3f12067", GGUFSHA256: "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c", GGUFSizeBytes: 4920739232,
		MLXRepo: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.1-8B-Instruct", DiskGB: 5.2,
	},
	"qwen2.5-vl-7b-instruct": {ModelID: "qwen2.5-vl-7b-instruct", OllamaTag: "qwen2.5vl:7b", Publisher: "Qwen", GGUFRepo: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF", GGUFFile: "qwen2.5-vl-7b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-VL-7B-Instruct", DiskGB: 5.3},
	"mistral-nemo-12b-instruct": {
		ModelID: "mistral-nemo-12b-instruct", OllamaTag: "mistral-nemo:12b", Publisher: "bartowski",
		GGUFRepo: "bartowski/Mistral-Nemo-Instruct-2407-GGUF", GGUFFile: "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
		GGUFRevision: "a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908", GGUFSHA256: "7c1a10d202d8788dbe5628dc962254d10654c853cae6aaeca0618f05490d4a46", GGUFSizeBytes: 7477208192,
		MLXRepo: "mlx-community/Mistral-Nemo-Instruct-2407-4bit", HFRepo: "mistralai/Mistral-Nemo-Instruct-2407", DiskGB: 7.8,
	},
	"deepseek-v2-lite-chat": {ModelID: "deepseek-v2-lite-chat", OllamaTag: "deepseek-v2:16b", Publisher: "bartowski", GGUFRepo: "bartowski/DeepSeek-V2-Lite-Chat-GGUF", GGUFFile: "DeepSeek-V2-Lite-Chat-Q4_K_M.gguf", MLXRepo: "mlx-community/DeepSeek-V2-Lite-Chat-4bit", HFRepo: "deepseek-ai/DeepSeek-V2-Lite-Chat", DiskGB: 9.5},
	"qwen2.5-coder-14b-instruct": {
		ModelID: "qwen2.5-coder-14b-instruct", OllamaTag: "qwen2.5-coder:14b", Publisher: "Qwen",
		GGUFRepo: "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", GGUFFile: "qwen2.5-coder-14b-instruct-q4_k_m.gguf",
		GGUFRevision: "d0a692ef765eefbf2fabb130b3cb2e8917e3d225", GGUFSHA256: "c1e659736d89ac1065fb495330fb824d94001974a4bfa78e7270e43476a8d940", GGUFSizeBytes: 8988110272,
		MLXRepo: "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-Coder-14B-Instruct", DiskGB: 9.5,
	},
	"mistral-small-24b-instruct": {
		ModelID: "mistral-small-24b-instruct", OllamaTag: "mistral-small:24b", Publisher: "bartowski",
		GGUFRepo: "bartowski/Mistral-Small-24B-Instruct-2501-GGUF", GGUFFile: "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
		GGUFRevision: "62a613c92d5a5f73bba6d348b51433b232c4640c", GGUFSHA256: "d1a6d049f09730c3f8ba26cf6b0b60c89790b5fdafa9a59c819acdfe93fffd1b", GGUFSizeBytes: 14333908672,
		MLXRepo: "mlx-community/Mistral-Small-24B-Instruct-2501-4bit", HFRepo: "mistralai/Mistral-Small-24B-Instruct-2501", DiskGB: 15.0,
	},
	"qwen2.5-32b-instruct": {ModelID: "qwen2.5-32b-instruct", OllamaTag: "qwen2.5:32b", Publisher: "Qwen", GGUFRepo: "Qwen/Qwen2.5-32B-Instruct-GGUF", GGUFFile: "qwen2.5-32b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-32B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-32B-Instruct", DiskGB: 20.0},
	"mixtral-8x7b-instruct": {
		ModelID: "mixtral-8x7b-instruct", OllamaTag: "mixtral:8x7b", Publisher: "TheBloke",
		GGUFRepo: "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF", GGUFFile: "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
		GGUFRevision: "fa1d3835c5d45a3a74c0b68805fcdc133dba2b6a", GGUFSHA256: "9193684683657e90707087bd1ed19fd0b277ab66358d19edeadc26d6fdec4f53", GGUFSizeBytes: 26441533376,
		MLXRepo: "mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit", HFRepo: "mistralai/Mixtral-8x7B-Instruct-v0.1", DiskGB: 27.3,
	},
	"llama3.3-70b-instruct": {
		ModelID: "llama3.3-70b-instruct", OllamaTag: "llama3.3:70b", Publisher: "bartowski",
		GGUFRepo: "bartowski/Llama-3.3-70B-Instruct-GGUF", GGUFFile: "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
		GGUFRevision: "b6c5c9f176f3279204034e1d16d393105e95cb88", GGUFSHA256: "32df3baccb556f9840059b2528b2dee4d3d516b24afdfb9d0c56ff5f63e3a664", GGUFSizeBytes: 42520398816,
		MLXRepo: "mlx-community/Llama-3.3-70B-Instruct-4bit", HFRepo: "meta-llama/Llama-3.3-70B-Instruct", DiskGB: 42.0,
	},
	"deepseek-r1-distill-llama-70b": {
		ModelID: "deepseek-r1-distill-llama-70b", OllamaTag: "deepseek-r1:70b", Publisher: "bartowski",
		GGUFRepo: "bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF", GGUFFile: "DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf",
		GGUFRevision: "1842c5f7280f933ead58adf8afd078672c9f6cd0", GGUFSHA256: "181a82a1d6d2fa24fe4db83a68eee030384986bdbdd4773ba76424e3a6eb9fd8", GGUFSizeBytes: 42520395936,
		MLXRepo: "mlx-community/DeepSeek-R1-Distill-Llama-70B-4bit", HFRepo: "deepseek-ai/DeepSeek-R1-Distill-Llama-70B", DiskGB: 42.0,
	},
	"qwen2.5-72b-instruct": {ModelID: "qwen2.5-72b-instruct", OllamaTag: "qwen2.5:72b", Publisher: "Qwen", GGUFRepo: "Qwen/Qwen2.5-72B-Instruct-GGUF", GGUFFile: "qwen2.5-72b-instruct-q4_k_m.gguf", MLXRepo: "mlx-community/Qwen2.5-72B-Instruct-4bit", HFRepo: "Qwen/Qwen2.5-72B-Instruct", DiskGB: 44.1},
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
	case "omlx", "vllm-mlx", "mlx-lm", "exo":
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
