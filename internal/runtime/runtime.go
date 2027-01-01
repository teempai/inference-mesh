// Package runtime defines the pluggable runtime supervisor interface and
// concrete adapters for llama-server, omlx, vllm-mlx, mlx-lm, vLLM, SGLang, exo,
// Ollama, and a deterministic mock runtime for tests.
package runtime

import (
	"context"
	"os"
	"os/exec"
	"sort"
	"strings"
	"sync"
	"time"
)

// DefaultProbeTimeout is the default model conformance probe timeout.
const DefaultProbeTimeout = 10 * time.Second

// ModelSpec describes a model to load into a runtime.
type ModelSpec struct {
	Model         string         `json:"model"`
	Alias         string         `json:"alias,omitempty"`
	ContextLength int            `json:"context_length,omitempty"`
	Port          int            `json:"port,omitempty"`
	Quantization  string         `json:"quantization,omitempty"`
	Extra         map[string]any `json:"extra,omitempty"`
}

// Health is runtime health status.
type Health struct {
	Healthy bool   `json:"healthy"`
	Status  string `json:"status"`
	Detail  string `json:"detail,omitempty"`
}

// HealthStatus is an alias for Health.
type HealthStatus = Health

// LoadedModel describes a loaded model instance.
type LoadedModel struct {
	Model         string `json:"model"`
	Port          int    `json:"port,omitempty"`
	State         string `json:"state"`
	ContextLength int    `json:"context_length,omitempty"`
}

// RuntimeMetrics captures runtime counters.
type RuntimeMetrics struct {
	RequestsTotal int64          `json:"requests_total"`
	TokensPerSec  float64        `json:"tokens_per_sec"`
	QueueDepth    int            `json:"queue_depth"`
	VRAMUsedGB    float64        `json:"vram_used_gb"`
	UptimeSeconds float64        `json:"uptime_seconds"`
	Raw           map[string]any `json:"raw,omitempty"`
}

// Metrics is an alias for RuntimeMetrics.
type Metrics = RuntimeMetrics

// ConformanceResult is the outcome of the model conformance probe.
type ConformanceResult struct {
	Passed          bool          `json:"passed"`
	JSONModeOK      bool          `json:"json_mode_ok"`
	ToolCallOK      bool          `json:"tool_call_ok"`
	DeterministicOK bool          `json:"deterministic_ok"`
	Latency         time.Duration `json:"latency"`
	Detail          string        `json:"detail,omitempty"`
	Error           string        `json:"error,omitempty"`
}

// Adapter is the unified runtime supervisor interface.
type Adapter interface {
	Name() string
	Available() bool
	StartModel(ctx context.Context, spec ModelSpec) error
	StopModel(ctx context.Context, model string) error
	Health(ctx context.Context) Health
	LoadedModels(ctx context.Context) []LoadedModel
	Metrics(ctx context.Context) RuntimeMetrics
	ConformanceProbe(ctx context.Context, spec ModelSpec) ConformanceResult
}

// Registry holds all known runtime adapters.
type Registry struct {
	mu       sync.RWMutex
	adapters map[string]Adapter
	order    []string
}

// NewRegistry builds a registry from the given adapters.
func NewRegistry(adapters ...Adapter) *Registry {
	r := &Registry{adapters: make(map[string]Adapter)}
	for _, a := range adapters {
		r.Add(a)
	}
	return r
}

// Add registers an adapter, replacing any previous adapter with the same name.
func (r *Registry) Add(a Adapter) {
	if a == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	name := a.Name()
	if _, ok := r.adapters[name]; !ok {
		r.order = append(r.order, name)
	}
	r.adapters[name] = a
}

// Get returns an adapter by name (case-insensitive).
func (r *Registry) Get(name string) (Adapter, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if a, ok := r.adapters[name]; ok {
		return a, true
	}
	for n, a := range r.adapters {
		if strings.EqualFold(n, name) {
			return a, true
		}
	}
	return nil, false
}

// All returns every adapter sorted by name.
func (r *Registry) All() []Adapter {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.adapters))
	for n := range r.adapters {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]Adapter, 0, len(names))
	for _, n := range names {
		out = append(out, r.adapters[n])
	}
	return out
}

// Names returns all adapter names sorted.
func (r *Registry) Names() []string {
	all := r.All()
	out := make([]string, 0, len(all))
	for _, a := range all {
		out = append(out, a.Name())
	}
	return out
}

// Available returns names of adapters currently available on this host.
func (r *Registry) Available() []string {
	var out []string
	for _, a := range r.All() {
		if a.Available() {
			out = append(out, a.Name())
		}
	}
	sort.Strings(out)
	return out
}

// Detect probes the host for known local runtimes. The deterministic mock
// runtime is always available; native runtimes require their binary on PATH
// or an explicitly configured local URL via environment variables.
func Detect() *Registry {
	r := NewRegistry(NewMock())
	probes := []struct {
		name   string
		binary string
		env    string
		ctor   func(string) Adapter
	}{
		{"llama-server", "llama-server", "MESH_LLAMA_SERVER_URL", NewLlamaServer},
		{"omlx", "omlx", "MESH_OMLX_URL", NewOMLX},
		{"vllm-mlx", "vllm-mlx", "MESH_VLLM_MLX_URL", NewVLLMMLX},
		{"mlx-lm", "mlx_lm.server", "MESH_MLX_LM_URL", NewMLXLM},
		{"vllm", "vllm", "MESH_VLLM_URL", NewVLLM},
		{"sglang", "sglang", "MESH_SGLANG_URL", NewSGLang},
		{"exo", "exo", "MESH_EXO_URL", NewExo},
		{"ollama", "ollama", "MESH_OLLAMA_URL", NewOllama},
	}
	for _, p := range probes {
		url := os.Getenv(p.env)
		hasBin := false
		if _, err := exec.LookPath(p.binary); err == nil {
			hasBin = true
		}
		if url == "" && !hasBin {
			continue
		}
		a := p.ctor(url)
		r.Add(a)
	}
	return r
}

// AdapterBinaryNames maps runtime names to their host binary names.
func AdapterBinaryNames() map[string]string {
	return map[string]string{
		"llama-server": "llama-server",
		"omlx":         "omlx",
		"vllm-mlx":     "vllm-mlx",
		"mlx-lm":       "mlx_lm.server",
		"vllm":         "vllm",
		"sglang":       "sglang",
		"exo":          "exo",
		"ollama":       "ollama",
		"mock":         "",
	}
}
