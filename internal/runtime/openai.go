package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os/exec"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

type compatConfig struct {
	name        string
	binary      string
	defaultURL  string
	healthPath  string
	explicitURL bool
}

// openAICompatAdapter serves llama-server, omlx, vllm-mlx, mlx-lm, vLLM, SGLang,
// exo and Ollama through their local OpenAI-compatible HTTP interfaces.
type openAICompatAdapter struct {
	cfg       compatConfig
	baseURL   string
	cfgErr    error
	client    *http.Client
	mu        sync.Mutex
	loaded    map[string]ModelSpec
	startedAt time.Time
	reqCount  int64
	available *bool
}

func newCompatAdapter(cfg compatConfig, rawURL string) *openAICompatAdapter {
	explicit := cfg.explicitURL || strings.TrimSpace(rawURL) != ""
	base := strings.TrimSpace(rawURL)
	if base == "" {
		base = cfg.defaultURL
	}
	base = strings.TrimRight(base, "/")
	cfg.explicitURL = explicit
	a := &openAICompatAdapter{
		cfg:     cfg,
		baseURL: base,
		client: &http.Client{
			Timeout: 5 * time.Second,
			Transport: &http.Transport{
				Proxy:       nil,
				DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 5 * time.Second}),
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		loaded:    make(map[string]ModelSpec),
		startedAt: time.Now(),
	}
	if err := policy.ValidateEndpoint(base); err != nil {
		a.cfgErr = fmt.Errorf("%s: %w", cfg.name, err)
	}
	return a
}

// NewLlamaServer creates an adapter for llama.cpp's llama-server.
func NewLlamaServer(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "llama-server", binary: "llama-server", defaultURL: "http://127.0.0.1:8081", healthPath: "/health"}, baseURL)
}

// NewOMLX creates an adapter for oMLX (Apple Silicon MLX with tiered RAM+SSD KV cache).
func NewOMLX(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "omlx", binary: "omlx", defaultURL: "http://127.0.0.1:8000", healthPath: "/v1/models"}, baseURL)
}

// NewVLLMMLX creates an adapter for vllm-mlx (Apple Silicon MLX).
func NewVLLMMLX(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "vllm-mlx", binary: "vllm-mlx", defaultURL: "http://127.0.0.1:8001", healthPath: "/health"}, baseURL)
}

// NewMLXLM creates an adapter for mlx-lm's server.
func NewMLXLM(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "mlx-lm", binary: "mlx_lm.server", defaultURL: "http://127.0.0.1:8002", healthPath: "/health"}, baseURL)
}

// NewVLLM creates an adapter for vLLM.
func NewVLLM(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "vllm", binary: "vllm", defaultURL: "http://127.0.0.1:8000", healthPath: "/health"}, baseURL)
}

// NewSGLang creates an adapter for SGLang.
func NewSGLang(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "sglang", binary: "sglang", defaultURL: "http://127.0.0.1:30000", healthPath: "/health"}, baseURL)
}

// NewExo creates an adapter for exo distributed inference.
func NewExo(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "exo", binary: "exo", defaultURL: "http://127.0.0.1:52415", healthPath: "/health"}, baseURL)
}

// NewOllama creates an adapter for Ollama.
func NewOllama(baseURL string) Adapter {
	return newCompatAdapter(compatConfig{name: "ollama", binary: "ollama", defaultURL: "http://127.0.0.1:11434", healthPath: "/api/tags"}, baseURL)
}

func (a *openAICompatAdapter) Name() string { return a.cfg.name }

func (a *openAICompatAdapter) Available() bool {
	if a.cfgErr != nil {
		return false
	}
	if a.available != nil {
		return *a.available
	}
	if a.cfg.explicitURL {
		return true
	}
	if a.cfg.binary == "" {
		return false
	}
	_, err := exec.LookPath(a.cfg.binary)
	return err == nil
}

func (a *openAICompatAdapter) validate() error {
	if a.cfgErr != nil {
		return a.cfgErr
	}
	if err := policy.ValidateEndpoint(a.baseURL); err != nil {
		return fmt.Errorf("%s: %w", a.cfg.name, err)
	}
	return nil
}

func (a *openAICompatAdapter) StartModel(ctx context.Context, spec ModelSpec) error {
	if err := a.validate(); err != nil {
		return err
	}
	if strings.TrimSpace(spec.Model) == "" {
		return errors.New("model name is required")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.loaded[spec.Model] = spec
	return nil
}

func (a *openAICompatAdapter) StopModel(ctx context.Context, model string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	delete(a.loaded, model)
	return nil
}

func (a *openAICompatAdapter) Health(ctx context.Context) Health {
	if err := a.validate(); err != nil {
		return Health{Healthy: false, Status: "invalid_config", Detail: err.Error()}
	}
	status, _, err := a.get(ctx, a.cfg.healthPath)
	if err == nil && status >= 200 && status < 300 {
		return Health{Healthy: true, Status: "ok", Detail: a.baseURL + a.cfg.healthPath}
	}
	// Some OpenAI-compatible servers do not expose /health; fall back to models.
	status, _, err2 := a.get(ctx, "/v1/models")
	if err2 == nil && status >= 200 && status < 300 {
		return Health{Healthy: true, Status: "ok", Detail: a.baseURL + "/v1/models"}
	}
	detail := "unreachable"
	if err != nil {
		detail = err.Error()
	} else if err2 != nil {
		detail = err2.Error()
	}
	return Health{Healthy: false, Status: "unreachable", Detail: detail}
}

func (a *openAICompatAdapter) LoadedModels(ctx context.Context) []LoadedModel {
	byModel := map[string]LoadedModel{}
	status, body, err := a.get(ctx, "/v1/models")
	if err == nil && status >= 200 && status < 300 {
		var parsed struct {
			Data []struct {
				ID      string `json:"id"`
				Context int    `json:"context_length"`
			} `json:"data"`
			Models []struct {
				Name string `json:"name"`
			} `json:"models"`
		}
		if json.Unmarshal(body, &parsed) == nil {
			for _, d := range parsed.Data {
				byModel[d.ID] = LoadedModel{Model: d.ID, State: "available", ContextLength: d.Context}
			}
			for _, m := range parsed.Models {
				byModel[m.Name] = LoadedModel{Model: m.Name, State: "available"}
			}
		}
	}
	a.mu.Lock()
	for name, spec := range a.loaded {
		if _, ok := byModel[name]; !ok {
			byModel[name] = LoadedModel{Model: name, Port: spec.Port, State: "loaded", ContextLength: spec.ContextLength}
		}
	}
	a.mu.Unlock()
	out := make([]LoadedModel, 0, len(byModel))
	for _, lm := range byModel {
		out = append(out, lm)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Model < out[j].Model })
	return out
}

func (a *openAICompatAdapter) Metrics(ctx context.Context) RuntimeMetrics {
	a.mu.Lock()
	reqs := a.reqCount
	started := a.startedAt
	a.mu.Unlock()
	raw := map[string]any{"runtime": a.cfg.name, "base_url": a.baseURL}
	status, body, err := a.get(ctx, "/metrics")
	if err == nil && status >= 200 && status < 300 && len(body) < 16384 {
		raw["prometheus"] = string(body)
	}
	return RuntimeMetrics{
		RequestsTotal: reqs,
		UptimeSeconds: time.Since(started).Seconds(),
		Raw:           raw,
	}
}

func (a *openAICompatAdapter) ConformanceProbe(ctx context.Context, spec ModelSpec) ConformanceResult {
	if err := a.validate(); err != nil {
		return ConformanceResult{Passed: false, Error: err.Error(), Detail: "invalid endpoint"}
	}
	if strings.TrimSpace(spec.Model) == "" {
		return ConformanceResult{Passed: false, Error: "model name is required"}
	}
	return runConformanceHTTP(ctx, spec, func(ctx context.Context, body map[string]any) (int, []byte, error) {
		return a.post(ctx, "/v1/chat/completions", body)
	})
}

func (a *openAICompatAdapter) get(ctx context.Context, path string) (int, []byte, error) {
	if err := a.validate(); err != nil {
		return 0, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.baseURL+path, nil)
	if err != nil {
		return 0, nil, err
	}
	resp, err := a.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	a.mu.Lock()
	a.reqCount++
	a.mu.Unlock()
	return resp.StatusCode, b, err
}

func (a *openAICompatAdapter) post(ctx context.Context, path string, body map[string]any) (int, []byte, error) {
	if err := a.validate(); err != nil {
		return 0, nil, err
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return 0, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.baseURL+path, bytes.NewReader(raw))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := a.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	a.mu.Lock()
	a.reqCount++
	a.mu.Unlock()
	return resp.StatusCode, b, err
}

type conformancePoster func(ctx context.Context, body map[string]any) (int, []byte, error)

// runConformanceHTTP performs the standard 10-second conformance probe:
// JSON mode, tool-calling schema, and temperature=0 determinism.
func runConformanceHTTP(ctx context.Context, spec ModelSpec, post conformancePoster) ConformanceResult {
	start := time.Now()
	timeout := DefaultProbeTimeout
	if t, ok := spec.Extra["conformance_timeout_ms"].(float64); ok && t > 0 {
		timeout = time.Duration(t) * time.Millisecond
	}
	probeCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	res := ConformanceResult{}
	model := spec.Model
	if model == "" {
		model = "default"
	}
	jsonReq := map[string]any{
		"model":           model,
		"temperature":     0,
		"stream":          false,
		"response_format": map[string]any{"type": "json_object"},
		"messages": []map[string]any{
			{"role": "system", "content": "You are a conformance probe. Reply only with JSON."},
			{"role": "user", "content": "Return {\"ok\":true} as JSON."},
		},
	}
	content1, err := callProbeJSON(probeCtx, post, jsonReq)
	if err != nil {
		res.Error = err.Error()
		res.Detail = "json mode conformance failed"
		res.Latency = time.Since(start)
		return res
	}
	res.JSONModeOK = true
	content2, err := callProbeJSON(probeCtx, post, jsonReq)
	if err != nil {
		res.Error = err.Error()
		res.Detail = "determinism conformance failed"
		res.Latency = time.Since(start)
		return res
	}
	res.DeterministicOK = strings.TrimSpace(content1) == strings.TrimSpace(content2)

	toolReq := map[string]any{
		"model":       model,
		"temperature": 0,
		"stream":      false,
		"messages": []map[string]any{
			{"role": "user", "content": "Call the mesh_probe tool with probe=true."},
		},
		"tools": []map[string]any{{
			"type": "function",
			"function": map[string]any{
				"name":        "mesh_probe",
				"description": "conformance probe tool",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"probe": map[string]any{"type": "boolean"},
					},
					"required": []string{"probe"},
				},
			},
		}},
	}
	if err := callProbeTool(probeCtx, post, toolReq); err != nil {
		res.Error = err.Error()
		res.Detail = "tool-calling conformance failed"
		res.Latency = time.Since(start)
		return res
	}
	res.ToolCallOK = true
	res.Passed = res.JSONModeOK && res.ToolCallOK && res.DeterministicOK && res.Error == ""
	res.Detail = "json mode, tool calling, and deterministic temperature=0 checks passed"
	res.Latency = time.Since(start)
	return res
}

func callProbeJSON(ctx context.Context, post conformancePoster, body map[string]any) (string, error) {
	status, raw, err := post(ctx, body)
	if err != nil {
		return "", err
	}
	if status < 200 || status >= 300 {
		return "", fmt.Errorf("conformance HTTP status %d: %s", status, truncate(string(raw), 200))
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return "", fmt.Errorf("decode conformance response: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", errors.New("conformance response has no choices")
	}
	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return "", errors.New("conformance JSON-mode content is empty")
	}
	var obj map[string]any
	if err := json.Unmarshal([]byte(content), &obj); err != nil {
		return "", fmt.Errorf("conformance content is not valid JSON: %w", err)
	}
	return content, nil
}

func callProbeTool(ctx context.Context, post conformancePoster, body map[string]any) error {
	status, raw, err := post(ctx, body)
	if err != nil {
		return err
	}
	if status < 200 || status >= 300 {
		return fmt.Errorf("tool probe HTTP status %d: %s", status, truncate(string(raw), 200))
	}
	var resp struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return fmt.Errorf("decode tool response: %w", err)
	}
	if len(resp.Choices) == 0 || len(resp.Choices[0].Message.ToolCalls) == 0 {
		return errors.New("conformance response missing tool_calls")
	}
	tc := resp.Choices[0].Message.ToolCalls[0]
	if tc.Function.Name != "mesh_probe" {
		return fmt.Errorf("unexpected tool call name %q", tc.Function.Name)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		return fmt.Errorf("tool call arguments are not valid JSON: %w", err)
	}
	if _, ok := args["probe"]; !ok {
		return errors.New("tool call arguments missing probe field")
	}
	return nil
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}
