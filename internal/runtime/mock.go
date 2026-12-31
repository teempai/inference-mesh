package runtime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// MockAdapter is a deterministic in-process runtime used for tests, local
// bootstrap, and E2E validation. It implements Adapter and http.Handler serving
// OpenAI-compatible endpoints.
type MockAdapter struct {
	mu           sync.Mutex
	loaded       map[string]ModelSpec
	requests     atomic.Int64
	startedAt    time.Time
	failNext     atomic.Int64
	delay        atomic.Int64 // nanoseconds
	seenPrefixes map[string]int
	cacheEnabled bool
	totalTokens  atomic.Int64
	name         string
}

// NewMock creates a deterministic mock runtime adapter.
func NewMock() *MockAdapter {
	return &MockAdapter{
		loaded:       make(map[string]ModelSpec),
		startedAt:    time.Now(),
		seenPrefixes: make(map[string]int),
		cacheEnabled: true,
		name:         "mock",
	}
}

// NewNamedMock creates a deterministic mock adapter with a custom runtime name
// (useful for testing runtime selection without native binaries).
func NewNamedMock(name string) *MockAdapter {
	m := NewMock()
	m.name = name
	return m
}

// Name implements Adapter.
func (m *MockAdapter) Name() string { return m.name }

// Available implements Adapter.
func (m *MockAdapter) Available() bool { return true }

// StartModel implements Adapter.
func (m *MockAdapter) StartModel(ctx context.Context, spec ModelSpec) error {
	if strings.TrimSpace(spec.Model) == "" {
		return fmt.Errorf("model name is required")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.loaded[spec.Model] = spec
	return nil
}

// StopModel implements Adapter.
func (m *MockAdapter) StopModel(ctx context.Context, model string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.loaded, model)
	return nil
}

// Health implements Adapter.
func (m *MockAdapter) Health(ctx context.Context) Health {
	return Health{Healthy: true, Status: "ok", Detail: "mock runtime ready"}
}

// LoadedModels implements Adapter.
func (m *MockAdapter) LoadedModels(ctx context.Context) []LoadedModel {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]LoadedModel, 0, len(m.loaded))
	for _, spec := range m.loaded {
		out = append(out, LoadedModel{Model: spec.Model, Port: spec.Port, State: "loaded", ContextLength: spec.ContextLength})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Model < out[j].Model })
	return out
}

// Metrics implements Adapter.
func (m *MockAdapter) Metrics(ctx context.Context) RuntimeMetrics {
	secs := time.Since(m.startedAt).Seconds()
	tps := 0.0
	if secs > 0 {
		tps = float64(m.totalTokens.Load()) / secs
	}
	return RuntimeMetrics{
		RequestsTotal: m.requests.Load(),
		TokensPerSec:  tps,
		QueueDepth:    0,
		UptimeSeconds: secs,
		Raw:           map[string]any{"runtime": m.name, "mock": true},
	}
}

// SetFailNext makes the next n HTTP inference calls fail with 500.
func (m *MockAdapter) SetFailNext(n int) { m.failNext.Store(int64(n)) }

// SetDelay injects a per-request delay into HTTP inference calls.
func (m *MockAdapter) SetDelay(d time.Duration) { m.delay.Store(int64(d)) }

// SetCacheEnabled toggles simulated provider prefix caching feedback.
func (m *MockAdapter) SetCacheEnabled(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cacheEnabled = enabled
}

// ConformanceProbe implements Adapter using the in-process HTTP handler.
func (m *MockAdapter) ConformanceProbe(ctx context.Context, spec ModelSpec) ConformanceResult {
	if fail, _ := spec.Extra["fail_conformance"].(bool); fail {
		return ConformanceResult{Passed: false, Error: "mock conformance failure injected", Detail: "failed"}
	}
	if err := m.StartModel(ctx, spec); err != nil {
		return ConformanceResult{Passed: false, Error: err.Error()}
	}
	// Run the same conformance probe routine against the in-process handler so
	// the JSON/tool-call/determinism checks exercise real request handling.
	return runConformanceHTTP(ctx, spec, func(ctx context.Context, body map[string]any) (int, []byte, error) {
		rec := &captureResponseWriter{header: http.Header{}}
		raw, _ := json.Marshal(body)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "/v1/chat/completions", strings.NewReader(string(raw)))
		if err != nil {
			return 0, nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		m.ServeHTTP(rec, req)
		return rec.status, rec.body, nil
	})
}

// ServeHTTP implements an OpenAI-compatible local mock server.
func (m *MockAdapter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/health":
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "runtime": m.name})
	case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
		models := m.LoadedModels(r.Context())
		data := make([]map[string]any, 0, len(models)+1)
		if len(models) == 0 {
			data = append(data, map[string]any{"id": "mock-model", "object": "model", "owned_by": "inference-mesh"})
		}
		for _, lm := range models {
			data = append(data, map[string]any{"id": lm.Model, "object": "model", "owned_by": "inference-mesh"})
		}
		writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
	case r.Method == http.MethodPost && (r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/completions"):
		m.handleInference(w, r)
	case r.Method == http.MethodPost && r.URL.Path == "/v1/embeddings":
		m.handleEmbeddings(w, r)
	default:
		writeJSON(w, http.StatusNotFound, map[string]any{"error": map[string]any{"message": "not found", "code": "not_found"}})
	}
}

func (m *MockAdapter) handleInference(w http.ResponseWriter, r *http.Request) {
	m.requests.Add(1)
	if d := time.Duration(m.delay.Load()); d > 0 {
		select {
		case <-time.After(d):
		case <-r.Context().Done():
			return
		}
	}
	if r.Context().Err() != nil {
		return
	}
	if n := m.failNext.Load(); n > 0 {
		if m.failNext.CompareAndSwap(n, n-1) {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]any{"message": "injected mock failure", "code": "mock_failure"}})
			return
		}
	}
	var req map[string]any
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": "invalid JSON body", "code": "bad_request"}})
		return
	}
	model, _ := req["model"].(string)
	if model == "" {
		model = "mock-model"
	}
	m.mu.Lock()
	if _, ok := m.loaded[model]; !ok {
		// The mock accepts arbitrary model names for lightweight tests.
		m.loaded[model] = ModelSpec{Model: model}
	}
	m.mu.Unlock()

	promptText := extractPrompt(req)
	promptTokens := len(strings.Fields(promptText))
	if promptTokens < 8 {
		promptTokens = 8
	}
	prefixKey := r.Header.Get("X-QoS-Prefix-Key")
	if prefixKey == "" {
		sum := sha256.Sum256([]byte(promptText))
		prefixKey = hex.EncodeToString(sum[:8])
	}
	cachedTokens := 0
	m.mu.Lock()
	if m.cacheEnabled {
		if m.seenPrefixes[prefixKey] > 0 {
			cachedTokens = promptTokens / 2
		}
		m.seenPrefixes[prefixKey]++
	}
	m.mu.Unlock()

	content := "mock completion: deterministic local response"
	if tools, ok := req["tools"].([]any); ok && len(tools) > 0 {
		content = `{"tool":"` + firstToolName(tools) + `","arguments":{"probe":true}}`
	} else if rf, ok := req["response_format"].(map[string]any); ok {
		if t, _ := rf["type"].(string); t == "json_object" || t == "json_schema" {
			content = `{"ok":true,"runtime":"mock"}`
		}
	}
	completionTokens := len(strings.Fields(content))
	m.totalTokens.Add(int64(completionTokens))

	isChat := strings.HasSuffix(r.URL.Path, "/chat/completions")
	stream, _ := req["stream"].(bool)
	usage := map[string]any{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
		"total_tokens":      promptTokens + completionTokens,
		"prompt_tokens_details": map[string]any{
			"cached_tokens": cachedTokens,
		},
	}
	if stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, _ := w.(http.Flusher)
		chunks := []string{"mock ", "local ", "response"}
		if isChat {
			for i, part := range chunks {
				delta := map[string]any{"content": part}
				if i == 0 {
					delta["role"] = "assistant"
				}
				ev := map[string]any{
					"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": time.Now().Unix(), "model": model,
					"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": nil}},
				}
				b, _ := json.Marshal(ev)
				fmt.Fprintf(w, "data: %s\n\n", b)
				if flusher != nil {
					flusher.Flush()
				}
			}
			fin := map[string]any{
				"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": time.Now().Unix(), "model": model,
				"choices": []map[string]any{{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}},
				"usage":   usage,
			}
			b, _ := json.Marshal(fin)
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
		} else {
			for _, part := range chunks {
				ev := map[string]any{
					"id": "cmpl-mock", "object": "text_completion", "created": time.Now().Unix(), "model": model,
					"choices": []map[string]any{{"index": 0, "text": part, "finish_reason": nil}},
				}
				b, _ := json.Marshal(ev)
				fmt.Fprintf(w, "data: %s\n\n", b)
			}
			fmt.Fprintf(w, "data: [DONE]\n\n")
		}
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	if isChat {
		message := map[string]any{"role": "assistant", "content": content}
		if tools, ok := req["tools"].([]any); ok && len(tools) > 0 {
			message["tool_calls"] = []map[string]any{{
				"id": "call_mock_1", "type": "function",
				"function": map[string]any{"name": firstToolName(tools), "arguments": `{"probe":true}`},
			}}
			message["content"] = ""
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id": "chatcmpl-mock", "object": "chat.completion", "created": time.Now().Unix(), "model": model,
			"choices": []map[string]any{{"index": 0, "message": message, "finish_reason": "stop"}},
			"usage":   usage,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": "cmpl-mock", "object": "text_completion", "created": time.Now().Unix(), "model": model,
		"choices": []map[string]any{{"index": 0, "text": content, "finish_reason": "stop"}},
		"usage":   usage,
	})
}

func (m *MockAdapter) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	var req map[string]any
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": "invalid JSON"}})
		return
	}
	model, _ := req["model"].(string)
	if model == "" {
		model = "mock-embed"
	}
	var inputs []string
	switch v := req["input"].(type) {
	case string:
		inputs = []string{v}
	case []any:
		for _, x := range v {
			if s, ok := x.(string); ok {
				inputs = append(inputs, s)
			}
		}
	}
	if len(inputs) == 0 {
		inputs = []string{""}
	}
	data := make([]map[string]any, 0, len(inputs))
	for i, in := range inputs {
		sum := sha256.Sum256([]byte(in))
		vec := make([]float64, 8)
		for j := range vec {
			vec[j] = float64(sum[j]) / 255.0
		}
		data = append(data, map[string]any{"object": "embedding", "index": i, "embedding": vec})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list", "data": data, "model": model,
		"usage": map[string]any{"prompt_tokens": len(inputs) * 4, "total_tokens": len(inputs) * 4},
	})
}

func extractPrompt(req map[string]any) string {
	var parts []string
	if msgs, ok := req["messages"].([]any); ok {
		for _, m := range msgs {
			if mm, ok := m.(map[string]any); ok {
				if c, ok := mm["content"].(string); ok {
					parts = append(parts, c)
				}
			}
		}
	}
	if p, ok := req["prompt"].(string); ok {
		parts = append(parts, p)
	}
	return strings.Join(parts, "\n")
}

func firstToolName(tools []any) string {
	if len(tools) == 0 {
		return ""
	}
	if t, ok := tools[0].(map[string]any); ok {
		if fn, ok := t["function"].(map[string]any); ok {
			if n, ok := fn["name"].(string); ok {
				return n
			}
		}
		if n, ok := t["name"].(string); ok {
			return n
		}
	}
	return ""
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

type captureResponseWriter struct {
	header http.Header
	status int
	body   []byte
}

func (c *captureResponseWriter) Header() http.Header  { return c.header }
func (c *captureResponseWriter) WriteHeader(code int) { c.status = code }
func (c *captureResponseWriter) Write(p []byte) (int, error) {
	if c.status == 0 {
		c.status = http.StatusOK
	}
	c.body = append(c.body, p...)
	return len(p), nil
}
