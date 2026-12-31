package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestMockLifecycleAndMetrics(t *testing.T) {
	m := NewMock()
	ctx := context.Background()
	if !m.Available() || m.Name() != "mock" {
		t.Fatal("mock should be available")
	}
	if !m.Health(ctx).Healthy {
		t.Fatal("mock health should be healthy")
	}
	if err := m.StartModel(ctx, ModelSpec{Model: "qwen2.5-3b-instruct", ContextLength: 8192}); err != nil {
		t.Fatal(err)
	}
	loaded := m.LoadedModels(ctx)
	if len(loaded) != 1 || loaded[0].Model != "qwen2.5-3b-instruct" {
		t.Fatalf("unexpected loaded models: %+v", loaded)
	}
	if err := m.StopModel(ctx, "qwen2.5-3b-instruct"); err != nil {
		t.Fatal(err)
	}
	if len(m.LoadedModels(ctx)) != 0 {
		t.Fatal("model should be unloaded")
	}
	if err := m.StartModel(ctx, ModelSpec{}); err == nil {
		t.Fatal("empty model must fail")
	}
	if m.Metrics(ctx).Raw["mock"] != true {
		t.Fatal("expected mock metrics marker")
	}
}

func TestMockConformanceProbe(t *testing.T) {
	m := NewMock()
	res := m.ConformanceProbe(context.Background(), ModelSpec{Model: "qwen2.5-3b-instruct"})
	if !res.Passed || !res.JSONModeOK || !res.ToolCallOK || !res.DeterministicOK {
		t.Fatalf("mock conformance should pass: %+v", res)
	}
	fail := m.ConformanceProbe(context.Background(), ModelSpec{Model: "bad", Extra: map[string]any{"fail_conformance": true}})
	if fail.Passed || fail.Error == "" {
		t.Fatalf("injected conformance failure should fail: %+v", fail)
	}
}

func TestMockHTTPOpenAIAndPrefixCacheFeedback(t *testing.T) {
	m := NewMock()
	_ = m.StartModel(context.Background(), ModelSpec{Model: "qwen2.5-3b-instruct"})
	srv := httptest.NewServer(m)
	defer srv.Close()

	body := map[string]any{
		"model": "qwen2.5-3b-instruct",
		"messages": []map[string]any{
			{"role": "user", "content": "hello mesh prefix cache test"},
		},
	}
	call := func(extra map[string]any) map[string]any {
		if extra == nil {
			extra = map[string]any{}
		}
		raw, _ := json.Marshal(body)
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/json")
		for k, v := range extra {
			req.Header.Set(k, v.(string))
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("status %d", resp.StatusCode)
		}
		var out map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	first := call(nil)
	second := call(nil)
	cached1 := cachedTokens(first)
	cached2 := cachedTokens(second)
	if cached1 != 0 || cached2 <= 0 {
		t.Fatalf("expected cache feedback 0 then >0, got %d then %d", cached1, cached2)
	}
	// Disable cache -> zero cached tokens.
	m.SetCacheEnabled(false)
	if got := cachedTokens(call(nil)); got != 0 {
		t.Fatalf("expected 0 cached tokens with cache disabled, got %d", got)
	}

	// Embeddings.
	embody := `{"model":"nomic-embed-text-v1.5","input":["a","b"]}`
	resp, err := http.Post(srv.URL+"/v1/embeddings", "application/json", strings.NewReader(embody))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("embeddings failed: %v", err)
	}
	resp.Body.Close()

	// Streaming chat SSE.
	sbody := `{"model":"qwen2.5-3b-instruct","stream":true,"messages":[{"role":"user","content":"stream please"}]}`
	resp, err = http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(sbody))
	if err != nil {
		t.Fatal(err)
	}
	buf := new(bytes.Buffer)
	_, _ = buf.ReadFrom(resp.Body)
	resp.Body.Close()
	if !strings.Contains(buf.String(), "data: [DONE]") || !strings.Contains(buf.String(), "chat.completion.chunk") {
		t.Fatalf("unexpected SSE stream: %s", buf.String())
	}
}

func cachedTokens(resp map[string]any) int {
	usage, _ := resp["usage"].(map[string]any)
	details, _ := usage["prompt_tokens_details"].(map[string]any)
	v, _ := details["cached_tokens"].(float64)
	return int(v)
}

// fakeRuntimeServer emulates an OpenAI-compatible local runtime.
func fakeRuntimeServer(t *testing.T, valid bool) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/health":
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.URL.Path == "/v1/models" && r.Method == http.MethodGet:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"qwen2.5-3b-instruct"}]}`))
		case r.URL.Path == "/v1/chat/completions":
			var req map[string]any
			_ = json.NewDecoder(r.Body).Decode(&req)
			w.Header().Set("Content-Type", "application/json")
			if _, hasTools := req["tools"]; hasTools {
				if !valid {
					_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"no tools"}}]}`))
					return
				}
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"mesh_probe","arguments":"{\"probe\":true}"}}]}}]}`))
				return
			}
			if !valid {
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"not json"}}]}`))
				return
			}
			content := `{"ok":true}`
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"` + strings.ReplaceAll(content, `"`, `\"`) + `"}}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
}

func TestOpenAICompatAdaptersAgainstLocalServer(t *testing.T) {
	srv := fakeRuntimeServer(t, true)
	defer srv.Close()
	adapters := []Adapter{
		NewLlamaServer(srv.URL), NewVLLMMLX(srv.URL), NewMLXLM(srv.URL),
		NewVLLM(srv.URL), NewSGLang(srv.URL), NewExo(srv.URL), NewOllama(srv.URL),
	}
	for _, a := range adapters {
		if !a.Available() {
			t.Errorf("%s should be available with explicit local URL", a.Name())
		}
		if h := a.Health(context.Background()); !h.Healthy {
			t.Errorf("%s health failed: %+v", a.Name(), h)
		}
		if err := a.StartModel(context.Background(), ModelSpec{Model: "qwen2.5-3b-instruct"}); err != nil {
			t.Errorf("%s start failed: %v", a.Name(), err)
		}
		models := a.LoadedModels(context.Background())
		if len(models) == 0 || models[0].Model != "qwen2.5-3b-instruct" {
			t.Errorf("%s loaded models mismatch: %+v", a.Name(), models)
		}
		res := a.ConformanceProbe(context.Background(), ModelSpec{Model: "qwen2.5-3b-instruct"})
		if !res.Passed || !res.JSONModeOK || !res.ToolCallOK {
			t.Errorf("%s conformance failed: %+v", a.Name(), res)
		}
		if err := a.StopModel(context.Background(), "qwen2.5-3b-instruct"); err != nil {
			t.Errorf("%s stop failed: %v", a.Name(), err)
		}
		if m := a.Metrics(context.Background()); m.Raw == nil {
			t.Errorf("%s metrics missing raw", a.Name())
		}
	}
}

func TestOpenAIAdapterConformanceFailure(t *testing.T) {
	srv := fakeRuntimeServer(t, false)
	defer srv.Close()
	a := NewLlamaServer(srv.URL)
	res := a.ConformanceProbe(context.Background(), ModelSpec{Model: "qwen2.5-3b-instruct"})
	if res.Passed || res.JSONModeOK {
		t.Fatalf("expected JSON conformance failure: %+v", res)
	}
}

func TestRuntimeRejectsPublicEndpoint(t *testing.T) {
	a := NewLlamaServer("https://public.example.com")
	if a.Available() {
		t.Fatal("public runtime URL must not be available")
	}
	if err := a.StartModel(context.Background(), ModelSpec{Model: "x"}); err == nil {
		t.Fatal("public runtime URL must be rejected fail-closed")
	}
	if res := a.ConformanceProbe(context.Background(), ModelSpec{Model: "x"}); res.Passed {
		t.Fatal("public runtime conformance must fail")
	}
	if h := a.Health(context.Background()); h.Healthy {
		t.Fatal("public runtime health must be false")
	}
}

func TestRegistryDetectAndLookup(t *testing.T) {
	r := Detect()
	if _, ok := r.Get("mock"); !ok {
		t.Fatal("mock runtime must always be detected")
	}
	names := r.Names()
	if len(names) == 0 {
		t.Fatal("registry should have names")
	}
	if len(r.Available()) == 0 {
		t.Fatal("mock should be available")
	}
	custom := NewRegistry()
	m := NewNamedMock("exo")
	custom.Add(m)
	if got, ok := custom.Get("EXO"); !ok || got.Name() != "exo" {
		t.Fatal("registry lookup should be case-insensitive")
	}
	if AdapterBinaryNames()["llama-server"] == "" {
		t.Fatal("missing binary mapping")
	}
}

func TestConformanceTimeout(t *testing.T) {
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"ok\":true}"}}]}`))
	}))
	defer slow.Close()
	a := NewLlamaServer(slow.URL)
	res := a.ConformanceProbe(context.Background(), ModelSpec{Model: "slow", Extra: map[string]any{"conformance_timeout_ms": float64(30)}})
	if res.Passed || res.Error == "" {
		t.Fatalf("expected timeout failure: %+v", res)
	}
}
