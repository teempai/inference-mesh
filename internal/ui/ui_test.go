package ui

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDashboardServesHTMLAndData(t *testing.T) {
	d := NewDashboard(ProviderFunc(func() Data {
		return Data{
			Version:    "test-1",
			LocalOnly:  true,
			Nodes:      []NodeCard{{ID: "gpu-a", Role: "gpu_node", State: "approved", MemoryGB: 24, Bandwidth: 900, Tags: []string{"local", "approved"}}},
			Runnable:   []ModelCard{{ID: "qwen-fast", Strategy: "single", RequiredMemoryGB: 8, EstimatedTokPerS: 90, EligibleNodes: []string{"gpu-a"}, Loaded: true}},
			Placements: []PlacementRow{{ModelID: "qwen-fast", Strategy: "single", Nodes: []string{"gpu-a"}, Primary: "gpu-a"}},
			Metrics:    MetricsCard{Requests: 42, QueueDepth: 1, ActiveRequests: 2, QueueLatencyMs: 12, PrefixHitRate: 0.75, TokensPerSecond: 60.5},
		}
	}))
	rec := httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "text/html") {
		t.Fatalf("expected html, got %q", ct)
	}
	html := rec.Body.String()
	for _, want := range []string{"inference-mesh", "/ui/data.json", "Fleet topology", "Runnable model catalog", "No external requests"} {
		if !strings.Contains(html, want) {
			t.Errorf("html missing %q", want)
		}
	}
	for _, forbidden := range []string{"https://fonts.", "https://cdn.", "googleapis", "<script src=\"http"} {
		if strings.Contains(html, forbidden) {
			t.Errorf("embedded UI must not load external assets: %q", forbidden)
		}
	}
	rec = httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui/data.json", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	var got Data
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.SchemaVersion != 1 || !got.LocalOnly || len(got.Nodes) != 1 || got.Metrics.PrefixHitRate != 0.75 {
		t.Fatalf("unexpected data: %+v", got)
	}
}

func TestDashboardMethodAndNotFound(t *testing.T) {
	d := NewDashboard(nil)
	rec := httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/ui", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("expected 405, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui/nope", nil))
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "unknown_route") {
		t.Fatalf("expected 404 error payload, got %d %s", rec.Code, rec.Body.String())
	}
	rec = httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui/", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("trailing slash should serve ui: %d", rec.Code)
	}
}

func TestDashboardEmbeddedChatLeaderAndDrainUI(t *testing.T) {
	d := NewDashboard(ProviderFunc(func() Data {
		return Data{
			Version: "test-1", LocalOnly: true,
			MeshName: "mesh.local", Leader: "node-a", LeaderEndpoint: "http://127.0.0.1:4000", IsLeader: true, LeaderHealthy: true, Term: 4,
			GatewayURL: "http://127.0.0.1:4000/v1",
			Nodes: []NodeCard{{
				ID: "node-a", Role: "gpu_node", State: "approved",
				Tags: []string{"local", "approved"}, Runtimes: []string{"llama-server"},
				DrainReason: "owner_busy", OwnerBusy: true,
			}},
			Runnable: []ModelCard{{ID: "qwen-fast", Strategy: "single", EligibleNodes: []string{"node-a"}, Loaded: true}},
		}
	}))
	rec := httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("ui status=%d", rec.Code)
	}
	html := rec.Body.String()
	for _, want := range []string{
		"Built-in Chat", "localStorage", "tab-chat", "leader-badge",
		"/v1/chat/completions", "/v1/models", "/v1/capabilities",
		"[DONE]", "streamChat", "Reconnecting across leader failover",
		"TextDecoder", "model-select", "cap-select", "owner_busy", "drain_reason",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("embedded /ui missing %q", want)
		}
	}
	rec = httptest.NewRecorder()
	d.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/ui/data.json", nil))
	var data map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &data); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"leader", "is_leader", "gateway_url", "mesh_name", "nodes"} {
		if _, ok := data[key]; !ok {
			t.Errorf("data.json missing %q", key)
		}
	}
	nodes, _ := data["nodes"].([]any)
	if len(nodes) != 1 {
		t.Fatalf("nodes=%v", nodes)
	}
	node := nodes[0].(map[string]any)
	if node["drain_reason"] != "owner_busy" || node["owner_busy"] != true {
		t.Fatalf("drain/owner state missing: %+v", node)
	}
}
