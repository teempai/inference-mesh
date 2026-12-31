package router

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

type stubSpecDec struct {
	outcome SpecDecOutcome
	err     error
	calls   int
}

func (s *stubSpecDec) Run(_ context.Context, _ SpecDecRequest) (SpecDecOutcome, error) {
	s.calls++
	return s.outcome, s.err
}

func TestLiveLocalCascadeEscalationAndP0Guard(t *testing.T) {
	up := &mockUpstream{}
	s, _ := newTestServer(t, up, nil)

	// Complex code prompt escalates from code -> reasoning locally.
	body := `{"model":"auto","messages":[{"role":"user","content":"Please architect and prove step by step how to fix a distributed race condition in Go code: ` + "```go func main(){} ```" + `"}]}`
	req := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Mesh-Capability", "code")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Mesh-Cascade") != "escalated" || rec.Header().Get("X-Mesh-Cascade-From") != "code" {
		t.Fatalf("expected local cascade escalation headers, got %v", rec.Header())
	}

	// X-Mesh-Cascade: off disables escalation.
	reqOff := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(body))
	reqOff.Header.Set("Content-Type", "application/json")
	reqOff.Header.Set("X-Mesh-Capability", "code")
	reqOff.Header.Set("X-Mesh-Cascade", "off")
	recOff := httptest.NewRecorder()
	s.ServeHTTP(recOff, reqOff)
	if recOff.Header().Get("X-Mesh-Cascade") != "" {
		t.Fatalf("expected cascade disabled via header, got %v", recOff.Header())
	}

	// P0 realtime lane never cascades even when forced.
	reqP0 := httptest.NewRequest(http.MethodPost, "/lanes/realtime/v1/chat/completions", strings.NewReader(body))
	reqP0.Header.Set("Content-Type", "application/json")
	reqP0.Header.Set("X-Mesh-Cascade", "force")
	recP0 := httptest.NewRecorder()
	s.ServeHTTP(recP0, reqP0)
	if recP0.Header().Get("X-Mesh-Cascade") != "" {
		t.Fatalf("P0 realtime lane must never cascade, got %v", recP0.Header())
	}
}

func TestLiveSpecDecWiringAndFallback(t *testing.T) {
	up := &mockUpstream{}
	sd := &stubSpecDec{
		outcome: SpecDecOutcome{Used: true, Text: "specdec-answer", TokenIDs: []int{10, 20, 30}, AcceptanceRate: 0.85, DraftSteps: 2},
	}
	s, _ := newTestServer(t, up, func(c *Config) {
		c.SpecDec = sd
	})

	req := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(`{"model":"deep-reasoner","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Header().Get("X-Mesh-SpecDec") != "active" {
		t.Fatalf("expected active specdec, got code=%d headers=%v body=%s", rec.Code, rec.Header(), rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "specdec-answer") || up.callCount() != 0 {
		t.Fatalf("expected specdec response without direct fallback: calls=%d body=%s", up.callCount(), rec.Body.String())
	}

	// SpecDec error cleanly falls back to direct target upstream with zero request failure.
	sd.err = errors.New("drafter busy")
	req2 := httptest.NewRequest(http.MethodPost, "/lanes/interactive/v1/chat/completions", strings.NewReader(`{"model":"deep-reasoner","messages":[{"role":"user","content":"hi"}]}`))
	req2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	s.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK || rec2.Header().Get("X-Mesh-SpecDec") != "fallback" || up.callCount() != 1 {
		t.Fatalf("expected clean fallback to target, got code=%d specdec=%q calls=%d", rec2.Code, rec2.Header().Get("X-Mesh-SpecDec"), up.callCount())
	}
}

func TestHybridReplicaRoutingUsesPrimaryNodes(t *testing.T) {
	p := DefaultPolicy()
	snap := FleetSnapshot{
		Nodes: []NodeView{
			{ID: "node-large", URL: "http://127.0.0.1:18001", State: "approved", Healthy: true, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning"}, BandwidthGBs: 800},
			{ID: "node-a", URL: "http://127.0.0.1:18002", State: "approved", Healthy: true, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning"}, BandwidthGBs: 540},
			{ID: "node-b", URL: "http://127.0.0.1:18003", State: "approved", Healthy: true, Tags: []string{"local", "approved"}, Capabilities: []string{"reasoning"}, BandwidthGBs: 540},
		},
		Runnable: []RunnableModel{{
			ID: "frontier-400b", Capabilities: []string{"reasoning"}, Strategy: "hybrid_dp_tp",
			EligibleNodes: []string{"node-large", "node-a", "node-b"}, Replicas: 2,
			ReplicaGroups: []planner.ReplicaGroup{
				{ID: "replica-1", Strategy: "single", Nodes: []string{"node-large"}, PrimaryNode: "node-large"},
				{ID: "replica-2", Strategy: "tp", Nodes: []string{"node-a", "node-b"}, PrimaryNode: "node-a", TPShards: 2},
			},
		}},
	}
	cands, _ := selectCandidates(p, snap, "reasoning", "frontier-400b", []string{"local", "approved"})
	if len(cands) != 2 {
		t.Fatalf("expected exactly 2 primary replica endpoints, got %+v", cands)
	}
	ids := map[string]bool{cands[0].ID: true, cands[1].ID: true}
	if !ids["node-large"] || !ids["node-a"] || ids["node-b"] {
		t.Fatalf("expected node-large and TP primary node-a (not follower node-b), got %+v", ids)
	}
}

func TestSecurityFixesAdminCSRFAndCORSAndMetadata(t *testing.T) {
	up := &mockUpstream{}
	ctrl := &fakeAdmin{states: map[string]string{}}
	s, _ := newTestServer(t, up, func(c *Config) {
		c.Admin = ctrl
		c.AdminKey = "" // default loopback mode
	})

	// 1. Cross-origin text/plain CSRF on loopback /admin/approve must be rejected.
	req := httptest.NewRequest(http.MethodPost, "/admin/approve", strings.NewReader(`{"node_id":"evil","tags":["local","approved"]}`))
	req.RemoteAddr = "127.0.0.1:54321"
	req.Host = "127.0.0.1:4000"
	req.Header.Set("Origin", "https://evil.example")
	req.Header.Set("Content-Type", "text/plain;charset=UTF-8")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden || ctrl.states["evil"] != "" {
		t.Fatalf("cross-origin admin CSRF must fail closed: code=%d state=%q", rec.Code, ctrl.states["evil"])
	}

	// 2. DNS rebinding forged Host on loopback /admin/approve must be rejected.
	reqHost := httptest.NewRequest(http.MethodPost, "/admin/approve", strings.NewReader(`{"node_id":"evil","tags":["local","approved"]}`))
	reqHost.RemoteAddr = "127.0.0.1:54321"
	reqHost.Host = "evil.example:4000"
	reqHost.Header.Set("Content-Type", "application/json")
	recHost := httptest.NewRecorder()
	s.ServeHTTP(recHost, reqHost)
	if recHost.Code != http.StatusForbidden || ctrl.states["evil"] != "" {
		t.Fatalf("forged Host admin request must fail closed: code=%d", recHost.Code)
	}

	// 3. Public Origin on /v1/introspect and text/plain POST /v1/chat/completions must be blocked.
	reqIntro := httptest.NewRequest(http.MethodGet, "/v1/introspect", nil)
	reqIntro.Header.Set("Origin", "https://evil.example")
	recIntro := httptest.NewRecorder()
	s.ServeHTTP(recIntro, reqIntro)
	if recIntro.Code != http.StatusForbidden || recIntro.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("public Origin /v1/introspect must be rejected without ACAO: code=%d headers=%v", recIntro.Code, recIntro.Header())
	}

	reqText := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"qwen-fast","messages":[{"role":"user","content":"hi"}]}`))
	reqText.Header.Set("Content-Type", "text/plain")
	recText := httptest.NewRecorder()
	s.ServeHTTP(recText, reqText)
	if recText.Code != http.StatusUnsupportedMediaType || up.callCount() != 0 {
		t.Fatalf("text/plain inference POST must be rejected: code=%d calls=%d", recText.Code, up.callCount())
	}

	// 4. Cloud metadata IPs must be rejected in both policy and router validators.
	for _, rawIP := range []string{"169.254.169.254", "169.254.170.2", "169.254.170.23", "100.100.100.200", "fd00:ec2::254"} {
		ip := net.ParseIP(rawIP)
		if policy.IsLocalIP(ip) || IsLocalIP(ip) {
			t.Fatalf("cloud metadata IP %s must be denied", rawIP)
		}
	}
	// Verify introspect exposes automation/safety/overrides.
	recOK := httptest.NewRecorder()
	s.ServeHTTP(recOK, httptest.NewRequest(http.MethodGet, "/v1/introspect", nil))
	var intro map[string]any
	if err := json.Unmarshal(recOK.Body.Bytes(), &intro); err != nil {
		t.Fatal(err)
	}
	polObj, _ := intro["policy"].(map[string]any)
	if polObj["automation"] == nil || polObj["safety"] == nil {
		t.Fatalf("expected automation and safety in /v1/introspect: %v", polObj)
	}
}
