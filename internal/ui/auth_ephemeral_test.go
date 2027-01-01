package ui

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestUISessionAuthAndEphemeralMode(t *testing.T) {
	d := NewDashboard(ProviderFunc(func() Data {
		return Data{
			Version:            "0.5.2",
			ClientAuthRequired: true,
			Leader:             "node-secret",
			Nodes:              []NodeCard{{ID: "node-secret", Role: "gpu_node"}},
		}
	}))
	d.SetClientKeys([]string{"secret-client-key-123456"})

	// Unauthenticated /ui/data.json must redact nodes/leader while advertising client_auth_required.
	recData := httptest.NewRecorder()
	d.ServeHTTP(recData, httptest.NewRequest(http.MethodGet, "/ui/data.json", nil))
	if recData.Code != http.StatusOK {
		t.Fatalf("expected 200 on /ui/data.json, got %d", recData.Code)
	}
	var got Data
	if err := json.Unmarshal(recData.Body.Bytes(), &got); err != nil || !got.ClientAuthRequired {
		t.Fatalf("expected client_auth_required=true in /ui/data.json, got %+v err=%v", got, err)
	}
	if len(got.Nodes) != 0 || got.Leader != "" {
		t.Fatalf("unauthenticated /ui/data.json must redact fleet topology, got %+v", got)
	}

	// Authenticated /ui/data.json returns full fleet topology.
	reqAuth := httptest.NewRequest(http.MethodGet, "/ui/data.json", nil)
	reqAuth.Header.Set("Authorization", "Bearer secret-client-key-123456")
	recAuth := httptest.NewRecorder()
	d.ServeHTTP(recAuth, reqAuth)
	var gotAuth Data
	if err := json.Unmarshal(recAuth.Body.Bytes(), &gotAuth); err != nil || len(gotAuth.Nodes) != 1 || gotAuth.Leader != "node-secret" {
		t.Fatalf("authenticated /ui/data.json missing fleet topology: %+v err=%v", gotAuth, err)
	}

	recHTML := httptest.NewRecorder()
	d.ServeHTTP(recHTML, httptest.NewRequest(http.MethodGet, "/ui", nil))
	body := recHTML.Body.String()
	for _, needle := range []string{"sessionStorage.getItem(SESSION_KEY_STORAGE)", "ephemeral-mode", "Authorization", "Bearer "} {
		if !strings.Contains(body, needle) {
			t.Fatalf("expected /ui HTML to contain %q", needle)
		}
	}
	if strings.Contains(body, "localStorage.setItem(SESSION_KEY_STORAGE") {
		t.Fatal("client API key must never be written to localStorage")
	}
}
