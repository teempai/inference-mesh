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
		return Data{Version: "0.5.2", ClientAuthRequired: true}
	}))

	recData := httptest.NewRecorder()
	d.ServeHTTP(recData, httptest.NewRequest(http.MethodGet, "/ui/data.json", nil))
	if recData.Code != http.StatusOK {
		t.Fatalf("expected 200 on /ui/data.json, got %d", recData.Code)
	}
	var got Data
	if err := json.Unmarshal(recData.Body.Bytes(), &got); err != nil || !got.ClientAuthRequired {
		t.Fatalf("expected client_auth_required=true in /ui/data.json, got %+v err=%v", got, err)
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
