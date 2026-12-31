package router

import (
	"encoding/json"
	"net/http"
)

// ErrorPayload is the machine-readable structured error shape used by both
// HTTP responses and the CLI envelope.
type ErrorPayload struct {
	Code        string         `json:"code"`
	Message     string         `json:"message"`
	Component   string         `json:"component"`
	Remediation []string       `json:"remediation"`
	Details     map[string]any `json:"details,omitempty"`
	Retryable   bool           `json:"retryable,omitempty"`
}

// ErrorEnvelope wraps an ErrorPayload under "error".
type ErrorEnvelope struct {
	Error ErrorPayload `json:"error"`
}

// WriteError writes a structured fail-closed HTTP error.
func WriteError(w http.ResponseWriter, status int, payload ErrorPayload) {
	if payload.Component == "" {
		payload.Component = "router"
	}
	if payload.Remediation == nil {
		payload.Remediation = []string{}
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Mesh-Local-Only", "true")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(ErrorEnvelope{Error: payload})
}

// WriteJSON writes a JSON response with local-only markers.
func WriteJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Mesh-Local-Only", "true")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func remediationForNoCapacity(capability string, requiredTags []string) []string {
	rems := []string{
		"mesh nodes --json",
		"mesh doctor --json",
		"mesh catalog --runnable --json",
	}
	if len(requiredTags) > 0 {
		rems = append(rems, "mesh approve <node> --tags "+joinComma(requiredTags))
	} else {
		rems = append(rems, "mesh approve <node> --tags local,approved")
	}
	if capability != "" && capability != "auto" {
		rems = append(rems, "mesh inspect --json")
	}
	return rems
}

func joinComma(xs []string) string {
	out := ""
	for i, x := range xs {
		if i > 0 {
			out += ","
		}
		out += x
	}
	return out
}
