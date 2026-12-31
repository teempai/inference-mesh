package router

import (
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"
)

func (s *Server) handleLLMs(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	p := s.Policy()
	snap := s.provider.Snapshot()
	caps := ResolveCapabilities(p, snap)

	var sb strings.Builder
	sb.WriteString("# inference-mesh — Agent Operating Guide\n\n")
	sb.WriteString("Strictly local-only inference mesh. Zero cloud overflow, zero external API fallback, zero telemetry.\n")
	sb.WriteString("All inference backends must be loopback, RFC1918 LAN, ULA IPv6, CGNAT/private mesh, or link-local.\n")
	sb.WriteString("Quarantined nodes receive zero traffic until explicitly approved with tags.\n\n")

	sb.WriteString("## Live topology\n\n")
	approved, quarantined, draining := 0, 0, 0
	for _, n := range snap.Nodes {
		if n.Eligible() {
			approved++
		}
		if n.Quarantined {
			quarantined++
		}
		if n.State == "draining" {
			draining++
		}
	}
	sb.WriteString(fmt.Sprintf("- version: %s\n", s.version))
	sb.WriteString(fmt.Sprintf("- local_only: true\n"))
	sb.WriteString(fmt.Sprintf("- nodes: total=%d approved_eligible=%d quarantined=%d draining=%d\n", len(snap.Nodes), approved, quarantined, draining))
	sb.WriteString(fmt.Sprintf("- runnable models: %d\n", len(snap.Runnable)))
	sb.WriteString(fmt.Sprintf("- header_prefix: %s\n", p.HeaderPrefix))
	sb.WriteString(fmt.Sprintf("- scheduler: max_concurrent=%d p0_reserved_slots=%d\n\n", p.Scheduler.MaxConcurrent, p.Scheduler.P0ReservedSlots))

	sb.WriteString("### Nodes\n\n")
	if len(snap.Nodes) == 0 {
		sb.WriteString("(none registered yet)\n")
	} else {
		for _, n := range snap.Nodes {
			state := n.State
			if n.Quarantined {
				state = "quarantined"
			}
			if n.OwnerBusy {
				state += ",owner_busy"
			}
			sb.WriteString(fmt.Sprintf("- %s state=%s eligible=%t roles=%s tags=%s models=%s\n",
				n.ID, state, n.Eligible(), strings.Join(n.Roles, ","), strings.Join(n.Tags, ","), strings.Join(n.Models, ",")))
		}
	}
	sb.WriteString("\n### Runnable models\n\n")
	if len(snap.Runnable) == 0 {
		sb.WriteString("(none currently runnable on approved fleet)\n")
	} else {
		for _, m := range snap.Runnable {
			sb.WriteString(fmt.Sprintf("- %s strategy=%s est_tok_s=%.1f required_memory_gb=%.1f capabilities=%s nodes=%s\n",
				m.ID, m.Strategy, m.EstimatedTokPerSec, m.RequiredMemoryGB,
				strings.Join(m.Capabilities, ","), strings.Join(m.EligibleNodes, ",")))
		}
	}
	sb.WriteString("\n### Capabilities\n\n")
	for _, c := range caps {
		sb.WriteString(fmt.Sprintf("- %s available=%t models=%s require_tags=%s\n",
			c.Name, c.Available, strings.Join(c.Models, ","), strings.Join(c.RequiredTags, ",")))
	}

	sb.WriteString("\n## HTTP API\n\n")
	sb.WriteString("- `GET /health` — liveness and local-only marker\n")
	sb.WriteString("- `GET /llms.txt` — this guide\n")
	sb.WriteString("- `GET /openapi.json` — OpenAPI 3.1 schema\n")
	sb.WriteString("- `GET /v1/introspect` — machine-readable fleet, policy, scheduler, prefix-cache and health diagnostics\n")
	sb.WriteString("- `GET /v1/models` — OpenAI-compatible runnable/active model list\n")
	sb.WriteString("- `GET /v1/capabilities` — resolved logical capabilities\n")
	sb.WriteString("- `GET /v1/catalog/runnable` — detailed per-model fit report (memory, tok/s, strategy, eligible nodes, disk, loaded/downloaded)\n")
	sb.WriteString("- `GET /v1/cluster` — replicated cluster/leader status (leader lease, term, members, placements, mesh.local advertisement)\n")
	sb.WriteString("- `POST /v1/audio/speech` — optional TTS sidecar passthrough (enabled via `mesh sidecars enable --tts --apply`)\n")
	sb.WriteString("- `POST /v1/audio/transcriptions` — optional STT sidecar passthrough (enabled via `mesh sidecars enable --stt --apply`)\n")
	sb.WriteString("- `POST /v1/images/generations` — optional ImageGen sidecar passthrough (enabled via `mesh sidecars enable --image --apply`)\n")
	sb.WriteString("- `POST /cluster/rpc` — peer-to-peer cluster state replication/leader RPC (local-only peers)\n")
	sb.WriteString("- `GET /ui` & `GET /ui/data.json` — embedded dashboard and stateless localStorage SSE chat tab\n")
	sb.WriteString("- `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings` — OpenAI-compatible inference\n")
	sb.WriteString("- `POST /lanes/{lane}/v1/...` — path-scoped QoS lane inference\n")
	sb.WriteString("- `GET /admin/metrics` — operator metrics (admin auth)\n")
	sb.WriteString("- `POST /admin/reload` — zero-downtime policy hot reload (admin auth)\n")
	sb.WriteString("- `POST /admin/approve`, `/admin/revoke`, `/admin/drain`, `/admin/undrain` — fleet trust/state admin\n\n")
	sb.WriteString("### Zero-SPOF gateway, CORS, SSE & chat\n\n")
	sb.WriteString("- Every node serves the local OpenAI gateway at `http://127.0.0.1:4000/v1`; the active leader advertises `http://mesh.local:4000/v1`.\n")
	sb.WriteString("- `OPTIONS` CORS preflight and `Access-Control-Allow-*` headers are handled before auth for browser/mobile OpenAI apps.\n")
	sb.WriteString("- `/v1/models` returns raw runnable model IDs plus friendly aliases (`auto`, `default`, `chat`, capability names) accepted in the `model` field.\n")
	sb.WriteString("- Streaming responses use standard SSE with a terminal `data: [DONE]` marker and a final `usage` chunk; pre-TTFT worker failures retry transparently on another healthy local node.\n")
	sb.WriteString("- `/ui` includes a zero-dependency stateless chat tab storing conversation history only in browser `localStorage`, streaming via `/v1/chat/completions` and reconnecting across leader failover.\n\n")

	sb.WriteString("### QoS headers\n\n")
	sb.WriteString(fmt.Sprintf("- `%s` — capabilities: %s\n", p.Header("Deadline-Ms"), "end-to-end deadline in milliseconds, clamped per lane"))
	sb.WriteString(fmt.Sprintf("- `%s` — request capability (default per lane)\n", p.Header("Capability")))
	sb.WriteString(fmt.Sprintf("- `%s` — latest-wins supersede key (lanes with supersede_enabled)\n", p.Header("Supersede-Key")))
	sb.WriteString(fmt.Sprintf("- `%s` — prefix-cache affinity key (falls back to prompt-prefix hash)\n", p.Header("Prefix-Key")))
	sb.WriteString(fmt.Sprintf("- `%s` — admin key header for admin endpoints (client keys are never admin keys)\n\n", "X-Admin-Key"))

	sb.WriteString("### Lanes\n\n")
	laneNames := make([]string, 0, len(p.Lanes))
	for n := range p.Lanes {
		laneNames = append(laneNames, n)
	}
	sort.Strings(laneNames)
	for _, name := range laneNames {
		l := p.Lanes[name]
		sb.WriteString(fmt.Sprintf("- `%s` P%d default=%s allowed=%s deadline_default_ms=%d deadline_max_ms=%d supersede=%t\n",
			name, l.Priority, l.DefaultCapability, strings.Join(l.AllowedCapabilities, ","), l.DefaultDeadlineMs, l.MaxDeadlineMs, l.SupersedeEnabled))
	}

	sb.WriteString("\n## CLI commands (all support --json)\n\n")
	for _, cmd := range []string{
		"mesh version --json",
		"mesh doctor --json",
		"mesh up --json",
		"mesh join --id <node> --address <http://host:port> --json",
		"mesh approve <node> --tags local,approved --json",
		"mesh revoke <node> --json",
		"mesh status --json",
		"mesh nodes --json",
		"mesh catalog --runnable --json",
		"mesh inspect --json",
		"mesh drain <node> --reason owner --json",
		"mesh undrain <node> --json",
		"mesh models --json",
		"mesh metrics --json",
		"mesh plan --json",
		"mesh apply --dry-run --json",
		"mesh mcp",
	} {
		sb.WriteString("- `" + cmd + "`\n")
	}

	sb.WriteString("\n### JSON envelope and exit codes\n\n")
	sb.WriteString("Every CLI command emits `{\"schema_version\":1,\"ok\":true|false,\"data\":...,\"error\":...}`.\n")
	sb.WriteString("Exit codes: 0 success, 1 internal error, 2 usage/config error, 3 policy/auth/trust failure, 4 no eligible local capacity, 5 missing dependency/runtime.\n")
	sb.WriteString("Errors include `code`, `message`, `component`, `remediation`.\n\n")
	sb.WriteString("### Failure semantics\n\n")
	sb.WriteString("- `503 no_eligible_capacity`: no approved local node matches `require_tags`/capability; never overflows to cloud.\n")
	sb.WriteString("- `503 auto_load_disabled`: requested model is runnable on cluster hardware but loaded:false and policy.automation.auto_launch_engines is false; set it true or run `mesh load <model> --execute`.\n")
	sb.WriteString("- `504 cold_start_timeout`: on-demand load exceeded the bounded readiness timeout; retry, raise the timeout, or pre-load the model.\n")
	sb.WriteString("- `507 cold_start_disk_budget_exhausted` / `503 cold_start_vram_budget_exhausted`: local disk or VRAM/RAM budget cannot fit the on-demand load; free resources or add approved local nodes.\n")
	sb.WriteString("- `409 cold_start_auto_download_disabled`: artifact is not local and auto_download is off/blocked; run `mesh pull <model>` or enable gated auto-download within disk_budget_gb.\n")
	sb.WriteString("- `503 upstream_unavailable` / `preempted`: local upstream down or displaced by P0; retry locally.\n")
	sb.WriteString("- `504 deadline_exceeded`: deadline expired in queue or upstream.\n")
	sb.WriteString("- `409 superseded`: replaced by newer request sharing supersede key.\n")
	sb.WriteString("- `401 unauthorized` / `403 admin_auth_failed`: fix client/admin credentials via env vars.\n")
	sb.WriteString("\n### Remediation quick reference\n\n")
	sb.WriteString("1. `mesh doctor --json`\n2. `mesh nodes --json`\n3. `mesh approve <node> --tags local,approved,low_latency --json`\n4. `mesh catalog --runnable --json`\n5. `mesh mcp` (stdio JSON-RPC MCP server)\n")

	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("X-Mesh-Local-Only", "true")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(sb.String()))
}

func (s *Server) handleOpenAPI(w http.ResponseWriter, r *http.Request) {
	if !s.requireMethod(w, r, http.MethodGet) {
		return
	}
	WriteJSON(w, http.StatusOK, OpenAPISpec(s.version))
}

// OpenAPISpec returns the complete OpenAPI 3.1 schema document.
func OpenAPISpec(version string) map[string]any {
	jsonContent := map[string]any{
		"application/json": map[string]any{"schema": map[string]any{"type": "object"}},
	}
	okResp := func(desc string) map[string]any {
		return map[string]any{"description": desc, "content": jsonContent}
	}
	errResp := func(desc string) map[string]any {
		return map[string]any{
			"description": desc,
			"content": map[string]any{
				"application/json": map[string]any{"schema": map[string]any{"$ref": "#/components/schemas/ErrorEnvelope"}},
			},
		}
	}
	pathParamLane := []map[string]any{{
		"name": "lane", "in": "path", "required": true,
		"schema": map[string]any{"type": "string"}, "description": "QoS lane name (realtime, interactive, background, batch, or policy-defined)",
	}}
	return map[string]any{
		"openapi": "3.1.0",
		"info": map[string]any{
			"title":       "inference-mesh router API",
			"version":     version,
			"description": "Strictly local-only heterogeneous inference mesh. No cloud overflow, no external fallback. Structured 503/504 fail-closed errors include remediation hints.",
		},
		"servers": []map[string]any{
			{"url": "http://127.0.0.1:4000", "description": "local node gateway"},
			{"url": "http://mesh.local:4000", "description": "floating leader/mesh gateway (mDNS/VIP)"},
		},
		"paths": map[string]any{
			"/health": map[string]any{"get": map[string]any{
				"summary": "Liveness", "responses": map[string]any{"200": okResp("Service healthy")},
			}},
			"/llms.txt": map[string]any{"get": map[string]any{
				"summary":   "Agent-readable operating guide with live topology",
				"responses": map[string]any{"200": map[string]any{"description": "text/plain guide", "content": map[string]any{"text/plain": map[string]any{"schema": map[string]any{"type": "string"}}}}},
			}},
			"/openapi.json": map[string]any{"get": map[string]any{
				"summary": "OpenAPI 3.1 schema", "responses": map[string]any{"200": okResp("OpenAPI document")},
			}},
			"/v1/introspect": map[string]any{"get": map[string]any{
				"summary":   "Machine-readable fleet state, policy summary, active placements, health diagnostics",
				"responses": map[string]any{"200": okResp("Introspection snapshot")},
			}},
			"/v1/models": map[string]any{"get": map[string]any{
				"summary":   "OpenAI-compatible list of currently runnable/active models and capabilities",
				"responses": map[string]any{"200": okResp("Model list")},
			}},
			"/v1/capabilities": map[string]any{"get": map[string]any{
				"summary":   "Resolved logical capabilities",
				"responses": map[string]any{"200": okResp("Capability list")},
			}},
			"/v1/catalog/runnable": map[string]any{"get": map[string]any{
				"summary":   "Detailed per-model fit report for the live approved fleet",
				"responses": map[string]any{"200": okResp("Runnable model catalog")},
			}},
			"/v1/cluster": map[string]any{"get": map[string]any{
				"summary":   "Replicated cluster/leader status and mesh.local advertisement",
				"responses": map[string]any{"200": okResp("Cluster status")},
			}},
			"/cluster/rpc": map[string]any{"post": map[string]any{
				"summary":   "Peer-to-peer cluster replication/leader lease RPC",
				"responses": map[string]any{"200": okResp("RPC response"), "400": errResp("Invalid RPC")},
			}},
			"/ui": map[string]any{"get": map[string]any{
				"summary":   "Embedded fleet dashboard with leader badge and stateless localStorage SSE chat tab",
				"responses": map[string]any{"200": map[string]any{"description": "text/html dashboard", "content": map[string]any{"text/html": map[string]any{"schema": map[string]any{"type": "string"}}}}},
			}},
			"/ui/data.json": map[string]any{"get": map[string]any{
				"summary":   "Dashboard data (nodes, drain/owner state, leader, runnable catalog, placements, metrics)",
				"responses": map[string]any{"200": okResp("Dashboard snapshot")},
			}},
			"/v1/chat/completions":              map[string]any{"post": chatOp("OpenAI-compatible chat completions (interactive lane; CORS preflight, SSE [DONE]+usage, pre-TTFT retry across healthy local nodes)", errResp, okResp)},
			"/v1/completions":                   map[string]any{"post": chatOp("OpenAI-compatible completions (interactive lane)", errResp, okResp)},
			"/v1/embeddings":                    map[string]any{"post": chatOp("OpenAI-compatible embeddings (batch lane)", errResp, okResp)},
			"/lanes/{lane}/v1/chat/completions": laneOp("Lane-scoped chat completions", []string{"/lanes/{lane}/v1/chat/completions", "/lanes/{lane}/v1/completions", "/lanes/{lane}/v1/embeddings"}, pathParamLane, errResp, okResp),
			"/lanes/{lane}/v1/completions":      laneOp("Lane-scoped completions", nil, pathParamLane, errResp, okResp),
			"/lanes/{lane}/v1/embeddings":       laneOp("Lane-scoped embeddings", nil, pathParamLane, errResp, okResp),
			"/admin/metrics": map[string]any{"get": map[string]any{
				"summary":   "Operator metrics: queue, latency, QoS events, prefix cache hit rate, circuits",
				"responses": map[string]any{"200": okResp("Metrics"), "403": errResp("Admin auth required")},
			}},
			"/admin/reload": map[string]any{"post": map[string]any{
				"summary":   "Zero-downtime policy hot reload",
				"responses": map[string]any{"200": okResp("Reloaded"), "400": errResp("Invalid policy"), "403": errResp("Admin auth required")},
			}},
			"/admin/nodes": map[string]any{"get": map[string]any{
				"summary": "List fleet nodes", "responses": map[string]any{"200": okResp("Nodes"), "403": errResp("Admin auth required")},
			}},
			"/admin/approve": map[string]any{"post": adminOp("Approve a quarantined node with tags", errResp, okResp)},
			"/admin/revoke":  map[string]any{"post": adminOp("Revoke trust from a node", errResp, okResp)},
			"/admin/drain":   map[string]any{"post": adminOp("Drain a node from service", errResp, okResp)},
			"/admin/undrain": map[string]any{"post": adminOp("Return a drained node to service", errResp, okResp)},
		},
		"components": map[string]any{
			"schemas": map[string]any{
				"ErrorEnvelope": map[string]any{
					"type":     "object",
					"required": []string{"error"},
					"properties": map[string]any{
						"error": map[string]any{
							"type":     "object",
							"required": []string{"code", "message", "component", "remediation"},
							"properties": map[string]any{
								"code":        map[string]any{"type": "string"},
								"message":     map[string]any{"type": "string"},
								"component":   map[string]any{"type": "string"},
								"remediation": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
								"details":     map[string]any{"type": "object"},
								"retryable":   map[string]any{"type": "boolean"},
							},
						},
					},
				},
				"RunnableModel": map[string]any{
					"type":     "object",
					"required": []string{"id", "required_memory_gb", "estimated_tok_per_sec", "strategy", "eligible_nodes", "disk_requirement_gb", "downloaded", "loaded"},
					"properties": map[string]any{
						"id":                    map[string]any{"type": "string"},
						"display_name":          map[string]any{"type": "string"},
						"capabilities":          map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"roles":                 map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"context_length":        map[string]any{"type": "integer"},
						"quantization":          map[string]any{"type": "string"},
						"runtime":               map[string]any{"type": "string"},
						"required_memory_gb":    map[string]any{"type": "number"},
						"estimated_tok_per_sec": map[string]any{"type": "number"},
						"strategy":              map[string]any{"type": "string", "enum": []string{"single", "dp", "tp", "ep"}},
						"eligible_nodes":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"disk_requirement_gb":   map[string]any{"type": "number"},
						"downloaded":            map[string]any{"type": "boolean"},
						"loaded":                map[string]any{"type": "boolean"},
					},
				},
			},
			"securitySchemes": map[string]any{
				"AdminKey":     map[string]any{"type": "apiKey", "in": "header", "name": "X-Admin-Key"},
				"ClientBearer": map[string]any{"type": "http", "scheme": "bearer"},
			},
		},
	}
}

func chatOp(summary string, errResp, okResp func(string) map[string]any) map[string]any {
	return map[string]any{
		"summary": summary,
		"parameters": []map[string]any{
			{"name": "X-QoS-Deadline-Ms", "in": "header", "required": false, "schema": map[string]any{"type": "integer"}},
			{"name": "X-QoS-Capability", "in": "header", "required": false, "schema": map[string]any{"type": "string"}},
			{"name": "X-QoS-Supersede-Key", "in": "header", "required": false, "schema": map[string]any{"type": "string"}},
			{"name": "X-QoS-Prefix-Key", "in": "header", "required": false, "schema": map[string]any{"type": "string"}},
		},
		"requestBody": map[string]any{
			"required": true,
			"content":  map[string]any{"application/json": map[string]any{"schema": map[string]any{"type": "object", "required": []string{"model"}}}},
		},
		"responses": map[string]any{
			"200": okResp("Inference response (JSON or SSE with terminal [DONE] and usage)"),
			"204": map[string]any{"description": "CORS preflight OPTIONS"},
			"400": errResp("Invalid usage / capability not allowed"),
			"409": errResp("Superseded"),
			"503": errResp("No eligible local capacity / upstream unavailable / preempted"),
			"504": errResp("Deadline exceeded"),
		},
	}
}

func laneOp(summary string, aliases []string, laneParams []map[string]any, errResp, okResp func(string) map[string]any) map[string]any {
	op := chatOp(summary, errResp, okResp)
	op["parameters"] = append(laneParams, op["parameters"].([]map[string]any)...)
	if len(aliases) > 0 {
		op["x-endpoint-aliases"] = aliases
	}
	return map[string]any{"post": op}
}

func adminOp(summary string, errResp, okResp func(string) map[string]any) map[string]any {
	return map[string]any{
		"summary":  summary,
		"security": []map[string][]string{{"AdminKey": {}}},
		"requestBody": map[string]any{
			"required": true,
			"content":  map[string]any{"application/json": map[string]any{"schema": map[string]any{"type": "object"}}},
		},
		"responses": map[string]any{
			"200": okResp("Applied"),
			"400": errResp("Invalid request"),
			"403": errResp("Admin auth required"),
		},
	}
}

var _ = time.Now
