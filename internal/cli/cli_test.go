package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

type envelope struct {
	SchemaVersion int             `json:"schema_version"`
	OK            bool            `json:"ok"`
	Data          json.RawMessage `json:"data"`
	Error         *ErrorDetail    `json:"error"`
}

func runCLI(t *testing.T, stdin string, args ...string) (int, string, string) {
	t.Helper()
	var out, errBuf bytes.Buffer
	rc := Run(context.Background(), args, IO{
		Stdin:  strings.NewReader(stdin),
		Stdout: &out,
		Stderr: &errBuf,
		Getenv: func(k string) string {
			if k == "MESH_STATE" || k == "MESH_POLICY" {
				return ""
			}
			return ""
		},
	})
	return rc, out.String(), errBuf.String()
}

func parseEnvelope(t *testing.T, raw string) envelope {
	t.Helper()
	var env envelope
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &env); err != nil {
		t.Fatalf("invalid JSON envelope: %v\nraw=%q", err, raw)
	}
	if env.SchemaVersion != 1 {
		t.Fatalf("schema_version = %d, want 1", env.SchemaVersion)
	}
	return env
}

func TestVersionJSONEnvelope(t *testing.T) {
	rc, out, _ := runCLI(t, "", "version", "--json")
	if rc != ExitOK {
		t.Fatalf("rc=%d out=%s", rc, out)
	}
	env := parseEnvelope(t, out)
	if !env.OK || env.Error != nil {
		t.Fatalf("expected ok envelope, got %+v", env)
	}
	var data map[string]any
	if err := json.Unmarshal(env.Data, &data); err != nil {
		t.Fatal(err)
	}
	if data["local_only"] != true {
		t.Fatalf("version must advertise local_only=true: %v", data)
	}
	if data["version"] == "" {
		t.Fatal("missing version")
	}
}

func TestHelpAndHumanOutput(t *testing.T) {
	rc, out, _ := runCLI(t, "", "--help")
	if rc != ExitOK || !strings.Contains(out, "local-only") {
		t.Fatalf("unexpected help rc=%d out=%s", rc, out)
	}
	rc, out, errOut := runCLI(t, "", "not-a-command")
	if rc != ExitUsage {
		t.Fatalf("expected usage exit 2, got %d", rc)
	}
	for _, field := range []string{"error [", "component:", "remediation:"} {
		if !strings.Contains(errOut, field) {
			t.Fatalf("human error missing %q: %s", field, errOut)
		}
	}
	if out != "" {
		t.Fatalf("expected no stdout for human error, got %q", out)
	}
}

func TestStructuredUsageErrorEnvelope(t *testing.T) {
	rc, out, _ := runCLI(t, "", "not-a-command", "--json")
	if rc != ExitUsage {
		t.Fatalf("rc=%d want 2", rc)
	}
	env := parseEnvelope(t, out)
	if env.OK || env.Error == nil {
		t.Fatalf("expected error envelope: %+v", env)
	}
	if env.Error.Code == "" || env.Error.Message == "" || env.Error.Component == "" || env.Error.Remediation == "" {
		t.Fatalf("error missing required structured fields: %+v", env.Error)
	}
}

func TestJoinRejectsPublicEndpointFailClosed(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	rc, out, _ := runCLI(t, "", "join", "--id", "cloud-node", "--address", "https://api.openai.com/v1", "--state", state, "--json")
	if rc != ExitPolicy {
		t.Fatalf("expected policy exit 3, got rc=%d out=%s", rc, out)
	}
	env := parseEnvelope(t, out)
	if env.OK || env.Error == nil || env.Error.Code != "POLICY_VIOLATION" {
		t.Fatalf("expected POLICY_VIOLATION, got %+v", env)
	}
	if env.Error.Remediation == "" || env.Error.Component == "" {
		t.Fatalf("missing remediation/component: %+v", env.Error)
	}
}

func TestQuarantineApproveCatalogDrainLifecycle(t *testing.T) {
	state := filepath.Join(t.TempDir(), "mesh", "state.json")
	joinArgs := []string{
		"join", "--id", "local-box", "--address", "http://127.0.0.1:8080",
		"--state", state, "--ram-gb", "64", "--vram-gb", "48", "--bw-gbs", "800",
		"--runtimes", "mock,llama-server", "--role", "gpu_node", "--tags", "control", "--json",
	}
	rc, out, _ := runCLI(t, "", joinArgs...)
	if rc != ExitOK {
		t.Fatalf("join rc=%d out=%s", rc, out)
	}
	env := parseEnvelope(t, out)
	var joinData struct {
		Node struct {
			State string   `json:"state"`
			Tags  []string `json:"tags"`
		} `json:"node"`
	}
	if err := json.Unmarshal(env.Data, &joinData); err != nil {
		t.Fatal(err)
	}
	if joinData.Node.State != "quarantined" {
		t.Fatalf("new node must be quarantined, got %q", joinData.Node.State)
	}

	// Quarantined node must not expose runnable models.
	rc, out, _ = runCLI(t, "", "catalog", "--runnable", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("catalog rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var cat struct {
		Runnable []any `json:"runnable"`
	}
	if err := json.Unmarshal(env.Data, &cat); err != nil {
		t.Fatal(err)
	}
	if len(cat.Runnable) != 0 {
		t.Fatalf("quarantined node must expose zero runnable models: %+v", cat.Runnable)
	}

	// Approve with tags makes models runnable.
	rc, out, _ = runCLI(t, "", "approve", "local-box", "--tags", "low_latency", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("approve rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var appr struct {
		Node struct {
			State string   `json:"state"`
			Tags  []string `json:"tags"`
		} `json:"node"`
	}
	if err := json.Unmarshal(env.Data, &appr); err != nil {
		t.Fatal(err)
	}
	if appr.Node.State != "approved" {
		t.Fatalf("expected approved, got %q", appr.Node.State)
	}
	hasLocal, hasApproved, hasLowLat := false, false, false
	for _, tag := range appr.Node.Tags {
		switch tag {
		case "local":
			hasLocal = true
		case "approved":
			hasApproved = true
		case "low_latency":
			hasLowLat = true
		}
	}
	if !hasLocal || !hasApproved || !hasLowLat {
		t.Fatalf("approval tags incomplete: %v", appr.Node.Tags)
	}

	rc, out, _ = runCLI(t, "", "catalog", "--runnable", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("catalog rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	if err := json.Unmarshal(env.Data, &cat); err != nil {
		t.Fatal(err)
	}
	if len(cat.Runnable) == 0 {
		t.Fatal("approved local node should expose runnable models")
	}

	// Drain removes the node from runnable capacity.
	rc, out, _ = runCLI(t, "", "drain", "local-box", "--reason", "maintenance", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("drain rc=%d out=%s", rc, out)
	}
	rc, out, _ = runCLI(t, "", "catalog", "--runnable", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("catalog after drain rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	cat.Runnable = nil
	if err := json.Unmarshal(env.Data, &cat); err != nil {
		t.Fatal(err)
	}
	if len(cat.Runnable) != 0 {
		t.Fatalf("draining node must expose zero runnable models, got %d", len(cat.Runnable))
	}

	// Undrain restores capacity; revoke returns to quarantine and clears approved tag.
	rc, out, _ = runCLI(t, "", "undrain", "local-box", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("undrain rc=%d out=%s", rc, out)
	}
	rc, out, _ = runCLI(t, "", "revoke", "local-box", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("revoke rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var rev struct {
		Node struct {
			State string   `json:"state"`
			Tags  []string `json:"tags"`
		} `json:"node"`
	}
	if err := json.Unmarshal(env.Data, &rev); err != nil {
		t.Fatal(err)
	}
	if rev.Node.State != "quarantined" {
		t.Fatalf("expected quarantined after revoke, got %q", rev.Node.State)
	}
	for _, tag := range rev.Node.Tags {
		if tag == "approved" {
			t.Fatalf("revoked node still carries approved tag: %v", rev.Node.Tags)
		}
	}

	// State must be persisted and readable by `nodes --json`.
	rc, out, _ = runCLI(t, "", "nodes", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("nodes rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	if !env.OK {
		t.Fatalf("nodes not ok: %+v", env)
	}
}

func TestStatusPlanApplyDoctorJSON(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	rc, out, _ := runCLI(t, "", "join", "--id", "n1", "--address", "http://127.0.0.1:9000",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json")
	if rc != ExitOK {
		t.Fatalf("join rc=%d out=%s", rc, out)
	}
	rc, out, _ = runCLI(t, "", "approve", "n1", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("approve rc=%d out=%s", rc, out)
	}
	for _, sub := range [][]string{
		{"status", "--state", state, "--json"},
		{"plan", "--state", state, "--json"},
		{"plan", "--moe", "--state", state, "--json"},
		{"apply", "--dry-run", "--state", state, "--json"},
		{"doctor", "--state", state, "--listen", "127.0.0.1:18787", "--json"},
	} {
		rc, out, _ := runCLI(t, "", sub...)
		if rc != ExitOK {
			t.Fatalf("%v rc=%d out=%s", sub, rc, out)
		}
		env := parseEnvelope(t, out)
		if !env.OK || env.Error != nil {
			t.Fatalf("%v not ok: %+v", sub, env)
		}
		if sub[0] == "doctor" {
			var doc map[string]any
			if err := json.Unmarshal(env.Data, &doc); err != nil {
				t.Fatal(err)
			}
			if doc["local_gateway"] != "http://127.0.0.1:18787/v1" || doc["mesh_gateway"] != "http://mesh.local:4000/v1" {
				t.Fatalf("doctor missing gateway defaults: %+v", doc)
			}
		}
	}
}

func TestMCPHandshakeToolsListAndCall(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mesh_status","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mesh_join","arguments":{"node_id":"mcp-node","address":"https://api.anthropic.com/v1"}}}`,
	}, "\n") + "\n"
	rc, out, _ := runCLI(t, reqs, "mcp", "--state", state)
	if rc != ExitOK {
		t.Fatalf("mcp rc=%d out=%s", rc, out)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) < 4 {
		t.Fatalf("expected >=4 JSON-RPC responses, got %d: %s", len(lines), out)
	}
	resp := map[int]map[string]any{}
	for _, line := range lines {
		var obj map[string]any
		if err := json.Unmarshal([]byte(line), &obj); err != nil {
			t.Fatalf("bad MCP line %q: %v", line, err)
		}
		if obj["jsonrpc"] != "2.0" {
			t.Fatalf("missing jsonrpc 2.0: %v", obj)
		}
		if id, ok := obj["id"].(float64); ok {
			resp[int(id)] = obj
		}
	}
	if _, ok := resp[1]["result"]; !ok {
		t.Fatalf("initialize missing result: %v", resp[1])
	}
	listRes, _ := resp[2]["result"].(map[string]any)
	tools, _ := listRes["tools"].([]any)
	if len(tools) < 8 {
		t.Fatalf("expected >=8 MCP tools, got %v", tools)
	}
	call3, _ := resp[3]["result"].(map[string]any)
	if call3["isError"] != false {
		t.Fatalf("mesh_status should succeed: %v", call3)
	}
	call4, _ := resp[4]["result"].(map[string]any)
	if call4["isError"] != true {
		t.Fatalf("mesh_join with public endpoint must fail closed: %v", call4)
	}
	if _, err := filepath.Abs(state); err != nil {
		t.Fatal(err)
	}
}

func decodeData(t *testing.T, env envelope, dst any) {
	t.Helper()
	if err := json.Unmarshal(env.Data, dst); err != nil {
		t.Fatal(err)
	}
}

func nodeRoleInState(t *testing.T, state, id string) string {
	t.Helper()
	raw, err := os.ReadFile(state)
	if err != nil {
		t.Fatal(err)
	}
	var sf struct {
		Nodes []struct {
			ID   string `json:"id"`
			Role string `json:"role"`
		} `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &sf); err != nil {
		t.Fatal(err)
	}
	for _, n := range sf.Nodes {
		if n.ID == id {
			return n.Role
		}
	}
	t.Fatalf("node %s not found in state", id)
	return ""
}

func TestInspectModelsMetricsJSON(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	rc, out, _ := runCLI(t, "", "join", "--id", "n1", "--address", "http://127.0.0.1:9000",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json")
	if rc != ExitOK {
		t.Fatalf("join rc=%d out=%s", rc, out)
	}
	rc, out, _ = runCLI(t, "", "approve", "n1", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("approve rc=%d out=%s", rc, out)
	}
	for _, sub := range [][]string{
		{"inspect", "--state", state, "--json"},
		{"inspect", "n1", "--state", state, "--json"},
		{"models", "--state", state, "--json"},
		{"models", "--capability", "reasoning", "--state", state, "--json"},
		{"metrics", "--state", state, "--json"},
	} {
		rc, out, _ := runCLI(t, "", sub...)
		if rc != ExitOK {
			t.Fatalf("%v rc=%d out=%s", sub, rc, out)
		}
		env := parseEnvelope(t, out)
		if !env.OK || env.Error != nil {
			t.Fatalf("%v not ok: %+v", sub, env)
		}
	}
	rc, out, _ = runCLI(t, "", "models", "--state", state, "--json")
	env := parseEnvelope(t, out)
	var models struct {
		Data []map[string]any `json:"data"`
	}
	decodeData(t, env, &models)
	if len(models.Data) == 0 {
		t.Fatal("models should expose runnable models for approved fleet")
	}
	rc, out, _ = runCLI(t, "", "metrics", "--state", state, "--json")
	env = parseEnvelope(t, out)
	var metrics struct {
		CloudOverflow bool `json:"cloud_overflow"`
		LocalOnly     bool `json:"local_only"`
	}
	decodeData(t, env, &metrics)
	if metrics.CloudOverflow || !metrics.LocalOnly {
		t.Fatalf("bad metrics: %+v", metrics)
	}
}

func TestApplyPersistsProposedRoles(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	rc, out, _ := runCLI(t, "", "join", "--id", "island", "--address", "http://127.0.0.1:9001",
		"--state", state, "--ram-gb", "256", "--vram-gb", "0", "--bw-gbs", "400",
		"--runtimes", "mock", "--role", "gpu_node", "--json")
	if rc != ExitOK {
		t.Fatalf("join rc=%d out=%s", rc, out)
	}
	rc, out, _ = runCLI(t, "", "approve", "island", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("approve rc=%d out=%s", rc, out)
	}
	// Dry run reports a role change but must not mutate persisted state.
	rc, out, _ = runCLI(t, "", "apply", "--dry-run", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("apply dry-run rc=%d out=%s", rc, out)
	}
	env := parseEnvelope(t, out)
	var dry struct {
		DryRun      bool             `json:"dry_run"`
		Applied     bool             `json:"applied"`
		RoleChanges []map[string]any `json:"role_changes"`
	}
	decodeData(t, env, &dry)
	if !dry.DryRun || dry.Applied || len(dry.RoleChanges) == 0 {
		t.Fatalf("unexpected dry-run apply: %+v", dry)
	}
	if role := nodeRoleInState(t, state, "island"); role != "gpu_node" {
		t.Fatalf("dry-run mutated role to %q", role)
	}
	rc, out, _ = runCLI(t, "", "apply", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("apply rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var applied struct {
		Applied      bool             `json:"applied"`
		AppliedRoles bool             `json:"applied_roles"`
		RoleChanges  []map[string]any `json:"role_changes"`
	}
	decodeData(t, env, &applied)
	if !applied.Applied || !applied.AppliedRoles || len(applied.RoleChanges) == 0 {
		t.Fatalf("unexpected apply: %+v", applied)
	}
	if role := nodeRoleInState(t, state, "island"); role != "high_ram_island" {
		t.Fatalf("apply did not persist role, got %q", role)
	}
	// Persisted node remains approved with its tags.
	rc, out, _ = runCLI(t, "", "inspect", "island", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("inspect rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var insp struct {
		Node struct {
			State string   `json:"state"`
			Tags  []string `json:"tags"`
		} `json:"node"`
	}
	decodeData(t, env, &insp)
	if insp.Node.State != "approved" {
		t.Fatalf("apply changed trust state to %q", insp.Node.State)
	}
	hasApproved := false
	for _, tag := range insp.Node.Tags {
		if tag == "approved" {
			hasApproved = true
		}
	}
	if !hasApproved {
		t.Fatalf("apply dropped approval tag: %v", insp.Node.Tags)
	}
	rc, out, _ = runCLI(t, "", "apply", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("second apply rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	var second struct {
		RoleChanges []map[string]any `json:"role_changes"`
	}
	decodeData(t, env, &second)
	if len(second.RoleChanges) != 0 {
		t.Fatalf("apply not idempotent: %+v", second.RoleChanges)
	}
}

func TestAllExposedMCPTools(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state.json")
	reqs := []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mesh_status","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mesh_doctor","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mesh_join","arguments":{"node_id":"mcp-box","address":"127.0.0.1:9100","ram_gb":64,"vram_gb":32,"runtimes":"mock"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mesh_catalog","arguments":{"runnable_only":true}}}`,
		`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mesh_approve","arguments":{"node_id":"mcp-box","tags":"local,approved,low_latency"}}}`,
		`{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"mesh_plan","arguments":{"moe":true}}}`,
		`{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"mesh_apply_dry_run","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mesh_drain","arguments":{"node_id":"mcp-box","reason":"test"}}}`,
		`{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"mesh_undrain","arguments":{"node_id":"mcp-box"}}}`,
		`{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"mesh_revoke","arguments":{"node_id":"mcp-box"}}}`,
	}
	rc, out, _ := runCLI(t, strings.Join(reqs, "\n")+"\n", "mcp", "--state", state)
	if rc != ExitOK {
		t.Fatalf("mcp rc=%d out=%s", rc, out)
	}
	resp := map[int]map[string]any{}
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		var obj map[string]any
		if err := json.Unmarshal([]byte(line), &obj); err != nil {
			t.Fatalf("bad MCP line %q: %v", line, err)
		}
		if id, ok := obj["id"].(float64); ok {
			resp[int(id)] = obj
		}
	}
	listRes, _ := resp[2]["result"].(map[string]any)
	tools, _ := listRes["tools"].([]any)
	if len(tools) < 15 {
		t.Fatalf("expected at least 15 MCP tools, got %d", len(tools))
	}
	seen := map[string]bool{}
	for _, rawTool := range tools {
		tool, _ := rawTool.(map[string]any)
		if name, ok := tool["name"].(string); ok {
			seen[name] = true
		}
	}
	for _, name := range []string{"mesh_status", "mesh_doctor", "mesh_catalog", "mesh_plan", "mesh_apply_dry_run", "mesh_join", "mesh_approve", "mesh_revoke", "mesh_drain", "mesh_undrain", "mesh_auto", "mesh_override", "mesh_probe_links", "mesh_pull", "mesh_load"} {
		if !seen[name] {
			t.Fatalf("missing exposed tool %s", name)
		}
	}
	for id := 3; id <= 12; id++ {
		res, ok := resp[id]["result"].(map[string]any)
		if !ok {
			t.Fatalf("tool call %d missing result: %v", id, resp[id])
		}
		if res["isError"] != false {
			t.Fatalf("tool call %d failed: %v", id, res)
		}
		content, _ := res["content"].([]any)
		if len(content) == 0 {
			t.Fatalf("tool call %d empty content", id)
		}
		part, _ := content[0].(map[string]any)
		text, _ := part["text"].(string)
		var payload struct {
			OK   bool            `json:"ok"`
			Data json.RawMessage `json:"data"`
		}
		if err := json.Unmarshal([]byte(text), &payload); err != nil || !payload.OK {
			t.Fatalf("tool call %d bad envelope %q err=%v", id, text, err)
		}
		if id == 8 && !strings.Contains(text, "moe_plans") {
			t.Fatalf("mesh_plan(moe=true) missing moe_plans: %s", text)
		}
		if id == 9 {
			var apply struct {
				DryRun bool `json:"dry_run"`
			}
			if err := json.Unmarshal(payload.Data, &apply); err != nil || !apply.DryRun {
				t.Fatalf("mesh_apply_dry_run not dry-run: %s", text)
			}
		}
	}
}

func waitHTTP(t *testing.T, fn func() bool) {
	t.Helper()
	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		if fn() {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("condition not met before timeout")
}

func TestUpPolicyHotReloadAndMockRuntime(t *testing.T) {
	dir := t.TempDir()
	state := filepath.Join(dir, "state.json")
	polPath := filepath.Join(dir, "policy.json")
	base, err := os.ReadFile("../../policy.example.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(polPath, base, 0o600); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	t.Setenv("MESH_ADMIN_KEY", "test-admin-key")

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan int, 1)
	var upOut, upErr syncBuffer
	go func() {
		done <- Run(ctx, []string{"up", "--listen", addr, "--state", state, "--policy", polPath, "--mock", "--json"}, IO{
			Stdin: strings.NewReader(""), Stdout: &upOut, Stderr: &upErr,
			Getenv: func(string) string { return "" },
		})
	}()
	defer func() {
		cancel()
		select {
		case <-done:
		case <-time.After(4 * time.Second):
			t.Fatal("up did not shut down")
		}
	}()

	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	baseURL := "http://" + addr
	waitHTTP(t, func() bool {
		resp, err := client.Get(baseURL + "/health")
		if err != nil {
			return false
		}
		_ = resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	})

	// mesh up --json must report the effective --listen override as local_gateway.
	waitHTTP(t, func() bool { return strings.TrimSpace(upOut.String()) != "" })
	var upEnvelope struct {
		OK   bool `json:"ok"`
		Data struct {
			LocalGateway string `json:"local_gateway"`
		} `json:"data"`
	}
	if err := json.Unmarshal([]byte(upOut.String()), &upEnvelope); err != nil {
		t.Fatalf("mesh up --json invalid: %v %q", err, upOut.String())
	}
	if !upEnvelope.OK || upEnvelope.Data.LocalGateway != "http://"+addr+"/v1" {
		t.Fatalf("mesh up --json local_gateway=%q want %q", upEnvelope.Data.LocalGateway, "http://"+addr+"/v1")
	}

	// --mock must expose a real synthetic local node with runnable models.
	resp, err := client.Get(baseURL + "/v1/catalog/runnable")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "mesh-mock-local") {
		t.Fatalf("--mock did not expose runnable mock node: %d %s", resp.StatusCode, body)
	}
	resp, err = client.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	var modList struct {
		Data []any `json:"data"`
	}
	if err := json.Unmarshal(body, &modList); err != nil || len(modList.Data) == 0 {
		t.Fatalf("/v1/models empty with --mock: %d %s err=%v", resp.StatusCode, body, err)
	}

	prefix := func() string {
		resp, err := client.Get(baseURL + "/v1/introspect")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var payload struct {
			Policy struct {
				HeaderPrefix string `json:"header_prefix"`
			} `json:"policy"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		return payload.Policy.HeaderPrefix
	}
	if got := prefix(); got != "X-QoS" {
		t.Fatalf("initial header_prefix=%q", got)
	}
	var doc map[string]any
	if err := json.Unmarshal(base, &doc); err != nil {
		t.Fatal(err)
	}
	doc["header_prefix"] = "X-MeshQoS"
	updated, _ := json.Marshal(doc)
	if err := os.WriteFile(polPath, updated, 0o600); err != nil {
		t.Fatal(err)
	}
	req, _ := http.NewRequest(http.MethodPost, baseURL+"/admin/reload", nil)
	req.Header.Set("X-Admin-Key", "test-admin-key")
	reloadResp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	reloadBody, _ := io.ReadAll(reloadResp.Body)
	_ = reloadResp.Body.Close()
	if reloadResp.StatusCode != http.StatusOK || !strings.Contains(string(reloadBody), `"reloaded":true`) {
		t.Fatalf("reload failed: %d %s", reloadResp.StatusCode, reloadBody)
	}
	if got := prefix(); got != "X-MeshQoS" {
		t.Fatalf("reloaded header_prefix=%q want X-MeshQoS", got)
	}
}

func TestLiveDaemonStateCoherenceCLIAndMCP(t *testing.T) {
	dir := t.TempDir()
	state := filepath.Join(dir, "state.json")
	rc, out, errOut := runCLI(t, "", "join", "--id", "n1", "--address", "http://127.0.0.1:11434",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json")
	if rc != ExitOK {
		t.Fatalf("pre-start join rc=%d out=%s err=%s", rc, out, errOut)
	}
	rc, out, _ = runCLI(t, "", "approve", "n1", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("pre-start approve rc=%d out=%s", rc, out)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	t.Setenv("MESH_ADMIN_KEY", "live-admin-key")

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan int, 1)
	go func() {
		var o, e bytes.Buffer
		done <- Run(ctx, []string{"up", "--listen", addr, "--state", state, "--json"}, IO{
			Stdin: strings.NewReader(""), Stdout: &o, Stderr: &e,
			Getenv: func(string) string { return "" },
		})
	}()
	stopped := false
	defer func() {
		if !stopped {
			cancel()
			<-done
		}
	}()

	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	baseURL := "http://" + addr
	waitHTTP(t, func() bool {
		resp, err := client.Get(baseURL + "/health")
		if err != nil {
			return false
		}
		_ = resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	})

	nodeState := func(id string) string {
		resp, err := client.Get(baseURL + "/v1/introspect")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var payload struct {
			Fleet struct {
				Nodes []struct {
					ID    string `json:"id"`
					State string `json:"state"`
				} `json:"nodes"`
			} `json:"fleet"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		for _, n := range payload.Fleet.Nodes {
			if n.ID == id {
				return n.State
			}
		}
		return ""
	}
	modelCount := func() int {
		resp, err := client.Get(baseURL + "/v1/models")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var payload struct {
			Data []any `json:"data"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		return len(payload.Data)
	}
	catalogBody := func() string {
		resp, err := client.Get(baseURL + "/v1/catalog/runnable")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return string(b)
	}

	if got := nodeState("n1"); got != "approved" {
		t.Fatalf("initial n1 state=%q", got)
	}
	if modelCount() == 0 {
		t.Fatal("expected runnable models with approved n1")
	}

	// CLI drain/undrain must be visible immediately on the live daemon.
	rc, out, _ = runCLI(t, "", "drain", "n1", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("drain rc=%d out=%s", rc, out)
	}
	if got := nodeState("n1"); got != "draining" {
		t.Fatalf("live n1 after CLI drain=%q want draining", got)
	}
	if got := modelCount(); got != 0 {
		t.Fatalf("live /v1/models after drain=%d want 0", got)
	}
	rc, out, _ = runCLI(t, "", "undrain", "n1", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("undrain rc=%d out=%s", rc, out)
	}
	if got := nodeState("n1"); got != "approved" {
		t.Fatalf("live n1 after CLI undrain=%q want approved", got)
	}
	if modelCount() == 0 {
		t.Fatal("expected runnable models to return after undrain")
	}

	// CLI join while daemon runs must appear live and be approvable via the
	// daemon admin API.
	rc, out, _ = runCLI(t, "", "join", "--id", "n2", "--address", "http://127.0.0.1:11435",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json")
	if rc != ExitOK {
		t.Fatalf("live join rc=%d out=%s", rc, out)
	}
	if got := nodeState("n2"); got != "quarantined" {
		t.Fatalf("live n2 after CLI join=%q want quarantined", got)
	}
	req, _ := http.NewRequest(http.MethodPost, baseURL+"/admin/approve",
		strings.NewReader(`{"node_id":"n2","tags":["local","approved"]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Admin-Key", "live-admin-key")
	approveResp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	ab, _ := io.ReadAll(approveResp.Body)
	_ = approveResp.Body.Close()
	if approveResp.StatusCode != http.StatusOK {
		t.Fatalf("admin approve externally joined n2 failed: %d %s", approveResp.StatusCode, ab)
	}
	if got := nodeState("n2"); got != "approved" {
		t.Fatalf("live n2 after admin approve=%q want approved", got)
	}
	if body := catalogBody(); !strings.Contains(body, `"n2"`) {
		t.Fatalf("live runnable catalog missing approved n2: %s", body)
	}

	// MCP lifecycle tools must affect the live daemon identically.
	mcpTool := func(name string, args map[string]any) {
		t.Helper()
		params, err := json.Marshal(map[string]any{"name": name, "arguments": args})
		if err != nil {
			t.Fatal(err)
		}
		lines := []string{
			`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}`,
			`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":` + string(params) + `}`,
		}
		rc, out, errOut := runCLI(t, strings.Join(lines, "\n")+"\n", "mcp", "--state", state)
		if rc != ExitOK {
			t.Fatalf("mcp %s rc=%d out=%s err=%s", name, rc, out, errOut)
		}
		found := false
		for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
			var obj map[string]any
			if err := json.Unmarshal([]byte(line), &obj); err != nil {
				continue
			}
			if id, _ := obj["id"].(float64); id != 2 {
				continue
			}
			res, ok := obj["result"].(map[string]any)
			if !ok {
				t.Fatalf("mcp %s bad result: %v", name, obj)
			}
			if res["isError"] == true {
				t.Fatalf("mcp %s returned error: %v", name, res)
			}
			found = true
		}
		if !found {
			t.Fatalf("mcp %s missing response: %s", name, out)
		}
	}
	mcpTool("mesh_drain", map[string]any{"node_id": "n2", "reason": "mcp-live"})
	if got := nodeState("n2"); got != "draining" {
		t.Fatalf("live n2 after MCP drain=%q want draining", got)
	}
	mcpTool("mesh_undrain", map[string]any{"node_id": "n2"})
	if got := nodeState("n2"); got != "approved" {
		t.Fatalf("live n2 after MCP undrain=%q want approved", got)
	}
	mcpTool("mesh_revoke", map[string]any{"node_id": "n2"})
	if got := nodeState("n2"); got != "quarantined" {
		t.Fatalf("live n2 after MCP revoke=%q want quarantined", got)
	}
	mcpTool("mesh_approve", map[string]any{"node_id": "n2", "tags": "local,approved"})
	if got := nodeState("n2"); got != "approved" {
		t.Fatalf("live n2 after MCP approve=%q want approved", got)
	}
	mcpTool("mesh_join", map[string]any{
		"node_id": "n3", "address": "http://127.0.0.1:11436",
		"ram_gb": 64, "vram_gb": 32, "runtimes": "mock",
	})
	if got := nodeState("n3"); got != "quarantined" {
		t.Fatalf("live n3 after MCP join=%q want quarantined", got)
	}

	// Even if the last mutation happens just before shutdown without any HTTP
	// read, graceful shutdown must preserve it instead of writing stale memory.
	rc, out, _ = runCLI(t, "", "drain", "n2", "--state", state, "--json")
	if rc != ExitOK {
		t.Fatalf("final drain rc=%d out=%s", rc, out)
	}
	cancel()
	select {
	case code := <-done:
		if code != ExitOK {
			t.Fatalf("daemon exit code=%d", code)
		}
	case <-time.After(8 * time.Second):
		t.Fatal("daemon did not shut down after cancel")
	}
	stopped = true
	raw, err := os.ReadFile(state)
	if err != nil {
		t.Fatal(err)
	}
	var sf struct {
		Nodes []struct {
			ID    string `json:"id"`
			State string `json:"state"`
		} `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &sf); err != nil {
		t.Fatal(err)
	}
	states := map[string]string{}
	for _, n := range sf.Nodes {
		states[n.ID] = n.State
	}
	if states["n2"] != "draining" {
		t.Fatalf("shutdown clobbered newer external state: n2=%q want draining (file=%s)", states["n2"], raw)
	}
	if states["n3"] != "quarantined" {
		t.Fatalf("shutdown lost joined n3: %q (file=%s)", states["n3"], raw)
	}
}
