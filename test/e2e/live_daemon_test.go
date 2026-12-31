package e2e

import (
	"bytes"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestLiveDaemonCLIAndMCPStateCoherenceAcrossSIGTERM(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "mesh")
	build := exec.Command("go", "build", "-o", bin, "./cmd/mesh")
	build.Dir = root
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build mesh binary: %v\n%s", err, out)
	}
	runBin := func(stdin string, args ...string) (string, error) {
		cmd := exec.Command(bin, args...)
		cmd.Dir = dir
		cmd.Stdin = strings.NewReader(stdin)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		err := cmd.Run()
		return out.String(), err
	}
	state := filepath.Join(dir, "state.json")

	if out, err := runBin("", "join", "--id", "n1", "--address", "http://127.0.0.1:11434",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json"); err != nil {
		t.Fatalf("pre-start join: %v %s", err, out)
	}
	if out, err := runBin("", "approve", "n1", "--state", state, "--json"); err != nil {
		t.Fatalf("pre-start approve: %v %s", err, out)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	daemon := exec.Command(bin, "up", "--listen", addr, "--state", state, "--json")
	daemon.Dir = dir
	daemon.Env = append(os.Environ(), "MESH_ADMIN_KEY=live-admin-key")
	var daemonOut bytes.Buffer
	daemon.Stdout = &daemonOut
	daemon.Stderr = &daemonOut
	if err := daemon.Start(); err != nil {
		t.Fatal(err)
	}
	exited := false
	defer func() {
		if !exited {
			_ = daemon.Process.Kill()
			_ = daemon.Wait()
		}
	}()

	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	baseURL := "http://" + addr
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := client.Get(baseURL + "/health")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("daemon did not become healthy: %s", daemonOut.String())
		}
		time.Sleep(25 * time.Millisecond)
	}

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
	mcpTool := func(name string, args map[string]any) {
		t.Helper()
		params, _ := json.Marshal(map[string]any{"name": name, "arguments": args})
		lines := []string{
			`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}`,
			`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":` + string(params) + `}`,
		}
		out, err := runBin(strings.Join(lines, "\n")+"\n", "mcp", "--state", state)
		if err != nil {
			t.Fatalf("mcp %s: %v %s", name, err, out)
		}
		for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
			var obj map[string]any
			if json.Unmarshal([]byte(line), &obj) != nil {
				continue
			}
			if id, _ := obj["id"].(float64); id != 2 {
				continue
			}
			res, ok := obj["result"].(map[string]any)
			if !ok || res["isError"] == true {
				t.Fatalf("mcp %s failed: %s", name, line)
			}
			return
		}
		t.Fatalf("mcp %s missing response: %s", name, out)
	}

	// CLI join/approve/drain/undrain are visible immediately.
	if out, err := runBin("", "join", "--id", "n2", "--address", "http://127.0.0.1:11435",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json"); err != nil {
		t.Fatalf("live CLI join: %v %s", err, out)
	}
	if got := nodeState("n2"); got != "quarantined" {
		t.Fatalf("after CLI join n2=%q", got)
	}
	if out, err := runBin("", "approve", "n2", "--state", state, "--json"); err != nil {
		t.Fatalf("live CLI approve: %v %s", err, out)
	}
	if got := nodeState("n2"); got != "approved" {
		t.Fatalf("after CLI approve n2=%q", got)
	}
	if out, err := runBin("", "drain", "n2", "--state", state, "--json"); err != nil {
		t.Fatalf("live CLI drain: %v %s", err, out)
	}
	if got := nodeState("n2"); got != "draining" {
		t.Fatalf("after CLI drain n2=%q", got)
	}
	if out, err := runBin("", "undrain", "n2", "--state", state, "--json"); err != nil {
		t.Fatalf("live CLI undrain: %v %s", err, out)
	}
	if got := nodeState("n2"); got != "approved" {
		t.Fatalf("after CLI undrain n2=%q", got)
	}

	// MCP join/approve/drain/undrain are visible immediately.
	mcpTool("mesh_join", map[string]any{
		"node_id": "n3", "address": "http://127.0.0.1:11436",
		"ram_gb": 64, "vram_gb": 32, "runtimes": "mock",
	})
	if got := nodeState("n3"); got != "quarantined" {
		t.Fatalf("after MCP join n3=%q", got)
	}
	// Admin API must see the externally joined node too.
	req, _ := http.NewRequest(http.MethodPost, baseURL+"/admin/approve",
		strings.NewReader(`{"node_id":"n3","tags":["local","approved"]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Admin-Key", "live-admin-key")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("admin approve n3: %d %s", resp.StatusCode, body)
	}
	mcpTool("mesh_drain", map[string]any{"node_id": "n3", "reason": "e2e"})
	if got := nodeState("n3"); got != "draining" {
		t.Fatalf("after MCP drain n3=%q", got)
	}
	mcpTool("mesh_undrain", map[string]any{"node_id": "n3"})
	if got := nodeState("n3"); got != "approved" {
		t.Fatalf("after MCP undrain n3=%q", got)
	}
	mcpTool("mesh_revoke", map[string]any{"node_id": "n3"})
	if got := nodeState("n3"); got != "quarantined" {
		t.Fatalf("after MCP revoke n3=%q", got)
	}
	mcpTool("mesh_approve", map[string]any{"node_id": "n3", "tags": "local,approved"})
	if got := nodeState("n3"); got != "approved" {
		t.Fatalf("after MCP approve n3=%q", got)
	}

	// Last mutation occurs without a subsequent HTTP read; SIGTERM shutdown
	// must preserve it rather than writing stale daemon memory.
	if out, err := runBin("", "drain", "n3", "--state", state, "--json"); err != nil {
		t.Fatalf("final drain: %v %s", err, out)
	}
	if err := daemon.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	waitDone := make(chan error, 1)
	go func() { waitDone <- daemon.Wait() }()
	select {
	case err := <-waitDone:
		exited = true
		if err != nil {
			t.Fatalf("daemon SIGTERM exit: %v\n%s", err, daemonOut.String())
		}
	case <-time.After(8 * time.Second):
		t.Fatal("daemon did not exit after SIGTERM")
	}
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
	if states["n2"] != "approved" || states["n3"] != "draining" {
		t.Fatalf("state after SIGTERM = %v; want n2 approved n3 draining", states)
	}
}

func TestLiveDaemonClusterGatewayCORSAndChatUI(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "mesh")
	build := exec.Command("go", "build", "-o", bin, "./cmd/mesh")
	build.Dir = root
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build mesh binary: %v\n%s", err, out)
	}
	state := filepath.Join(dir, "state.json")
	runBin := func(args ...string) string {
		cmd := exec.Command(bin, args...)
		cmd.Dir = dir
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%v: %v\n%s", args, err, out)
		}
		return string(out)
	}
	runBin("join", "--id", "n1", "--address", "http://127.0.0.1:11434",
		"--state", state, "--ram-gb", "64", "--vram-gb", "32", "--bw-gbs", "500",
		"--runtimes", "mock", "--json")
	runBin("approve", "n1", "--state", state, "--json")

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	daemon := exec.Command(bin, "up", "--listen", addr, "--state", state, "--json")
	daemon.Dir = dir
	daemon.Env = append(os.Environ(),
		"MESH_NODE_ID=live-node-a",
		"MESH_ADVERTISE_ENDPOINT=http://"+addr,
		"MESH_ADMIN_KEY=live-admin-key",
	)
	var daemonOut bytes.Buffer
	daemon.Stdout = &daemonOut
	daemon.Stderr = &daemonOut
	if err := daemon.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = daemon.Process.Signal(syscall.SIGTERM)
		done := make(chan struct{})
		go func() { _ = daemon.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			_ = daemon.Process.Kill()
			_ = daemon.Wait()
		}
	}()
	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	baseURL := "http://" + addr
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := client.Get(baseURL + "/health")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("daemon not healthy: %s", daemonOut.String())
		}
		time.Sleep(25 * time.Millisecond)
	}

	// Leader lease elects the solo always-on daemon and advertises mesh.local.
	leaderOK := false
	deadline = time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := client.Get(baseURL + "/v1/cluster")
		if err == nil {
			var payload struct {
				Available    bool   `json:"available"`
				LocalGateway string `json:"local_gateway"`
				Leader       struct {
					LeaderID string `json:"leader_id"`
				} `json:"leader"`
			}
			_ = json.NewDecoder(resp.Body).Decode(&payload)
			_ = resp.Body.Close()
			if payload.Available && payload.Leader.LeaderID == "live-node-a" && payload.LocalGateway == "http://"+addr+"/v1" {
				leaderOK = true
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !leaderOK {
		t.Fatalf("cluster leader not elected: %s", daemonOut.String())
	}
	// /v1/introspect must report the effective --listen gateway too.
	intro := httptestRequest(t, client, http.MethodGet, baseURL+"/v1/introspect", "", nil)
	introRaw, _ := io.ReadAll(intro.Body)
	_ = intro.Body.Close()
	if intro.StatusCode != http.StatusOK || !strings.Contains(string(introRaw), `"local_url":"http://`+addr+`/v1"`) {
		t.Fatalf("/v1/introspect local_url missing effective gateway: %d %s", intro.StatusCode, introRaw)
	}

	// CORS preflight and models aliases for mobile/desktop OpenAI clients.
	pre := httptestRequest(t, client, http.MethodOptions, baseURL+"/v1/chat/completions", "", map[string]string{
		"Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "POST",
		"Access-Control-Request-Headers": "authorization,content-type",
	})
	if pre.StatusCode != http.StatusNoContent && pre.StatusCode != http.StatusOK {
		t.Fatalf("preflight status=%d", pre.StatusCode)
	}
	if pre.Header.Get("Access-Control-Allow-Origin") != "http://127.0.0.1:3000" {
		t.Fatalf("missing CORS origin header: %v", pre.Header)
	}
	_ = pre.Body.Close()

	models := httptestRequest(t, client, http.MethodGet, baseURL+"/v1/models", "", nil)
	raw, _ := io.ReadAll(models.Body)
	_ = models.Body.Close()
	if models.StatusCode != http.StatusOK || !strings.Contains(string(raw), `"aliases"`) || !strings.Contains(string(raw), `"data"`) {
		t.Fatalf("models response invalid: %d %s", models.StatusCode, raw)
	}

	// Embedded /ui includes dashboard leader badge and stateless chat tab.
	uiResp := httptestRequest(t, client, http.MethodGet, baseURL+"/ui", "", nil)
	htmlBytes, _ := io.ReadAll(uiResp.Body)
	_ = uiResp.Body.Close()
	html := string(htmlBytes)
	for _, want := range []string{"Built-in Chat", "localStorage", "leader-badge", "/v1/chat/completions", "[DONE]"} {
		if !strings.Contains(html, want) {
			t.Errorf("/ui missing %q", want)
		}
	}
	// /ui/data.json reports live leader and drain/owner fields.
	dataResp := httptestRequest(t, client, http.MethodGet, baseURL+"/ui/data.json", "", nil)
	dataBytes, _ := io.ReadAll(dataResp.Body)
	_ = dataResp.Body.Close()
	for _, want := range []string{`"leader":"live-node-a"`, `"is_leader":true`, `"gateway_url"`} {
		if !strings.Contains(string(dataBytes), want) {
			t.Errorf("/ui/data.json missing %s: %s", want, dataBytes)
		}
	}
}

func httptestRequest(t *testing.T, client *http.Client, method, url, body string, headers map[string]string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(method, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}
