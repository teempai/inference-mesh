package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestMeshAutoAndOverrideCLI(t *testing.T) {
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")
	polFile := filepath.Join(dir, "policy.json")

	// Save default policy to temp file.
	if err := policy.SavePolicy(polFile, policy.DefaultPolicy()); err != nil {
		t.Fatal(err)
	}

	runJSON := func(args ...string) (int, Envelope) {
		var out, errBuf bytes.Buffer
		rc := Run(context.Background(), append(args, "--state", stateFile, "--policy", polFile, "--json"), IO{
			Stdout: &out, Stderr: &errBuf, Getenv: func(string) string { return "" },
		})
		var env Envelope
		if err := json.Unmarshal(out.Bytes(), &env); err != nil {
			t.Fatalf("invalid json for %v: %v (raw=%q)", args, err, out.String())
		}
		return rc, env
	}

	// 1. mesh auto preview works safely.
	rc, env := runJSON("auto")
	if rc != ExitOK || !env.OK {
		t.Fatalf("mesh auto failed: rc=%d env=%+v", rc, env)
	}

	// 2. mesh auto --launch fails closed when policy.automation.auto_launch_engines is false.
	rc, env = runJSON("auto", "--launch")
	if rc != ExitPolicy || env.OK || env.Error == nil || env.Error.Code != "AUTO_LAUNCH_DISABLED" {
		t.Fatalf("expected AUTO_LAUNCH_DISABLED fail-closed, got rc=%d env=%+v", rc, env)
	}

	// 3. mesh override set/list/clear persists cleanly to policy.json.
	rc, env = runJSON("override", "set", "--model", "qwen2.5-3b-instruct", "--replicas", "node-a;node-b,node-c", "--runtime", "exo", "--disable-cascade")
	if rc != ExitOK || !env.OK {
		t.Fatalf("override set failed: rc=%d env=%+v", rc, env)
	}
	loaded, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatal(err)
	}
	ov, ok := loaded.ModelOverrideFor("qwen2.5-3b-instruct")
	if !ok || len(ov.Replicas) != 2 || ov.Runtime != "exo" || !ov.DisableCascade {
		t.Fatalf("override not persisted accurately: %+v", ov)
	}

	rc, env = runJSON("override", "clear", "--model", "qwen2.5-3b-instruct")
	if rc != ExitOK || !env.OK {
		t.Fatalf("override clear failed: rc=%d env=%+v", rc, env)
	}
	loaded2, err := policy.LoadPolicy(polFile)
	if err != nil {
		t.Fatal(err)
	}
	if _, still := loaded2.ModelOverrideFor("qwen2.5-3b-instruct"); still {
		t.Fatal("override was not cleared")
	}
}

func TestSecurityFixClusterRPCFailsClosedAndHostCheck(t *testing.T) {
	t.Setenv("MESH_CLUSTER_KEY", "")
	t.Setenv("MESH_CLUSTER_PEERS", "")
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")
	mgr := node.NewManager()
	if err := mgr.SaveState(stateFile); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	addr := reserveLocalAddr(t)
	srv, err := startDaemon(ctx, addr, stateFile, "", mgr, policy.DefaultPolicy(), router.DefaultPolicy(), false)
	if err != nil {
		cancel()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		cancel()
		if serr := srv.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon shutdown: %v", serr)
		}
	})

	// 1. /cluster/rpc must fail closed (403) when MESH_CLUSTER_KEY is unset.
	resp, err := http.Post("http://"+srv.addr+"/cluster/rpc", "application/json", strings.NewReader(`{"type":"sync","from":"anonymous"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 on unauthenticated /cluster/rpc, got %d", resp.StatusCode)
	}

	// 2. Non-local Host header (DNS rebinding) on /ui/data.json must return 403.
	req, err := http.NewRequest(http.MethodGet, "http://"+srv.addr+"/ui/data.json", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Host = "evil.example:4000"
	resp2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for non-local Host DNS rebinding on /ui/data.json, got %d", resp2.StatusCode)
	}
}
