package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestPairGeneratesAndReplicatesClientKey(t *testing.T) {
	dirA := t.TempDir()
	stateA := filepath.Join(dirA, "state.json")
	var outA bytes.Buffer
	rc := Run(context.Background(), []string{
		"pair", "--state", stateA, "--advertise", "https://127.0.0.1:19450", "--json",
	}, IO{Stdout: &outA, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("pair failed: rc=%d out=%s", rc, outA.String())
	}
	var envA struct {
		OK   bool `json:"ok"`
		Data struct {
			ClientKey string `json:"client_key"`
			Token     string `json:"token"`
		} `json:"data"`
	}
	if err := json.Unmarshal(outA.Bytes(), &envA); err != nil || !envA.OK || len(envA.Data.ClientKey) < 32 {
		t.Fatalf("expected auto-generated client_key from pair, got %s", outA.String())
	}
	cfgA, ok, err := discovery.LoadClusterConfig(discovery.ClusterConfigPath(stateA))
	if err != nil || !ok || cfgA.ClientKey != envA.Data.ClientKey {
		t.Fatalf("client_key not persisted in cluster.json: ok=%v err=%v cfg=%+v", ok, err, cfgA)
	}

	// Joining peer receives and persists the same client_key from the token.
	dirB := t.TempDir()
	stateB := filepath.Join(dirB, "state.json")
	var outB bytes.Buffer
	rc = Run(context.Background(), []string{
		"join", "--token", envA.Data.Token, "--no-auto", "--state", stateB, "--advertise", "https://127.0.0.1:19451", "--json",
	}, IO{Stdout: &outB, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("join --token failed: rc=%d out=%s", rc, outB.String())
	}
	cfgB, ok, err := discovery.LoadClusterConfig(discovery.ClusterConfigPath(stateB))
	if err != nil || !ok || cfgB.ClientKey != envA.Data.ClientKey {
		t.Fatalf("joined peer did not persist client_key: ok=%v err=%v cfg=%+v", ok, err, cfgB)
	}
}

func TestLoopbackOpenVsExplicitClientAuthAndUIStatus(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// 1. Loopback bind with no MESH_CLIENT_KEYS stays friction-free (200 on /v1/models).
	t.Setenv("MESH_CLIENT_KEYS", "")
	mgr := node.NewManager()
	srv, err := startDaemon(ctx, "127.0.0.1:0", filepath.Join(t.TempDir(), "state.json"), "", mgr, policy.DefaultPolicy(), router.DefaultPolicy(), true)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Shutdown(5 * time.Second) }()

	if srv.clientAuthRequired {
		t.Fatal("expected loopback bind with no MESH_CLIENT_KEYS to keep clientAuthRequired=false")
	}
	resp, err := http.Get("http://" + srv.addr + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on loopback /v1/models, got %d", resp.StatusCode)
	}

	// 2. Non-loopback detection helper distinguishes loopback vs private LAN/Tailscale IPs.
	if !isLoopbackBindHost("127.0.0.1") || !isLoopbackBindHost("::1") || !isLoopbackBindHost("localhost") {
		t.Fatal("expected loopback hosts to return true")
	}
	if isLoopbackBindHost("10.0.0.5") || isLoopbackBindHost("100.64.1.2") || isLoopbackBindHost("192.168.1.10") {
		t.Fatal("expected non-loopback LAN/Tailscale IPs to return false")
	}
}
