package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestMeshPairAndJoinTokenFlow(t *testing.T) {
	dirA, dirB := t.TempDir(), t.TempDir()
	stateA := filepath.Join(dirA, "state.json")
	stateB := filepath.Join(dirB, "state.json")

	// Default `mesh pair` (no flags) must enable mTLS and emit https://.
	var defPairOut bytes.Buffer
	defState := filepath.Join(t.TempDir(), "state.json")
	if drc := Run(context.Background(), []string{"pair", "--node-id", "mtls-default", "--state", defState, "--json"}, IO{
		Stdout: &defPairOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	}); drc != ExitOK || !strings.Contains(defPairOut.String(), `"tls_enabled":true`) || !strings.Contains(defPairOut.String(), `"https://`) {
		t.Fatalf("expected default mesh pair to enable mTLS and https://, rc=%d out=%s", drc, defPairOut.String())
	}

	// Plaintext dev/test pairing via --insecure-plaintext.
	addrA := reserveLocalAddr(t)
	var pairOut bytes.Buffer
	rc := Run(context.Background(), []string{
		"pair", "--insecure-plaintext", "--node-id", "host-a", "--advertise", "http://" + addrA, "--state", stateA, "--json",
	}, IO{Stdout: &pairOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("mesh pair failed: rc=%d out=%s", rc, pairOut.String())
	}
	var pairEnv struct {
		OK   bool `json:"ok"`
		Data struct {
			Token       string `json:"token"`
			JoinCommand string `json:"join_command"`
			ClusterCfg  string `json:"cluster_config"`
		} `json:"data"`
	}
	if err := json.Unmarshal(pairOut.Bytes(), &pairEnv); err != nil || !pairEnv.OK || pairEnv.Data.Token == "" {
		t.Fatalf("bad pair output: %v %s", err, pairOut.String())
	}

	// Verify cluster.json has 0600 permissions.
	info, err := os.Stat(pairEnv.Data.ClusterCfg)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm()&0o077 != 0 {
		t.Fatalf("cluster.json permissions too open: %o", info.Mode().Perm())
	}

	// Start daemon A (loads cluster.json automatically without env vars!).
	t.Setenv("MESH_CLUSTER_KEY", "")
	t.Setenv("MESH_CLUSTER_PEERS", "")
	mgrA := node.NewManager()
	_ = mgrA.SaveState(stateA)
	ctx, cancel := context.WithCancel(context.Background())
	srvA, err := startDaemon(ctx, addrA, stateA, "", mgrA, policy.DefaultPolicy(), router.DefaultPolicy(), false)
	if err != nil {
		cancel()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		cancel()
		if serr := srvA.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon shutdown: %v", serr)
		}
	})

	// Reject wrong cluster key on /cluster/pair-join.
	reqBad, _ := http.NewRequest(http.MethodPost, "http://"+addrA+"/cluster/pair-join", strings.NewReader(`{"member":{"id":"rogue","endpoint":"http://127.0.0.1:19999"}}`))
	reqBad.Header.Set("Content-Type", "application/json")
	reqBad.Header.Set("X-Cluster-Key", "wrong-key-value")
	respBad, err := http.DefaultClient.Do(reqBad)
	if err != nil {
		t.Fatal(err)
	}
	respBad.Body.Close()
	if respBad.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for wrong pair-join key, got %d", respBad.StatusCode)
	}

	// On machine B, join in 1 command using the pairing token.
	addrB := reserveLocalAddr(t)
	var joinOut bytes.Buffer
	rc = Run(context.Background(), []string{
		"join", "--token", pairEnv.Data.Token, "--id", "host-b", "--advertise", "http://" + addrB, "--state", stateB, "--json",
	}, IO{Stdout: &joinOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("mesh join --token failed: rc=%d out=%s", rc, joinOut.String())
	}
	var joinEnv struct {
		OK   bool `json:"ok"`
		Data struct {
			Paired         bool              `json:"paired"`
			PeerHandshaked bool              `json:"peer_handshaked"`
			Peers          map[string]string `json:"peers"`
		} `json:"data"`
	}
	if err := json.Unmarshal(joinOut.Bytes(), &joinEnv); err != nil || !joinEnv.OK || !joinEnv.Data.Paired || !joinEnv.Data.PeerHandshaked {
		t.Fatalf("expected live reciprocal handshake on join --token: %s", joinOut.String())
	}

	// Verify daemon A dynamically registered host-b as a peer!
	foundB := false
	for _, m := range srvA.cluster.Status().Peers {
		if m.ID == "host-b" && m.Endpoint == "http://"+addrB {
			foundB = true
		}
	}
	if !foundB {
		t.Fatalf("daemon A did not register host-b via /cluster/pair-join: %+v", srvA.cluster.Status().Peers)
	}

	// Expired and public-URL pairing tokens must fail closed.
	expTok, _ := discovery.EncodePairToken(discovery.PairToken{
		Version: 1, ClusterKey: "aaaaaaaaaaaaaaaa", PeerID: "a",
		PeerEndpoint: "http://127.0.0.1:4000", ExpiresAt: time.Now().Add(-time.Minute).Unix(),
	})
	if _, err := discovery.DecodePairToken(expTok, time.Now()); err == nil {
		t.Fatal("expired pairing token must be rejected")
	}
	if _, err := discovery.EncodePairToken(discovery.PairToken{
		Version: 1, ClusterKey: "aaaaaaaaaaaaaaaa", PeerID: "a",
		PeerEndpoint: "https://api.openai.com", ExpiresAt: time.Now().Add(time.Minute).Unix(),
	}); err == nil {
		t.Fatal("public URL pairing token must be rejected")
	}
}

func TestMeshUpWildcardListenErrorHintAndJoinNoAuto(t *testing.T) {
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")

	// 1. Wildcard bind 0.0.0.0 must fail closed with actionable local-IP remediation.
	var out bytes.Buffer
	rc := Run(context.Background(), []string{"up", "--listen", "0.0.0.0:19400", "--state", stateFile, "--json"}, IO{
		Stdout: &out, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitPolicy {
		t.Fatalf("expected ExitPolicy for 0.0.0.0 bind, got rc=%d out=%s", rc, out.String())
	}
	if !strings.Contains(out.String(), "--listen") || !strings.Contains(out.String(), "mesh pair") {
		t.Fatalf("expected actionable remediation in error output: %s", out.String())
	}

	// 2. mesh join --token --no-auto succeeds cleanly and includes firewall_hint + handshake_hint.
	tok, err := discovery.EncodePairToken(discovery.PairToken{
		Version: 1, ClusterKey: "aaaaaaaaaaaaaaaa", PeerID: "offline-peer",
		PeerEndpoint: "http://127.0.0.1:19998", ExpiresAt: time.Now().Add(5 * time.Minute).Unix(),
	})
	if err != nil {
		t.Fatal(err)
	}
	var joinOut bytes.Buffer
	rc = Run(context.Background(), []string{"join", "--token", tok, "--id", "node-x", "--advertise", "http://127.0.0.1:19997", "--no-auto", "--state", stateFile, "--json"}, IO{
		Stdout: &joinOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("join --token --no-auto failed: rc=%d out=%s", rc, joinOut.String())
	}
	if !strings.Contains(joinOut.String(), "firewall_hint") || !strings.Contains(joinOut.String(), "handshake_hint") {
		t.Fatalf("expected firewall_hint and handshake_hint: %s", joinOut.String())
	}
}
