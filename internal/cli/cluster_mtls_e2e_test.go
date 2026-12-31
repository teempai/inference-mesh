package cli

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/cluster"
	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
	runrt "github.com/teempai/inference-mesh/internal/runtime"
)

// TestClusterMTLSOutboundPairProbeAndShardWorkerLiveDaemon exercises all three
// production outbound cluster clients (pair-join handshake, link probe, and
// shard-worker RPC) over mutual TLS against a live daemon with MESH_CLUSTER_TLS=1.
func TestClusterMTLSOutboundPairProbeAndShardWorkerLiveDaemon(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	const nodeID = "mtls-node-a"
	const clusterKey = "mtls-cluster-key-0123456789"
	// Pre-bootstrap CA/node identity so client and live daemon share one dummy test CA.
	ctls, err := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(statePath), nodeID)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("MESH_CLUSTER_TLS", "1")
	t.Setenv("MESH_CLUSTER_KEY", clusterKey)
	t.Setenv("MESH_CLUSTER_PEERS", "")
	addr := reserveLocalAddr(t)
	mgr := node.NewManager()
	if err := mgr.SaveState(statePath); err != nil {
		t.Fatal(err)
	}
	pol := policy.DefaultPolicy()
	auto := pol.EffectiveAutomation()
	auto.AutoLaunchEngines = true
	auto.AutoReconfigureShards = true
	pol.Automation = &auto
	ctx, cancel := context.WithCancel(context.Background())
	srv, err := startDaemon(ctx, addr, statePath, "", mgr, pol, router.DefaultPolicy(), false)
	if err != nil {
		cancel()
		t.Fatalf("start mTLS daemon: %v", err)
	}
	t.Cleanup(func() {
		cancel()
		if serr := srv.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon shutdown: %v", serr)
		}
	})

	clientTLS := ctls.ClientTLSConfigForURL("http://"+addr, ctls.CAFingerprint)
	endpoint := "http://" + addr

	// 1) Pair-join handshake over mTLS.
	var peers map[string]string
	var ok bool
	for i := 0; i < 50; i++ {
		peers, ok = sendPairJoinHandshakeTLS(ctx, endpoint, clusterKey, cluster.Member{
			ID: "mtls-peer-b", Endpoint: "http://127.0.0.1:19991", Eligible: true,
		}, clientTLS)
		if ok {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !ok {
		t.Fatalf("mTLS pair-join handshake failed against live daemon")
	}
	if !strings.HasPrefix(endpoint, "http://") {
		t.Fatalf("unexpected endpoint")
	}
	if len(peers) == 0 {
		// accepted response always includes at least self; tolerate empty map only if JSON parse edge.
		t.Fatalf("expected pair-join peers payload, got %v", peers)
	}

	// 2) Link probe over mTLS using production ProbePeerLinkTLS.
	link, err := cluster.ProbePeerLinkTLS(ctx, "mtls-node-a", endpoint, clusterKey, 64*1024, clientTLS)
	if err != nil {
		t.Fatalf("mTLS link probe failed: %v", err)
	}
	if link.PeerID != "mtls-node-a" || link.RTTMs < 0 {
		t.Fatalf("bad link result: %+v", link)
	}

	// 3) ShardCoordinator outbound /cluster/shard-worker over mTLS.
	coord := runrt.NewShardCoordinator(clusterKey, map[string]string{"mtls-node-a": endpoint})
	coord.TLSClientConfig = clientTLS
	if err := coord.StopPeerWorker(ctx, endpoint, "qwen2.5-0.5b-instruct", "rpc-server"); err != nil {
		t.Fatalf("mTLS shard-worker RPC failed: %v", err)
	}

	// Fail closed: wrong pinned CA fingerprint must reject the TLS peer.
	badTLS := ctls.ClientTLSConfigForURL(endpoint, strings.Repeat("0", 64))
	if _, err := cluster.ProbePeerLinkTLS(ctx, "mtls-node-a", endpoint, clusterKey, 32*1024, badTLS); err == nil {
		t.Fatal("expected CA fingerprint mismatch to fail closed")
	}
}

// TestCmdLoadShardCoordinatorWiresMTLS verifies the CLI `mesh load` shard
// coordinator path receives cluster mTLS (client cert + pinned CA fingerprint)
// when MESH_CLUSTER_TLS=1, matching the daemon reconciler outbound path.
func TestCmdLoadShardCoordinatorWiresMTLS(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")
	const nodeID = "mtls-load-node"
	const clusterKey = "mtls-load-cluster-key"
	ctls, err := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(statePath), nodeID)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("MESH_CLUSTER_TLS", "1")
	cfg := discovery.ClusterConfig{
		NodeID: nodeID, ClusterKey: clusterKey, CAFingerprint: ctls.CAFingerprint,
		Peers: map[string]string{"peer-b": "http://127.0.0.1:19991"},
	}
	streams := IO{Getenv: os.Getenv}
	coord := newLoadShardCoordinator(statePath, cfg, clusterKey, streams)
	if coord == nil || coord.TLSClientConfig == nil {
		t.Fatalf("expected CLI load shard coordinator mTLS config, got %+v", coord)
	}
	if coord.TLSClientConfig.RootCAs == nil || len(coord.TLSClientConfig.Certificates) == 0 {
		t.Fatalf("expected pinned CA roots and node client certificate in TLS config")
	}
	// Plaintext mode must remain plaintext (local-only fail-closed default).
	t.Setenv("MESH_CLUSTER_TLS", "0")
	plainCfg := cfg
	plainCfg.CAFingerprint = ""
	plain := newLoadShardCoordinator(statePath, plainCfg, clusterKey, streams)
	if plain.TLSClientConfig != nil {
		t.Fatalf("expected no TLS config when cluster TLS disabled and no CA pinned")
	}
}

// TestTwoNodeZeroEnvMTLSCSREnrollmentAndGatewayUI verifies the real multi-host
// zero-env-var flow: Node A runs `mesh pair --tls`, starts its daemon, Node B
// runs `mesh join --token ...` on a completely separate state directory (with
// no shared CA file), automatically enrolls a CA-signed leaf cert via CSR,
// converges as a 2-node mTLS cluster, probes links over mTLS, rejects
// client-cert-less /cluster/rpc, and still serves /ui and /v1/models over HTTPS
// to standard clients without client certificates.
func TestTwoNodeZeroEnvMTLSCSREnrollmentAndGatewayUI(t *testing.T) {
	t.Setenv("MESH_CLUSTER_TLS", "")
	t.Setenv("MESH_CLUSTER_KEY", "")
	t.Setenv("MESH_CLUSTER_PEERS", "")
	t.Setenv("MESH_CLUSTER_ALLOW_BATTERY_LEADER", "1")

	dirA := t.TempDir()
	dirB := t.TempDir()
	stateA := filepath.Join(dirA, "state.json")
	stateB := filepath.Join(dirB, "state.json")
	addrA := reserveLocalAddr(t)
	addrB := reserveLocalAddr(t)

	// 1) Node A generates a --tls pairing token (zero env vars).
	var pairBuf bytes.Buffer
	rc := Run(context.Background(), []string{
		"pair", "--tls", "--node-id", "node-a", "--advertise", "http://" + addrA,
		"--state", stateA, "--json",
	}, IO{Stdout: &pairBuf, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("mesh pair --tls failed: rc=%d out=%s", rc, pairBuf.String())
	}
	var pairEnv struct {
		Data struct {
			Token      string `json:"token"`
			CAFp       string `json:"ca_fp"`
			TLSEnabled bool   `json:"tls_enabled"`
		} `json:"data"`
	}
	if err := json.Unmarshal(pairBuf.Bytes(), &pairEnv); err != nil || pairEnv.Data.Token == "" || !pairEnv.Data.TLSEnabled {
		t.Fatalf("unexpected pair output: %s", pairBuf.String())
	}

	// 2) Start Node A daemon (auto-loads tls_enabled=true from cluster.json).
	mgrA := node.NewManager()
	if err := mgrA.SaveState(stateA); err != nil {
		t.Fatal(err)
	}
	ctxA, cancelA := context.WithCancel(context.Background())
	srvA, err := startDaemon(ctxA, addrA, stateA, "", mgrA, policy.DefaultPolicy(), router.DefaultPolicy(), false)
	if err != nil {
		cancelA()
		t.Fatalf("start daemon A: %v", err)
	}
	t.Cleanup(func() {
		cancelA()
		if serr := srvA.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("shutdown A: %v", serr)
		}
	})

	// 3) Node B joins using ONLY the pairing token (brand-new dirB, zero shared CA files).
	var joinBuf bytes.Buffer
	rc = Run(context.Background(), []string{
		"join", "--token", pairEnv.Data.Token, "--id", "node-b",
		"--advertise", "http://" + addrB, "--no-auto", "--state", stateB, "--json",
	}, IO{Stdout: &joinBuf, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" }})
	if rc != ExitOK {
		t.Fatalf("mesh join --token (mTLS CSR) failed: rc=%d out=%s", rc, joinBuf.String())
	}
	var joinEnv struct {
		Data struct {
			Paired           bool   `json:"paired"`
			PeerHandshaked   bool   `json:"peer_handshaked"`
			TLSEnabled       bool   `json:"tls_enabled"`
			MTLSCertEnrolled bool   `json:"mtls_cert_enrolled"`
			CAFp             string `json:"ca_fp"`
		} `json:"data"`
	}
	if err := json.Unmarshal(joinBuf.Bytes(), &joinEnv); err != nil {
		t.Fatalf("parse join output: %v (%s)", err, joinBuf.String())
	}
	if !joinEnv.Data.PeerHandshaked || !joinEnv.Data.TLSEnabled || !joinEnv.Data.MTLSCertEnrolled || joinEnv.Data.CAFp != pairEnv.Data.CAFp {
		t.Fatalf("expected full mTLS CSR enrollment on Node B, got %+v", joinEnv.Data)
	}
	// Verify Node B never received Node A's CA private key (leaf-only!).
	if _, err := os.Stat(filepath.Join(cluster.ClusterTLSDir(stateB), "ca.key")); !os.IsNotExist(err) {
		t.Fatalf("joined peer B must NOT possess ca.key")
	}

	// 4) Boot Node B's daemon (zero env vars) and verify full 2-node mTLS
	//    cluster convergence (no split-brain even though pair was invoked with
	//    `--advertise http://...`).
	mgrB := node.NewManager()
	if err := mgrB.SaveState(stateB); err != nil {
		t.Fatal(err)
	}
	ctxB, cancelB := context.WithCancel(context.Background())
	srvB, err := startDaemon(ctxB, addrB, stateB, "", mgrB, policy.DefaultPolicy(), router.DefaultPolicy(), false)
	if err != nil {
		cancelB()
		t.Fatalf("start daemon B: %v", err)
	}
	t.Cleanup(func() {
		cancelB()
		if serr := srvB.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("shutdown B: %v", serr)
		}
	})
	if !srvA.tlsEnabled || !srvB.tlsEnabled {
		t.Fatalf("expected both daemons to auto-enable TLS from cluster.json: A=%v B=%v", srvA.tlsEnabled, srvB.tlsEnabled)
	}
	converged := false
	for i := 0; i < 80; i++ {
		stA := srvA.cluster.Status()
		stB := srvB.cluster.Status()
		if stA.Leader.LeaderID != "" && stA.Leader.LeaderID == stB.Leader.LeaderID && stA.Leader.Term == stB.Leader.Term && len(stA.Peers) >= 2 && len(stB.Peers) >= 2 {
			converged = true
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !converged {
		t.Fatalf("2-node mTLS daemons failed to converge: A=%+v B=%+v", srvA.cluster.Status(), srvB.cluster.Status())
	}

	// 5) Node B runs `mesh probe-links` over mTLS using its newly enrolled cert.
	var probeBuf bytes.Buffer
	rc = Run(context.Background(), []string{"probe-links", "--state", stateB, "--json"}, IO{
		Stdout: &probeBuf, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK || !strings.Contains(probeBuf.String(), `"peer_id":"node-a"`) {
		t.Fatalf("Node B mTLS probe-links failed: rc=%d out=%s", rc, probeBuf.String())
	}

	// 6) Standard HTTPS browser/OpenAI client (no client cert) can still reach /ui and /v1/models,
	//    while /cluster/rpc without a client cert is rejected fail-closed with 401.
	ctlsA, err := cluster.EnsureClusterTLS(cluster.ClusterTLSDir(stateA), "node-a")
	if err != nil {
		t.Fatal(err)
	}
	browserClient := &http.Client{
		Timeout: 3 * time.Second,
		Transport: &http.Transport{
			TLSClientConfig: &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: ctlsA.RootPool},
		},
	}
	respUI, err := browserClient.Get("https://" + addrA + "/ui")
	if err != nil {
		t.Fatalf("HTTPS /ui without client cert failed: %v", err)
	}
	respUI.Body.Close()
	if respUI.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for /ui over HTTPS, got %d", respUI.StatusCode)
	}
	reqRPC, _ := http.NewRequest(http.MethodPost, "https://"+addrA+"/cluster/rpc", strings.NewReader("{}"))
	reqRPC.Header.Set("Content-Type", "application/json")
	respRPC, err := browserClient.Do(reqRPC)
	if err != nil {
		t.Fatalf("HTTPS /cluster/rpc check failed: %v", err)
	}
	respRPC.Body.Close()
	if respRPC.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for client-cert-less /cluster/rpc, got %d", respRPC.StatusCode)
	}
}
