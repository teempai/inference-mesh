package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func reserveLocalAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	if strings.HasSuffix(addr, ":4000") {
		t.Fatal("test must not use default gateway port 4000")
	}
	return addr
}

func waitHTTPUntil(t *testing.T, timeout time.Duration, check func() bool, desc string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if check() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func TestClusterFailoverUsesReplicatedPeerStateWithIsolatedStateFiles(t *testing.T) {
	t.Setenv("MESH_CLUSTER_KEY", "test-cluster-secret")
	upstreamCalls := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"chatcmpl-cluster","object":"chat.completion","model":"qwen2.5-3b-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"served-from-replicated-state"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`)
	}))
	defer upstream.Close()

	dirA, dirB := t.TempDir(), t.TempDir()
	stateA := filepath.Join(dirA, "state.json")
	stateB := filepath.Join(dirB, "state.json")

	// Only A's isolated state file has the approved node record. B's state
	// file is completely empty; B must learn the approved placement/model from
	// replicated cluster state, not from a shared disk.
	mgrA := node.NewManager()
	name := "qwen2.5-3b-instruct"
	_, err := mgrA.Enroll(node.Node{
		ID: "node-b", Address: strings.TrimPrefix(upstream.URL, "http://"), Role: "gpu_node",
		Runtimes:         []string{"mock"},
		DownloadedModels: []string{name}, LoadedModels: []string{name},
		Hardware: node.Hardware{
			RAMTotalGB: 64, RAMFreeGB: 64, VRAMTotalGB: 32, VRAMFreeGB: 32,
			MemoryBandwidthGBs: 500, DiskTotalGB: 1000, DiskFreeGB: 800,
			DiskBudgetGB: 700, MaxDiskGB: 500, AutoDownload: true,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mgrA.Approve("node-b", []string{"local", "approved", "low_latency"}); err != nil {
		t.Fatal(err)
	}
	if err := mgrA.SaveState(stateA); err != nil {
		t.Fatal(err)
	}
	mgrB := node.NewManager()
	if err := mgrB.SaveState(stateB); err != nil {
		t.Fatal(err)
	}

	addrA, addrB := reserveLocalAddr(t), reserveLocalAddr(t)
	ctxA, cancelA := context.WithCancel(context.Background())
	srvA, err := startDaemonWithOptions(ctxA, addrA, stateA, "", mgrA, policy.DefaultPolicy(), router.DefaultPolicy(), false, daemonOptions{
		nodeID: "daemon-a", advertiseEndpoint: "http://" + addrA,
		clusterPeers: "daemon-b=http://" + addrB,
	})
	if err != nil {
		t.Fatalf("start leader candidate: %v", err)
	}
	closedA := false
	stopA := func() {
		if closedA {
			return
		}
		closedA = true
		cancelA()
		if serr := srvA.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon A shutdown: %v", serr)
		}
	}
	t.Cleanup(stopA)

	waitHTTPUntil(t, 5*time.Second, func() bool { return srvA.cluster.IsLeader() }, "daemon-a initial leader")

	ctxB, cancelB := context.WithCancel(context.Background())
	srvB, err := startDaemonWithOptions(ctxB, addrB, stateB, "", mgrB, policy.DefaultPolicy(), router.DefaultPolicy(), false, daemonOptions{
		nodeID: "daemon-b", advertiseEndpoint: "http://" + addrB,
		clusterPeers: "daemon-a=http://" + addrA,
	})
	if err != nil {
		t.Fatalf("start follower: %v", err)
	}
	closedB := false
	stopB := func() {
		if closedB {
			return
		}
		closedB = true
		cancelB()
		if serr := srvB.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon B shutdown: %v", serr)
		}
	}
	t.Cleanup(stopB)

	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	// The follower must converge on the replicated approved record from A.
	waitHTTPUntil(t, 4*time.Second, func() bool {
		st := srvB.cluster.State()
		rec, ok := st.Nodes["node-b"]
		return ok && rec.State == string(node.StateApproved) && len(rec.LoadedModels) == 1
	}, "replicated peer node record on isolated follower state")

	// Custom --listen ports must be reported verbatim as local_gateway.
	var clusterB map[string]any
	resp, err := client.Get("http://" + addrB + "/v1/cluster")
	if err != nil {
		t.Fatal(err)
	}
	_ = json.NewDecoder(resp.Body).Decode(&clusterB)
	_ = resp.Body.Close()
	if clusterB["local_gateway"] != "http://"+addrB+"/v1" {
		t.Fatalf("local_gateway=%v want http://%s/v1", clusterB["local_gateway"], addrB)
	}
	if clusterB["leader"].(map[string]any)["leader_id"] != "daemon-a" {
		t.Fatalf("expected daemon-a leader before failover: %+v", clusterB)
	}

	// Simulate leader crash/failure: stop A, wait for B's lease takeover.
	stopA()
	waitHTTPUntil(t, 6*time.Second, func() bool { return srvB.cluster.IsLeader() }, "survivor daemon-b leader lease")

	resp, err = client.Get("http://" + addrB + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	modelsRaw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(modelsRaw), name) {
		t.Fatalf("survivor /v1/models missing replicated model: %d %s", resp.StatusCode, modelsRaw)
	}

	// Route inference through the survivor using the replicated node-b record.
	reqBody := fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"hello"}]}`, name)
	resp, err = client.Post("http://"+addrB+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "served-from-replicated-state") {
		t.Fatalf("survivor inference failed: %d %s", resp.StatusCode, body)
	}
	if upstreamCalls == 0 {
		t.Fatal("survivor did not route to healthy local capacity")
	}
	// /ui must remain available on the surviving compute too.
	resp, err = client.Get("http://" + addrB + "/ui")
	if err != nil {
		t.Fatal(err)
	}
	uiRaw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(uiRaw), "Built-in Chat") {
		t.Fatalf("survivor /ui failed: %d", resp.StatusCode)
	}
}
