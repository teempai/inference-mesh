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

	"github.com/teempai/inference-mesh/internal/discovery"
	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestProbeLinksPullAndLoadCLIAndAuthEndpoints(t *testing.T) {
	t.Setenv("MESH_CLUSTER_KEY", "test-v03-cluster-key")
	t.Setenv("MESH_CLUSTER_PEERS", "")
	dirA, dirB := t.TempDir(), t.TempDir()
	stateA := filepath.Join(dirA, "state.json")
	stateB := filepath.Join(dirB, "state.json")

	// Start daemon A with authenticated /cluster/link-probe & /cluster/shard-worker.
	addrA := reserveLocalAddr(t)
	mgrA := node.NewManager()
	_, _ = mgrA.Enroll(node.Node{
		ID: "node-a", Address: "127.0.0.1:8081", Role: "high_ram_island", Runtimes: []string{"llama-server"},
		Hardware: node.Hardware{RAMTotalGB: 64, RAMFreeGB: 48, VRAMTotalGB: 48, VRAMFreeGB: 48, UnifiedMemory: true, MemoryBandwidthGBs: 400, DiskFreeGB: 500, DiskBudgetGB: 400, MaxDiskGB: 100, AutoDownload: false},
	})
	_, _ = mgrA.Approve("node-a", []string{"local", "approved"})
	if err := mgrA.SaveState(stateA); err != nil {
		t.Fatal(err)
	}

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

	// 1. Unauthenticated /cluster/link-probe & /cluster/shard-worker must return 401.
	resp1, err := http.Post("http://"+addrA+"/cluster/link-probe?mode=ping", "application/octet-stream", strings.NewReader("hi"))
	if err != nil {
		t.Fatal(err)
	}
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauth /cluster/link-probe, got %d", resp1.StatusCode)
	}
	resp2, err := http.Post("http://"+addrA+"/cluster/shard-worker", "application/json", strings.NewReader(`{"action":"start","model_id":"m1","runtime":"rpc-server"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauth /cluster/shard-worker, got %d", resp2.StatusCode)
	}

	// 2. Authenticated /cluster/shard-worker must still respect local auto_launch_engines=false veto (403).
	reqVeto, _ := http.NewRequest(http.MethodPost, "http://"+addrA+"/cluster/shard-worker", strings.NewReader(`{"action":"start","model_id":"m1","runtime":"rpc-server"}`))
	reqVeto.Header.Set("Content-Type", "application/json")
	reqVeto.Header.Set("X-Cluster-Key", "test-v03-cluster-key")
	respVeto, err := http.DefaultClient.Do(reqVeto)
	if err != nil {
		t.Fatal(err)
	}
	respVeto.Body.Close()
	if respVeto.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 when local auto_launch_engines=false vetoes shard launch, got %d", respVeto.StatusCode)
	}

	// 3. mesh probe-links measures live RTT + Gbps to daemon A.
	_ = discovery.SaveClusterConfig(discovery.ClusterConfigPath(stateB), discovery.ClusterConfig{
		NodeID:     "node-b",
		ClusterKey: "test-v03-cluster-key",
		Peers:      map[string]string{"node-a": "http://" + addrA},
	})
	var probeOut bytes.Buffer
	rc := Run(context.Background(), []string{"probe-links", "--save", "--state", stateB, "--json"}, IO{
		Stdout: &probeOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK || !strings.Contains(probeOut.String(), `"peer_id":"node-a"`) || !strings.Contains(probeOut.String(), `"throughput_gbps"`) || !strings.Contains(probeOut.String(), `"save_note"`) {
		t.Fatalf("mesh probe-links failed: rc=%d out=%s", rc, probeOut.String())
	}

	// Verify doctor interpolates custom --listen port into firewall remediation hint.
	var docOut bytes.Buffer
	rc = Run(context.Background(), []string{"doctor", "--listen", "127.0.0.1:19455", "--state", stateA, "--json"}, IO{
		Stdout: &docOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK || !strings.Contains(docOut.String(), "19455") {
		t.Fatalf("expected custom listen port 19455 in doctor firewall hint: rc=%d out=%s", rc, docOut.String())
	}

	// 4. mesh pull fails closed when auto_download=false on node-a.
	var pullFail bytes.Buffer
	rc = Run(context.Background(), []string{"pull", "qwen2.5-32b-instruct", "--node", "node-a", "--dry-run", "--state", stateA, "--json"}, IO{
		Stdout: &pullFail, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitPolicy || !strings.Contains(pullFail.String(), "DISK_BUDGET_EXCEEDED") {
		t.Fatalf("expected DISK_BUDGET_EXCEEDED when auto_download=false, got rc=%d out=%s", rc, pullFail.String())
	}

	// 5. mesh load --dry-run produces concrete launch plan; --execute vetoes when auto_launch_engines=false.
	var loadOut bytes.Buffer
	rc = Run(context.Background(), []string{"load", "qwen2.5-32b-instruct", "--runtime", "llama-server", "--dry-run", "--state", stateA, "--json"}, IO{
		Stdout: &loadOut, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("mesh load --dry-run failed: rc=%d out=%s", rc, loadOut.String())
	}
	var loadEnv struct {
		OK   bool `json:"ok"`
		Data struct {
			LaunchPlan struct {
				PrimaryCmd string `json:"primary_command"`
			} `json:"launch_plan"`
		} `json:"data"`
	}
	if err := json.Unmarshal(loadOut.Bytes(), &loadEnv); err != nil || !loadEnv.OK || !strings.Contains(loadEnv.Data.LaunchPlan.PrimaryCmd, "llama-server") {
		t.Fatalf("unexpected load output: %s", loadOut.String())
	}

	var loadExec bytes.Buffer
	rc = Run(context.Background(), []string{"load", "qwen2.5-32b-instruct", "--execute", "--state", stateA, "--json"}, IO{
		Stdout: &loadExec, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitPolicy || !strings.Contains(loadExec.String(), "AUTO_LAUNCH_DISABLED") {
		t.Fatalf("expected AUTO_LAUNCH_DISABLED on load --execute, got rc=%d out=%s", rc, loadExec.String())
	}
}
