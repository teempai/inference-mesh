package runtime

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/planner"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestShardCoordinatorMixedOSPPAndRollback(t *testing.T) {
	ctx := context.Background()
	runnerB := &fakeRunner{}
	runnerC := &fakeRunner{}
	runnerA := &fakeRunner{}

	polAllow := policy.DefaultPolicy()
	auto := polAllow.EffectiveAutomation()
	auto.AutoLaunchEngines = true
	auto.AutoReconfigureShards = true
	polAllow.Automation = &auto

	supB := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: runnerB})
	supC := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: runnerC})
	supA := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: runnerA})

	peerServer := func(id string, sup *Supervisor, pol *policy.Policy) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("X-Cluster-Key") != "shard-test-key" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			var req ShardWorkerRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, "bad json", http.StatusBadRequest)
				return
			}
			resp := HandleShardWorker(r.Context(), id, sup, pol, req)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		}))
	}

	srvB := peerServer("peer-b", supB, polAllow)
	defer srvB.Close()
	srvC := peerServer("peer-c", supC, polAllow)
	defer srvC.Close()

	pl := planner.Placement{
		ModelID:     "dense-640b",
		Strategy:    "pp",
		PrimaryNode: "node-a",
		Nodes:       []string{"node-a", "peer-b", "peer-c"},
		LayerSplits: []planner.PipelineStage{
			{NodeID: "node-a", StartLayer: 0, EndLayer: 40, Layers: 40},
			{NodeID: "peer-b", StartLayer: 40, EndLayer: 60, Layers: 20},
			{NodeID: "peer-c", StartLayer: 60, EndLayer: 80, Layers: 20},
		},
	}

	coord := NewShardCoordinator("shard-test-key", map[string]string{
		"peer-b": srvB.URL,
		"peer-c": srvC.URL,
	})
	plan, err := coord.BuildPlan(pl, "dense-640b.gguf", "llama-server")
	if err != nil {
		t.Fatalf("BuildPlan failed: %v", err)
	}
	if !strings.Contains(plan.PrimaryCmd, "--rpc") || !strings.Contains(plan.PrimaryCmd, "--tensor-split 40,20,20") {
		t.Fatalf("expected --rpc and --tensor-split in primary cmd, got %q", plan.PrimaryCmd)
	}
	if len(plan.PeerWorkers) != 2 || plan.PeerWorkers[0].Request.Runtime != "rpc-server" {
		t.Fatalf("expected 2 rpc-server peer workers, got %+v", plan.PeerWorkers)
	}

	execPlan, err := coord.Execute(ctx, plan, supA)
	if err != nil || !execPlan.Executed {
		t.Fatalf("Execute failed: err=%v plan=%+v", err, execPlan)
	}
	if supA.Status().RunningCount != 1 || supB.Status().RunningCount != 1 || supC.Status().RunningCount != 1 {
		t.Fatalf("expected all 3 nodes running managed shard processes")
	}

	// Verify automatic rollback if peer-c opts out (auto_launch_engines=false).
	polVeto := policy.DefaultPolicy() // AutoLaunchEngines=false by default!
	supB2 := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: runnerB})
	supC2 := NewSupervisor(SupervisorConfig{AutoLaunch: false, AutoReconfigure: false, BindLoopbackOnly: true, Runner: runnerC})
	srvB2 := peerServer("peer-b", supB2, polAllow)
	defer srvB2.Close()
	srvC2 := peerServer("peer-c", supC2, polVeto)
	defer srvC2.Close()

	coord2 := NewShardCoordinator("shard-test-key", map[string]string{"peer-b": srvB2.URL, "peer-c": srvC2.URL})
	plan2, _ := coord2.BuildPlan(pl, "dense-640b.gguf", "llama-server")
	res2, err := coord2.Execute(ctx, plan2, supA)
	if err == nil || !res2.RolledBack {
		t.Fatalf("expected rollback when peer-c vetoes auto-launch, got err=%v res=%+v", err, res2)
	}
	if supB2.Status().RunningCount != 0 {
		t.Fatalf("expected peer-b worker to be stopped on rollback, still running: %d", supB2.Status().RunningCount)
	}
}

func TestShardCoordinatorTunneledRPCProxyEndToEnd(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Spin up a loopback TCP echo server simulating a loopback-only rpc-server.
	echoLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer echoLn.Close()
	echoPort := echoLn.Addr().(*net.TCPAddr).Port
	go func() {
		for {
			c, aerr := echoLn.Accept()
			if aerr != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				_, _ = io.Copy(conn, conn)
			}(c)
		}
	}()

	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{
		ClusterKey:     "tunnel-test-key",
		AllowedPeerIPs: []string{"127.0.0.1"},
		AllowedPorts:   []int{50053},
		UpstreamResolver: func(port int) (string, bool) {
			if port == 50053 {
				return fmt.Sprintf("127.0.0.1:%d", echoPort), true
			}
			return "", false
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	polAllow := policy.DefaultPolicy()
	auto := polAllow.EffectiveAutomation()
	auto.AutoLaunchEngines = true
	auto.AutoReconfigureShards = true
	polAllow.Automation = &auto
	supB := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: &fakeRunner{}})
	supA := NewSupervisor(SupervisorConfig{AutoLaunch: true, AutoReconfigure: true, BindLoopbackOnly: true, Runner: &fakeRunner{}})

	peerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == RPCProxyPath {
			proxy.ServeHTTP(w, r)
			return
		}
		if r.Header.Get("X-Cluster-Key") != "tunnel-test-key" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req ShardWorkerRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		resp := HandleShardWorker(r.Context(), "peer-b", supB, polAllow, req)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer peerSrv.Close()

	pl := planner.Placement{
		ModelID:     "qwen2.5-72b-instruct",
		Strategy:    "pp",
		PrimaryNode: "node-a",
		Nodes:       []string{"node-a", "peer-b"},
		LayerSplits: []planner.PipelineStage{
			{NodeID: "node-a", StartLayer: 0, EndLayer: 40, Layers: 40},
			{NodeID: "peer-b", StartLayer: 40, EndLayer: 80, Layers: 40},
		},
	}

	coord := NewShardCoordinator("tunnel-test-key", map[string]string{"peer-b": peerSrv.URL})
	defer coord.CloseAllTunnels()
	plan, err := coord.BuildPlan(pl, "model.gguf", "llama-server")
	if err != nil {
		t.Fatalf("BuildPlan failed: %v", err)
	}
	if !plan.PeerWorkers[0].Tunneled || plan.PeerWorkers[0].Request.Host != "127.0.0.1" {
		t.Fatalf("expected peer rpc-server forced to 127.0.0.1 with Tunneled=true, got %+v", plan.PeerWorkers[0])
	}
	execPlan, err := coord.Execute(ctx, plan, supA)
	if err != nil || !execPlan.Executed {
		t.Fatalf("Execute failed: err=%v plan=%+v", err, execPlan)
	}
	tunAddr := execPlan.PeerWorkers[0].TunnelAddr
	if !strings.HasPrefix(tunAddr, "127.0.0.1:") || !strings.Contains(execPlan.PrimaryCmd, "--rpc "+tunAddr) {
		t.Fatalf("expected primary llama-server --rpc wired to local loopback tunnel, cmd=%q addr=%q", execPlan.PrimaryCmd, tunAddr)
	}

	// Dial the local loopback tunnel just like llama-server --rpc does and verify echo round-trip!
	c, err := net.Dial("tcp", tunAddr)
	if err != nil {
		t.Fatalf("dial local RPC tunnel %s: %v", tunAddr, err)
	}
	defer c.Close()
	msg := "hello-tunneled-rpc-shard"
	if _, err := c.Write([]byte(msg)); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, len(msg))
	if _, err := io.ReadFull(c, buf); err != nil {
		t.Fatalf("read from tunneled rpc echo: %v", err)
	}
	if string(buf) != msg {
		t.Fatalf("tunnel payload mismatch: got %q want %q", string(buf), msg)
	}
}
