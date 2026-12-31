package cli

import (
	"context"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestDaemonAuthenticatedRPCProxyRouteFailClosed(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Setenv("MESH_CLUSTER_KEY", "cluster-test-key")
	t.Setenv("MESH_CLUSTER_TLS", "")
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	stateFile := t.TempDir() + "/state.json"
	mgr := node.NewManager()
	srv, err := startDaemon(ctx, addr, stateFile, "", mgr, policy.DefaultPolicy(), router.DefaultPolicy(), false)
	if err != nil {
		cancel()
		t.Fatalf("daemon start failed: %v", err)
	}
	t.Cleanup(func() {
		cancel()
		if serr := srv.Shutdown(15 * time.Second); serr != nil {
			t.Errorf("daemon shutdown: %v", serr)
		}
	})
	if srv.rpcProxy == nil {
		t.Fatal("daemon did not initialize authenticated rpc proxy")
	}
	base := "http://" + srv.addr
	// Route exists and rejects unauthenticated requests fail-closed (401, not 404/405).
	req, _ := http.NewRequest(http.MethodConnect, base+"/cluster/rpc-proxy?port=50052", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("rpc proxy route request failed: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without cluster key, got %d", resp.StatusCode)
	}
	// Authenticated but non-allowlisted port is rejected.
	req, _ = http.NewRequest(http.MethodConnect, base+"/cluster/rpc-proxy?port=9999", nil)
	req.Header.Set("X-Cluster-Key", "cluster-test-key")
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("rpc proxy route request failed: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for non-allowlisted port, got %d", resp.StatusCode)
	}
}
