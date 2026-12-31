package cli

import (
	"bufio"
	"bytes"
	"context"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/router"
)

func TestMCPRebuildArgsPreservesApplyAndLaunch(t *testing.T) {
	p, cerr := parseFlags([]string{"--apply", "--launch", "--moe"}, commonSpecFor("auto"))
	if cerr != nil {
		t.Fatalf("parseFlags auto failed: %v", cerr)
	}
	args := strings.Join(rebuildArgs("auto", p), " ")
	for _, want := range []string{"--apply", "--launch", "--moe"} {
		if !strings.Contains(args, want) {
			t.Fatalf("rebuildArgs dropped %q: got %q", want, args)
		}
	}
}

func TestPullAndLoadDryRunDoNotMutateState(t *testing.T) {
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")
	mgr := node.NewManager()
	_, _ = mgr.Enroll(node.Node{
		ID: "n1", Address: "127.0.0.1:8081", Role: "gpu_node",
		Runtimes: []string{"llama-server"},
		Hardware: node.Hardware{
			RAMTotalGB: 32, RAMFreeGB: 28, VRAMTotalGB: 24, VRAMFreeGB: 24,
			DiskTotalGB: 200, DiskFreeGB: 100, DiskBudgetGB: 80, MaxDiskGB: 50, AutoDownload: true,
		},
	})
	_, _ = mgr.Approve("n1", []string{"local", "approved"})
	if err := mgr.SaveState(stateFile); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(stateFile)
	if err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	rc := Run(context.Background(), []string{"pull", "qwen2.5-0.5b-instruct", "--runtime", "llama-server", "--dry-run", "--state", stateFile, "--json"}, IO{
		Stdout: &out, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("pull --dry-run failed: rc=%d out=%s", rc, out.String())
	}
	afterPull, _ := os.ReadFile(stateFile)
	if !bytes.Equal(before, afterPull) {
		t.Fatalf("pull --dry-run mutated state.json:\nbefore=%s\nafter=%s", before, afterPull)
	}

	out.Reset()
	rc = Run(context.Background(), []string{"load", "qwen2.5-0.5b-instruct", "--dry-run", "--state", stateFile, "--json"}, IO{
		Stdout: &out, Stderr: &bytes.Buffer{}, Getenv: func(string) string { return "" },
	})
	if rc != ExitOK {
		t.Fatalf("load --dry-run failed: rc=%d out=%s", rc, out.String())
	}
	afterLoad, _ := os.ReadFile(stateFile)
	if !bytes.Equal(before, afterLoad) {
		t.Fatalf("load --dry-run mutated state.json:\nbefore=%s\nafter=%s", before, afterLoad)
	}
}

func TestServiceManifestQuotingSystemdAndWindows(t *testing.T) {
	unit, err := GenerateSystemdUnit(ServiceOptions{
		BinaryPath: "/usr/local/bin/mesh",
		StatePath:  "/home/user/My Models/%h/state.json",
		Listen:     "127.0.0.1:4000",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(unit, "%%h") {
		t.Fatalf("expected systemd unit to escape %% as %%%%: %s", unit)
	}
	if !strings.Contains(unit, `Environment="MESH_STATE=/home/user/My Models/%%h/state.json"`) {
		t.Fatalf("expected quoted systemd Environment line with escaped percent: %s", unit)
	}

	ps, err := GenerateWindowsServiceManifest(ServiceOptions{
		BinaryPath: `C:\Program Files\Inference Mesh\mesh.exe`,
		StatePath:  `C:\Users\Demo User\state.json`,
		Listen:     "127.0.0.1:4000",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ps, `"C:\Program Files\Inference Mesh\mesh.exe"`) {
		t.Fatalf("expected Windows argv quoting in manifest: %s", ps)
	}
}

func TestDaemonRejectsEmptyHostHeaderFailClosed(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mgr := node.NewManager()
	srv, err := startDaemon(ctx, "127.0.0.1:0", filepath.Join(t.TempDir(), "state.json"), "", mgr, policy.DefaultPolicy(), router.DefaultPolicy(), true)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Shutdown(5 * time.Second) }()

	conn, err := net.DialTimeout("tcp", srv.addr, 2*time.Second)
	if err != nil {
		t.Fatalf("dial daemon: %v", err)
	}
	defer func() { _ = conn.Close() }()
	_, _ = conn.Write([]byte("GET /health HTTP/1.0\r\n\r\n"))
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("read HTTP/1.0 response: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 on HTTP/1.0 request without Host header, got %d", resp.StatusCode)
	}
}
