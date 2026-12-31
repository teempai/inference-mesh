package node

import (
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func testNode(id, addr string) Node {
	return Node{
		ID: id, Name: id, Address: addr, Role: "gpu_node",
		Hardware: Hardware{
			RAMTotalGB: 64, RAMFreeGB: 40, VRAMTotalGB: 24, VRAMFreeGB: 20,
			MemoryBandwidthGBs: 900, DiskFreeGB: 500, DiskBudgetGB: 300, MaxDiskGB: 200,
			AutoDownload: true,
		},
		Runtimes: []string{"mock", "llama-server"},
	}
}

func TestEnrollQuarantinedByDefault(t *testing.T) {
	m := NewManager()
	n, err := m.Enroll(testNode("node-a", "127.0.0.1:9001"))
	if err != nil {
		t.Fatalf("enroll: %v", err)
	}
	if n.State != StateQuarantined {
		t.Fatalf("expected quarantined, got %s", n.State)
	}
	if n.HasTag("approved") {
		t.Fatal("quarantined node must not carry approved tag")
	}
	if len(m.ApprovedOnline()) != 0 {
		t.Fatal("quarantined node must receive zero inference traffic")
	}
}

func TestApproveAddsLocalApprovedAndTags(t *testing.T) {
	m := NewManager()
	if _, err := m.Enroll(testNode("node-a", "10.0.0.2:9001")); err != nil {
		t.Fatal(err)
	}
	n, err := m.Approve("node-a", []string{"low_latency", "gpu"})
	if err != nil {
		t.Fatalf("approve: %v", err)
	}
	if n.State != StateApproved {
		t.Fatalf("expected approved, got %s", n.State)
	}
	for _, tag := range []string{"local", "approved", "low_latency", "gpu"} {
		if !n.HasTag(tag) {
			t.Errorf("missing tag %s in %v", tag, n.Tags)
		}
	}
	if len(m.ApprovedOnline()) != 1 {
		t.Fatal("approved node should be schedulable")
	}
}

func TestRevokeQuarantineAndConformanceFailure(t *testing.T) {
	m := NewManager()
	_, _ = m.Enroll(testNode("node-a", "127.0.0.1:9001"))
	_, _ = m.Approve("node-a", nil)
	n, err := m.ConformanceResult("node-a", false, "invalid tool schema")
	if err != nil {
		t.Fatal(err)
	}
	if n.State != StateQuarantined || n.HasTag("approved") {
		t.Fatalf("conformance failure must quarantine node: %+v", n)
	}
	if n.QuarantineReason == "" {
		t.Fatal("expected quarantine reason")
	}
	_, _ = m.Approve("node-a", []string{"low_latency"})
	n, err = m.Revoke("node-a")
	if err != nil {
		t.Fatal(err)
	}
	if n.State != StateQuarantined || n.HasTag("approved") || n.HasTag("low_latency") {
		t.Fatalf("revoke must remove trust tags: %+v", n.Tags)
	}
}

func TestDrainUndrainLeaveLifecycle(t *testing.T) {
	m := NewManager()
	_, _ = m.Enroll(testNode("node-a", "127.0.0.1:9001"))
	if _, err := m.Drain("node-a", "owner"); err == nil {
		t.Fatal("draining a quarantined node must fail")
	}
	_, _ = m.Approve("node-a", nil)
	n, err := m.Drain("node-a", "owner_busy:game")
	if err != nil || n.State != StateDraining || n.DrainReason != "owner_busy:game" {
		t.Fatalf("drain: %+v %v", n, err)
	}
	if len(m.ApprovedOnline()) != 0 {
		t.Fatal("draining node must not receive new traffic")
	}
	n, err = m.Undrain("node-a")
	if err != nil || n.State != StateApproved {
		t.Fatalf("undrain: %+v %v", n, err)
	}
	n, err = m.Leave("node-a")
	if err != nil || n.State != StateOffline {
		t.Fatalf("leave: %+v %v", n, err)
	}
}

func TestEnrollValidationAndDuplicates(t *testing.T) {
	m := NewManager()
	if _, err := m.Enroll(Node{ID: ""}); err == nil {
		t.Fatal("expected missing ID error")
	}
	if _, err := m.Enroll(testNode("pub", "8.8.8.8:8000")); err == nil {
		t.Fatal("public address must be rejected fail-closed")
	}
	_, _ = m.Enroll(testNode("node-a", "127.0.0.1:9001"))
	if _, err := m.Enroll(testNode("node-a", "127.0.0.1:9002")); err == nil {
		t.Fatal("duplicate enroll should fail")
	}
}

func TestHeartbeatLoadedAndSaveLoadState(t *testing.T) {
	m := NewManager()
	_, _ = m.Enroll(testNode("node-a", "192.168.1.5:9001"))
	_, _ = m.Approve("node-a", []string{"low_latency"})
	hw := testNode("x", "").Hardware
	hw.RAMFreeGB = 12
	n, err := m.Heartbeat("node-a", hw, []string{"mock"})
	if err != nil || n.Hardware.RAMFreeGB != 12 || !n.HasRuntime("mock") {
		t.Fatalf("heartbeat: %+v %v", n, err)
	}
	if err := m.SetLoadedModels("node-a", []string{"qwen2.5-3b-instruct"}); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "state.json")
	if err := m.SaveState(path); err != nil {
		t.Fatalf("save: %v", err)
	}
	m2 := NewManager()
	if err := m2.LoadState(path); err != nil {
		t.Fatalf("load: %v", err)
	}
	got, ok := m2.Get("node-a")
	if !ok || got.State != StateApproved || !got.HasTag("low_latency") || !got.IsModelLoaded("qwen2.5-3b-instruct") {
		t.Fatalf("restored node mismatch: %+v", got)
	}
}

func TestConcurrentManagerAccess(t *testing.T) {
	m := NewManager()
	_, _ = m.Enroll(testNode("node-a", "127.0.0.1:9001"))
	_, _ = m.Approve("node-a", nil)
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				_, _ = m.Heartbeat("node-a", testNode("x", "").Hardware, []string{"mock"})
				_ = m.List()
				_ = m.ApprovedOnline()
				if i%3 == 0 {
					_, _ = m.Drain("node-a", "test")
					_, _ = m.Undrain("node-a")
				}
			}
		}(i)
	}
	wg.Wait()
	m.SetClock(func() time.Time { return time.Unix(100, 0) })
	if _, err := m.Approve("node-a", nil); err != nil {
		t.Fatal(err)
	}
}

func TestNodeHelpers(t *testing.T) {
	n := testNode("node-a", "")
	n.Tags = []string{"local", "approved"}
	if !n.HasTags([]string{"local", "approved"}) || n.HasTags([]string{"local", "low_latency"}) {
		t.Fatal("tag helper mismatch")
	}
	if n.Eligible() {
		t.Fatal("quarantined should not be eligible")
	}
	n.State = StateApproved
	if !n.Eligible() {
		t.Fatal("approved should be eligible")
	}
	n.Role = "laptop"
	if n.UsableMemoryGB() != 20 {
		t.Fatalf("expected discrete VRAM 20, got %v", n.UsableMemoryGB())
	}
	n.Hardware.UnifiedMemory = true
	if n.UsableMemoryGB() != 40 {
		t.Fatalf("expected unified RAM 40, got %v", n.UsableMemoryGB())
	}
}
