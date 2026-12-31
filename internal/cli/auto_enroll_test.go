package cli

import (
	"context"
	"testing"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

func TestAutoEnrollHostNodeZeroEnginesPreservesLinksPathsAndRevocation(t *testing.T) {
	ctx := context.Background()
	mgr := node.NewManager()
	pol := policy.DefaultPolicy()
	safety := pol.EffectiveSafety()
	safety.AutoApproveLocalSelf = true
	pol.Safety = &safety

	const id = "host-enroll-race-test"
	gotID, err := autoEnrollHostNode(ctx, mgr, pol, true, id)
	if err != nil || gotID != id {
		t.Fatalf("autoEnrollHostNode failed: id=%q err=%v", gotID, err)
	}
	n, ok := mgr.Get(id)
	if !ok {
		t.Fatalf("host node %q not enrolled with zero engines", id)
	}
	if n.State != node.StateApproved {
		t.Fatalf("expected auto-approved local host, got %s", n.State)
	}
	if n.Hardware.CPU == "" || n.Hardware.OS == "" {
		t.Fatalf("expected hardware telemetry to be populated: %+v", n.Hardware)
	}

	links := []node.Link{{PeerID: "peer-x", Kind: "lan", RTTMs: 1.2, ThroughputGbps: 10}}
	if err := mgr.SetLinks(id, links); err != nil {
		t.Fatal(err)
	}
	if err := mgr.SetModelPath(id, "qwen2.5-0.5b-instruct", "/tmp/models/qwen.gguf"); err != nil {
		t.Fatal(err)
	}

	// Refresh must preserve links, artifact paths, and approval.
	if _, err := autoEnrollHostNode(ctx, mgr, pol, true, id); err != nil {
		t.Fatal(err)
	}
	n, _ = mgr.Get(id)
	if len(n.Links) != 1 || n.Links[0].PeerID != "peer-x" {
		t.Fatalf("telemetry refresh clobbered links: %+v", n.Links)
	}
	if p, ok := n.ResolveArtifactPath("qwen2.5-0.5b-instruct"); !ok || p != "/tmp/models/qwen.gguf" {
		t.Fatalf("telemetry refresh clobbered model paths: %q ok=%v", p, ok)
	}

	// Revocation must stick: auto-enrollment never re-approves revoked nodes.
	if _, err := mgr.Revoke(id); err != nil {
		t.Fatal(err)
	}
	if _, err := autoEnrollHostNode(ctx, mgr, pol, true, id); err != nil {
		t.Fatal(err)
	}
	n, _ = mgr.Get(id)
	if n.State != node.StateQuarantined || n.QuarantineReason != "revoked" {
		t.Fatalf("revoked host was silently re-approved: state=%s reason=%s", n.State, n.QuarantineReason)
	}
	// Links and artifact paths survive telemetry refresh even while revoked.
	if len(n.Links) != 1 {
		t.Fatalf("revoked refresh lost links: %+v", n.Links)
	}
	if p, ok := n.ResolveArtifactPath("qwen2.5-0.5b-instruct"); !ok || p != "/tmp/models/qwen.gguf" {
		t.Fatalf("revoked refresh lost model path: %q ok=%v", p, ok)
	}
}
