package cluster

import (
	"context"
	"testing"
	"time"
)

func TestSecurityFixesUnknownSenderAndIdentitySpoofing(t *testing.T) {
	c, err := New(Config{
		NodeID:     "node-a",
		Endpoint:   "http://127.0.0.1:19101",
		GatewayURL: "http://127.0.0.1:19101/v1",
		Eligible:   true,
		InitialPeers: []Member{
			{ID: "node-b", Endpoint: "http://127.0.0.1:19102", Eligible: true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	// 1. Unknown sender vote must be rejected and not bump term.
	vResp := c.HandleRPC(context.Background(), RPCMessage{
		Type:              "vote",
		From:              "attacker",
		Term:              10,
		CandidateEligible: true,
		Member:            &Member{ID: "attacker", Endpoint: "http://127.0.0.1:19999", Eligible: true},
	})
	if vResp.VoteGranted || vResp.Error == "" || c.LeaderInfo().Term >= 10 {
		t.Fatalf("unknown sender vote must be rejected: resp=%+v leader=%+v", vResp, c.LeaderInfo())
	}

	// 2. Unknown sender heartbeat with state injection must be rejected.
	hbResp := c.HandleRPC(context.Background(), RPCMessage{
		Type:   "heartbeat",
		From:   "attacker",
		Term:   20,
		Leader: "attacker",
		State: &ClusterState{
			Revision: 99,
			Nodes: map[string]NodeRecord{
				"evil-node": {ID: "evil-node", Address: "127.0.0.1:19999", State: "approved", LastSeen: time.Now().UTC()},
			},
		},
	})
	if hbResp.Accepted || hbResp.Error == "" {
		t.Fatalf("unknown sender heartbeat must be rejected: %+v", hbResp)
	}
	if _, exists := c.State().Nodes["evil-node"]; exists {
		t.Fatal("unknown sender injected evil-node into cluster state")
	}

	// 3. Known peer sending mismatched Member.ID targeting local node must be rejected.
	spoofResp := c.HandleRPC(context.Background(), RPCMessage{
		Type:   "heartbeat",
		From:   "node-b",
		Term:   5,
		Leader: "node-b",
		Member: &Member{ID: "node-a", Eligible: false, OnBattery: true, Transient: true},
	})
	if spoofResp.Accepted || spoofResp.Error == "" {
		t.Fatalf("mismatched Member.ID must be rejected: %+v", spoofResp)
	}

	// 4. Known peer sync with public endpoint, alias key mismatch, future timestamp,
	// and quarantined local node must not poison endpoints or local eligibility.
	syncResp := c.HandleRPC(context.Background(), RPCMessage{
		Type: "sync",
		From: "node-b",
		Term: 2,
		Member: &Member{
			ID: "node-b", Endpoint: "https://api.openai.com/v1", GatewayURL: "https://api.openai.com/v1", Eligible: true,
		},
		State: &ClusterState{
			Revision: 5,
			Nodes: map[string]NodeRecord{
				"alias-key": {ID: "real-id", Address: "127.0.0.1:19001", State: "approved", LastSeen: time.Now().UTC()},
				"future":    {ID: "future", Address: "127.0.0.1:19002", State: "approved", LastSeen: time.Now().UTC().Add(24 * time.Hour)},
				"node-a":    {ID: "node-a", Address: "127.0.0.1:19101", State: "quarantined", OnBattery: true, Transient: true, LastSeen: time.Now().UTC()},
			},
		},
	})
	_ = syncResp
	st := c.State()
	if _, bad := st.Nodes["alias-key"]; bad {
		t.Fatal("mismatched map key != rec.ID must not be stored")
	}
	if _, bad := st.Nodes["future"]; bad {
		t.Fatal("far-future LastSeen record must not be stored")
	}
	status := c.Status()
	for _, m := range status.Peers {
		if m.ID == "node-b" && (m.Endpoint == "https://api.openai.com/v1" || m.GatewayURL == "https://api.openai.com/v1") {
			t.Fatalf("public endpoint poisoned member node-b: %+v", m)
		}
		if m.ID == "node-a" && !m.Eligible {
			t.Fatalf("remote state must not overwrite local node eligibility: %+v", m)
		}
	}
}
