package discovery

import (
	"testing"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
)

var testSecret = []byte("0123456789abcdef")

func TestSignVerifyJoinToken(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	tok, err := SignJoinToken(testSecret, JoinClaims{
		NodeID: "mac-1", Address: "100.64.1.2:9001", IssuedAt: now.Unix(), ExpiresAt: now.Add(time.Minute).Unix(),
	})
	if err != nil {
		t.Fatalf("sign: %v", err)
	}
	claims, err := VerifyJoinToken(testSecret, tok, now.Add(30*time.Second))
	if err != nil || claims.NodeID != "mac-1" || claims.Address != "100.64.1.2:9001" {
		t.Fatalf("verify: %+v %v", claims, err)
	}
	if _, err := VerifyJoinToken(testSecret, tok, now.Add(2*time.Minute)); err == nil {
		t.Fatal("expired token must fail")
	}
	if _, err := VerifyJoinToken([]byte("other-secret-value"), tok, now); err == nil {
		t.Fatal("wrong secret must fail")
	}
	if _, err := VerifyJoinToken(testSecret, tok+"x", now); err == nil {
		t.Fatal("tampered token must fail")
	}
}

func TestRejectPublicJoinTokenAndAddress(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	tok, err := SignJoinToken(testSecret, JoinClaims{
		NodeID: "bad", Address: "8.8.8.8:8000", IssuedAt: now.Unix(), ExpiresAt: now.Add(time.Minute).Unix(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyJoinToken(testSecret, tok, now); err == nil {
		t.Fatal("public address in join token must be rejected fail-closed")
	}
	good, _ := SignJoinToken(testSecret, JoinClaims{NodeID: "n1", Address: "127.0.0.1:9000", IssuedAt: now.Unix(), ExpiresAt: now.Add(time.Minute).Unix()})
	if _, err := VerifyJoinToken(testSecret, good, now); err != nil {
		t.Fatalf("valid token rejected: %v", err)
	}
}

func TestSubmitJoinEnrollsQuarantined(t *testing.T) {
	m := node.NewManager()
	svc := NewService(m, testSecret)
	now := time.Unix(1_700_000_000, 0)
	svc.SetClock(func() time.Time { return now })
	tok, err := svc.IssueToken("mac-1", "192.168.1.20:9001", time.Minute, []string{"approved"})
	if err != nil {
		t.Fatal(err)
	}
	n, err := svc.SubmitJoin(tok, node.Node{ID: "mac-1", Hardware: node.Hardware{RAMFreeGB: 32}})
	if err != nil {
		t.Fatalf("submit join: %v", err)
	}
	if n.State != node.StateQuarantined || n.HasTag("approved") {
		t.Fatalf("auto-discovered node must be quarantined: %+v", n)
	}
	if len(m.ApprovedOnline()) != 0 {
		t.Fatal("quarantined node must receive zero traffic")
	}
	if _, err := svc.SubmitJoin(tok, node.Node{ID: "wrong-id"}); err == nil {
		t.Fatal("node id mismatch must fail")
	}
}

func TestDiscoverySourcesFilterPublic(t *testing.T) {
	svc := NewService(node.NewManager(), testSecret)
	svc.AddSource(StaticSource{Peers: []Peer{
		{ID: "a", Address: "192.168.1.2:8000"},
		{ID: "b", Address: "10.0.0.2:8000"},
		{ID: "public", Address: "8.8.8.8:8000"},
		{ID: "c", Address: "100.100.1.1:9000"},
	}})
	peers := svc.Discover()
	if len(peers) != 3 {
		t.Fatalf("expected 3 local peers, got %d: %+v", len(peers), peers)
	}
	for _, p := range peers {
		if p.ID == "public" {
			t.Fatal("public peer leaked through discovery")
		}
	}
}

func TestParseTailscaleStatus(t *testing.T) {
	raw := []byte(`{
		"Self": {"HostName": "self", "TailscaleIPs": ["100.64.0.1"]},
		"Peer": {
			"key1": {"HostName": "mac-mini", "DNSName": "mac-mini.tailnet.ts.net.", "TailscaleIPs": ["100.64.0.2", "fd7a:115c::2"], "Online": true},
			"key2": {"HostName": "offline", "TailscaleIPs": ["100.64.0.3"], "Online": false}
		}
	}`)
	peers, err := ParseTailscaleStatus(raw)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(peers) != 2 {
		t.Fatalf("expected 2 peers, got %d", len(peers))
	}
	found := false
	for _, p := range peers {
		if p.ID == "mac-mini" && p.Address == "100.64.0.2" && p.Online && p.Source == "tailscale" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected mac-mini peer, got %+v", peers)
	}
}

func TestParseMDNSAndStatic(t *testing.T) {
	peers, err := ParseMDNSResponse([]byte("name=box1,address=192.168.1.9:9001\nname=evil,address=1.1.1.1:80\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(peers) != 1 || peers[0].ID != "box1" || peers[0].Address != "192.168.1.9:9001" {
		t.Fatalf("unexpected mdns peers: %+v", peers)
	}
	_, err = ParseTailscaleStatus([]byte("not-json"))
	if err == nil {
		t.Fatal("expected parse error")
	}
	short := []byte("x")
	if _, err := SignJoinToken(short, JoinClaims{NodeID: "a"}); err == nil {
		t.Fatal("short secret must be rejected")
	}
}
