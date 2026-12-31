package cluster

import (
	"context"
	"encoding/binary"
	"testing"
	"time"
)

// TestMDNSFailoverLeaderWithdrawAndReadvertise models a same-LAN mesh.local
// leader failure: the leader advertises the endpoint, withdraws (TTL=0 goodbye),
// and a standby responder promotes/re-advertises a new local endpoint that
// answers subsequent queries with the standby IP.
func TestMDNSFailoverLeaderWithdrawAndReadvertise(t *testing.T) {
	leader := NewMDNSResponder()
	leader.ListenAddr = "127.0.0.1:0"
	standby := NewMDNSResponder()
	standby.ListenAddr = "127.0.0.1:0"
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := leader.Start(ctx); err != nil {
		t.Fatalf("leader Start: %v", err)
	}
	defer leader.Close()
	if err := standby.Start(ctx); err != nil {
		t.Fatalf("standby Start: %v", err)
	}
	defer standby.Close()

	const name = "mesh.local"
	leaderEP := "http://192.168.1.10:4000"
	standbyEP := "http://192.168.1.11:4000"
	if err := leader.Advertise(ctx, name, leaderEP); err != nil {
		t.Fatalf("leader advertise: %v", err)
	}
	if err := standby.Advertise(ctx, name, standbyEP); err != nil {
		t.Fatalf("standby advertise: %v", err)
	}

	q, err := BuildMDNSQuery(0x4242, name, dnsTypeA)
	if err != nil {
		t.Fatal(err)
	}
	leaderResp := leader.HandleQueryPacket(q)
	if len(leaderResp) == 0 {
		t.Fatal("leader must answer mesh.local before failover")
	}
	if ip := lastIPv4(leaderResp); ip != "192.168.1.10" {
		t.Fatalf("leader A record = %s, want 192.168.1.10", ip)
	}

	// Leader failure: withdraw emits a TTL=0 goodbye and stops answering.
	if err := leader.Withdraw(ctx, name, leaderEP); err != nil {
		t.Fatalf("leader withdraw: %v", err)
	}
	if got := leader.HandleQueryPacket(q); len(got) != 0 {
		t.Fatalf("withdrawn leader must not answer, got %d bytes", len(got))
	}
	if _, ok := leader.Lookup(name); ok {
		t.Fatal("withdrawn leader still records mesh.local")
	}

	// Standby re-advertises after detecting the leader loss and answers with
	// the new local endpoint.
	if err := standby.Advertise(ctx, name, standbyEP); err != nil {
		t.Fatalf("standby re-advertise: %v", err)
	}
	standbyResp := standby.HandleQueryPacket(q)
	if len(standbyResp) == 0 {
		t.Fatal("standby must answer mesh.local after leader failover")
	}
	if flags := binary.BigEndian.Uint16(standbyResp[2:4]); flags&0x8400 != 0x8400 {
		t.Fatalf("standby response flags = %#x, want QR+AA", flags)
	}
	if ip := lastIPv4(standbyResp); ip != "192.168.1.11" {
		t.Fatalf("standby A record = %s, want 192.168.1.11", ip)
	}
	// The mDNS failover re-advertisement must never publish a public/wildcard IP.
	if err := standby.Advertise(ctx, name, "http://0.0.0.0:4000"); err == nil {
		t.Fatal("mDNS advertise must reject wildcard endpoint")
	}
	if err := standby.Advertise(ctx, name, "http://8.8.8.8:4000"); err == nil {
		t.Fatal("mDNS advertise must reject public endpoint")
	}
	if ep, ok := standby.Lookup(name); !ok || ep != standbyEP {
		t.Fatalf("standby lookup = %q,%v want %q", ep, ok, standbyEP)
	}
	_ = time.Now()
}

func lastIPv4(pkt []byte) string {
	if len(pkt) < 4 {
		return ""
	}
	b := pkt[len(pkt)-4:]
	return netIPv4String(b[0], b[1], b[2], b[3])
}

func netIPv4String(a, b, c, d byte) string {
	return itoa(a) + "." + itoa(b) + "." + itoa(c) + "." + itoa(d)
}

func itoa(v byte) string {
	if v == 0 {
		return "0"
	}
	var buf [3]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = '0' + v%10
		v /= 10
	}
	return string(buf[i:])
}
