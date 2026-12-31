package cluster

import (
	"context"
	"encoding/binary"
	"net"
	"testing"
	"time"
)

func TestMDNSResponderAnswersUDPQueriesAndWithdraws(t *testing.T) {
	resp := NewMDNSResponder()
	resp.ListenAddr = "127.0.0.1:0"
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := resp.Start(ctx); err != nil {
		t.Fatalf("Start responder failed: %v", err)
	}
	defer resp.Close()

	if err := resp.Advertise(ctx, "mesh.local", "http://192.168.1.42:4000"); err != nil {
		t.Fatalf("Advertise failed: %v", err)
	}

	// Send a real DNS/mDNS A query over UDP to the responder socket.
	q, err := BuildMDNSQuery(0x1234, "mesh.local", dnsTypeA)
	if err != nil {
		t.Fatal(err)
	}
	conn, err := net.DialTimeout("udp4", resp.LocalAddr(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
	if _, err := conn.Write(q); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 1024)
	n, err := conn.Read(buf)
	if err != nil {
		t.Fatalf("expected mDNS UDP response, got err: %v", err)
	}
	if n < 16 {
		t.Fatalf("short mDNS response: %d bytes", n)
	}
	if gotID := binary.BigEndian.Uint16(buf[0:2]); gotID != 0x1234 {
		t.Fatalf("response ID=%#x want 0x1234", gotID)
	}
	if flags := binary.BigEndian.Uint16(buf[2:4]); flags&0x8400 != 0x8400 {
		t.Fatalf("expected QR=1 AA=1 flags, got %#x", flags)
	}
	if anCount := binary.BigEndian.Uint16(buf[6:8]); anCount < 1 {
		t.Fatalf("expected at least 1 answer RR, got %d", anCount)
	}
	// Last 4 bytes of A record RDATA must be 192.168.1.42.
	ipBytes := buf[n-4 : n]
	if ipBytes[0] != 192 || ipBytes[1] != 168 || ipBytes[2] != 1 || ipBytes[3] != 42 {
		t.Fatalf("unexpected A record IP bytes: %v", ipBytes)
	}

	// Malformed compression pointer loop must not panic or hang.
	malformed := []byte{0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xc0, 0x0c, 0, 1, 0, 1}
	if got := resp.HandleQueryPacket(malformed); len(got) != 0 {
		t.Fatalf("malformed query must return nil response")
	}

	// Withdraw stops answering queries.
	_ = resp.Withdraw(ctx, "mesh.local", "http://192.168.1.42:4000")
	if got := resp.HandleQueryPacket(q); len(got) != 0 {
		t.Fatalf("expected no answer after withdraw, got %d bytes", len(got))
	}
}
