package cluster

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestClassifyLinkPhysics(t *testing.T) {
	if k := ClassifyLink(40.0, 0.3); k != "rdma" {
		t.Fatalf("expected rdma, got %s", k)
	}
	if k := ClassifyLink(9.4, 0.8); k != "10gbe" {
		t.Fatalf("expected 10gbe, got %s", k)
	}
	if k := ClassifyLink(0.95, 1.5); k != "1gbe" {
		t.Fatalf("expected 1gbe, got %s", k)
	}
	if k := ClassifyLink(10.0, 45.0); k != "mesh_vpn" {
		t.Fatalf("high-RTT WAN link must classify as mesh_vpn, got %s", k)
	}
	if k := ClassifyLink(0.3, 4.0); k != "wifi" {
		t.Fatalf("expected wifi, got %s", k)
	}
}

func TestProbePeerLinkEndToEndAndLocalOnly(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/cluster/link-probe" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("X-Cluster-Key") != "probe-key" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		HandleLinkProbeHTTP(w, r)
	}))
	defer srv.Close()

	link, err := ProbePeerLink(context.Background(), "peer-b", srv.URL, "probe-key", 256*1024)
	if err != nil {
		t.Fatalf("ProbePeerLink failed: %v", err)
	}
	if link.PeerID != "peer-b" || link.ThroughputGbps <= 0 || link.RTTMs < 0 {
		t.Fatalf("unexpected measured link: %+v", link)
	}
	// Wrong cluster key must fail.
	if _, err := ProbePeerLink(context.Background(), "peer-b", srv.URL, "wrong", 64*1024); err == nil {
		t.Fatal("expected auth failure with wrong cluster key")
	}
	// Public endpoint must fail closed.
	if _, err := ProbePeerLink(context.Background(), "peer-b", "https://example.com", "probe-key", 64*1024); err == nil {
		t.Fatal("expected public endpoint rejected fail-closed")
	}
}

func TestProbePeerLinkWANAdaptiveBurstDownsize(t *testing.T) {
	var seenBurstBytes int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("mode") == "ping" {
			time.Sleep(25 * time.Millisecond) // >15ms -> WAN mesh_vpn
			HandleLinkProbeHTTP(w, r)
			return
		}
		n, _ := io.Copy(io.Discard, r.Body)
		seenBurstBytes = n
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	// Request default 2 MiB burst; high-RTT (>15ms) must automatically cap it to 128 KiB.
	link, err := ProbePeerLink(context.Background(), "wan-peer", srv.URL, "probe-key", DefaultLinkProbeBurstBytes)
	if err != nil {
		t.Fatalf("WAN ProbePeerLink failed: %v", err)
	}
	if link.Kind != "mesh_vpn" || link.RTTMs < 20 {
		t.Fatalf("expected mesh_vpn with RTT>=20ms, got %+v", link)
	}
	if seenBurstBytes != 128*1024 {
		t.Fatalf("expected adaptive WAN burst downsize to 128 KiB, got %d bytes", seenBurstBytes)
	}
}
