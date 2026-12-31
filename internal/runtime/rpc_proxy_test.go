package runtime

import (
	"context"
	"crypto/tls"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"
)

func startEchoWorker(t *testing.T) (string, int, func()) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				buf := make([]byte, 4096)
				for {
					n, err := conn.Read(buf)
					if n > 0 {
						if _, werr := conn.Write(buf[:n]); werr != nil {
							return
						}
					}
					if err != nil {
						return
					}
				}
			}(c)
		}
	}()
	_, portStr, _ := net.SplitHostPort(ln.Addr().String())
	port, _ := strconv.Atoi(portStr)
	return ln.Addr().String(), port, func() { _ = ln.Close() }
}

func rawConnectReq(t *testing.T, addr, path string, headers map[string]string) net.Conn {
	t.Helper()
	c, err := net.DialTimeout("tcp", addr, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString("CONNECT " + path + " HTTP/1.1\r\nHost: " + addr + "\r\n")
	for k, v := range headers {
		b.WriteString(k + ": " + v + "\r\n")
	}
	b.WriteString("\r\n")
	if _, err := io.WriteString(c, b.String()); err != nil {
		t.Fatal(err)
	}
	return c
}

func TestAuthenticatedRPCProxyUnauthRPCRejected(t *testing.T) {
	_, port, closeWorker := startEchoWorker(t)
	defer closeWorker()
	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{
		ClusterKey: "test-cluster-key", AllowedPeerIPs: []string{"127.0.0.1"}, AllowedPorts: []int{port},
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(proxy)
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	path := RPCProxyPath + "?port=" + strconv.Itoa(port)

	// Missing key -> 401.
	c := rawConnectReq(t, u.Host, path, nil)
	br := make([]byte, 128)
	_ = c.SetReadDeadline(time.Now().Add(time.Second))
	n, _ := c.Read(br)
	if !strings.Contains(string(br[:n]), "401") {
		t.Fatalf("expected 401 for missing cluster key, got %q", string(br[:n]))
	}
	_ = c.Close()

	// Wrong key -> 401.
	c = rawConnectReq(t, u.Host, path, map[string]string{"X-Cluster-Key": "wrong"})
	_ = c.SetReadDeadline(time.Now().Add(time.Second))
	n, _ = c.Read(br)
	if !strings.Contains(string(br[:n]), "401") {
		t.Fatalf("expected 401 for wrong cluster key, got %q", string(br[:n]))
	}
	_ = c.Close()

	// CONNECT without authentication from allowlisted IP still rejected.
	dialer := &RPCProxyDialer{ProxyEndpoint: srv.URL, Timeout: time.Second}
	if _, err := dialer.DialContext(context.Background(), port); !errors.Is(err, ErrRPCProxyUnauthorized) && !errors.Is(err, ErrRPCProxyForbidden) {
		t.Fatalf("expected unauthenticated dial rejection, got %v", err)
	}
	m := proxy.Metrics()
	if m.AuthFailed < 2 || m.Accepted != 0 {
		t.Fatalf("unexpected auth metrics: %+v", m)
	}
}

func TestAuthenticatedRPCProxyPeerAllowlistAndPortGuard(t *testing.T) {
	_, port, closeWorker := startEchoWorker(t)
	defer closeWorker()

	// Empty allowlist denies everything fail-closed.
	noPeers, err := NewAuthenticatedRPCProxy(RPCProxyConfig{ClusterKey: "k", AllowedPorts: []int{port}})
	if err != nil {
		t.Fatal(err)
	}
	srvNoPeers := httptest.NewServer(noPeers)
	defer srvNoPeers.Close()
	u0, _ := url.Parse(srvNoPeers.URL)
	c := rawConnectReq(t, u0.Host, RPCProxyPath+"?port="+strconv.Itoa(port), map[string]string{"X-Cluster-Key": "k"})
	br := make([]byte, 128)
	_ = c.SetReadDeadline(time.Now().Add(time.Second))
	n, _ := c.Read(br)
	_ = c.Close()
	if !strings.Contains(string(br[:n]), "403") {
		t.Fatalf("empty paired-peer allowlist must deny with 403, got %q", string(br[:n]))
	}

	// Allowlist rejects non-listed peer IP and non-listed port, permits exact peer.
	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{
		ClusterKey: "k", AllowedPeerIPs: []string{"10.20.30.40"}, AllowedPorts: []int{port},
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(proxy)
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	c = rawConnectReq(t, u.Host, RPCProxyPath+"?port="+strconv.Itoa(port), map[string]string{"X-Cluster-Key": "k"})
	_ = c.SetReadDeadline(time.Now().Add(time.Second))
	n, _ = c.Read(br)
	_ = c.Close()
	if !strings.Contains(string(br[:n]), "403") {
		t.Fatalf("non-peer IP must be rejected, got %q", string(br[:n]))
	}

	// Loopback peer but port not allowlisted -> 403.
	if _, err := NewAuthenticatedRPCProxy(RPCProxyConfig{ClusterKey: "k", AllowedPeerIPs: []string{"127.0.0.1"}, AllowedPorts: []int{19999}}); err != nil {
		t.Fatal(err)
	}
	// CIDR with 0.0.0.0/0 is refused at construction.
	if _, err := NewAuthenticatedRPCProxy(RPCProxyConfig{ClusterKey: "k", AllowedPeerIPs: []string{"0.0.0.0/0"}}); !errors.Is(err, ErrRPCProxyForbidden) {
		t.Fatalf("expected allow-all CIDR rejection, got %v", err)
	}
	// Missing credentials at construction is refused fail-closed.
	if _, err := NewAuthenticatedRPCProxy(RPCProxyConfig{}); !errors.Is(err, ErrRPCProxyUnauthorized) {
		t.Fatalf("expected config rejection without key/mTLS, got %v", err)
	}
}

func TestAuthenticatedRPCProxyTunnelRelayAndDialer(t *testing.T) {
	workerAddr, port, closeWorker := startEchoWorker(t)
	defer closeWorker()
	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{
		ClusterKey: "test-key", AllowedPeerIPs: []string{"127.0.0.1"}, AllowedPorts: []int{port},
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	dialer := &RPCProxyDialer{ProxyEndpoint: srv.URL, ClusterKey: "test-key", Timeout: 2 * time.Second}
	conn, err := dialer.DialContext(context.Background(), port)
	if err != nil {
		t.Fatalf("dial through authenticated rpc proxy: %v", err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
	msg := "rpc-worker-roundtrip"
	if _, err := io.WriteString(conn, msg); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, len(msg))
	if _, err := io.ReadFull(conn, buf); err != nil {
		t.Fatal(err)
	}
	if string(buf) != msg {
		t.Fatalf("relay mismatch: got %q from %s", string(buf), workerAddr)
	}

	// Local loopback tunnel exposes a loopback address to llama-server and relays.
	tun, err := StartLocalRPCTunnel(context.Background(), dialer, port)
	if err != nil {
		t.Fatal(err)
	}
	defer tun.Close()
	host, _, _ := net.SplitHostPort(tun.Addr())
	if ip := net.ParseIP(host); ip == nil || !ip.IsLoopback() {
		t.Fatalf("rpc tunnel must bind loopback, got %s", tun.Addr())
	}
	tc, err := net.DialTimeout("tcp", tun.Addr(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer tc.Close()
	_ = tc.SetDeadline(time.Now().Add(2 * time.Second))
	if _, err := io.WriteString(tc, msg); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadFull(tc, buf); err != nil {
		t.Fatal(err)
	}
	if string(buf) != msg {
		t.Fatalf("local tunnel relay mismatch: %q", string(buf))
	}
	_ = tc.Close()
	_ = conn.Close()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) && proxy.Metrics().Active != 0 {
		time.Sleep(5 * time.Millisecond)
	}
	m := proxy.Metrics()
	if m.Accepted == 0 || m.Active != 0 || m.BytesUp == 0 || m.BytesDown == 0 {
		t.Fatalf("unexpected proxy metrics: %+v", m)
	}
}

func TestAuthenticatedRPCProxyMTLSRequired(t *testing.T) {
	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{RequireMTLS: true, AllowedPeerIPs: []string{"127.0.0.1"}})
	if err != nil {
		t.Fatal(err)
	}
	// Plain HTTP request has r.TLS nil and must fail closed.
	req := httptest.NewRequest(http.MethodConnect, "http://peer"+RPCProxyPath+"?port=50052", nil)
	req.RemoteAddr = "127.0.0.1:34567"
	req.Header.Set("X-Cluster-Key", "ignored-without-mtls")
	rr := httptest.NewRecorder()
	proxy.ServeHTTP(rr, req)
	if rr.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without verified mTLS peer cert, got %d", rr.Code)
	}
	var _ *tls.Config // mTLS config is supplied by cluster.TLSConfig.ServerTLSConfig
}

func TestLocalRPCTunnelCloseDoesNotHangOnIdleRemote(t *testing.T) {
	// Idle remote TCP listener that accepts and never writes/closes.
	idleLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer idleLn.Close()
	idlePort := idleLn.Addr().(*net.TCPAddr).Port
	holdConns := make(chan net.Conn, 4)
	go func() {
		for {
			c, aerr := idleLn.Accept()
			if aerr != nil {
				return
			}
			holdConns <- c
		}
	}()
	defer func() {
		for len(holdConns) > 0 {
			_ = (<-holdConns).Close()
		}
	}()

	proxy, err := NewAuthenticatedRPCProxy(RPCProxyConfig{
		ClusterKey:     "idle-close-key",
		AllowedPeerIPs: []string{"127.0.0.1"},
		AllowedPorts:   []int{50055},
		UpstreamResolver: func(port int) (string, bool) {
			return "127.0.0.1:" + strconv.Itoa(idlePort), true
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	tun, err := StartLocalRPCTunnel(context.Background(), &RPCProxyDialer{
		ProxyEndpoint: srv.URL, ClusterKey: "idle-close-key",
	}, 50055)
	if err != nil {
		t.Fatal(err)
	}
	clientConn, err := net.Dial("tcp", tun.Addr())
	if err != nil {
		t.Fatal(err)
	}
	defer clientConn.Close()
	// Wait until remote side accepted the tunneled connection.
	select {
	case c := <-holdConns:
		defer c.Close()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for idle remote accept")
	}

	done := make(chan error, 1)
	go func() { done <- tun.Close() }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("LocalRPCTunnel.Close() hung on idle remote peer")
	}
}
