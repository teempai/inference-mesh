package runtime

import (
	"bufio"
	"context"
	"crypto/subtle"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// RPC proxy protection errors (fail-closed).
var (
	ErrRPCProxyUnauthorized = errors.New("rpc proxy: unauthenticated or non-peer request rejected")
	ErrRPCProxyForbidden    = errors.New("rpc proxy: target or peer allowlist rejected request")
	ErrRPCProxyTunnelClosed = errors.New("rpc proxy: tunnel closed")
)

// RPCProxyConfig configures an authenticated HTTP CONNECT tunnel proxy that
// exposes only loopback-bound llama.cpp rpc-server workers to paired peers.
//
// Security invariants:
//   - The local upstream is always forced to loopback (127.0.0.1/::1).
//   - The caller must present the cluster key (constant-time compare) unless
//     RequireMTLS is set and the listener already verified the client cert.
//   - The remote IP must match the strict paired-peer allowlist (exact IP or
//     CIDR); an empty allowlist denies every connection fail-closed.
//   - Only explicitly allowlisted loopback worker ports may be reached.
type RPCProxyConfig struct {
	ClusterKey     string
	AllowedPeerIPs []string
	AllowedPorts   []int
	RequireMTLS    bool
	// UpstreamResolver optionally maps an allowlisted loopback port to an
	// upstream address. It must still resolve to loopback; non-loopback is
	// rejected fail-closed.
	UpstreamResolver func(port int) (string, bool)
	DialTimeout      time.Duration
}

// RPCProxyMetrics reports tunnel counters for diagnostics/status.
type RPCProxyMetrics struct {
	Accepted   int64 `json:"accepted"`
	Rejected   int64 `json:"rejected"`
	BytesUp    int64 `json:"bytes_up"`
	BytesDown  int64 `json:"bytes_down"`
	Active     int64 `json:"active_tunnels"`
	AuthFailed int64 `json:"auth_failed"`
}

// AuthenticatedRPCProxy is an HTTP CONNECT proxy protecting local
// llama.cpp rpc-server workers behind cluster authentication and a strict
// paired-peer IP allowlist.
type AuthenticatedRPCProxy struct {
	cfg          RPCProxyConfig
	mu           sync.RWMutex
	allowedNets  []*net.IPNet
	allowedPorts map[int]bool
	accepted     atomic.Int64
	rejected     atomic.Int64
	authFailed   atomic.Int64
	bytesUp      atomic.Int64
	bytesDown    atomic.Int64
	active       atomic.Int64
}

// NewAuthenticatedRPCProxy constructs a fail-closed rpc-server tunnel proxy.
func NewAuthenticatedRPCProxy(cfg RPCProxyConfig) (*AuthenticatedRPCProxy, error) {
	if strings.TrimSpace(cfg.ClusterKey) == "" && !cfg.RequireMTLS {
		return nil, fmt.Errorf("%w: cluster key or mTLS is required", ErrRPCProxyUnauthorized)
	}
	if cfg.DialTimeout <= 0 {
		cfg.DialTimeout = 2 * time.Second
	}
	proxy := &AuthenticatedRPCProxy{cfg: cfg, allowedPorts: map[int]bool{}}
	for _, raw := range cfg.AllowedPeerIPs {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		var ipnet *net.IPNet
		if strings.Contains(raw, "/") {
			_, parsed, err := net.ParseCIDR(raw)
			if err != nil {
				return nil, fmt.Errorf("%w: invalid peer CIDR %q", ErrRPCProxyForbidden, raw)
			}
			if ones, bits := parsed.Mask.Size(); ones == 0 && bits > 0 {
				return nil, fmt.Errorf("%w: refusing allow-all CIDR %q", ErrRPCProxyForbidden, raw)
			}
			ipnet = parsed
		} else {
			ip := net.ParseIP(raw)
			if ip == nil {
				return nil, fmt.Errorf("%w: invalid peer IP %q", ErrRPCProxyForbidden, raw)
			}
			if ip.IsUnspecified() || ip.IsMulticast() {
				return nil, fmt.Errorf("%w: peer IP %q is not a valid unicast peer", ErrRPCProxyForbidden, raw)
			}
			bits := 128
			if ip4 := ip.To4(); ip4 != nil {
				ip = ip4
				bits = 32
			}
			ipnet = &net.IPNet{IP: ip, Mask: net.CIDRMask(bits, bits)}
		}
		proxy.allowedNets = append(proxy.allowedNets, ipnet)
	}
	for _, p := range cfg.AllowedPorts {
		if p >= 1024 && p <= 65535 {
			proxy.allowedPorts[p] = true
		}
	}
	return proxy, nil
}

// AllowPeerEndpoint dynamically adds a validated paired peer's IP to the
// rpc-server tunnel allowlist without requiring a daemon restart.
func (p *AuthenticatedRPCProxy) AllowPeerEndpoint(endpoint string) error {
	if p == nil {
		return nil
	}
	u, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil {
		return err
	}
	ip := net.ParseIP(u.Hostname())
	if ip == nil || ip.IsUnspecified() || ip.IsMulticast() || !policy.IsLocalIP(ip) {
		return fmt.Errorf("%w: peer endpoint %q has no valid local IP", ErrRPCProxyForbidden, endpoint)
	}
	bits := 128
	if ip4 := ip.To4(); ip4 != nil {
		ip = ip4
		bits = 32
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, n := range p.allowedNets {
		if n.Contains(ip) {
			return nil
		}
	}
	p.allowedNets = append(p.allowedNets, &net.IPNet{IP: ip, Mask: net.CIDRMask(bits, bits)})
	return nil
}

// Metrics returns a snapshot of proxy counters.
func (p *AuthenticatedRPCProxy) Metrics() RPCProxyMetrics {
	return RPCProxyMetrics{
		Accepted: p.accepted.Load(), Rejected: p.rejected.Load(),
		BytesUp: p.bytesUp.Load(), BytesDown: p.bytesDown.Load(),
		Active: p.active.Load(), AuthFailed: p.authFailed.Load(),
	}
}

// Path is the authenticated HTTP CONNECT endpoint used by peers.
const RPCProxyPath = "/cluster/rpc-proxy"

func (p *AuthenticatedRPCProxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if p == nil {
		http.Error(w, "rpc proxy unavailable", http.StatusServiceUnavailable)
		return
	}
	if r.Header.Get("Origin") != "" {
		p.rejected.Add(1)
		http.Error(w, "cross-origin rpc proxy forbidden", http.StatusForbidden)
		return
	}
	if !p.authorized(r) {
		p.rejected.Add(1)
		p.authFailed.Add(1)
		http.Error(w, "unauthorized rpc proxy request", http.StatusUnauthorized)
		return
	}
	if !p.peerAllowed(r) {
		p.rejected.Add(1)
		http.Error(w, "rpc proxy peer not in paired allowlist", http.StatusForbidden)
		return
	}
	if r.Method != http.MethodConnect {
		p.rejected.Add(1)
		http.Error(w, "rpc proxy requires CONNECT", http.StatusMethodNotAllowed)
		return
	}
	if r.Header.Get("X-Forwarded-For") != "" {
		p.rejected.Add(1)
		http.Error(w, "forwarded headers rejected on rpc proxy", http.StatusForbidden)
		return
	}
	port, err := p.requestedPort(r)
	if err != nil {
		p.rejected.Add(1)
		http.Error(w, err.Error(), http.StatusForbidden)
		return
	}
	if !p.allowedPorts[port] {
		p.rejected.Add(1)
		http.Error(w, "rpc worker port is not allowlisted", http.StatusForbidden)
		return
	}
	upstreamAddr, ok := p.resolveLoopbackUpstream(port)
	if !ok {
		p.rejected.Add(1)
		http.Error(w, "rpc upstream must remain loopback-bound", http.StatusForbidden)
		return
	}
	// Dial the loopback rpc-server before hijacking so failures are reported
	// as a clean HTTP error rather than a fake successful tunnel.
	dialer := &net.Dialer{Timeout: p.cfg.DialTimeout}
	upConn, err := dialer.DialContext(r.Context(), "tcp", upstreamAddr)
	if err != nil {
		p.rejected.Add(1)
		http.Error(w, "rpc upstream unavailable", http.StatusBadGateway)
		return
	}
	hj, ok := w.(http.Hijacker)
	if !ok {
		_ = upConn.Close()
		p.rejected.Add(1)
		http.Error(w, "rpc proxy requires connection hijacking", http.StatusInternalServerError)
		return
	}
	clientConn, clientRW, err := hj.Hijack()
	if err != nil {
		_ = upConn.Close()
		p.rejected.Add(1)
		return
	}
	p.accepted.Add(1)
	p.active.Add(1)
	defer p.active.Add(-1)

	_, _ = clientRW.WriteString("HTTP/1.1 200 Connection Established\r\n\r\n")
	if err := clientRW.Flush(); err != nil {
		_ = clientConn.Close()
		_ = upConn.Close()
		return
	}
	relayRPCConn(clientConn, clientRW.Reader, upConn, &p.bytesUp, &p.bytesDown)
}

func (p *AuthenticatedRPCProxy) authorized(r *http.Request) bool {
	if p.cfg.RequireMTLS {
		if r.TLS == nil || len(r.TLS.VerifiedChains) == 0 {
			return false
		}
	}
	// When a cluster key is configured it is always required, even over mTLS,
	// providing defence in depth and backwards compatibility with plaintext
	// loopback/test mode when TLS is not configured.
	key := strings.TrimSpace(p.cfg.ClusterKey)
	if key == "" {
		return p.cfg.RequireMTLS
	}
	got := r.Header.Get("X-Cluster-Key")
	return subtle.ConstantTimeCompare([]byte(got), []byte(key)) == 1
}

func (p *AuthenticatedRPCProxy) peerAllowed(r *http.Request) bool {
	p.mu.RLock()
	nets := p.allowedNets
	p.mu.RUnlock()
	if len(nets) == 0 {
		return false
	}
	host, _, err := net.SplitHostPort(strings.TrimSpace(r.RemoteAddr))
	if err != nil {
		host = strings.TrimSpace(r.RemoteAddr)
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return false
	}
	for _, n := range nets {
		if n.Contains(ip) {
			return true
		}
	}
	return false
}

func (p *AuthenticatedRPCProxy) requestedPort(r *http.Request) (int, error) {
	raw := strings.TrimSpace(r.URL.Query().Get("port"))
	if raw == "" {
		// Also accept the CONNECT authority form peer:port.
		if _, portStr, err := net.SplitHostPort(r.Host); err == nil {
			raw = portStr
		}
	}
	port, err := strconv.Atoi(raw)
	if err != nil || port < 1024 || port > 65535 {
		return 0, fmt.Errorf("%w: invalid rpc target port", ErrRPCProxyForbidden)
	}
	return port, nil
}

func (p *AuthenticatedRPCProxy) resolveLoopbackUpstream(port int) (string, bool) {
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	if p.cfg.UpstreamResolver != nil {
		resolved, ok := p.cfg.UpstreamResolver(port)
		if !ok {
			return "", false
		}
		addr = strings.TrimSpace(resolved)
	}
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return "", false
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	if ip == nil || !ip.IsLoopback() {
		return "", false
	}
	if _, err := strconv.Atoi(portStr); err != nil {
		return "", false
	}
	return net.JoinHostPort(ip.String(), portStr), true
}

func relayRPCConn(client net.Conn, clientReader io.Reader, upstream net.Conn, bytesUp, bytesDown *atomic.Int64) {
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		n, _ := io.Copy(upstream, clientReader)
		bytesUp.Add(n)
		if cw, ok := upstream.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		}
	}()
	go func() {
		defer wg.Done()
		n, _ := io.Copy(client, upstream)
		bytesDown.Add(n)
		if cw, ok := client.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		}
	}()
	wg.Wait()
	_ = client.Close()
	_ = upstream.Close()
}

// RPCProxyDialer dials a loopback rpc-server worker through a peer daemon's
// authenticated HTTP CONNECT /cluster/rpc-proxy endpoint.
type RPCProxyDialer struct {
	ProxyEndpoint   string // peer base URL, e.g. https://10.0.0.11:4000
	ClusterKey      string
	TLSClientConfig *tls.Config
	Timeout         time.Duration
}

// DialContext opens an authenticated tunnel to the peer's loopback rpc-server
// listening on targetPort and returns the raw tunneled connection.
func (d *RPCProxyDialer) DialContext(ctx context.Context, targetPort int) (net.Conn, error) {
	if d == nil {
		return nil, ErrRPCProxyUnauthorized
	}
	if targetPort < 1024 || targetPort > 65535 {
		return nil, fmt.Errorf("%w: invalid target port %d", ErrRPCProxyForbidden, targetPort)
	}
	endpoint := strings.TrimRight(strings.TrimSpace(d.ProxyEndpoint), "/")
	if err := policy.ValidateEndpoint(endpoint); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrRPCProxyForbidden, err)
	}
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" {
		return nil, fmt.Errorf("%w: invalid proxy endpoint", ErrRPCProxyForbidden)
	}
	if strings.TrimSpace(d.ClusterKey) == "" && !strings.HasPrefix(strings.ToLower(u.Scheme), "https") && d.TLSClientConfig == nil {
		return nil, ErrRPCProxyUnauthorized
	}
	timeout := d.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	dctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	nd := &net.Dialer{Timeout: timeout, KeepAlive: 30 * time.Second}
	conn, err := policy.LocalOnlyDialContext(nd)(dctx, "tcp", u.Host)
	if err != nil {
		return nil, err
	}
	if u.Scheme == "https" {
		cfg := d.TLSClientConfig
		if cfg == nil {
			cfg = &tls.Config{}
		} else {
			cfg = cfg.Clone()
		}
		if cfg.ServerName == "" {
			host, _, _ := net.SplitHostPort(u.Host)
			cfg.ServerName = host
		}
		tconn := tls.Client(conn, cfg)
		if err := tconn.HandshakeContext(dctx); err != nil {
			_ = conn.Close()
			return nil, err
		}
		conn = tconn
	}
	path := RPCProxyPath + "?port=" + strconv.Itoa(targetPort)
	req := "CONNECT " + path + " HTTP/1.1\r\nHost: " + u.Host + "\r\n"
	if d.ClusterKey != "" {
		req += "X-Cluster-Key: " + d.ClusterKey + "\r\n"
	}
	req += "\r\n"
	if _, err := io.WriteString(conn, req); err != nil {
		_ = conn.Close()
		return nil, err
	}
	br := bufio.NewReader(conn)
	resp, err := http.ReadResponse(br, &http.Request{Method: http.MethodConnect})
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		_ = conn.Close()
		if resp.StatusCode == http.StatusUnauthorized {
			return nil, ErrRPCProxyUnauthorized
		}
		return nil, fmt.Errorf("%w: proxy HTTP %d", ErrRPCProxyForbidden, resp.StatusCode)
	}
	return &bufferedConn{Conn: conn, r: br}, nil
}

type bufferedConn struct {
	net.Conn
	r *bufio.Reader
}

func (c *bufferedConn) Read(p []byte) (int, error) { return c.r.Read(p) }

func (c *bufferedConn) CloseWrite() error {
	if cw, ok := c.Conn.(interface{ CloseWrite() error }); ok {
		return cw.CloseWrite()
	}
	return c.Conn.Close()
}

// LocalRPCTunnel is a loopback-only listener that bridges local llama-server
// --rpc connections to a remote peer's authenticated rpc-proxy tunnel.
type LocalRPCTunnel struct {
	ln         net.Listener
	dialer     *RPCProxyDialer
	targetPort int
	ctx        context.Context
	cancel     context.CancelFunc
	wg         sync.WaitGroup
	closeOnce  sync.Once
	mu         sync.Mutex
	conns      map[net.Conn]struct{}
}

// StartLocalRPCTunnel listens on 127.0.0.1:0 and forwards each connection
// through dialer.DialContext to targetPort. The returned address is safe to
// pass to llama-server --rpc, keeping the remote rpc-server loopback-only.
func StartLocalRPCTunnel(ctx context.Context, dialer *RPCProxyDialer, targetPort int) (*LocalRPCTunnel, error) {
	if dialer == nil {
		return nil, ErrRPCProxyUnauthorized
	}
	if targetPort < 1024 || targetPort > 65535 {
		return nil, fmt.Errorf("%w: invalid target port %d", ErrRPCProxyForbidden, targetPort)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	cctx, cancel := context.WithCancel(ctx)
	t := &LocalRPCTunnel{ln: ln, dialer: dialer, targetPort: targetPort, ctx: cctx, cancel: cancel, conns: map[net.Conn]struct{}{}}
	go t.acceptLoop()
	return t, nil
}

func (t *LocalRPCTunnel) acceptLoop() {
	for {
		conn, err := t.ln.Accept()
		if err != nil {
			return
		}
		t.wg.Add(1)
		t.mu.Lock()
		t.conns[conn] = struct{}{}
		t.mu.Unlock()
		go func(c net.Conn) {
			defer t.wg.Done()
			defer func() {
				t.mu.Lock()
				delete(t.conns, c)
				t.mu.Unlock()
				_ = c.Close()
			}()
			remote, err := t.dialer.DialContext(t.ctx, t.targetPort)
			if err != nil {
				return
			}
			t.mu.Lock()
			if t.ctx.Err() != nil {
				t.mu.Unlock()
				_ = remote.Close()
				return
			}
			t.conns[remote] = struct{}{}
			t.mu.Unlock()
			defer func() {
				t.mu.Lock()
				delete(t.conns, remote)
				t.mu.Unlock()
				_ = remote.Close()
			}()
			var up, down atomic.Int64
			relayRPCConn(c, c, remote, &up, &down)
		}(conn)
	}
}

// Addr returns the loopback listen address (host:port).
func (t *LocalRPCTunnel) Addr() string { return t.ln.Addr().String() }

// Close stops the loopback tunnel listener and cancels active dials.
func (t *LocalRPCTunnel) Close() error {
	var err error
	t.closeOnce.Do(func() {
		t.cancel()
		err = t.ln.Close()
		t.mu.Lock()
		for c := range t.conns {
			_ = c.Close()
		}
		t.mu.Unlock()
		t.wg.Wait()
	})
	return err
}
