package cluster

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// Advertiser publishes the floating mesh endpoint (for example mesh.local ->
// active leader address) on the local network. Implementations must be safe
// for concurrent use; Withdraw only clears the record when it still points at
// endpoint so a stale leader cannot remove a newer leader's advertisement.
type Advertiser interface {
	Advertise(ctx context.Context, name, endpoint string) error
	Withdraw(ctx context.Context, name, endpoint string) error
	Lookup(name string) (endpoint string, ok bool)
}

// AdvertRecord is one advertisement transition recorded by MemoryAdvertiser.
type AdvertRecord struct {
	At       time.Time `json:"at"`
	Action   string    `json:"action"`
	Name     string    `json:"name"`
	Endpoint string    `json:"endpoint"`
}

// MemoryAdvertiser is an in-process advertiser used by unit/race tests and
// embedded simulations.
type MemoryAdvertiser struct {
	mu      sync.RWMutex
	records map[string]string
	history []AdvertRecord
}

// NewMemoryAdvertiser creates an empty in-memory advertiser.
func NewMemoryAdvertiser() *MemoryAdvertiser {
	return &MemoryAdvertiser{records: map[string]string{}}
}

// Advertise records name -> endpoint.
func (a *MemoryAdvertiser) Advertise(_ context.Context, name, endpoint string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.records[name] = endpoint
	a.history = append(a.history, AdvertRecord{At: time.Now().UTC(), Action: "advertise", Name: name, Endpoint: endpoint})
	return nil
}

// Withdraw clears name only if it still points at endpoint.
func (a *MemoryAdvertiser) Withdraw(_ context.Context, name, endpoint string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if cur, ok := a.records[name]; ok && (endpoint == "" || cur == endpoint) {
		delete(a.records, name)
		a.history = append(a.history, AdvertRecord{At: time.Now().UTC(), Action: "withdraw", Name: name, Endpoint: endpoint})
	}
	return nil
}

// Lookup returns the currently advertised endpoint for name.
func (a *MemoryAdvertiser) Lookup(name string) (string, bool) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	v, ok := a.records[name]
	return v, ok
}

// History returns a copy of advertisement transitions.
func (a *MemoryAdvertiser) History() []AdvertRecord {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return append([]AdvertRecord(nil), a.history...)
}

// MDNSAdvertiser publishes a floating .local hostname over multicast DNS
// (224.0.0.251:5353 / [ff02::fb]:5353) using only the Go standard library.
type MDNSAdvertiser struct {
	// Address is the multicast destination, defaulting to 224.0.0.251:5353.
	Address string
	// TTL is the DNS record lifetime in seconds (default 120).
	TTL uint32
	// Instance is the HTTP service instance label (default inference-mesh).
	Instance string
	// DialContext optionally overrides socket creation (used by tests).
	DialContext func(ctx context.Context, network, address string) (net.Conn, error)

	mu      sync.RWMutex
	records map[string]string
}

// NewMDNSAdvertiser creates a best-effort LAN mDNS advertiser.
func NewMDNSAdvertiser() *MDNSAdvertiser {
	return &MDNSAdvertiser{Address: "224.0.0.251:5353", TTL: 120, Instance: "inference-mesh", records: map[string]string{}}
}

func (a *MDNSAdvertiser) ensureInit() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.Address == "" {
		a.Address = "224.0.0.251:5353"
	}
	if a.TTL == 0 {
		a.TTL = 120
	}
	if a.Instance == "" {
		a.Instance = "inference-mesh"
	}
	if a.records == nil {
		a.records = map[string]string{}
	}
}

// Advertise sends an unsolicited mDNS response for name -> endpoint.
func (a *MDNSAdvertiser) Advertise(ctx context.Context, name, endpoint string) error {
	a.ensureInit()
	_, port, ip, err := endpointHostPort(endpoint)
	if err != nil {
		return err
	}
	if ip == nil {
		ip = firstLocalIPv4()
	}
	if ip == nil {
		return errors.New("no local interface address available for mDNS announcement")
	}
	host := strings.TrimSuffix(strings.TrimSpace(name), ".")
	if host == "" {
		host = "mesh.local"
	}
	a.mu.RLock()
	inst := a.Instance
	ttl := a.TTL
	a.mu.RUnlock()
	packet := encodeMDNSPacket(inst, host, ip, port, ttl)
	if err := a.send(ctx, packet); err != nil {
		return err
	}
	a.mu.Lock()
	a.records[name] = endpoint
	a.mu.Unlock()
	return nil
}

// Withdraw sends a goodbye mDNS packet (TTL=0) when the record still points
// at endpoint.
func (a *MDNSAdvertiser) Withdraw(ctx context.Context, name, endpoint string) error {
	a.ensureInit()
	a.mu.Lock()
	cur, ok := a.records[name]
	inst := a.Instance
	if !ok || (endpoint != "" && cur != endpoint) {
		a.mu.Unlock()
		return nil
	}
	delete(a.records, name)
	a.mu.Unlock()
	_, port, ip, err := endpointHostPort(cur)
	if err == nil && ip == nil {
		ip = firstLocalIPv4()
	}
	if err != nil || ip == nil {
		return nil
	}
	host := strings.TrimSuffix(strings.TrimSpace(name), ".")
	if host == "" {
		host = "mesh.local"
	}
	packet := encodeMDNSPacket(inst, host, ip, port, 0)
	_ = a.send(ctx, packet)
	return nil
}

// Lookup reports the last endpoint advertised through this instance.
func (a *MDNSAdvertiser) Lookup(name string) (string, bool) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	v, ok := a.records[name]
	return v, ok
}

func (a *MDNSAdvertiser) send(ctx context.Context, packet []byte) error {
	a.mu.RLock()
	addr := a.Address
	dial := a.DialContext
	a.mu.RUnlock()
	if dial == nil {
		d := &net.Dialer{Timeout: 750 * time.Millisecond}
		dial = d.DialContext
	}
	network := "udp4"
	if host, _, err := net.SplitHostPort(addr); err == nil {
		if ip := net.ParseIP(host); ip != nil && ip.To4() == nil {
			network = "udp6"
		}
	}
	conn, err := dial(ctx, network, addr)
	if err != nil {
		return fmt.Errorf("mdns dial %s: %w", addr, err)
	}
	defer conn.Close()
	_ = conn.SetWriteDeadline(time.Now().Add(750 * time.Millisecond))
	_, err = conn.Write(packet)
	return err
}

func endpointHostPort(endpoint string) (string, int, net.IP, error) {
	raw := strings.TrimSpace(endpoint)
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", 0, nil, fmt.Errorf("invalid advertise endpoint %q: %w", endpoint, err)
	}
	host := u.Hostname()
	if host == "" {
		return "", 0, nil, fmt.Errorf("advertise endpoint %q has no host", endpoint)
	}
	port := 80
	if p := u.Port(); p != "" {
		n, err := strconv.Atoi(p)
		if err != nil || n <= 0 || n > 65535 {
			return "", 0, nil, fmt.Errorf("advertise endpoint %q has invalid port", endpoint)
		}
		port = n
	}
	return host, port, net.ParseIP(host), nil
}

func firstLocalIPv4() net.IP {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return nil
	}
	var loopback net.IP
	for _, a := range addrs {
		ipNet, ok := a.(*net.IPNet)
		if !ok {
			continue
		}
		ip4 := ipNet.IP.To4()
		if ip4 == nil || ip4.IsLinkLocalUnicast() {
			continue
		}
		if ip4.IsLoopback() {
			if loopback == nil {
				loopback = append(net.IP(nil), ip4...)
			}
			continue
		}
		return append(net.IP(nil), ip4...)
	}
	return loopback
}

// encodeMDNSPacket builds a minimal authoritative mDNS response advertising
// an HTTP service instance and the floating mesh hostname/address.
func encodeMDNSPacket(instance, host string, ip net.IP, port int, ttl uint32) []byte {
	if instance == "" {
		instance = "inference-mesh"
	}
	host = strings.TrimSuffix(host, ".")
	instanceName := instance + "._http._tcp.local"
	var records [][]byte
	// PTR _http._tcp.local -> instance._http._tcp.local
	records = append(records, dnsRecord(dnsName("_http._tcp.local"), 12, 1, ttl, dnsName(instanceName)))
	// SRV instance._http._tcp.local -> host:port
	srv := make([]byte, 6)
	binary.BigEndian.PutUint16(srv[4:6], uint16(port))
	srv = append(srv, dnsName(host)...)
	records = append(records, dnsRecord(dnsName(instanceName), 33, 0x8001, ttl, srv))
	if ip4 := ip.To4(); ip4 != nil {
		records = append(records, dnsRecord(dnsName(host), 1, 0x8001, ttl, append([]byte(nil), ip4...)))
	} else if ip16 := ip.To16(); ip16 != nil {
		records = append(records, dnsRecord(dnsName(host), 28, 0x8001, ttl, append([]byte(nil), ip16...)))
	}
	out := make([]byte, 12)
	binary.BigEndian.PutUint16(out[2:4], 0x8400) // response + authoritative
	binary.BigEndian.PutUint16(out[6:8], uint16(len(records)))
	for _, r := range records {
		out = append(out, r...)
	}
	return out
}

func dnsName(name string) []byte {
	name = strings.TrimSuffix(name, ".")
	var out []byte
	if name != "" {
		for _, label := range strings.Split(name, ".") {
			if len(label) > 63 {
				label = label[:63]
			}
			out = append(out, byte(len(label)))
			out = append(out, label...)
		}
	}
	return append(out, 0)
}

func dnsRecord(name []byte, typ uint16, class uint16, ttl uint32, rdata []byte) []byte {
	rec := make([]byte, 0, len(name)+10+len(rdata))
	rec = append(rec, name...)
	hdr := make([]byte, 10)
	binary.BigEndian.PutUint16(hdr[0:2], typ)
	binary.BigEndian.PutUint16(hdr[2:4], class)
	binary.BigEndian.PutUint32(hdr[4:8], ttl)
	binary.BigEndian.PutUint16(hdr[8:10], uint16(len(rdata)))
	rec = append(rec, hdr...)
	rec = append(rec, rdata...)
	return rec
}

// ServiceEndpoint describes the floating service currently owned by a leader.
type ServiceEndpoint struct {
	Name     string `json:"name"`
	Endpoint string `json:"endpoint"`
	NodeID   string `json:"node_id"`
	Term     uint64 `json:"term"`
}

// ServiceHook is the pluggable VIP/Tailscale/external service hook invoked
// when leadership changes. A hook can move a virtual IP, update a Tailscale
// serve/route, or run any local-only service reconciliation command.
type ServiceHook interface {
	OnLeader(ctx context.Context, service ServiceEndpoint) error
	OnFollower(ctx context.Context, service ServiceEndpoint) error
}

// HookFunc adapts functions to ServiceHook.
type HookFunc struct {
	Leader   func(ctx context.Context, s ServiceEndpoint) error
	Follower func(ctx context.Context, s ServiceEndpoint) error
}

// OnLeader invokes the leader callback when configured.
func (h HookFunc) OnLeader(ctx context.Context, s ServiceEndpoint) error {
	if h.Leader != nil {
		return h.Leader(ctx, s)
	}
	return nil
}

// OnFollower invokes the follower callback when configured.
func (h HookFunc) OnFollower(ctx context.Context, s ServiceEndpoint) error {
	if h.Follower != nil {
		return h.Follower(ctx, s)
	}
	return nil
}

// MultiHook fans leadership events out to multiple hooks.
type MultiHook []ServiceHook

// OnLeader notifies each hook and returns the first error.
func (m MultiHook) OnLeader(ctx context.Context, s ServiceEndpoint) error {
	var first error
	for _, h := range m {
		if h == nil {
			continue
		}
		if err := h.OnLeader(ctx, s); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// OnFollower notifies each hook and returns the first error.
func (m MultiHook) OnFollower(ctx context.Context, s ServiceEndpoint) error {
	var first error
	for _, h := range m {
		if h == nil {
			continue
		}
		if err := h.OnFollower(ctx, s); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// CommandHook executes a local command on leadership transitions. Commands
// are passed as an argument vector (never via a shell) and receive
// MESH_SERVICE_NAME, MESH_SERVICE_ENDPOINT, MESH_SERVICE_NODE_ID and
// MESH_SERVICE_TERM environment variables.
type CommandHook struct {
	LeaderCommand   []string
	FollowerCommand []string
	Timeout         time.Duration
}

// OnLeader runs LeaderCommand if configured.
func (h *CommandHook) OnLeader(ctx context.Context, s ServiceEndpoint) error {
	return h.run(ctx, h.LeaderCommand, s)
}

// OnFollower runs FollowerCommand if configured.
func (h *CommandHook) OnFollower(ctx context.Context, s ServiceEndpoint) error {
	return h.run(ctx, h.FollowerCommand, s)
}

func (h *CommandHook) run(ctx context.Context, argv []string, s ServiceEndpoint) error {
	if len(argv) == 0 {
		return nil
	}
	timeout := h.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	if err := validateServiceEndpoint(s); err != nil {
		return err
	}
	cmd := exec.CommandContext(runCtx, argv[0], argv[1:]...)
	env := []string{
		"MESH_SERVICE_NAME=" + s.Name,
		"MESH_SERVICE_ENDPOINT=" + s.Endpoint,
		"MESH_SERVICE_NODE_ID=" + s.NodeID,
		fmt.Sprintf("MESH_SERVICE_TERM=%d", s.Term),
	}
	for _, k := range []string{"PATH", "HOME", "TMPDIR", "USER", "SYSTEMROOT"} {
		if v := os.Getenv(k); v != "" {
			env = append(env, k+"="+v)
		}
	}
	cmd.Env = env
	return cmd.Run()
}

func validateServiceEndpoint(s ServiceEndpoint) error {
	for _, field := range []struct{ label, val string }{
		{"name", s.Name},
		{"endpoint", s.Endpoint},
		{"node_id", s.NodeID},
	} {
		if strings.HasPrefix(field.val, "-") || strings.ContainsAny(field.val, "\x00\r\n") {
			return fmt.Errorf("unsafe service hook %s value %q", field.label, field.val)
		}
	}
	if s.Endpoint != "" {
		if err := policy.ValidateEndpoint(s.Endpoint); err != nil {
			return fmt.Errorf("service hook non-local endpoint: %w", err)
		}
	}
	return nil
}

// TailscaleHook is a pluggable Tailscale/VIP service hook. It invokes a local
// tailscale CLI (or a compatible wrapper) to expose or withdraw the floating
// endpoint; the actual command surface is configurable so deployments can
// bind a VIP, run `tailscale serve`, or update a route without changing core
// cluster code.
type TailscaleHook struct {
	Binary          string
	ServeArgs       []string
	WithdrawArgs    []string
	Timeout         time.Duration
	LeaderCommand   []string
	FollowerCommand []string
}

// OnLeader exposes the service via tailscale or custom command arguments.
func (h *TailscaleHook) OnLeader(ctx context.Context, s ServiceEndpoint) error {
	bin := h.Binary
	if bin == "" {
		bin = "tailscale"
	}
	args := h.ServeArgs
	if len(args) == 0 && len(h.LeaderCommand) > 0 {
		return (&CommandHook{LeaderCommand: h.LeaderCommand, Timeout: h.Timeout}).OnLeader(ctx, s)
	}
	if len(args) == 0 {
		return nil
	}
	expanded := expandServiceArgs(args, s)
	return (&CommandHook{LeaderCommand: append([]string{bin}, expanded...), Timeout: h.Timeout}).OnLeader(ctx, s)
}

// OnFollower withdraws the service hook.
func (h *TailscaleHook) OnFollower(ctx context.Context, s ServiceEndpoint) error {
	bin := h.Binary
	if bin == "" {
		bin = "tailscale"
	}
	args := h.WithdrawArgs
	if len(args) == 0 && len(h.FollowerCommand) > 0 {
		return (&CommandHook{FollowerCommand: h.FollowerCommand, Timeout: h.Timeout}).OnFollower(ctx, s)
	}
	if len(args) == 0 {
		return nil
	}
	expanded := expandServiceArgs(args, s)
	return (&CommandHook{FollowerCommand: append([]string{bin}, expanded...), Timeout: h.Timeout}).OnFollower(ctx, s)
}

func expandServiceArgs(args []string, s ServiceEndpoint) []string {
	repl := strings.NewReplacer(
		"{endpoint}", s.Endpoint,
		"{name}", s.Name,
		"{node}", s.NodeID,
		"{term}", fmt.Sprintf("%d", s.Term),
	)
	out := make([]string, len(args))
	for i, a := range args {
		out[i] = repl.Replace(a)
	}
	return out
}

// FallbackAdvertiser updates a primary advertiser (for example mDNS) while
// always mirroring records into a fallback (for example an in-memory registry)
// so leadership status remains observable in sandboxed or offline networks.
type FallbackAdvertiser struct {
	Primary  Advertiser
	Fallback Advertiser
}

// NewFallbackAdvertiser builds a robust advertiser with an in-memory mirror.
func NewFallbackAdvertiser(primary Advertiser) *FallbackAdvertiser {
	if primary == nil {
		primary = NewMemoryAdvertiser()
	}
	return &FallbackAdvertiser{Primary: primary, Fallback: NewMemoryAdvertiser()}
}

// Advertise publishes to both advertisers; it succeeds if either accepts.
func (a *FallbackAdvertiser) Advertise(ctx context.Context, name, endpoint string) error {
	var firstErr error
	ok := false
	if a.Primary != nil {
		if err := a.Primary.Advertise(ctx, name, endpoint); err != nil {
			firstErr = err
		} else {
			ok = true
		}
	}
	if a.Fallback != nil {
		if err := a.Fallback.Advertise(ctx, name, endpoint); err != nil {
			if firstErr == nil {
				firstErr = err
			}
		} else {
			ok = true
		}
	}
	if ok {
		return nil
	}
	return firstErr
}

// Withdraw clears both mirrors.
func (a *FallbackAdvertiser) Withdraw(ctx context.Context, name, endpoint string) error {
	if a.Primary != nil {
		_ = a.Primary.Withdraw(ctx, name, endpoint)
	}
	if a.Fallback != nil {
		return a.Fallback.Withdraw(ctx, name, endpoint)
	}
	return nil
}

// Lookup returns the fallback or primary record.
func (a *FallbackAdvertiser) Lookup(name string) (string, bool) {
	if a.Fallback != nil {
		if v, ok := a.Fallback.Lookup(name); ok {
			return v, true
		}
	}
	if a.Primary != nil {
		return a.Primary.Lookup(name)
	}
	return "", false
}
