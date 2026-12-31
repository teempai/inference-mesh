package cluster

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

const (
	dnsTypeA    uint16 = 1
	dnsTypeTXT  uint16 = 16
	dnsTypeAAAA uint16 = 28
	dnsTypeSRV  uint16 = 33
	dnsTypeANY  uint16 = 255
)

// MDNSQuestion is one parsed DNS/mDNS question entry.
type MDNSQuestion struct {
	Name            string
	Type            uint16
	Class           uint16
	UnicastResponse bool
}

// ParseMDNSQuery safely decodes a standard DNS/mDNS query packet (QR==0)
// without panics or pointer-compression loops on malformed input.
func ParseMDNSQuery(pkt []byte) ([]MDNSQuestion, uint16, bool) {
	if len(pkt) < 12 {
		return nil, 0, false
	}
	id := binary.BigEndian.Uint16(pkt[0:2])
	flags := binary.BigEndian.Uint16(pkt[2:4])
	if flags&0x8000 != 0 {
		return nil, id, false // response, not a query
	}
	qdcount := int(binary.BigEndian.Uint16(pkt[4:6]))
	if qdcount <= 0 || qdcount > 32 {
		return nil, id, false
	}
	off := 12
	out := make([]MDNSQuestion, 0, qdcount)
	for i := 0; i < qdcount; i++ {
		name, nextOff, ok := decodeDNSName(pkt, off)
		if !ok || nextOff+4 > len(pkt) {
			return nil, id, false
		}
		qtype := binary.BigEndian.Uint16(pkt[nextOff : nextOff+2])
		rawClass := binary.BigEndian.Uint16(pkt[nextOff+2 : nextOff+4])
		off = nextOff + 4
		out = append(out, MDNSQuestion{
			Name:            strings.ToLower(strings.TrimSuffix(name, ".")),
			Type:            qtype,
			Class:           rawClass & 0x7fff,
			UnicastResponse: rawClass&0x8000 != 0,
		})
	}
	return out, id, true
}

func decodeDNSName(pkt []byte, start int) (string, int, bool) {
	var labels []string
	off := start
	nextOff := -1
	jumped := false
	for jumps := 0; jumps < 16; jumps++ {
		if off >= len(pkt) {
			return "", 0, false
		}
		l := int(pkt[off])
		if l == 0 {
			if !jumped {
				nextOff = off + 1
			}
			return strings.Join(labels, "."), nextOff, true
		}
		if l&0xc0 == 0xc0 {
			if off+1 >= len(pkt) {
				return "", 0, false
			}
			ptr := int(binary.BigEndian.Uint16(pkt[off:off+2]) & 0x3fff)
			if ptr >= len(pkt) {
				return "", 0, false
			}
			if !jumped {
				nextOff = off + 2
				jumped = true
			}
			off = ptr
			continue
		}
		if l&0xc0 != 0 || l > 63 || off+1+l > len(pkt) {
			return "", 0, false
		}
		labels = append(labels, string(pkt[off+1:off+1+l]))
		off += 1 + l
		if len(labels) > 64 {
			return "", 0, false
		}
	}
	return "", 0, false
}

func encodeDNSName(name string) ([]byte, error) {
	trimmed := strings.Trim(strings.TrimSpace(name), ".")
	if trimmed == "" {
		return nil, errors.New("empty DNS name")
	}
	parts := strings.Split(trimmed, ".")
	var out []byte
	for _, p := range parts {
		if len(p) == 0 || len(p) > 63 {
			return nil, fmt.Errorf("invalid DNS label %q", p)
		}
		out = append(out, byte(len(p)))
		out = append(out, p...)
	}
	out = append(out, 0)
	return out, nil
}

// BuildMDNSQuery encodes a minimal standard DNS/mDNS query packet (used by tests).
func BuildMDNSQuery(id uint16, name string, qtype uint16) ([]byte, error) {
	encoded, err := encodeDNSName(name)
	if err != nil {
		return nil, err
	}
	buf := make([]byte, 12, 12+len(encoded)+4)
	binary.BigEndian.PutUint16(buf[0:2], id)
	binary.BigEndian.PutUint16(buf[4:6], 1)
	buf = append(buf, encoded...)
	buf = binary.BigEndian.AppendUint16(buf, qtype)
	buf = binary.BigEndian.AppendUint16(buf, 1) // IN
	return buf, nil
}

// BuildMDNSResponse constructs an RFC 6762 authoritative mDNS response for
// name -> ip:port covering A/AAAA, SRV, and TXT records.
func BuildMDNSResponse(id uint16, name string, ip net.IP, port uint16, ttl uint32, qtype uint16) ([]byte, error) {
	if ip == nil || !policy.IsLocalIP(ip) {
		return nil, errors.New("mdns response requires a local/private IP")
	}
	encName, err := encodeDNSName(name)
	if err != nil {
		return nil, err
	}
	if port == 0 {
		port = 4000
	}

	var answers []byte
	anCount := uint16(0)

	appendRR := func(owner []byte, rtype uint16, rdata []byte) {
		answers = append(answers, owner...)
		answers = binary.BigEndian.AppendUint16(answers, rtype)
		answers = binary.BigEndian.AppendUint16(answers, 0x8001) // IN + cache-flush
		answers = binary.BigEndian.AppendUint32(answers, ttl)
		answers = binary.BigEndian.AppendUint16(answers, uint16(len(rdata)))
		answers = append(answers, rdata...)
		anCount++
	}

	if v4 := ip.To4(); v4 != nil {
		if qtype == dnsTypeA || qtype == dnsTypeANY || qtype == dnsTypeSRV {
			appendRR(encName, dnsTypeA, v4)
		}
	} else if v16 := ip.To16(); v16 != nil {
		if qtype == dnsTypeAAAA || qtype == dnsTypeANY || qtype == dnsTypeSRV {
			appendRR(encName, dnsTypeAAAA, v16)
		}
	}

	if qtype == dnsTypeSRV || qtype == dnsTypeANY {
		var srv []byte
		srv = binary.BigEndian.AppendUint16(srv, 0) // priority
		srv = binary.BigEndian.AppendUint16(srv, 0) // weight
		srv = binary.BigEndian.AppendUint16(srv, port)
		srv = append(srv, encName...)
		appendRR(encName, dnsTypeSRV, srv)
	}
	if qtype == dnsTypeTXT || qtype == dnsTypeANY {
		txtEntries := []string{"path=/v1", "local_only=true"}
		var txt []byte
		for _, s := range txtEntries {
			txt = append(txt, byte(len(s)))
			txt = append(txt, s...)
		}
		appendRR(encName, dnsTypeTXT, txt)
	}
	if anCount == 0 {
		return nil, nil
	}

	hdr := make([]byte, 12)
	binary.BigEndian.PutUint16(hdr[0:2], id)
	binary.BigEndian.PutUint16(hdr[2:4], 0x8400) // QR=1, AA=1
	binary.BigEndian.PutUint16(hdr[6:8], anCount)
	return append(hdr, answers...), nil
}

// MDNSResponder is a stdlib-only mDNS UDP :5353 responder and Advertiser.
// When the local node holds the cluster leader lease, it answers LAN queries
// for mesh.local (and _inference-mesh._tcp.local) with the leader's local IP.
type MDNSResponder struct {
	// MulticastAddr defaults to 224.0.0.251:5353.
	MulticastAddr string
	// ListenAddr optionally binds a unicast UDP socket instead of multicast (for tests).
	ListenAddr string
	// TTL is the record TTL in seconds (default 120).
	TTL uint32

	mu      sync.RWMutex
	records map[string]string
	conn    net.PacketConn
	cancel  context.CancelFunc
	wg      sync.WaitGroup
}

// NewMDNSResponder creates a real mDNS responder ready to be started.
func NewMDNSResponder() *MDNSResponder {
	return &MDNSResponder{
		MulticastAddr: "224.0.0.251:5353",
		TTL:           120,
		records:       map[string]string{},
	}
}

// Start opens the UDP listener and begins answering mDNS queries until ctx is
// canceled or Close is called. If :5353 cannot be bound (e.g. inside an
// unprivileged container or when Avahi holds the port exclusively), Start
// returns the error so callers can fall back to unsolicited announcements.
func (r *MDNSResponder) Start(ctx context.Context) error {
	r.mu.Lock()
	if r.conn != nil {
		r.mu.Unlock()
		return nil
	}
	if r.TTL == 0 {
		r.TTL = 120
	}
	var pc net.PacketConn
	var err error
	if r.ListenAddr != "" {
		pc, err = net.ListenPacket("udp4", r.ListenAddr)
	} else {
		maddr := r.MulticastAddr
		if maddr == "" {
			maddr = "224.0.0.251:5353"
		}
		udpAddr, rerr := net.ResolveUDPAddr("udp4", maddr)
		if rerr != nil {
			r.mu.Unlock()
			return rerr
		}
		pc, err = net.ListenMulticastUDP("udp4", nil, udpAddr)
	}
	if err != nil {
		r.mu.Unlock()
		return err
	}
	rctx, cancel := context.WithCancel(ctx)
	r.conn = pc
	r.cancel = cancel
	r.wg.Add(1)
	r.mu.Unlock()

	go r.serveLoop(rctx, pc)
	return nil
}

// LocalAddr returns the bound socket address (useful for tests).
func (r *MDNSResponder) LocalAddr() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.conn == nil {
		return ""
	}
	return r.conn.LocalAddr().String()
}

// Close stops the responder socket cleanly.
func (r *MDNSResponder) Close() error {
	r.mu.Lock()
	cancel := r.cancel
	pc := r.conn
	r.cancel = nil
	r.conn = nil
	r.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	var err error
	if pc != nil {
		err = pc.Close()
	}
	r.wg.Wait()
	return err
}

func (r *MDNSResponder) serveLoop(ctx context.Context, pc net.PacketConn) {
	defer r.wg.Done()
	buf := make([]byte, 2048)
	for {
		select {
		case <-ctx.Done():
			return
		default:
		}
		_ = pc.SetReadDeadline(time.Now().Add(250 * time.Millisecond))
		n, src, err := pc.ReadFrom(buf)
		if err != nil {
			if ne, ok := err.(net.Error); ok && ne.Timeout() {
				continue
			}
			return
		}
		resp := r.HandleQueryPacket(buf[:n])
		if len(resp) > 0 && src != nil {
			_, _ = pc.WriteTo(resp, src)
		}
	}
}

// HandleQueryPacket processes one raw DNS/mDNS query packet and returns a wire
// response if any queried name matches an actively advertised local endpoint.
func (r *MDNSResponder) HandleQueryPacket(pkt []byte) []byte {
	questions, id, ok := ParseMDNSQuery(pkt)
	if !ok {
		return nil
	}
	r.mu.RLock()
	ttl := r.TTL
	if ttl == 0 {
		ttl = 120
	}
	records := make(map[string]string, len(r.records))
	for k, v := range r.records {
		records[strings.ToLower(strings.TrimSuffix(k, "."))] = v
	}
	r.mu.RUnlock()

	for _, q := range questions {
		ep, found := records[q.Name]
		if !found && (q.Name == "_inference-mesh._tcp.local" || q.Name == "_openai._tcp.local") {
			for _, v := range records {
				ep = v
				found = true
				break
			}
		}
		if !found || ep == "" {
			continue
		}
		ip, port, perr := extractLocalIPPort(ep)
		if perr != nil {
			continue
		}
		resp, err := BuildMDNSResponse(id, q.Name, ip, port, ttl, q.Type)
		if err == nil && len(resp) > 0 {
			return resp
		}
	}
	return nil
}

func extractLocalIPPort(endpoint string) (net.IP, uint16, error) {
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, 0, err
	}
	host := u.Hostname()
	ip := net.ParseIP(host)
	if ip == nil && strings.EqualFold(host, "localhost") {
		ip = net.ParseIP("127.0.0.1")
	}
	if ip == nil || !policy.IsLocalIP(ip) {
		return nil, 0, fmt.Errorf("endpoint %q has no local IP", endpoint)
	}
	port := uint16(4000)
	if pStr := u.Port(); pStr != "" {
		if p, perr := strconv.Atoi(pStr); perr == nil && p > 0 && p <= 65535 {
			port = uint16(p)
		}
	}
	return ip, port, nil
}

// Advertise records name -> endpoint and emits an unsolicited mDNS packet.
func (r *MDNSResponder) Advertise(_ context.Context, name, endpoint string) error {
	if err := policy.ValidateEndpoint(endpoint); err != nil {
		return err
	}
	r.mu.Lock()
	if r.records == nil {
		r.records = map[string]string{}
	}
	r.records[name] = endpoint
	pc := r.conn
	ttl := r.TTL
	if ttl == 0 {
		ttl = 120
	}
	maddr := r.MulticastAddr
	r.mu.Unlock()

	if pc != nil && maddr != "" && r.ListenAddr == "" {
		if ip, port, err := extractLocalIPPort(endpoint); err == nil {
			if pkt, perr := BuildMDNSResponse(0, name, ip, port, ttl, dnsTypeANY); perr == nil && len(pkt) > 0 {
				if dst, derr := net.ResolveUDPAddr("udp4", maddr); derr == nil {
					_, _ = pc.WriteTo(pkt, dst)
				}
			}
		}
	}
	return nil
}

// Withdraw removes name if it still maps to endpoint and emits a TTL=0 goodbye.
func (r *MDNSResponder) Withdraw(_ context.Context, name, endpoint string) error {
	r.mu.Lock()
	cur, ok := r.records[name]
	removed := false
	if ok && (endpoint == "" || cur == endpoint) {
		delete(r.records, name)
		removed = true
	}
	pc := r.conn
	maddr := r.MulticastAddr
	r.mu.Unlock()

	if removed && pc != nil && maddr != "" && r.ListenAddr == "" && cur != "" {
		if ip, port, err := extractLocalIPPort(cur); err == nil {
			if pkt, perr := BuildMDNSResponse(0, name, ip, port, 0, dnsTypeANY); perr == nil && len(pkt) > 0 {
				if dst, derr := net.ResolveUDPAddr("udp4", maddr); derr == nil {
					_, _ = pc.WriteTo(pkt, dst)
				}
			}
		}
	}
	return nil
}

// Lookup returns the currently advertised endpoint for name.
func (r *MDNSResponder) Lookup(name string) (string, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	v, ok := r.records[name]
	return v, ok
}
