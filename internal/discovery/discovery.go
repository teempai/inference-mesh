// Package discovery implements local-only peer discovery (static/explicit
// peers, Tailscale status parsing, and mDNS response parsing) plus signed
// join-token authentication into zero-trust quarantine.
package discovery

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

// Sentinel errors.
var (
	ErrBadToken      = errors.New("invalid join token")
	ErrTokenExpired  = errors.New("join token expired")
	ErrTokenMismatch = errors.New("join token node mismatch")
	ErrNonLocalPeer  = errors.New("peer address is not local-only")
)

// JoinClaims are the signed payload of a join token.
type JoinClaims struct {
	NodeID    string   `json:"node_id"`
	Address   string   `json:"address,omitempty"`
	IssuedAt  int64    `json:"issued_at"`
	ExpiresAt int64    `json:"expires_at"`
	Nonce     string   `json:"nonce,omitempty"`
	Tags      []string `json:"tags,omitempty"`
}

// SignJoinToken signs claims with HMAC-SHA256. Secrets are provided at runtime
// from environment variables or 0600 files and never embedded in policy files.
func SignJoinToken(secret []byte, claims JoinClaims) (string, error) {
	if len(secret) < 8 {
		return "", errors.New("join secret must be at least 8 bytes")
	}
	if claims.NodeID == "" {
		return "", errors.New("join claims require node_id")
	}
	if claims.IssuedAt == 0 {
		claims.IssuedAt = time.Now().Unix()
	}
	if claims.ExpiresAt == 0 {
		claims.ExpiresAt = claims.IssuedAt + 300
	}
	payload, err := json.Marshal(claims)
	if err != nil {
		return "", err
	}
	sig := sign(secret, payload)
	return base64.RawURLEncoding.EncodeToString(payload) + "." + base64.RawURLEncoding.EncodeToString(sig), nil
}

// VerifyJoinToken validates a token's signature, expiry, and local-only address.
func VerifyJoinToken(secret []byte, token string, now time.Time) (JoinClaims, error) {
	var claims JoinClaims
	if len(secret) < 8 {
		return claims, errors.New("join secret must be at least 8 bytes")
	}
	parts := strings.Split(strings.TrimSpace(token), ".")
	if len(parts) != 2 {
		return claims, fmt.Errorf("%w: malformed token", ErrBadToken)
	}
	payload, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return claims, fmt.Errorf("%w: invalid payload encoding", ErrBadToken)
	}
	gotSig, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return claims, fmt.Errorf("%w: invalid signature encoding", ErrBadToken)
	}
	wantSig := sign(secret, payload)
	if !hmac.Equal(gotSig, wantSig) {
		return claims, fmt.Errorf("%w: signature mismatch", ErrBadToken)
	}
	if err := json.Unmarshal(payload, &claims); err != nil {
		return claims, fmt.Errorf("%w: invalid claims JSON", ErrBadToken)
	}
	if claims.NodeID == "" {
		return claims, fmt.Errorf("%w: missing node_id", ErrBadToken)
	}
	if claims.ExpiresAt <= 0 || now.Unix() > claims.ExpiresAt {
		return claims, ErrTokenExpired
	}
	if claims.Address != "" {
		if err := policy.ValidateAddress(claims.Address); err != nil {
			return claims, fmt.Errorf("%w: %v", ErrNonLocalPeer, err)
		}
	}
	return claims, nil
}

func sign(secret, payload []byte) []byte {
	h := hmac.New(sha256.New, secret)
	h.Write(payload)
	return h.Sum(nil)
}

// Peer is a discovered potential node.
type Peer struct {
	ID       string `json:"id"`
	Address  string `json:"address"`
	Source   string `json:"source"` // mdns, tailscale, explicit
	Online   bool   `json:"online"`
	Hostname string `json:"hostname,omitempty"`
}

// PeerSource supplies discovered peers.
type PeerSource interface {
	Discover() ([]Peer, error)
}

// StaticSource returns a fixed list of explicit peers.
type StaticSource struct{ Peers []Peer }

// Discover implements PeerSource.
func (s StaticSource) Discover() ([]Peer, error) {
	return filterLocal(s.Peers, "explicit")
}

func filterLocal(peers []Peer, defaultSource string) ([]Peer, error) {
	out := make([]Peer, 0, len(peers))
	for _, p := range peers {
		if p.Address == "" {
			continue
		}
		if err := policy.ValidateAddress(p.Address); err != nil {
			continue
		}
		if p.Source == "" {
			p.Source = defaultSource
		}
		out = append(out, p)
	}
	return out, nil
}

// TailscaleSource discovers peers from the local tailscale CLI output if
// provided by a caller-supplied command runner. It never contacts the public
// internet from the mesh itself.
type TailscaleSource struct {
	// StatusJSON returns the raw `tailscale status --json` output.
	StatusJSON func() ([]byte, error)
}

// Discover implements PeerSource.
func (t TailscaleSource) Discover() ([]Peer, error) {
	if t.StatusJSON == nil {
		return nil, nil
	}
	b, err := t.StatusJSON()
	if err != nil {
		return nil, err
	}
	return ParseTailscaleStatus(b)
}

// ParseTailscaleStatus parses tailscale status JSON into local mesh peers.
func ParseTailscaleStatus(b []byte) ([]Peer, error) {
	var raw struct {
		Self struct {
			HostName     string   `json:"HostName"`
			DNSName      string   `json:"DNSName"`
			TailscaleIPs []string `json:"TailscaleIPs"`
		} `json:"Self"`
		Peer map[string]struct {
			HostName     string   `json:"HostName"`
			DNSName      string   `json:"DNSName"`
			TailscaleIPs []string `json:"TailscaleIPs"`
			Online       bool     `json:"Online"`
			Active       bool     `json:"Active"`
		} `json:"Peer"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, fmt.Errorf("parse tailscale status: %w", err)
	}
	peers := make([]Peer, 0, len(raw.Peer))
	for key, p := range raw.Peer {
		ip := ""
		for _, cand := range p.TailscaleIPs {
			if policy.IsLocalHost(cand) {
				ip = cand
				break
			}
		}
		if ip == "" {
			continue
		}
		id := p.HostName
		if id == "" {
			id = key
		}
		peers = append(peers, Peer{
			ID: id, Address: ip, Source: "tailscale", Online: p.Online || p.Active,
			Hostname: strings.TrimSuffix(p.DNSName, "."),
		})
	}
	return peers, nil
}

// ParseMDNSResponse parses a minimal DNS-SD/mDNS PTR/SRV/A text blob of the
// form "name=host,address=ip:port" lines for deterministic unit testing and
// simple local discovery relays.
func ParseMDNSResponse(b []byte) ([]Peer, error) {
	var peers []Peer
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var p Peer
		p.Source = "mdns"
		p.Online = true
		for _, kv := range strings.Split(line, ",") {
			parts := strings.SplitN(strings.TrimSpace(kv), "=", 2)
			if len(parts) != 2 {
				continue
			}
			switch strings.ToLower(parts[0]) {
			case "name", "id":
				p.ID = parts[1]
			case "address", "addr":
				p.Address = parts[1]
			case "host", "hostname":
				p.Hostname = parts[1]
			}
		}
		if p.Address == "" {
			continue
		}
		if err := policy.ValidateAddress(p.Address); err != nil {
			continue
		}
		peers = append(peers, p)
	}
	return peers, nil
}

// Service coordinates discovery and signed join enrollment.
type Service struct {
	mu      sync.Mutex
	manager *node.Manager
	secret  []byte
	now     func() time.Time
	sources []PeerSource
	seen    map[string]Peer
}

// NewService creates a discovery service bound to a node manager.
func NewService(manager *node.Manager, secret []byte) *Service {
	return &Service{
		manager: manager,
		secret:  append([]byte(nil), secret...),
		now:     time.Now,
		seen:    make(map[string]Peer),
	}
}

// SetClock overrides the clock (for tests).
func (s *Service) SetClock(fn func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.now = fn
}

// AddSource adds a peer discovery source.
func (s *Service) AddSource(src PeerSource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sources = append(s.sources, src)
}

// IssueToken creates a signed join token for a node.
func (s *Service) IssueToken(nodeID, address string, ttl time.Duration, tags []string) (string, error) {
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	s.mu.Lock()
	now := s.now()
	s.mu.Unlock()
	return SignJoinToken(s.secret, JoinClaims{
		NodeID: nodeID, Address: address,
		IssuedAt: now.Unix(), ExpiresAt: now.Add(ttl).Unix(), Tags: tags,
	})
}

// Discover polls all configured sources, returning deduplicated local-only
// peers.
func (s *Service) Discover() []Peer {
	s.mu.Lock()
	sources := append([]PeerSource(nil), s.sources...)
	s.mu.Unlock()
	byAddr := make(map[string]Peer)
	for _, src := range sources {
		peers, err := src.Discover()
		if err != nil {
			continue
		}
		for _, p := range peers {
			if err := policy.ValidateAddress(p.Address); err != nil {
				continue
			}
			byAddr[p.Address] = p
		}
	}
	out := make([]Peer, 0, len(byAddr))
	for _, p := range byAddr {
		out = append(out, p)
	}
	return out
}

// SubmitJoin verifies a signed token and enrolls the node in quarantine. It
// never approves the node; explicit admin approval is required.
func (s *Service) SubmitJoin(token string, n node.Node) (*node.Node, error) {
	s.mu.Lock()
	now := s.now()
	s.mu.Unlock()
	claims, err := VerifyJoinToken(s.secret, token, now)
	if err != nil {
		return nil, err
	}
	if n.ID == "" {
		n.ID = claims.NodeID
	}
	if n.ID != claims.NodeID {
		return nil, fmt.Errorf("%w: token is for %s", ErrTokenMismatch, claims.NodeID)
	}
	if claims.Address != "" {
		if n.Address != "" && n.Address != claims.Address {
			return nil, fmt.Errorf("%w: token is bound to address %s", ErrTokenMismatch, claims.Address)
		}
		n.Address = claims.Address
	}
	if n.Address != "" {
		if err := policy.ValidateAddress(n.Address); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrNonLocalPeer, err)
		}
	}
	if n.Hardware.AutoDownload {
		// preserve
	}
	n.State = node.StateQuarantined
	n.Tags = append(n.Tags, "local")
	return s.manager.Enroll(n)
}

// RecordPeer remembers a discovered peer.
func (s *Service) RecordPeer(p Peer) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.seen[p.Address] = p
}

// SeenPeers returns remembered peers.
func (s *Service) SeenPeers() []Peer {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Peer, 0, len(s.seen))
	for _, p := range s.seen {
		out = append(out, p)
	}
	return out
}
