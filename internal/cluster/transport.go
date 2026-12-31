package cluster

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// RPCMessage is the small peer-to-peer control-plane message exchanged
// between mesh nodes. It carries leader heartbeats, vote requests and
// replicated cluster state snapshots.
type RPCMessage struct {
	Type              string        `json:"type"`
	From              string        `json:"from"`
	Term              uint64        `json:"term"`
	Leader            string        `json:"leader,omitempty"`
	Endpoint          string        `json:"endpoint,omitempty"`
	State             *ClusterState `json:"state,omitempty"`
	Member            *Member       `json:"member,omitempty"`
	VoteGranted       bool          `json:"vote_granted,omitempty"`
	Accepted          bool          `json:"accepted,omitempty"`
	Error             string        `json:"error,omitempty"`
	CandidateEligible bool          `json:"candidate_eligible,omitempty"`
}

// Handler processes one RPC message from a peer node.
type Handler func(ctx context.Context, msg RPCMessage) RPCMessage

// Transport delivers control-plane RPC messages between mesh peers. The
// implementation used in production speaks HTTP to private/local peer
// gateways; tests and embedded nodes can use the in-process Network.
type Transport interface {
	Send(ctx context.Context, from, to string, msg RPCMessage) (RPCMessage, error)
	Register(id string, h Handler) error
}

// loopbackTransport is a nil-safe transport for single-node clusters.
type loopbackTransport struct {
	mu       sync.RWMutex
	handlers map[string]Handler
}

func (t *loopbackTransport) Register(id string, h Handler) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.handlers == nil {
		t.handlers = map[string]Handler{}
	}
	t.handlers[id] = h
	return nil
}

func (t *loopbackTransport) Send(_ context.Context, _, to string, msg RPCMessage) (RPCMessage, error) {
	t.mu.RLock()
	h := t.handlers[to]
	t.mu.RUnlock()
	if h == nil {
		return RPCMessage{}, fmt.Errorf("peer %q unreachable", to)
	}
	return h(context.Background(), msg), nil
}

// Network is a deterministic in-process peer network used for simulated
// clusters and race tests. It can drop or partition nodes to emulate crashes.
type Network struct {
	mu       sync.RWMutex
	handlers map[string]Handler
	blocked  map[string]bool
	delay    time.Duration
}

// NewNetwork creates an in-process peer network.
func NewNetwork() *Network {
	return &Network{handlers: map[string]Handler{}, blocked: map[string]bool{}}
}

// Register attaches a node handler for RPC delivery.
func (n *Network) Register(id string, h Handler) error {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.handlers[id] = h
	delete(n.blocked, id)
	return nil
}

// Remove detaches a node, emulating a crash or network disappearance.
func (n *Network) Remove(id string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	delete(n.handlers, id)
	n.blocked[id] = true
}

// Partition drops traffic to and from the listed nodes without unmounting them.
func (n *Network) Partition(ids ...string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	for _, id := range ids {
		n.blocked[id] = true
	}
}

// Heal restores traffic after a partition.
func (n *Network) Heal() {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.blocked = map[string]bool{}
}

// SetDelay adds latency to every simulated RPC (useful for timing tests).
func (n *Network) SetDelay(d time.Duration) {
	n.mu.Lock()
	n.delay = d
	n.mu.Unlock()
}

// Send delivers msg to the target peer handler if it is reachable.
func (n *Network) Send(ctx context.Context, from, to string, msg RPCMessage) (RPCMessage, error) {
	n.mu.RLock()
	if n.blocked[from] || n.blocked[to] {
		n.mu.RUnlock()
		return RPCMessage{}, fmt.Errorf("peer %q unreachable (partitioned)", to)
	}
	h := n.handlers[to]
	delay := n.delay
	n.mu.RUnlock()
	if h == nil {
		return RPCMessage{}, fmt.Errorf("peer %q unreachable", to)
	}
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return RPCMessage{}, ctx.Err()
		}
	}
	if err := ctx.Err(); err != nil {
		return RPCMessage{}, err
	}
	return h(ctx, msg), nil
}

// HTTPTransport replicates control-plane state between nodes over local-only
// HTTP endpoints (for example http://10.0.0.4:4000).
type HTTPTransport struct {
	Client     *http.Client
	ClusterKey string

	mu         sync.RWMutex
	tlsEnabled bool
	urls       map[string]string
	peers      map[string]string
}

// NewHTTPTransport returns a transport with a bounded local-only HTTP client
// that disables proxies, blocks redirects, and validates resolved IPs at dial time.
func NewHTTPTransport() *HTTPTransport {
	return &HTTPTransport{
		Client: &http.Client{
			Timeout: 2 * time.Second,
			Transport: &http.Transport{
				Proxy:               nil,
				DialContext:         policy.LocalOnlyDialContext(&net.Dialer{Timeout: 2 * time.Second}),
				MaxIdleConnsPerHost: 8,
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		urls:  map[string]string{},
		peers: map[string]string{},
	}
}

func upgradeHTTPToHTTPS(baseURL string) string {
	if len(baseURL) >= 7 && strings.EqualFold(baseURL[:7], "http://") {
		return "https://" + baseURL[7:]
	}
	return baseURL
}

// EnableTLS upgrades the transport to mutual TLS using the supplied client
// config (auto-bootstrapped cluster CA). Leaving it unconfigured preserves
// plaintext loopback-only operation for single-node/test setups.
func (t *HTTPTransport) EnableTLS(cfg *tls.Config) {
	if cfg == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.tlsEnabled = true
	t.Client = NewTLSHTTPClient(2*time.Second, cfg)
	for id, u := range t.urls {
		t.urls[id] = upgradeHTTPToHTTPS(u)
	}
}

// SetPeer registers a peer node's base URL (validated local-only).
func (t *HTTPTransport) SetPeer(id, baseURL string) error {
	if id == "" || baseURL == "" {
		return errors.New("peer id and url are required")
	}
	if err := policy.ValidateEndpoint(baseURL); err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.urls == nil {
		t.urls = map[string]string{}
	}
	clean := strings.TrimRight(baseURL, "/")
	if t.tlsEnabled {
		clean = upgradeHTTPToHTTPS(clean)
	}
	t.urls[id] = clean
	return nil
}

// Register satisfies Transport. HTTP peers are discovered via SetPeer.
func (t *HTTPTransport) Register(id string, _ Handler) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.peers == nil {
		t.peers = map[string]string{}
	}
	t.peers[id] = id
	return nil
}

// Send POSTs an RPC message to the peer's /cluster/rpc endpoint.
func (t *HTTPTransport) Send(ctx context.Context, from, to string, msg RPCMessage) (RPCMessage, error) {
	t.mu.RLock()
	base := t.urls[to]
	tlsOn := t.tlsEnabled
	client := t.Client
	t.mu.RUnlock()
	if base == "" {
		return RPCMessage{}, fmt.Errorf("peer %q has no local endpoint", to)
	}
	if tlsOn {
		base = upgradeHTTPToHTTPS(base)
	}
	body, err := json.Marshal(msg)
	if err != nil {
		return RPCMessage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/cluster/rpc", bytes.NewReader(body))
	if err != nil {
		return RPCMessage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if t.ClusterKey != "" {
		req.Header.Set("X-Cluster-Key", t.ClusterKey)
	}
	if client == nil {
		client = NewHTTPTransport().Client
	}
	resp, err := client.Do(req)
	if err != nil {
		return RPCMessage{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return RPCMessage{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return RPCMessage{}, fmt.Errorf("peer %q rpc status %d: %s", to, resp.StatusCode, strings.TrimSpace(string(data)))
	}
	var out RPCMessage
	if err := json.Unmarshal(data, &out); err != nil {
		return RPCMessage{}, err
	}
	return out, nil
}
