// Package cluster implements the zero-SPOF peer-to-peer control plane for
// inference-mesh: replicated cluster state (approved node keys/tags, policy,
// live hardware and loaded models, placements), automatic leader-lease
// election among always-on eligible nodes (excluding battery/transient
// laptops), single-writer placement authority, and floating mesh.local
// advertisement with a pluggable VIP/Tailscale service hook.
package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

const (
	// DefaultMeshName is the floating mDNS hostname advertised by the leader.
	DefaultMeshName = "mesh.local"
	// DefaultLeaseTTL is the leader lease duration (failover target <= 5s).
	DefaultLeaseTTL = 3 * time.Second
	// DefaultHeartbeatInterval is how often the leader renews its lease.
	DefaultHeartbeatInterval = 500 * time.Millisecond
	// DefaultElectionTick is the election/lease check interval.
	DefaultElectionTick = 100 * time.Millisecond
	// DefaultElectionTimeout is the initial delay before an isolated node campaigns.
	DefaultElectionTimeout = 600 * time.Millisecond
	// DefaultElectionJitter spreads simultaneous campaigns with per-term randomness.
	DefaultElectionJitter = 400 * time.Millisecond
	// DefaultRPCTimeout bounds one peer round-trip (accommodates LAN and WAN/Tailscale RTT).
	DefaultRPCTimeout = 1500 * time.Millisecond
)

// Sentinel errors.
var (
	ErrNotLeader   = errors.New("cluster: local node is not the active leader")
	ErrNotEligible = errors.New("cluster: node is not eligible for leadership")
	ErrInvalid     = errors.New("cluster: invalid argument")
	ErrNotStarted  = errors.New("cluster: not started")
)

// Member is one node's control-plane membership and leadership eligibility.
type Member struct {
	ID         string    `json:"id"`
	Endpoint   string    `json:"endpoint,omitempty"` // advertised leader endpoint, e.g. http://10.0.0.5:4000
	GatewayURL string    `json:"gateway_url,omitempty"`
	Eligible   bool      `json:"eligible"`
	OnBattery  bool      `json:"on_battery,omitempty"`
	LidClosed  bool      `json:"lid_closed,omitempty"`
	Transient  bool      `json:"transient,omitempty"`
	Tags       []string  `json:"tags,omitempty"`
	LastSeen   time.Time `json:"last_seen,omitempty"`
}

// Clone returns a deep copy.
func (m Member) Clone() Member {
	c := m
	c.Tags = append([]string(nil), m.Tags...)
	return c
}

// LeaderEligible reports whether the member may participate in the
// always-on leader lease. Battery-powered, lid-closed, or transient/laptop
// nodes are explicitly excluded from leadership.
func (m Member) LeaderEligible() bool {
	if !m.Eligible || m.OnBattery || m.LidClosed || m.Transient {
		return false
	}
	for _, t := range m.Tags {
		switch t {
		case "transient", "battery", "laptop", "sleepy":
			return false
		}
	}
	return true
}

// NodeRecord is the replicated per-node state (approved identity key, tags,
// live hardware telemetry, drain state, downloaded/loaded models).
type NodeRecord struct {
	ID               string        `json:"id"`
	Address          string        `json:"address,omitempty"`
	PublicKey        string        `json:"public_key,omitempty"`
	State            string        `json:"state"`
	Role             string        `json:"role,omitempty"`
	Tags             []string      `json:"tags,omitempty"`
	Hardware         node.Hardware `json:"hardware"`
	Runtimes         []string      `json:"runtimes,omitempty"`
	DownloadedModels []string      `json:"downloaded_models,omitempty"`
	LoadedModels     []string      `json:"loaded_models,omitempty"`
	DrainReason      string        `json:"drain_reason,omitempty"`
	QuarantineReason string        `json:"quarantine_reason,omitempty"`
	OnBattery        bool          `json:"on_battery,omitempty"`
	Transient        bool          `json:"transient,omitempty"`
	LastSeen         time.Time     `json:"last_seen"`
}

// Clone returns a deep copy of the node record.
func (n NodeRecord) Clone() NodeRecord {
	c := n
	c.Tags = append([]string(nil), n.Tags...)
	c.Runtimes = append([]string(nil), n.Runtimes...)
	c.DownloadedModels = append([]string(nil), n.DownloadedModels...)
	c.LoadedModels = append([]string(nil), n.LoadedModels...)
	return c
}

// LeaderEligible reports whether this node is approved and always-on.
func (n NodeRecord) LeaderEligible() bool {
	if n.State != string(node.StateApproved) {
		return false
	}
	if n.OnBattery || n.Transient || n.Hardware.OnBattery || n.Hardware.LidClosed {
		return false
	}
	for _, t := range n.Tags {
		switch t {
		case "transient", "battery", "laptop", "sleepy":
			return false
		}
	}
	return true
}

// IsTransient reports whether a node should be treated as a battery/transient
// laptop for leader election and fragile placement purposes.
func IsTransient(n node.Node) bool {
	if n.Hardware.OnBattery || n.Hardware.LidClosed {
		return true
	}
	if n.Hardware.BatteryPct > 0 && !hasTag(n.Tags, "always_on") {
		return true
	}
	for _, t := range n.Tags {
		switch t {
		case "transient", "battery", "laptop", "sleepy":
			return true
		}
	}
	switch n.Role {
	case "transient", "laptop":
		return true
	}
	return false
}

func hasTag(tags []string, want string) bool {
	for _, t := range tags {
		if t == want {
			return true
		}
	}
	return false
}

// NodeRecordFromNode projects a node.Node into replicated cluster state.
func NodeRecordFromNode(n node.Node, publicKey string) NodeRecord {
	transient := IsTransient(n)
	return NodeRecord{
		ID: n.ID, Address: n.Address, PublicKey: publicKey, State: string(n.State),
		Role: n.Role, Tags: append([]string(nil), n.Tags...), Hardware: n.Hardware,
		Runtimes:         append([]string(nil), n.Runtimes...),
		DownloadedModels: append([]string(nil), n.DownloadedModels...),
		LoadedModels:     append([]string(nil), n.LoadedModels...),
		DrainReason:      n.DrainReason, QuarantineReason: n.QuarantineReason,
		OnBattery: n.Hardware.OnBattery, Transient: transient, LastSeen: n.LastSeen,
	}
}

// MemberFromNode derives election membership from a node.
func MemberFromNode(n node.Node, endpoint string) Member {
	return Member{
		ID: n.ID, Endpoint: endpoint, Eligible: n.State == node.StateApproved,
		OnBattery: n.Hardware.OnBattery, LidClosed: n.Hardware.LidClosed,
		Transient: IsTransient(n), Tags: append([]string(nil), n.Tags...), LastSeen: n.LastSeen,
	}
}

// Placement is a single-writer placement decision replicated by the leader.
type Placement struct {
	ModelID   string    `json:"model_id"`
	Strategy  string    `json:"strategy"`
	Nodes     []string  `json:"nodes"`
	Primary   string    `json:"primary_node,omitempty"`
	UpdatedAt time.Time `json:"updated_at"`
}

// ClusterState is the replicated control-plane state stored on every node.
type ClusterState struct {
	Revision      uint64                `json:"revision"`
	Nodes         map[string]NodeRecord `json:"nodes"`
	Policy        json.RawMessage       `json:"policy,omitempty"`
	PolicyVersion int                   `json:"policy_version,omitempty"`
	Placements    []Placement           `json:"placements,omitempty"`
	Leader        string                `json:"leader,omitempty"`
	Term          uint64                `json:"term,omitempty"`
	UpdatedAt     time.Time             `json:"updated_at"`
}

// Clone returns a deep copy of cluster state.
func (s ClusterState) Clone() ClusterState {
	out := s
	out.Policy = append(json.RawMessage(nil), s.Policy...)
	out.Placements = make([]Placement, len(s.Placements))
	for i, p := range s.Placements {
		p.Nodes = append([]string(nil), p.Nodes...)
		out.Placements[i] = p
	}
	if s.Nodes != nil {
		out.Nodes = make(map[string]NodeRecord, len(s.Nodes))
		for k, v := range s.Nodes {
			out.Nodes[k] = v.Clone()
		}
	} else {
		out.Nodes = map[string]NodeRecord{}
	}
	return out
}

// LeaderInfo is the current leader lease view from one node.
type LeaderInfo struct {
	MeshName      string    `json:"mesh_name"`
	LeaderID      string    `json:"leader_id,omitempty"`
	Endpoint      string    `json:"endpoint,omitempty"`
	LocalNodeID   string    `json:"local_node_id"`
	IsLeader      bool      `json:"is_leader"`
	Healthy       bool      `json:"healthy"`
	Term          uint64    `json:"term"`
	LeaseUntil    time.Time `json:"lease_until,omitempty"`
	LastHeartbeat time.Time `json:"last_heartbeat,omitempty"`
}

// Status is a diagnostics snapshot used by /v1/introspect, /ui and CLI status.
type Status struct {
	NodeID         string     `json:"node_id"`
	MeshName       string     `json:"mesh_name"`
	Leader         LeaderInfo `json:"leader"`
	StateRevision  uint64     `json:"state_revision"`
	StateUpdatedAt time.Time  `json:"state_updated_at"`
	NodeCount      int        `json:"node_count"`
	Peers          []Member   `json:"peers"`
	LeaderEligible []string   `json:"leader_eligible_nodes"`
	Advertised     bool       `json:"advertised"`
	AdvertEndpoint string     `json:"advertised_endpoint,omitempty"`
}

// Config configures a Cluster node.
type Config struct {
	NodeID            string
	MeshName          string
	Endpoint          string // endpoint advertised as mesh.local on leadership
	GatewayURL        string
	Eligible          bool
	OnBattery         bool
	LidClosed         bool
	Transient         bool
	Tags              []string
	InitialPeers      []Member
	Transport         Transport
	Advertiser        Advertiser
	ServiceHook       ServiceHook
	LeaseTTL          time.Duration
	HeartbeatInterval time.Duration
	ElectionTick      time.Duration
	ElectionTimeout   time.Duration
	ElectionJitter    time.Duration
	RPCTimeout        time.Duration
	Now               func() time.Time
	// PlacementAuthority optionally overrides the built-in leader placement
	// reconciler.
	PlacementAuthority func(*ClusterState) []Placement
}

func (c *Config) normalize() {
	if c.MeshName == "" {
		c.MeshName = DefaultMeshName
	}
	if c.LeaseTTL <= 0 {
		c.LeaseTTL = DefaultLeaseTTL
	}
	if c.HeartbeatInterval <= 0 {
		c.HeartbeatInterval = DefaultHeartbeatInterval
	}
	if c.HeartbeatInterval > c.LeaseTTL/2 {
		c.HeartbeatInterval = c.LeaseTTL / 2
	}
	if c.ElectionTick <= 0 {
		c.ElectionTick = DefaultElectionTick
	}
	if c.ElectionTick > c.HeartbeatInterval {
		c.ElectionTick = c.HeartbeatInterval
	}
	if c.ElectionTimeout <= 0 {
		c.ElectionTimeout = DefaultElectionTimeout
	}
	if c.ElectionTimeout > c.LeaseTTL {
		c.ElectionTimeout = c.LeaseTTL
	}
	if c.ElectionJitter <= 0 {
		c.ElectionJitter = DefaultElectionJitter
	}
	if c.RPCTimeout <= 0 {
		c.RPCTimeout = DefaultRPCTimeout
	}
	if c.Now == nil {
		c.Now = time.Now
	}
}

// Cluster is a peer-replicated control-plane participant.
type Cluster struct {
	cfg        Config
	transport  Transport
	advertiser Advertiser
	hook       ServiceHook
	now        func() time.Time

	mu                 sync.RWMutex
	state              ClusterState
	members            map[string]Member
	term               uint64
	votedFor           string
	leader             string
	leaderEndpoint     string
	leaseUntil         time.Time
	lastHeartbeat      time.Time
	lastAttempt        time.Time
	nextHeartbeat      time.Time
	role               string // leader, follower, candidate
	advertised         bool
	advertisedEndpoint string
	started            bool
	startTime          time.Time
	placedOnce         bool
	failedCampaigns    int
	leaseJitter        time.Duration
	rng                *rand.Rand

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// New creates a cluster participant (call Start to run the lease loop).
func New(cfg Config) (*Cluster, error) {
	if cfg.NodeID == "" {
		return nil, fmt.Errorf("%w: node id is required", ErrInvalid)
	}
	cfg.normalize()
	h := fnv.New64a()
	_, _ = h.Write([]byte(cfg.NodeID))
	seed := time.Now().UnixNano() ^ int64(h.Sum64())
	c := &Cluster{
		cfg:        cfg,
		transport:  cfg.Transport,
		advertiser: cfg.Advertiser,
		hook:       cfg.ServiceHook,
		now:        cfg.Now,
		rng:        rand.New(rand.NewSource(seed)),
		members:    map[string]Member{},
		state:      ClusterState{Nodes: map[string]NodeRecord{}, UpdatedAt: cfg.Now().UTC()},
		role:       "follower",
	}
	if c.transport == nil {
		c.transport = &loopbackTransport{}
	}
	if c.advertiser == nil {
		c.advertiser = NewMemoryAdvertiser()
	}
	local := Member{
		ID: cfg.NodeID, Endpoint: cfg.Endpoint, GatewayURL: cfg.GatewayURL,
		Eligible: cfg.Eligible, OnBattery: cfg.OnBattery, LidClosed: cfg.LidClosed,
		Transient: cfg.Transient, Tags: append([]string(nil), cfg.Tags...), LastSeen: cfg.Now().UTC(),
	}
	c.members[local.ID] = local
	for _, m := range cfg.InitialPeers {
		if m.ID == "" || m.ID == cfg.NodeID {
			continue
		}
		c.members[m.ID] = m.Clone()
	}
	return c, nil
}

// Start registers the RPC handler and starts lease maintenance.
func (c *Cluster) Start(ctx context.Context) error {
	c.mu.Lock()
	if c.started {
		c.mu.Unlock()
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	c.ctx, c.cancel = context.WithCancel(ctx)
	c.started = true
	now := c.now()
	c.startTime = now
	c.lastHeartbeat = now
	// Wait ElectionTimeout before the first campaign so an existing leader's
	// heartbeat can establish its lease.
	c.leaseUntil = now.Add(c.cfg.ElectionTimeout)
	c.lastAttempt = now.Add(c.cfg.ElectionTimeout)
	c.mu.Unlock()

	if err := c.transport.Register(c.cfg.NodeID, func(_ context.Context, msg RPCMessage) RPCMessage {
		return c.handleRPC(msg)
	}); err != nil {
		c.mu.Lock()
		c.started = false
		c.mu.Unlock()
		return err
	}
	c.wg.Add(1)
	go c.loop()
	return nil
}

// Close gracefully stops the node and withdraws any active advertisement.
func (c *Cluster) Close() error { return c.stop(true) }

// stop halts background loops. A non-graceful stop simulates a crash and
// intentionally leaves the last advertisement untouched so a new leader must
// overwrite it.
func (c *Cluster) stop(graceful bool) error {
	c.mu.Lock()
	if !c.started {
		c.mu.Unlock()
		return nil
	}
	c.started = false
	cancel := c.cancel
	wasLeader := c.role == "leader" || c.leader == c.cfg.NodeID
	wasAdvertised := c.advertised
	endpoint := c.advertisedEndpoint
	if endpoint == "" {
		endpoint = c.cfg.Endpoint
	}
	term := c.term
	nodeID := c.cfg.NodeID
	c.role = "follower"
	c.advertised = false
	c.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	c.wg.Wait()
	if graceful {
		if wasAdvertised || wasLeader {
			if endpoint != "" {
				_ = c.advertiser.Withdraw(context.Background(), c.cfg.MeshName, endpoint)
			}
			if c.hook != nil {
				_ = c.hook.OnFollower(context.Background(), ServiceEndpoint{Name: c.cfg.MeshName, Endpoint: endpoint, NodeID: nodeID, Term: term})
			}
		}
	}
	return nil
}

func (c *Cluster) loop() {
	defer c.wg.Done()
	tick := c.cfg.ElectionTick
	if tick <= 0 {
		tick = time.Millisecond
	}
	ticker := time.NewTicker(tick)
	defer ticker.Stop()
	for {
		select {
		case <-c.ctx.Done():
			return
		case <-ticker.C:
			c.tick()
		}
	}
}

func (c *Cluster) tick() {
	now := c.now()
	c.mu.Lock()
	if !c.started {
		c.mu.Unlock()
		return
	}
	if c.role == "leader" && c.leader == c.cfg.NodeID {
		if now.Before(c.nextHeartbeat) {
			c.mu.Unlock()
			return
		}
		c.nextHeartbeat = now.Add(c.cfg.HeartbeatInterval)
		c.leaseUntil = now.Add(c.cfg.LeaseTTL)
		c.lastHeartbeat = now
		msg := c.heartbeatMessageLocked()
		c.mu.Unlock()
		c.broadcastHeartbeat(msg)
		return
	}
	local := c.members[c.cfg.NodeID]
	if !local.LeaderEligible() {
		c.mu.Unlock()
		return
	}
	// Deterministic per-node jitter breaks simultaneous WAN campaigns without
	// depending on wall-clock/random scheduling under heavy race load.
	jitter := c.jitterOffsetLocked()
	if jitter == 0 && c.leaseJitter > 0 {
		jitter = c.leaseJitter
	}
	eligible := c.leader == "" || now.After(c.leaseUntil)
	if !eligible || now.Before(c.leaseUntil.Add(jitter)) || now.Before(c.lastAttempt) {
		c.mu.Unlock()
		return
	}
	c.leaseJitter = 0
	c.mu.Unlock()
	c.campaign()
}

func (c *Cluster) randomJitterLocked(mult int) time.Duration {
	max := c.cfg.ElectionJitter
	if max <= 0 {
		return 0
	}
	if mult > 1 {
		max *= time.Duration(mult)
		if max > 3*time.Second {
			max = 3 * time.Second
		}
	}
	span := int64(max / time.Millisecond)
	if span <= 1 {
		return 0
	}
	if c.rng == nil {
		h := fnv.New64a()
		_, _ = h.Write([]byte(c.cfg.NodeID))
		c.rng = rand.New(rand.NewSource(time.Now().UnixNano() ^ int64(h.Sum64())))
	}
	return time.Duration(c.rng.Int63n(span)) * time.Millisecond
}

func (c *Cluster) jitterOffsetLocked() time.Duration {
	max := c.cfg.ElectionJitter
	if max <= 0 {
		return 0
	}
	h := fnv.New64a()
	_, _ = h.Write([]byte(c.cfg.NodeID))
	span := int64(max / time.Millisecond)
	if span <= 0 {
		return 0
	}
	return time.Duration(h.Sum64()%uint64(span)) * time.Millisecond
}

func quorumSize(n int) int {
	if n <= 2 {
		return 1
	}
	return n/2 + 1
}

func (c *Cluster) eligibleMembersLocked() []Member {
	out := make([]Member, 0, len(c.members))
	for _, m := range c.members {
		if m.LeaderEligible() {
			out = append(out, m.Clone())
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func (c *Cluster) heartbeatMessageLocked() RPCMessage {
	st := c.state.Clone()
	local := c.members[c.cfg.NodeID].Clone()
	return RPCMessage{
		Type: "heartbeat", From: c.cfg.NodeID, Term: c.term, Leader: c.cfg.NodeID,
		Endpoint: c.leaderEndpoint, State: &st, Member: &local,
	}
}

func (c *Cluster) campaign() {
	c.mu.Lock()
	if !c.started || c.role == "leader" {
		c.mu.Unlock()
		return
	}
	now := c.now()
	if c.leader != "" && now.Before(c.leaseUntil) {
		c.mu.Unlock()
		return
	}
	local, ok := c.members[c.cfg.NodeID]
	if !ok || !local.LeaderEligible() {
		c.mu.Unlock()
		return
	}
	if now.Before(c.lastAttempt) {
		c.mu.Unlock()
		return
	}
	c.term++
	term := c.term
	c.votedFor = c.cfg.NodeID
	c.role = "candidate"
	c.leader = ""
	c.leaderEndpoint = ""
	// Prevent overlapping campaigns while RPCs are in flight over WAN links.
	c.lastAttempt = now.Add(c.cfg.RPCTimeout + c.cfg.ElectionJitter)
	peers := c.eligibleMembersLocked()
	quorum := quorumSize(len(peers))
	cand := local.Clone()
	st := c.state.Clone()
	c.mu.Unlock()

	votes := 1
	type voteResult struct {
		resp RPCMessage
		err  error
	}
	var wg sync.WaitGroup
	ch := make(chan voteResult, len(peers))
	for _, peer := range peers {
		if peer.ID == c.cfg.NodeID {
			continue
		}
		wg.Add(1)
		go func(p Member) {
			defer wg.Done()
			reqCtx, cancel := context.WithTimeout(c.ctx, c.cfg.RPCTimeout)
			defer cancel()
			resp, err := c.transport.Send(reqCtx, c.cfg.NodeID, p.ID, RPCMessage{
				Type: "vote", From: c.cfg.NodeID, Term: term, Endpoint: c.cfg.Endpoint,
				CandidateEligible: cand.LeaderEligible(), Member: &cand, State: &st,
			})
			ch <- voteResult{resp: resp, err: err}
		}(peer)
	}
	go func() {
		wg.Wait()
		close(ch)
	}()

	var higherTerm uint64
	for res := range ch {
		if res.err != nil {
			continue
		}
		if res.resp.Term > higherTerm {
			higherTerm = res.resp.Term
		}
		if res.resp.VoteGranted {
			votes++
		}
	}

	c.mu.Lock()
	if !c.started {
		c.mu.Unlock()
		return
	}
	if higherTerm > c.term {
		c.term = higherTerm
		c.votedFor = ""
		if c.role == "candidate" {
			c.role = "follower"
		}
		c.failedCampaigns++
		shift := c.failedCampaigns
		if shift > 3 {
			shift = 3
		}
		c.lastAttempt = c.now().Add(c.cfg.ElectionTick + c.randomJitterLocked(1<<shift))
		c.mu.Unlock()
		return
	}
	if c.term != term || c.role != "candidate" {
		c.mu.Unlock()
		return
	}
	if votes < quorum {
		// Step back to follower and apply exponentially widening randomized
		// Raft backoff so the jitter spread exceeds WAN RTT and breaks split
		// votes cleanly without livelocking.
		c.role = "follower"
		c.failedCampaigns++
		shift := c.failedCampaigns
		if shift > 3 {
			shift = 3
		}
		c.leaseJitter = 0
		c.lastAttempt = c.now().Add(c.cfg.ElectionTick + c.randomJitterLocked(1<<shift))
		c.mu.Unlock()
		return
	}
	// Become leader and reconcile placements as the single placement authority.
	c.failedCampaigns = 0
	c.role = "leader"
	c.leader = c.cfg.NodeID
	c.leaderEndpoint = c.cfg.Endpoint
	c.leaseUntil = c.now().Add(c.cfg.LeaseTTL)
	c.lastHeartbeat = c.now()
	c.nextHeartbeat = c.now().Add(c.cfg.HeartbeatInterval)
	c.state.Leader = c.cfg.NodeID
	c.state.Term = term
	c.state.UpdatedAt = c.now().UTC()
	c.reconcilePlacementsLocked()
	service := ServiceEndpoint{Name: c.cfg.MeshName, Endpoint: c.cfg.Endpoint, NodeID: c.cfg.NodeID, Term: term}
	msg := c.heartbeatMessageLocked()
	c.mu.Unlock()

	// Advertise floating endpoint and invoke pluggable service hook.
	if c.cfg.Endpoint != "" {
		_ = c.advertiser.Advertise(c.ctx, c.cfg.MeshName, c.cfg.Endpoint)
		c.mu.Lock()
		if c.role == "leader" && c.term == term && c.started {
			c.advertised = true
			c.advertisedEndpoint = c.cfg.Endpoint
		}
		c.mu.Unlock()
	}
	if c.hook != nil {
		_ = c.hook.OnLeader(c.ctx, service)
	}
	c.broadcastHeartbeat(msg)
}

func (c *Cluster) broadcastHeartbeat(msg RPCMessage) {
	c.mu.RLock()
	peers := make([]string, 0, len(c.members))
	for id := range c.members {
		if id != c.cfg.NodeID {
			peers = append(peers, id)
		}
	}
	c.mu.RUnlock()
	if len(peers) == 0 {
		return
	}
	responses := c.sendAll(peers, msg)
	highestTerm, highestRev := uint64(0), uint64(0)
	var newest *ClusterState
	for _, resp := range responses {
		if resp.Term > highestTerm {
			highestTerm = resp.Term
		}
		if resp.State != nil && resp.State.Revision > highestRev {
			highestRev = resp.State.Revision
			newest = resp.State
		}
	}
	if highestTerm > msg.Term {
		c.demoteTo(msg.Term, highestTerm)
		return
	}
	if newest != nil {
		c.mu.Lock()
		if msg.Term == c.term && newest.Revision > c.state.Revision {
			c.mergeStateLocked(newest)
			c.reconcilePlacementsLocked()
		}
		c.mu.Unlock()
	}
}

func (c *Cluster) sendAll(peers []string, msg RPCMessage) []RPCMessage {
	if len(peers) == 0 {
		return nil
	}
	results := make([]RPCMessage, len(peers))
	var wg sync.WaitGroup
	for i, id := range peers {
		wg.Add(1)
		go func(idx int, peer string) {
			defer wg.Done()
			reqCtx, cancel := context.WithTimeout(context.Background(), c.cfg.RPCTimeout)
			defer cancel()
			resp, err := c.transport.Send(reqCtx, c.cfg.NodeID, peer, msg)
			if err == nil {
				results[idx] = resp
			}
		}(i, id)
	}
	wg.Wait()
	return results
}

func (c *Cluster) demoteTo(oldTerm, newTerm uint64) {
	now := c.now()
	c.mu.Lock()
	if newTerm <= c.term {
		c.mu.Unlock()
		return
	}
	wasLeader := c.role == "leader" || c.leader == c.cfg.NodeID
	c.term = newTerm
	c.votedFor = ""
	c.role = "follower"
	c.leader = ""
	c.leaderEndpoint = ""
	c.leaseUntil = now
	c.lastAttempt = now.Add(c.cfg.ElectionTimeout)
	wasAdvertised := c.advertised
	endpoint := c.advertisedEndpoint
	c.advertised = false
	c.mu.Unlock()
	if wasLeader || wasAdvertised {
		if endpoint != "" {
			_ = c.advertiser.Withdraw(context.Background(), c.cfg.MeshName, endpoint)
		}
		if c.hook != nil {
			_ = c.hook.OnFollower(context.Background(), ServiceEndpoint{Name: c.cfg.MeshName, Endpoint: endpoint, NodeID: c.cfg.NodeID, Term: oldTerm})
		}
	}
}

// RegisterPeer dynamically admits a peer authenticated via the shared cluster
// pairing handshake (/cluster/pair-join) after strict local-only endpoint
// validation. It never overwrites the local node's own member entry.
func (c *Cluster) RegisterPeer(m Member) error {
	if strings.TrimSpace(m.ID) == "" || m.ID == c.cfg.NodeID {
		return ErrInvalid
	}
	if m.Endpoint != "" {
		if err := policy.ValidateEndpoint(m.Endpoint); err != nil {
			return err
		}
	}
	if m.GatewayURL != "" {
		if err := policy.ValidateEndpoint(m.GatewayURL); err != nil {
			return err
		}
	}
	c.mu.Lock()
	m.LastSeen = c.now().UTC()
	c.members[m.ID] = m.Clone()
	c.mu.Unlock()
	if ht, ok := c.transport.(*HTTPTransport); ok && m.Endpoint != "" {
		_ = ht.SetPeer(m.ID, m.Endpoint)
	}
	return nil
}

func (c *Cluster) handleRPC(msg RPCMessage) RPCMessage {
	switch msg.Type {
	case "heartbeat":
		return c.handleHeartbeat(msg)
	case "vote":
		return c.handleVoteRPC(msg)
	case "sync":
		return c.handleSyncRPC(msg)
	default:
		return RPCMessage{Type: msg.Type, From: c.cfg.NodeID, Error: "unknown rpc type"}
	}
}

type demoteAction struct {
	need     bool
	oldTerm  uint64
	endpoint string
}

func (c *Cluster) applyDemote(act demoteAction) {
	if !act.need {
		return
	}
	if act.endpoint != "" {
		_ = c.advertiser.Withdraw(context.Background(), c.cfg.MeshName, act.endpoint)
	}
	if c.hook != nil {
		_ = c.hook.OnFollower(context.Background(), ServiceEndpoint{Name: c.cfg.MeshName, Endpoint: act.endpoint, NodeID: c.cfg.NodeID, Term: act.oldTerm})
	}
}

func (c *Cluster) handleHeartbeat(msg RPCMessage) RPCMessage {
	now := c.now()
	c.mu.Lock()
	resp := RPCMessage{Type: "heartbeat", From: c.cfg.NodeID, Term: c.term}
	if !c.started {
		resp.Error = "not started"
		c.mu.Unlock()
		return resp
	}
	if msg.From == "" || msg.From == c.cfg.NodeID {
		resp.Error = "invalid sender"
		c.mu.Unlock()
		return resp
	}
	if _, known := c.members[msg.From]; !known {
		resp.Error = "unknown cluster peer"
		c.mu.Unlock()
		return resp
	}
	if msg.Member != nil && (msg.Member.ID != msg.From || msg.Member.ID == c.cfg.NodeID) {
		resp.Error = "mismatched member identity"
		c.mu.Unlock()
		return resp
	}
	if msg.Term < c.term {
		resp.Term = c.term
		c.mu.Unlock()
		return resp
	}
	// Same-term leader conflict yields to the deterministic lower node ID.
	// Higher-term leaders ALWAYS win and force local demotion.
	if c.role == "leader" && c.leader != msg.From && msg.Term == c.term && msg.From > c.cfg.NodeID {
		c.mu.Unlock()
		return resp
	}
	if msg.Endpoint != "" {
		if err := policy.ValidateEndpoint(msg.Endpoint); err != nil {
			resp.Error = "non-local leader endpoint rejected"
			c.mu.Unlock()
			return resp
		}
	}
	if msg.Member != nil {
		if msg.Member.Endpoint != "" {
			if err := policy.ValidateEndpoint(msg.Member.Endpoint); err != nil {
				resp.Error = "non-local member endpoint rejected"
				c.mu.Unlock()
				return resp
			}
		}
		if msg.Member.GatewayURL != "" {
			if err := policy.ValidateEndpoint(msg.Member.GatewayURL); err != nil {
				resp.Error = "non-local member gateway rejected"
				c.mu.Unlock()
				return resp
			}
		}
	}
	act := demoteAction{}
	oldTerm := c.term
	wasLeader := c.role == "leader" || c.leader == c.cfg.NodeID
	leaderChanged := c.leader != msg.From || c.leaderEndpoint != msg.Endpoint || msg.Term > c.term
	if msg.Term > c.term {
		c.term = msg.Term
		c.votedFor = ""
	}
	if leaderChanged {
		c.leader = msg.From
		c.leaderEndpoint = msg.Endpoint
	}
	c.leaseUntil = now.Add(c.cfg.LeaseTTL)
	c.lastHeartbeat = now
	c.failedCampaigns = 0
	c.leaseJitter = c.randomJitterLocked(1)
	if wasLeader && msg.From != c.cfg.NodeID {
		act = demoteAction{need: true, oldTerm: oldTerm, endpoint: c.advertisedEndpoint}
		c.role = "follower"
		c.leader = msg.From
		c.leaderEndpoint = msg.Endpoint
		c.leaseUntil = now.Add(c.cfg.LeaseTTL)
		c.advertised = false
		c.advertisedEndpoint = ""
	}
	if msg.Member != nil {
		c.mergeMemberLocked(*msg.Member)
	}
	c.mergeStateLocked(msg.State)
	resp.Term = c.term
	resp.Leader = c.leader
	resp.Accepted = true
	if msg.State != nil && c.state.Revision > msg.State.Revision {
		st := c.state.Clone()
		resp.State = &st
	}
	c.mu.Unlock()
	c.applyDemote(act)
	return resp
}

func (c *Cluster) handleVoteRPC(msg RPCMessage) RPCMessage {
	now := c.now()
	c.mu.Lock()
	resp := RPCMessage{Type: "vote", From: c.cfg.NodeID, Term: c.term}
	defer c.mu.Unlock()
	if !c.started {
		resp.Error = "not started"
		return resp
	}
	if msg.From == "" || msg.From == c.cfg.NodeID {
		resp.Error = "invalid sender"
		return resp
	}
	knownPeer, known := c.members[msg.From]
	if !known {
		resp.Error = "unknown cluster peer"
		return resp
	}
	if msg.Member != nil && (msg.Member.ID != msg.From || msg.Member.ID == c.cfg.NodeID) {
		resp.Error = "mismatched member identity"
		return resp
	}
	local := c.members[c.cfg.NodeID]
	if !local.LeaderEligible() {
		resp.Term = c.term
		return resp
	}
	if msg.Term < c.term {
		resp.Term = c.term
		return resp
	}
	// Candidate eligibility must come from our stored peer record (and be
	// confirmed by the candidate) — never allow an unknown or ineligible peer
	// to self-assert eligibility via msg.Member.
	candidateEligible := knownPeer.LeaderEligible() && msg.CandidateEligible
	if msg.Member != nil && !msg.Member.LeaderEligible() {
		candidateEligible = false
	}
	if !candidateEligible {
		resp.Term = c.term
		return resp
	}
	if msg.Member != nil {
		c.mergeMemberLocked(*msg.Member)
	}
	act := demoteAction{}
	if msg.Term > c.term {
		if c.role == "leader" {
			act = demoteAction{need: true, oldTerm: c.term, endpoint: c.advertisedEndpoint}
			c.advertised = false
		}
		c.term = msg.Term
		c.votedFor = ""
		c.role = "follower"
		c.leader = ""
		c.leaderEndpoint = ""
		c.leaseUntil = now
	}
	// Deterministic same-term tie-break: a candidate yields its self-vote to
	// a lower-ID candidate so simultaneous WAN campaigns cannot split votes
	// across the 450ms link and livelock.
	tieYield := c.role == "candidate" && c.votedFor == c.cfg.NodeID && msg.From < c.cfg.NodeID
	if c.votedFor == "" || c.votedFor == msg.From || tieYield {
		if tieYield {
			c.role = "follower"
		}
		c.votedFor = msg.From
		// Defer our own campaign so the candidate we just voted for can finish
		// collecting quorum without a competing election interrupting it.
		c.lastAttempt = now.Add(c.cfg.ElectionTimeout + c.randomJitterLocked(2))
		resp.VoteGranted = true
	}
	resp.Term = c.term
	if act.need {
		actCopy := act
		go c.applyDemote(actCopy)
	}
	return resp
}

func (c *Cluster) handleSyncRPC(msg RPCMessage) RPCMessage {
	c.mu.Lock()
	defer c.mu.Unlock()
	resp := RPCMessage{Type: "sync", From: c.cfg.NodeID, Term: c.term}
	if !c.started {
		resp.Error = "not started"
		return resp
	}
	if msg.From == "" || msg.From == c.cfg.NodeID {
		resp.Error = "invalid sender"
		return resp
	}
	if _, known := c.members[msg.From]; !known {
		resp.Error = "unknown cluster peer"
		return resp
	}
	if msg.Member != nil && (msg.Member.ID != msg.From || msg.Member.ID == c.cfg.NodeID) {
		resp.Error = "mismatched member identity"
		return resp
	}
	if msg.Term > c.term {
		c.term = msg.Term
	}
	if msg.Member != nil {
		c.mergeMemberLocked(*msg.Member)
	}
	changed := c.mergeStateLocked(msg.State)
	resp.Accepted = changed
	resp.Term = c.term
	resp.Leader = c.leader
	if c.state.Revision > 0 {
		st := c.state.Clone()
		resp.State = &st
	}
	return resp
}

func (c *Cluster) mergeMemberLocked(m Member) {
	if m.ID == "" || m.ID == c.cfg.NodeID {
		return
	}
	cur, ok := c.members[m.ID]
	if !ok {
		// Never add unknown members from unverified peer RPCs.
		return
	}
	if m.Endpoint != "" && policy.ValidateEndpoint(m.Endpoint) == nil {
		cur.Endpoint = m.Endpoint
	}
	if m.GatewayURL != "" && policy.ValidateEndpoint(m.GatewayURL) == nil {
		cur.GatewayURL = m.GatewayURL
	}
	cur.Eligible = m.Eligible
	cur.OnBattery = m.OnBattery
	cur.LidClosed = m.LidClosed
	cur.Transient = m.Transient
	cur.Tags = append([]string(nil), m.Tags...)
	if !m.LastSeen.IsZero() && !m.LastSeen.After(c.now().Add(5*time.Minute)) {
		cur.LastSeen = m.LastSeen
	}
	c.members[m.ID] = cur
}

func (c *Cluster) mergeStateLocked(in *ClusterState) bool {
	if in == nil {
		return false
	}
	changed := false
	maxFuture := c.now().Add(5 * time.Minute)
	if c.state.Nodes == nil {
		c.state.Nodes = map[string]NodeRecord{}
	}
	incomingNewer := in.Revision > c.state.Revision
	for id, rec := range in.Nodes {
		if id == "" || rec.ID == "" || id != rec.ID {
			continue
		}
		if !rec.LastSeen.IsZero() && rec.LastSeen.After(maxFuture) {
			continue
		}
		if rec.Address != "" {
			if err := policy.ValidateAddress(rec.Address); err != nil {
				continue
			}
		}
		cur, ok := c.state.Nodes[id]
		if !ok || rec.LastSeen.After(cur.LastSeen) || (rec.LastSeen.Equal(cur.LastSeen) && incomingNewer) {
			if !ok || !recordsEqual(cur, rec) {
				c.state.Nodes[id] = rec.Clone()
				changed = true
			}
		}
		// Keep remote peer election eligibility synchronized, but never allow
		// remote state to overwrite the local node's own eligibility.
		if id != c.cfg.NodeID {
			if m, ok := c.members[id]; ok {
				m.Eligible = rec.State == string(node.StateApproved)
				m.OnBattery = rec.OnBattery || rec.Hardware.OnBattery
				m.LidClosed = rec.Hardware.LidClosed
				m.Transient = rec.Transient
				m.Tags = append([]string(nil), rec.Tags...)
				if !rec.LastSeen.IsZero() {
					m.LastSeen = rec.LastSeen
				}
				c.members[id] = m
			}
		}
	}
	if len(in.Policy) > 0 && (incomingNewer || len(c.state.Policy) == 0) && !bytes.Equal(c.state.Policy, in.Policy) {
		if validateReplicatedPolicyJSON(in.Policy) {
			c.state.Policy = append(json.RawMessage(nil), in.Policy...)
			changed = true
		}
	}
	if incomingNewer || (in.PolicyVersion > c.state.PolicyVersion) {
		if in.PolicyVersion > c.state.PolicyVersion {
			c.state.PolicyVersion = in.PolicyVersion
			changed = true
		}
	}
	if incomingNewer && len(in.Placements) > 0 {
		c.state.Placements = clonePlacements(in.Placements)
		changed = true
	} else if len(c.state.Placements) == 0 && len(in.Placements) > 0 {
		c.state.Placements = clonePlacements(in.Placements)
		changed = true
	}
	if in.Revision > c.state.Revision {
		c.state.Revision = in.Revision
		c.state.UpdatedAt = in.UpdatedAt
		changed = true
	}
	if in.Term > c.state.Term {
		c.state.Term = in.Term
	}
	if in.Leader != "" && (incomingNewer || c.state.Leader == "") && in.Term >= c.state.Term {
		c.state.Leader = in.Leader
	}
	if changed && !in.UpdatedAt.IsZero() && in.UpdatedAt.After(c.state.UpdatedAt) {
		c.state.UpdatedAt = in.UpdatedAt
	}
	return changed
}

func recordsEqual(a, b NodeRecord) bool {
	aj, _ := json.Marshal(a)
	bj, _ := json.Marshal(b)
	return bytes.Equal(aj, bj)
}

func clonePlacements(ps []Placement) []Placement {
	out := make([]Placement, len(ps))
	for i, p := range ps {
		p.Nodes = append([]string(nil), p.Nodes...)
		out[i] = p
	}
	return out
}

func (c *Cluster) reconcilePlacementsLocked() {
	if c.cfg.PlacementAuthority != nil {
		ps := c.cfg.PlacementAuthority(&c.state)
		if placementsDiff(c.state.Placements, ps) {
			c.state.Placements = clonePlacements(ps)
			c.state.Revision++
			c.state.UpdatedAt = c.now().UTC()
		}
		return
	}
	ps := defaultReconcilePlacements(&c.state, c.now())
	if placementsDiff(c.state.Placements, ps) {
		c.state.Placements = ps
		c.state.Revision++
		c.state.UpdatedAt = c.now().UTC()
	}
}

func placementsDiff(a, b []Placement) bool {
	if len(a) != len(b) {
		return true
	}
	aj, _ := json.Marshal(a)
	bj, _ := json.Marshal(b)
	return !bytes.Equal(aj, bj)
}

// defaultReconcilePlacements deterministically rebuilds placements from the
// live approved/loaded node table while preserving existing strategies and
// primary choices that are still valid.
func defaultReconcilePlacements(state *ClusterState, now time.Time) []Placement {
	if state == nil {
		return nil
	}
	existing := map[string]Placement{}
	for _, p := range state.Placements {
		existing[p.ModelID] = p
	}
	modelNodes := map[string][]NodeRecord{}
	for _, n := range state.Nodes {
		if n.State != string(node.StateApproved) {
			continue
		}
		if n.OnBattery || n.Transient || n.Hardware.OnBattery || n.Hardware.LidClosed {
			// Transient nodes may serve inference but are not preferred primaries.
			continue
		}
		for _, m := range n.LoadedModels {
			modelNodes[m] = append(modelNodes[m], n)
		}
	}
	if len(modelNodes) == 0 {
		return clonePlacements(state.Placements)
	}
	models := make([]string, 0, len(modelNodes))
	for m := range modelNodes {
		models = append(models, m)
	}
	sort.Strings(models)
	out := make([]Placement, 0, len(models))
	for _, m := range models {
		nodes := modelNodes[m]
		sort.Slice(nodes, func(i, j int) bool {
			if nodes[i].Hardware.MemoryBandwidthGBs != nodes[j].Hardware.MemoryBandwidthGBs {
				return nodes[i].Hardware.MemoryBandwidthGBs > nodes[j].Hardware.MemoryBandwidthGBs
			}
			return nodes[i].ID < nodes[j].ID
		})
		ids := make([]string, 0, len(nodes))
		for _, n := range nodes {
			ids = append(ids, n.ID)
		}
		strategy := "single"
		if len(ids) > 1 {
			strategy = "dp"
		}
		primary := ids[0]
		if old, ok := existing[m]; ok {
			if old.Strategy != "" {
				strategy = old.Strategy
			}
			if old.Primary != "" && containsID(ids, old.Primary) {
				primary = old.Primary
			}
		}
		out = append(out, Placement{ModelID: m, Strategy: strategy, Nodes: ids, Primary: primary, UpdatedAt: now.UTC()})
	}
	return out
}

func validateReplicatedPolicyJSON(raw json.RawMessage) bool {
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil || doc == nil {
		return false
	}
	v, ok := doc["local_only"].(bool)
	return ok && v
}

func containsID(ids []string, want string) bool {
	for _, id := range ids {
		if id == want {
			return true
		}
	}
	return false
}

// --- State mutations -------------------------------------------------------

// UpsertNode inserts or updates a node record and replicates it to peers.
func (c *Cluster) UpsertNode(rec NodeRecord) error {
	if rec.ID == "" {
		return fmt.Errorf("%w: node id is required", ErrInvalid)
	}
	if rec.LastSeen.IsZero() {
		rec.LastSeen = c.now().UTC()
	}
	c.mu.Lock()
	if c.state.Nodes == nil {
		c.state.Nodes = map[string]NodeRecord{}
	}
	c.state.Nodes[rec.ID] = rec.Clone()
	c.state.Revision++
	c.state.UpdatedAt = c.now().UTC()
	if rec.ID == c.cfg.NodeID {
		m := c.members[c.cfg.NodeID]
		m.Eligible = rec.State == string(node.StateApproved)
		m.OnBattery = rec.OnBattery || rec.Hardware.OnBattery
		m.LidClosed = rec.Hardware.LidClosed
		m.Transient = rec.Transient
		m.Tags = append([]string(nil), rec.Tags...)
		m.LastSeen = rec.LastSeen
		c.members[c.cfg.NodeID] = m
	} else if m, ok := c.members[rec.ID]; ok {
		m.Eligible = rec.State == string(node.StateApproved)
		m.OnBattery = rec.OnBattery || rec.Hardware.OnBattery
		m.LidClosed = rec.Hardware.LidClosed
		m.Transient = rec.Transient
		m.Tags = append([]string(nil), rec.Tags...)
		m.LastSeen = rec.LastSeen
		c.members[rec.ID] = m
	}
	msg := c.syncMessageLocked()
	c.mu.Unlock()
	c.broadcastSync(msg)
	return nil
}

// SyncNodes merges a batch of live node records into replicated state. Peer
// records not present in the local batch are retained so isolated-state-file
// peers can converge and serve placement/model snapshots without a shared disk.
func (c *Cluster) SyncNodes(records []NodeRecord) error {
	c.mu.Lock()
	if c.state.Nodes == nil {
		c.state.Nodes = map[string]NodeRecord{}
	}
	changed := false
	for _, rec := range records {
		if rec.ID == "" {
			continue
		}
		if rec.LastSeen.IsZero() {
			rec.LastSeen = c.now().UTC()
		}
		cur, ok := c.state.Nodes[rec.ID]
		if !ok || !recordsEqual(cur, rec) {
			c.state.Nodes[rec.ID] = rec.Clone()
			changed = true
			if rec.ID == c.cfg.NodeID {
				m := c.members[c.cfg.NodeID]
				m.Eligible = rec.State == string(node.StateApproved)
				m.OnBattery = rec.OnBattery || rec.Hardware.OnBattery
				m.LidClosed = rec.Hardware.LidClosed
				m.Transient = rec.Transient
				m.Tags = append([]string(nil), rec.Tags...)
				m.LastSeen = rec.LastSeen
				c.members[c.cfg.NodeID] = m
			}
		}
	}
	if changed {
		c.state.Revision++
		c.state.UpdatedAt = c.now().UTC()
	}
	var msg RPCMessage
	if changed {
		msg = c.syncMessageLocked()
	}
	c.mu.Unlock()
	if changed {
		c.broadcastSync(msg)
	}
	return nil
}

// SetPolicy updates the replicated local-only policy document.
func (c *Cluster) SetPolicy(policyJSON []byte) error {
	if len(policyJSON) == 0 {
		return fmt.Errorf("%w: empty policy", ErrInvalid)
	}
	var probe struct {
		LocalOnly *bool `json:"local_only"`
	}
	if err := json.Unmarshal(policyJSON, &probe); err != nil {
		return fmt.Errorf("%w: invalid policy JSON: %v", ErrInvalid, err)
	}
	if probe.LocalOnly == nil || !*probe.LocalOnly {
		return fmt.Errorf("%w: policy.local_only must be true", ErrInvalid)
	}
	c.mu.Lock()
	c.state.Policy = append(json.RawMessage(nil), policyJSON...)
	c.state.PolicyVersion++
	c.state.Revision++
	c.state.UpdatedAt = c.now().UTC()
	msg := c.syncMessageLocked()
	c.mu.Unlock()
	c.broadcastSync(msg)
	return nil
}

// SetPlacements writes leader-owned placement state. Followers reject writes
// with ErrNotLeader, enforcing single-writer placement authority.
func (c *Cluster) SetPlacements(ps []Placement) error {
	c.mu.Lock()
	if !c.started || c.role != "leader" || c.leader != c.cfg.NodeID || c.now().After(c.leaseUntil) {
		c.mu.Unlock()
		return ErrNotLeader
	}
	c.state.Placements = clonePlacements(ps)
	c.state.Revision++
	c.state.UpdatedAt = c.now().UTC()
	msg := c.syncMessageLocked()
	c.mu.Unlock()
	c.broadcastSync(msg)
	return nil
}

// ReconcileNow runs the configured placement authority if this node is leader.
func (c *Cluster) ReconcileNow() error {
	c.mu.Lock()
	if !c.started || c.role != "leader" || c.leader != c.cfg.NodeID {
		c.mu.Unlock()
		return ErrNotLeader
	}
	c.reconcilePlacementsLocked()
	msg := c.syncMessageLocked()
	c.mu.Unlock()
	c.broadcastSync(msg)
	return nil
}

// SetLocalEligibility updates the local member's election eligibility (for
// example when the local node is approved, drained, or on battery).
func (c *Cluster) SetLocalEligibility(eligible bool, onBattery, transient bool) {
	c.mu.Lock()
	m := c.members[c.cfg.NodeID]
	m.Eligible = eligible
	m.OnBattery = onBattery
	m.Transient = transient
	m.LastSeen = c.now().UTC()
	c.members[c.cfg.NodeID] = m
	wasLeader := c.role == "leader" || c.leader == c.cfg.NodeID
	stepDown := wasLeader && (!eligible || onBattery || transient)
	act := demoteAction{}
	if stepDown {
		c.role = "follower"
		c.leader = ""
		c.leaderEndpoint = ""
		act = demoteAction{need: true, oldTerm: c.term, endpoint: c.advertisedEndpoint}
		c.advertised = false
		c.advertisedEndpoint = ""
	}
	c.mu.Unlock()
	if stepDown {
		c.applyDemote(act)
	}
}

// AddPeer registers a peer membership without duplicating it.
func (c *Cluster) AddPeer(m Member) {
	if m.ID == "" || m.ID == c.cfg.NodeID {
		return
	}
	c.mu.Lock()
	c.members[m.ID] = m.Clone()
	c.mu.Unlock()
}

func (c *Cluster) syncMessageLocked() RPCMessage {
	st := c.state.Clone()
	local := c.members[c.cfg.NodeID].Clone()
	return RPCMessage{
		Type: "sync", From: c.cfg.NodeID, Term: c.term, Leader: c.leader,
		Endpoint: c.leaderEndpoint, State: &st, Member: &local,
	}
}

func (c *Cluster) broadcastSync(msg RPCMessage) {
	c.mu.RLock()
	peers := make([]string, 0, len(c.members))
	for id := range c.members {
		if id != c.cfg.NodeID {
			peers = append(peers, id)
		}
	}
	term := c.term
	role := c.role
	c.mu.RUnlock()
	if len(peers) == 0 {
		return
	}
	responses := c.sendAll(peers, msg)
	c.mu.RLock()
	localRev := c.state.Revision
	c.mu.RUnlock()
	var highestTerm uint64
	var newest *ClusterState
	for _, resp := range responses {
		if resp.Term > highestTerm {
			highestTerm = resp.Term
		}
		if resp.State != nil && resp.State.Revision > localRev {
			newest = resp.State
		}
	}
	if highestTerm > term {
		c.demoteTo(term, highestTerm)
		return
	}
	if newest != nil {
		c.mu.Lock()
		if term == c.term {
			c.mergeStateLocked(newest)
			if role == "leader" && c.role == "leader" {
				c.reconcilePlacementsLocked()
			}
		}
		c.mu.Unlock()
	}
}

// --- Introspection ---------------------------------------------------------

// State returns a defensive copy of replicated cluster state.
func (c *Cluster) State() ClusterState {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.state.Clone()
}

// IsLeader reports whether this node currently owns a live leader lease.
func (c *Cluster) IsLeader() bool {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.started && c.role == "leader" && c.leader == c.cfg.NodeID && !c.now().After(c.leaseUntil)
}

// LeaderInfo returns the current leader lease view.
func (c *Cluster) LeaderInfo() LeaderInfo {
	c.mu.RLock()
	defer c.mu.RUnlock()
	now := c.now()
	return LeaderInfo{
		MeshName: c.cfg.MeshName, LeaderID: c.leader, Endpoint: c.leaderEndpoint,
		LocalNodeID: c.cfg.NodeID, IsLeader: c.role == "leader" && c.leader == c.cfg.NodeID,
		Healthy: c.leader != "" && now.Before(c.leaseUntil), Term: c.term,
		LeaseUntil: c.leaseUntil, LastHeartbeat: c.lastHeartbeat,
	}
}

// Status returns a diagnostics snapshot including peer eligibility.
func (c *Cluster) Status() Status {
	c.mu.RLock()
	defer c.mu.RUnlock()
	now := c.now()
	peers := make([]Member, 0, len(c.members))
	eligible := make([]string, 0, len(c.members))
	for _, m := range c.members {
		peers = append(peers, m.Clone())
		if m.LeaderEligible() {
			eligible = append(eligible, m.ID)
		}
	}
	sort.Slice(peers, func(i, j int) bool { return peers[i].ID < peers[j].ID })
	sort.Strings(eligible)
	return Status{
		NodeID: c.cfg.NodeID, MeshName: c.cfg.MeshName,
		Leader: LeaderInfo{
			MeshName: c.cfg.MeshName, LeaderID: c.leader, Endpoint: c.leaderEndpoint,
			LocalNodeID: c.cfg.NodeID, IsLeader: c.role == "leader" && c.leader == c.cfg.NodeID,
			Healthy: c.leader != "" && now.Before(c.leaseUntil), Term: c.term,
			LeaseUntil: c.leaseUntil, LastHeartbeat: c.lastHeartbeat,
		},
		StateRevision: c.state.Revision, StateUpdatedAt: c.state.UpdatedAt,
		NodeCount: len(c.state.Nodes), Peers: peers, LeaderEligible: eligible,
		Advertised: c.advertised, AdvertEndpoint: c.advertisedEndpoint,
	}
}

// AdvertisedEndpoint returns the currently advertised floating endpoint, if any.
func (c *Cluster) AdvertisedEndpoint() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.advertisedEndpoint
}

// MeshName returns the configured floating name.
func (c *Cluster) MeshName() string { return c.cfg.MeshName }

// NodeID returns this participant's node ID.
func (c *Cluster) NodeID() string { return c.cfg.NodeID }

// HandleRPC exposes the cluster RPC handler for HTTP mounting.
func (c *Cluster) HandleRPC(ctx context.Context, msg RPCMessage) RPCMessage {
	if ctx == nil {
		ctx = context.Background()
	}
	return c.handleRPC(msg)
}
