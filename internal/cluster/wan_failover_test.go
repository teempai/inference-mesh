package cluster

import (
	"context"
	"sync"
	"testing"
	"time"
)

type delayedTransport struct {
	mu       sync.RWMutex
	handlers map[string]Handler
	delay    time.Duration
	dropped  map[string]bool
}

func newDelayedTransport(delay time.Duration) *delayedTransport {
	return &delayedTransport{
		handlers: map[string]Handler{},
		delay:    delay,
		dropped:  map[string]bool{},
	}
}

func (d *delayedTransport) Register(id string, h Handler) error {
	d.mu.Lock()
	d.handlers[id] = h
	d.mu.Unlock()
	return nil
}

func (d *delayedTransport) Drop(id string) {
	d.mu.Lock()
	d.dropped[id] = true
	d.mu.Unlock()
}

func (d *delayedTransport) Send(ctx context.Context, from, to string, msg RPCMessage) (RPCMessage, error) {
	d.mu.RLock()
	drop := d.dropped[from] || d.dropped[to]
	delay := d.delay
	h := d.handlers[to]
	d.mu.RUnlock()
	if drop || h == nil {
		return RPCMessage{}, ErrNotStarted
	}
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return RPCMessage{}, ctx.Err()
		}
	}
	return h(ctx, msg), nil
}

// TestThreeNodeHighRTTWANLeaderFailoverNoLivelock reproduces cross-region WAN
// RTT (~450ms per RPC, exceeding the old 400ms DefaultRPCTimeout) and verifies
// that killing the leader in a 3-node cluster converges cleanly on a 2-of-3
// surviving leader without livelocking or spinning terms.
func TestThreeNodeHighRTTWANLeaderFailoverNoLivelock(t *testing.T) {
	tr := newDelayedTransport(450 * time.Millisecond)
	peers := []Member{
		{ID: "node-a", Endpoint: "http://127.0.0.1:19501", Eligible: true},
		{ID: "node-b", Endpoint: "http://127.0.0.1:19502", Eligible: true},
		{ID: "node-c", Endpoint: "http://127.0.0.1:19503", Eligible: true},
	}

	makeNode := func(id, ep string) *Cluster {
		var initPeers []Member
		for _, p := range peers {
			if p.ID != id {
				initPeers = append(initPeers, p)
			}
		}
		c, err := New(Config{
			NodeID:       id,
			Endpoint:     ep,
			GatewayURL:   ep + "/v1",
			Eligible:     true,
			Transport:    tr,
			InitialPeers: initPeers,
			// Use default RPCTimeout (1500ms) and ElectionJitter (400ms) to
			// exercise the exact production WAN defaults.
			LeaseTTL:          2500 * time.Millisecond,
			HeartbeatInterval: 400 * time.Millisecond,
		})
		if err != nil {
			t.Fatal(err)
		}
		tr.Register(id, c.HandleRPC)
		return c
	}

	a := makeNode("node-a", "http://127.0.0.1:19501")
	b := makeNode("node-b", "http://127.0.0.1:19502")
	c := makeNode("node-c", "http://127.0.0.1:19503")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	for _, n := range []*Cluster{a, b, c} {
		if err := n.Start(ctx); err != nil {
			t.Fatal(err)
		}
		defer n.Close()
	}

	// Wait for initial 3-node leader election over 450ms WAN RTT.
	var initialLeader *Cluster
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		for _, n := range []*Cluster{a, b, c} {
			if n.IsLeader() {
				initialLeader = n
				break
			}
		}
		if initialLeader != nil {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if initialLeader == nil {
		t.Fatalf("failed to elect initial leader over 450ms WAN RTT: a=%+v b=%+v c=%+v", a.LeaderInfo(), b.LeaderInfo(), c.LeaderInfo())
	}

	// Kill the leader and verify the remaining 2 of 3 nodes elect a new stable
	// leader cleanly without term livelock.
	deadID := initialLeader.cfg.NodeID
	tr.Drop(deadID)
	_ = initialLeader.Close()

	var survivors []*Cluster
	for _, n := range []*Cluster{a, b, c} {
		if n.cfg.NodeID != deadID {
			survivors = append(survivors, n)
		}
	}

	var newLeader string
	failDeadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(failDeadline) {
		l0, l1 := survivors[0].LeaderInfo(), survivors[1].LeaderInfo()
		if l0.LeaderID != "" && l0.LeaderID != deadID && l0.LeaderID == l1.LeaderID && (l0.IsLeader || l1.IsLeader) {
			newLeader = l0.LeaderID
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if newLeader == "" {
		t.Fatalf("3-node WAN failover livelocked after killing %s: s0=%+v s1=%+v", deadID, survivors[0].LeaderInfo(), survivors[1].LeaderInfo())
	}
	if survivors[0].LeaderInfo().Term > 15 {
		t.Fatalf("excessive term churn during WAN failover: term=%d", survivors[0].LeaderInfo().Term)
	}
}
