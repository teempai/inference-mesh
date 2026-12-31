// Package coop implements cooperative multi-user team pools for
// inference-mesh: owner-first preemption, weighted fair-share
// scheduling across team members, and strict per-tenant ephemeral KV/prefix
// isolation.
package coop

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// Errors returned by the cooperative pool.
var (
	ErrUnknownTenant = errors.New("unknown tenant")
	ErrPoolClosed    = errors.New("cooperative pool closed")
	ErrNoCapacity    = errors.New("no cooperative pool capacity")
)

// Tenant describes a team member sharing a fleet.
type Tenant struct {
	ID     string  `json:"id"`
	Owner  bool    `json:"owner"`
	Weight float64 `json:"weight"`
	Team   string  `json:"team,omitempty"`
}

// Lease represents an admitted inference request slot.
type Lease struct {
	pool     *Pool
	tenant   string
	owner    bool
	ctx      context.Context
	cancel   context.CancelFunc
	reason   atomic.Value // string
	released atomic.Bool
}

// Ctx returns the lease context, canceled on owner preemption or shutdown.
func (l *Lease) Ctx() context.Context { return l.ctx }

// CancelReason returns "" for an active lease or "owner_preempted" / "shutdown".
func (l *Lease) CancelReason() string {
	v := l.reason.Load()
	if v == nil {
		return ""
	}
	s, _ := v.(string)
	return s
}

// Release returns the slot to the pool. It is idempotent.
func (l *Lease) Release() {
	if l == nil || l.pool == nil {
		return
	}
	if !l.released.CompareAndSwap(false, true) {
		return
	}
	l.cancel()
	l.pool.releaseLease(l)
}

// Stats is a pool snapshot.
type Stats struct {
	Capacity       int            `json:"capacity"`
	Active         int            `json:"active"`
	ActiveByTenant map[string]int `json:"active_by_tenant"`
	Waiting        int            `json:"waiting"`
	OwnerActive    int            `json:"owner_active"`
	Preemptions    int64          `json:"preemptions"`
	Admitted       int64          `json:"admitted"`
}

// waiter is a queued request.
type waiter struct {
	tenant   string
	owner    bool
	weight   float64
	vtime    float64
	seq      uint64
	ch       chan *Lease
	enqueued time.Time
}

// Pool implements cooperative scheduling with owner-first preemption.
type Pool struct {
	mu       sync.Mutex
	capac    int
	tenants  map[string]Tenant
	active   map[*Lease]struct{}
	byTenant map[string]int
	vtime    map[string]float64
	waiters  []*waiter
	seq      uint64
	closed   bool
	preempt  int64
	admitted int64
	// Prefix/KV isolation table.
	prefixes map[string]map[string]prefixEntry // tenant -> key -> entry
}

type prefixEntry struct {
	Tenant  string
	Session string
	Node    string
	Key     string
}

// NewPool creates a cooperative pool with the given concurrency capacity.
func NewPool(capacity int) *Pool {
	if capacity <= 0 {
		capacity = 1
	}
	return &Pool{
		capac:    capacity,
		tenants:  map[string]Tenant{},
		active:   map[*Lease]struct{}{},
		byTenant: map[string]int{},
		vtime:    map[string]float64{},
		prefixes: map[string]map[string]prefixEntry{},
	}
}

// RegisterTenant adds or updates a tenant. Owner tenants bypass fair-share
// weights and always preempt guests on their own nodes.
func (p *Pool) RegisterTenant(t Tenant) error {
	if t.ID == "" {
		return errors.New("tenant id is required")
	}
	if t.Weight <= 0 {
		t.Weight = 1
	}
	p.mu.Lock()
	p.tenants[t.ID] = t
	if _, ok := p.vtime[t.ID]; !ok {
		p.vtime[t.ID] = 0
	}
	p.mu.Unlock()
	return nil
}

// Acquire admits a request for tenantID or blocks until capacity/fair-share
// permits or ctx expires. Owner requests preempt active guest leases.
func (p *Pool) Acquire(ctx context.Context, tenantID string) (*Lease, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, ErrPoolClosed
	}
	t, ok := p.tenants[tenantID]
	if !ok {
		p.mu.Unlock()
		return nil, fmt.Errorf("%w: %s", ErrUnknownTenant, tenantID)
	}
	// Owner-first: if owner requests and no capacity, preempt a guest.
	if t.Owner && len(p.active) >= p.capac {
		if lease := p.preemptGuestLocked(); lease != nil {
			// Capacity freed synchronously (preemptGuest decrements active).
		}
	}
	if len(p.active) < p.capac {
		lease := p.newLeaseLocked(t)
		p.mu.Unlock()
		return lease, nil
	}
	// Queue as waiter; dispatch picks weighted fair-share/owner-first.
	w := &waiter{
		tenant: tenantID, owner: t.Owner, weight: t.Weight,
		vtime: p.vtime[tenantID], seq: p.nextSeqLocked(), ch: make(chan *Lease, 1),
		enqueued: time.Now(),
	}
	p.waiters = append(p.waiters, w)
	p.mu.Unlock()

	select {
	case lease := <-w.ch:
		if lease == nil {
			return nil, ErrPoolClosed
		}
		return lease, nil
	case <-ctx.Done():
		p.mu.Lock()
		removed := p.removeWaiterLocked(w)
		p.mu.Unlock()
		if !removed {
			// Waiter was already granted concurrently; release its lease so capacity never leaks.
			if lease := <-w.ch; lease != nil {
				lease.Release()
			}
		}
		return nil, ctx.Err()
	}
}

func (p *Pool) newLeaseLocked(t Tenant) *Lease {
	ctx, cancel := context.WithCancel(context.Background())
	lease := &Lease{pool: p, tenant: t.ID, owner: t.Owner, ctx: ctx, cancel: cancel}
	lease.reason.Store("")
	p.active[lease] = struct{}{}
	p.byTenant[t.ID]++
	p.vtime[t.ID] += 1.0 / t.Weight
	p.admitted++
	return lease
}

func (p *Pool) nextSeqLocked() uint64 {
	p.seq++
	return p.seq
}

// releaseLease removes an active lease and dispatches waiters. If the lease
// was already preempted it is no longer in active, so this is a no-op apart
// from dispatching potentially freed capacity.
func (p *Pool) releaseLease(l *Lease) {
	p.mu.Lock()
	if _, ok := p.active[l]; ok {
		delete(p.active, l)
		if p.byTenant[l.tenant] > 0 {
			p.byTenant[l.tenant]--
		}
	}
	p.dispatchLocked()
	p.mu.Unlock()
}

// preemptGuestLocked cancels one active guest lease and removes it from active
// accounting so the owner can be admitted immediately.
func (p *Pool) preemptGuestLocked() *Lease {
	var victim *Lease
	victimWeight := 0.0
	for l := range p.active {
		if l.owner {
			continue
		}
		t := p.tenants[l.tenant]
		// Prefer preempting the guest with the smallest weight (or if equal,
		// first found deterministically by comparing tenant id/vtime).
		if victim == nil || t.Weight < victimWeight || (t.Weight == victimWeight && l.tenant < victim.tenant) {
			victim = l
			victimWeight = t.Weight
		}
	}
	if victim == nil {
		return nil
	}
	victim.reason.Store("owner_preempted")
	victim.cancel()
	delete(p.active, victim)
	if p.byTenant[victim.tenant] > 0 {
		p.byTenant[victim.tenant]--
	}
	p.preempt++
	// Mark released so subsequent Release is a no-op.
	victim.released.Store(true)
	return victim
}

// dispatchLocked admits queued waiters in owner-first weighted fair-share order.
func (p *Pool) dispatchLocked() {
	for len(p.active) < p.capac && len(p.waiters) > 0 {
		// Choose owner first (lowest seq), otherwise tenant with lowest virtual
		// runtime normalized by weight (virtual time already advances by 1/weight).
		best := -1
		bestOwner := false
		bestV := 0.0
		bestSeq := uint64(0)
		for i, w := range p.waiters {
			t := p.tenants[w.tenant]
			v := p.vtime[w.tenant]
			if best == -1 {
				best, bestOwner, bestV, bestSeq = i, t.Owner, v, w.seq
				continue
			}
			if t.Owner != bestOwner {
				if t.Owner {
					best, bestOwner, bestV, bestSeq = i, true, v, w.seq
				}
				continue
			}
			if v < bestV-1e-9 || (abs(v-bestV) <= 1e-9 && w.seq < bestSeq) {
				best, bestOwner, bestV, bestSeq = i, t.Owner, v, w.seq
			}
		}
		if best == -1 {
			return
		}
		w := p.waiters[best]
		if _, ok := p.tenants[w.tenant]; !ok {
			// Tenant removed while waiting.
			p.waiters = append(p.waiters[:best], p.waiters[best+1:]...)
			close(w.ch)
			continue
		}
		// Owner waiting while only guests occupy capacity: preempt.
		if w.owner && len(p.active) >= p.capac {
			if p.preemptGuestLocked() == nil {
				// No guest to preempt; cannot admit owner now.
				return
			}
		}
		p.waiters = append(p.waiters[:best], p.waiters[best+1:]...)
		lease := p.newLeaseLocked(p.tenants[w.tenant])
		w.ch <- lease
	}
}

func (p *Pool) removeWaiterLocked(target *waiter) bool {
	for i, w := range p.waiters {
		if w == target {
			p.waiters = append(p.waiters[:i], p.waiters[i+1:]...)
			return true
		}
	}
	return false
}

// Close cancels active leases and fails queued waiters with ErrPoolClosed.
func (p *Pool) Close() {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	for l := range p.active {
		l.reason.Store("shutdown")
		l.cancel()
		l.released.Store(true)
		delete(p.active, l)
		if p.byTenant[l.tenant] > 0 {
			p.byTenant[l.tenant]--
		}
	}
	waiters := p.waiters
	p.waiters = nil
	p.mu.Unlock()
	for _, w := range waiters {
		close(w.ch)
	}
}

// Stats returns a snapshot.
func (p *Pool) Stats() Stats {
	p.mu.Lock()
	defer p.mu.Unlock()
	by := map[string]int{}
	for k, v := range p.byTenant {
		by[k] = v
	}
	owners := 0
	for l := range p.active {
		if l.owner {
			owners++
		}
	}
	return Stats{
		Capacity: p.capac, Active: len(p.active), ActiveByTenant: by,
		Waiting: len(p.waiters), OwnerActive: owners, Preemptions: p.preempt, Admitted: p.admitted,
	}
}

// --- Tenant-scoped ephemeral prefix/KV isolation ---

// SetPrefix records node affinity for a tenant-scoped prefix key. Keys from
// different tenants are stored separately and can never collide or leak.
func (p *Pool) SetPrefix(tenantID, sessionID, key, nodeID string) error {
	if tenantID == "" || key == "" {
		return errors.New("tenant and prefix key are required")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, ok := p.tenants[tenantID]; !ok {
		return fmt.Errorf("%w: %s", ErrUnknownTenant, tenantID)
	}
	m := p.prefixes[tenantID]
	if m == nil {
		m = map[string]prefixEntry{}
		p.prefixes[tenantID] = m
	}
	m[key] = prefixEntry{Tenant: tenantID, Session: sessionID, Node: nodeID, Key: key}
	return nil
}

// LookupPrefix returns the node affinity for tenantID's key, never another
// tenant's.
func (p *Pool) LookupPrefix(tenantID, key string) (string, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	m := p.prefixes[tenantID]
	if m == nil {
		return "", false
	}
	e, ok := m[key]
	if !ok || e.Tenant != tenantID {
		return "", false
	}
	return e.Node, true
}

// EndSession evicts all ephemeral prefix entries for one tenant session.
func (p *Pool) EndSession(tenantID, sessionID string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	m := p.prefixes[tenantID]
	n := 0
	for k, e := range m {
		if e.Tenant == tenantID && (sessionID == "" || e.Session == sessionID) {
			delete(m, k)
			n++
		}
	}
	if len(m) == 0 {
		delete(p.prefixes, tenantID)
	}
	return n
}

// EvictTenant drops all KV metadata for a tenant.
func (p *Pool) EvictTenant(tenantID string) int {
	return p.EndSession(tenantID, "")
}

func abs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
