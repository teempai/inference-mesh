package router

import (
	"context"
	"errors"
	"math"
	"sync"
	"time"
)

// ErrPreempted, ErrSuperseded, and ErrQueueFull signal scheduler admission outcomes.
var (
	ErrPreempted  = errors.New("request preempted by higher-priority lane")
	ErrSuperseded = errors.New("request superseded by newer request with same key")
	ErrQueueFull  = errors.New("scheduler queue full")
)

// Lease represents one admitted in-flight request slot.
type Lease struct {
	s        *Scheduler
	id       int64
	priority int
	lane     string
	key      string
	cancel   context.CancelFunc
	ctx      context.Context

	mu       sync.Mutex
	reason   string
	released bool
}

// Release frees the scheduler slot. It is safe to call multiple times.
func (l *Lease) Release() {
	if l == nil {
		return
	}
	l.mu.Lock()
	if l.released {
		l.mu.Unlock()
		return
	}
	l.released = true
	cancel := l.cancel
	l.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	l.s.mu.Lock()
	l.s.removeActiveLocked(l)
	l.s.dispatchLocked()
	l.s.mu.Unlock()
}

// CancelReason returns "superseded", "preempted" or "".
func (l *Lease) CancelReason() string {
	if l == nil {
		return ""
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.reason
}

func (l *Lease) cancelWithReason(reason string) {
	l.mu.Lock()
	if l.reason == "" {
		l.reason = reason
	}
	l.mu.Unlock()
	if l.cancel != nil {
		l.cancel()
	}
}

// ID returns the unique lease identifier.
func (l *Lease) ID() int64 { return l.id }

// Ctx returns the lease-scoped context, canceled on supersede or preemption.
func (l *Lease) Ctx() context.Context {
	if l == nil || l.ctx == nil {
		return context.Background()
	}
	return l.ctx
}

// SchedulerSnapshot is a point-in-time view of scheduler state.
type SchedulerSnapshot struct {
	Active        int            `json:"active"`
	Pending       int            `json:"pending"`
	MaxConcurrent int            `json:"max_concurrent"`
	P0Reserved    int            `json:"p0_reserved_slots"`
	ActiveByLane  map[string]int `json:"active_by_lane"`
	ActiveByPrio  map[int]int    `json:"active_by_priority"`
}

type waiter struct {
	lease    *Lease
	priority int
	seq      int64
	created  time.Time
	ch       chan struct{}
	removed  bool
}

// Scheduler implements P0-P3 admission control with reserved P0 slots,
// preemption of batch/background work, latest-wins superseding and aging.
type Scheduler struct {
	mu            sync.Mutex
	policy        *Policy
	active        map[int64]*Lease
	waiters       []*waiter
	byKey         map[string]int64
	nextID        int64
	seq           int64
	Aging         time.Duration
	MaxQueueDepth int
}

// NewScheduler creates a scheduler bound to policy.
func NewScheduler(p *Policy) *Scheduler {
	return &Scheduler{
		policy:        p,
		active:        make(map[int64]*Lease),
		byKey:         make(map[string]int64),
		Aging:         10 * time.Second,
		MaxQueueDepth: 256,
	}
}

// SetPolicy swaps policy atomically for zero-downtime reload.
func (s *Scheduler) SetPolicy(p *Policy) {
	s.mu.Lock()
	s.policy = p
	s.mu.Unlock()
}

// Acquire blocks until a slot is available, the context is done, or the
// request is admitted. supersedeKey is only honoured when the caller has
// verified lane.SupersedeEnabled.
func (s *Scheduler) Acquire(ctx context.Context, priority int, lane, supersedeKey string) (*Lease, error) {
	s.mu.Lock()
	s.nextID++
	s.seq++
	id := s.nextID
	reqCtx, cancel := context.WithCancel(ctx)
	lease := &Lease{s: s, id: id, priority: priority, lane: lane, key: supersedeKey, cancel: cancel, ctx: reqCtx}

	// Latest-wins superseding: cancel and remove any in-flight or queued
	// request with the same key before admitting the newer one.
	if supersedeKey != "" {
		if oldID, ok := s.byKey[supersedeKey]; ok {
			if old, exists := s.active[oldID]; exists {
				old.cancelWithReason("superseded")
				s.removeActiveLocked(old)
			}
			delete(s.byKey, supersedeKey)
		}
		for i := len(s.waiters) - 1; i >= 0; i-- {
			qw := s.waiters[i]
			if qw.lease.key == supersedeKey {
				qw.lease.cancelWithReason("superseded")
				qw.removed = true
				s.waiters = append(s.waiters[:i], s.waiters[i+1:]...)
				close(qw.ch)
			}
		}
	}
	if s.MaxQueueDepth > 0 && len(s.waiters) >= s.MaxQueueDepth && priority > 0 {
		s.mu.Unlock()
		cancel()
		return nil, ErrQueueFull
	}

	w := &waiter{lease: lease, priority: priority, seq: s.seq, created: time.Now(), ch: make(chan struct{})}
	s.waiters = append(s.waiters, w)
	s.dispatchLocked()
	s.mu.Unlock()

	select {
	case <-w.ch:
		if reason := lease.CancelReason(); reason != "" {
			lease.Release()
			cancel()
			if reason == "superseded" {
				return nil, ErrSuperseded
			}
			if reason == "preempted" {
				return nil, ErrPreempted
			}
			return nil, context.Canceled
		}
		if err := ctx.Err(); err != nil {
			lease.Release()
			cancel()
			return nil, err
		}
		return lease, nil
	case <-ctx.Done():
		s.mu.Lock()
		if !w.removed {
			// Was not granted: remove from queue.
			w.removed = true
			s.removeWaiterLocked(w)
			s.mu.Unlock()
			cancel()
			return nil, ctx.Err()
		}
		s.mu.Unlock()
		// Granted concurrently with cancellation.
		lease.Release()
		cancel()
		return nil, ctx.Err()
	}
}

func (s *Scheduler) removeWaiterLocked(w *waiter) {
	for i, x := range s.waiters {
		if x == w {
			s.waiters = append(s.waiters[:i], s.waiters[i+1:]...)
			return
		}
	}
}

func (s *Scheduler) removeActiveLocked(l *Lease) {
	if _, ok := s.active[l.id]; ok {
		delete(s.active, l.id)
		if l.key != "" && s.byKey[l.key] == l.id {
			delete(s.byKey, l.key)
		}
	}
}

func (s *Scheduler) effectivePriority(w *waiter, now time.Time) int {
	p := w.priority
	if p > 0 && s.Aging > 0 {
		waited := now.Sub(w.created)
		if waited >= s.Aging {
			boost := int(waited / s.Aging)
			p -= boost
			// Cap aging at P1 so aged background work never outranks P0 realtime.
			if p < 1 {
				p = 1
			}
		}
	}
	return p
}

func (s *Scheduler) countsLocked() (total, p3, p0 int) {
	for _, l := range s.active {
		total++
		if l.priority == 3 {
			p3++
		}
		if l.priority == 0 {
			p0++
		}
	}
	return
}

func (s *Scheduler) fitsLocked(priority int) bool {
	p := s.policy
	if p == nil {
		p = DefaultPolicy()
	}
	max := p.Scheduler.MaxConcurrent
	if max <= 0 {
		max = 4
	}
	reserved := p.Scheduler.P0ReservedSlots
	if reserved < 0 {
		reserved = 0
	}
	if reserved > max {
		reserved = max
	}
	total, p3, _ := s.countsLocked()
	if total >= max {
		return false
	}
	if priority > 0 && total >= max-reserved {
		return false
	}
	if priority == 3 {
		frac := p.Scheduler.P3MaxConcurrentFraction
		limit := int(math.Floor(float64(max) * frac))
		if limit < 1 {
			limit = 1
		}
		if p3 >= limit {
			return false
		}
	}
	return true
}

func (s *Scheduler) grantLocked(w *waiter) {
	w.removed = true
	s.removeWaiterLocked(w)
	s.active[w.lease.id] = w.lease
	if w.lease.key != "" {
		s.byKey[w.lease.key] = w.lease.id
	}
	close(w.ch)
}

// preemptForP0Locked displaces a P2/P3 (or P1 as a last resort) request to
// make room for an urgent P0 request.
func (s *Scheduler) preemptForP0Locked() bool {
	var victim *Lease
	for _, l := range s.active {
		if l.priority >= 2 {
			if victim == nil || l.priority > victim.priority || (l.priority == victim.priority && l.id < victim.id) {
				victim = l
			}
		}
	}
	if victim == nil {
		for _, l := range s.active {
			if l.priority == 1 {
				if victim == nil || l.id < victim.id {
					victim = l
				}
			}
		}
	}
	if victim == nil {
		return false
	}
	victim.cancelWithReason("preempted")
	s.removeActiveLocked(victim)
	return true
}

func (s *Scheduler) canPreemptForP0Locked() bool {
	for _, l := range s.active {
		if l.priority >= 1 {
			return true
		}
	}
	return false
}

func (s *Scheduler) dispatchLocked() {
	now := time.Now()
	for {
		if len(s.waiters) == 0 {
			return
		}
		bestIdx := -1
		bestPrio := 0
		bestSeq := int64(0)
		bestNeedsPreempt := false
		for i, w := range s.waiters {
			ep := s.effectivePriority(w, now)
			fits := s.fitsLocked(w.priority)
			canPreempt := !fits && w.priority == 0 && s.canPreemptForP0Locked()
			if !fits && !canPreempt {
				continue
			}
			if bestIdx == -1 || ep < bestPrio || (ep == bestPrio && w.seq < bestSeq) {
				bestIdx = i
				bestPrio = ep
				bestSeq = w.seq
				bestNeedsPreempt = canPreempt
			}
		}
		if bestIdx == -1 {
			return
		}
		w := s.waiters[bestIdx]
		if bestNeedsPreempt {
			if !s.preemptForP0Locked() || !s.fitsLocked(0) {
				return
			}
		}
		s.grantLocked(w)
	}
}

// Snapshot returns scheduler metrics.
func (s *Scheduler) Snapshot() SchedulerSnapshot {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.policy
	if p == nil {
		p = DefaultPolicy()
	}
	snap := SchedulerSnapshot{
		Active:        len(s.active),
		Pending:       len(s.waiters),
		MaxConcurrent: p.Scheduler.MaxConcurrent,
		P0Reserved:    p.Scheduler.P0ReservedSlots,
		ActiveByLane:  map[string]int{},
		ActiveByPrio:  map[int]int{},
	}
	for _, l := range s.active {
		snap.ActiveByLane[l.lane]++
		snap.ActiveByPrio[l.priority]++
	}
	return snap
}

// SetPolicyAndReset swaps policy and wakes waiters (used on reload).
func (s *Scheduler) SetPolicyAndReset(p *Policy) {
	s.mu.Lock()
	s.policy = p
	s.dispatchLocked()
	s.mu.Unlock()
}
