package coop

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func newTestPool(t *testing.T, capacity int, tenants ...Tenant) *Pool {
	t.Helper()
	p := NewPool(capacity)
	for _, tn := range tenants {
		if err := p.RegisterTenant(tn); err != nil {
			t.Fatal(err)
		}
	}
	return p
}

func TestOwnerPreemptsGuestTraffic(t *testing.T) {
	p := newTestPool(t, 1,
		Tenant{ID: "owner", Owner: true, Weight: 1},
		Tenant{ID: "guest-a", Weight: 1},
	)
	defer p.Close()
	guest, err := p.Acquire(context.Background(), "guest-a")
	if err != nil {
		t.Fatal(err)
	}
	if guest.CancelReason() != "" {
		t.Fatal("new guest lease should be active")
	}
	owner, err := p.Acquire(context.Background(), "owner")
	if err != nil {
		t.Fatalf("owner acquire must preempt guest: %v", err)
	}
	if guest.CancelReason() != "owner_preempted" {
		t.Fatalf("guest lease should be canceled as owner_preempted, got %q", guest.CancelReason())
	}
	select {
	case <-guest.Ctx().Done():
	default:
		t.Fatal("preempted guest context must be canceled synchronously")
	}
	stats := p.Stats()
	if stats.Active != 1 || stats.OwnerActive != 1 || stats.Preemptions != 1 {
		t.Fatalf("unexpected stats after preemption: %+v", stats)
	}
	// Idempotent release of preempted lease must not corrupt active count.
	guest.Release()
	guest.Release()
	if st := p.Stats(); st.Active != 1 || st.ActiveByTenant["guest-a"] != 0 {
		t.Fatalf("preempted release corrupted accounting: %+v", st)
	}
	owner.Release()
	if st := p.Stats(); st.Active != 0 {
		t.Fatalf("expected no active after owner release: %+v", st)
	}
}

func TestOwnerPreemptionWithTwoGuests(t *testing.T) {
	p := newTestPool(t, 1,
		Tenant{ID: "owner", Owner: true, Weight: 1},
		Tenant{ID: "guest-heavy", Weight: 5},
		Tenant{ID: "guest-light", Weight: 1},
	)
	defer p.Close()
	// Occupy slot with a heavy guest; owner should preempt the lightest-weight
	// guest if both were present, but here only one.
	g, err := p.Acquire(context.Background(), "guest-heavy")
	if err != nil {
		t.Fatal(err)
	}
	// Queue another guest, then owner arrives: preemption frees slot for owner.
	guest2Done := make(chan *Lease, 1)
	go func() {
		l, err := p.Acquire(context.Background(), "guest-light")
		if err == nil {
			guest2Done <- l
		} else {
			guest2Done <- nil
		}
	}()
	time.Sleep(15 * time.Millisecond)
	owner, err := p.Acquire(context.Background(), "owner")
	if err != nil {
		t.Fatal(err)
	}
	if owner.CancelReason() != "" {
		t.Fatal("owner lease should be active")
	}
	_ = g
	// guest-light should remain queued (not admitted while owner holds slot).
	select {
	case l := <-guest2Done:
		if l != nil {
			t.Fatal("guest should not be admitted while owner holds sole slot")
		}
	default:
	}
	owner.Release()
	select {
	case l := <-guest2Done:
		if l == nil {
			t.Fatal("queued guest should be admitted after owner releases")
		}
		l.Release()
	case <-time.After(time.Second):
		t.Fatal("queued guest was not admitted after release")
	}
}

func TestWeightedFairShareAntiStarvation(t *testing.T) {
	p := newTestPool(t, 1,
		Tenant{ID: "heavy", Weight: 3},
		Tenant{ID: "light", Weight: 1},
	)
	defer p.Close()
	// Deterministically queue both tenants while the slot is held, then
	// release and observe weighted virtual-time admission.
	heavyWins, lightWins := 0, 0
	for i := 0; i < 40; i++ {
		h := make(chan *Lease, 1)
		l := make(chan *Lease, 1)
		wh := &waiter{tenant: "heavy", weight: 3, ch: h}
		wl := &waiter{tenant: "light", weight: 1, ch: l}
		p.mu.Lock()
		wh.seq = p.nextSeqLocked()
		wl.seq = p.nextSeqLocked()
		p.waiters = append(p.waiters, wh, wl)
		p.dispatchLocked()
		p.mu.Unlock()
		var winner string
		var lease *Lease
		select {
		case lease = <-h:
			winner = "heavy"
			l = nil
		case lease = <-l:
			winner = "light"
			h = nil
		}
		k := wl
		if winner == "light" {
			k = wh
		}
		p.mu.Lock()
		p.removeWaiterLocked(k)
		p.mu.Unlock()
		if winner == "heavy" {
			heavyWins++
		} else {
			lightWins++
		}
		lease.Release()
	}
	if lightWins == 0 {
		t.Fatalf("light tenant starved: heavy=%d light=%d", heavyWins, lightWins)
	}
	if heavyWins <= lightWins {
		t.Fatalf("expected weighted heavy tenant to win more often: heavy=%d light=%d", heavyWins, lightWins)
	}
}

func TestWeightedFairShareRatio(t *testing.T) {
	p := newTestPool(t, 2,
		Tenant{ID: "heavy", Weight: 3},
		Tenant{ID: "light", Weight: 1},
	)
	defer p.Close()
	h, err := p.Acquire(context.Background(), "heavy")
	if err != nil {
		t.Fatal(err)
	}
	l, err := p.Acquire(context.Background(), "light")
	if err != nil {
		t.Fatal(err)
	}
	h.Release()
	l.Release()
	p.mu.Lock()
	hv, lv := p.vtime["heavy"], p.vtime["light"]
	p.mu.Unlock()
	if hv >= lv || lv-hv < 0.5 {
		t.Fatalf("heavy virtual time should grow 3x slower: heavy=%.3f light=%.3f", hv, lv)
	}
}

func TestTenantPrefixIsolationNoLeakage(t *testing.T) {
	p := newTestPool(t, 2,
		Tenant{ID: "alice", Weight: 1},
		Tenant{ID: "bob", Weight: 1},
	)
	defer p.Close()
	if err := p.SetPrefix("alice", "s1", "shared-prefix", "node-a"); err != nil {
		t.Fatal(err)
	}
	if err := p.SetPrefix("bob", "s1", "shared-prefix", "node-b"); err != nil {
		t.Fatal(err)
	}
	n, ok := p.LookupPrefix("alice", "shared-prefix")
	if !ok || n != "node-a" {
		t.Fatalf("alice affinity leaked/missing: %q %v", n, ok)
	}
	n, ok = p.LookupPrefix("bob", "shared-prefix")
	if !ok || n != "node-b" {
		t.Fatalf("bob affinity leaked/missing: %q %v", n, ok)
	}
	if _, ok := p.LookupPrefix("carol", "shared-prefix"); ok {
		t.Fatal("unknown tenant must not see prefixes")
	}
	// Ending alice's session evicts only alice's entries.
	if got := p.EndSession("alice", "s1"); got != 1 {
		t.Fatalf("expected 1 eviction, got %d", got)
	}
	if _, ok := p.LookupPrefix("alice", "shared-prefix"); ok {
		t.Fatal("alice prefix should be evicted")
	}
	if n, ok := p.LookupPrefix("bob", "shared-prefix"); !ok || n != "node-b" {
		t.Fatal("bob prefix must survive alice session end")
	}
	// Session-scoped eviction only removes matching session.
	_ = p.SetPrefix("bob", "s2", "other", "node-c")
	if got := p.EndSession("bob", "s1"); got != 1 {
		t.Fatalf("expected session s1 eviction only, got %d", got)
	}
	if _, ok := p.LookupPrefix("bob", "other"); !ok {
		t.Fatal("different session prefix should remain")
	}
	if got := p.EvictTenant("bob"); got != 1 {
		t.Fatalf("expected tenant eviction, got %d", got)
	}
	if err := p.SetPrefix("nobody", "s", "k", "n"); !errors.Is(err, ErrUnknownTenant) {
		t.Fatalf("unknown tenant set prefix should fail: %v", err)
	}
}

func TestPoolClosedAndContextCancel(t *testing.T) {
	p := newTestPool(t, 1, Tenant{ID: "a", Weight: 1}, Tenant{ID: "b", Weight: 1})
	if _, err := p.Acquire(context.Background(), "missing"); !errors.Is(err, ErrUnknownTenant) {
		t.Fatalf("expected ErrUnknownTenant, got %v", err)
	}
	hold, err := p.Acquire(context.Background(), "a")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := p.Acquire(ctx, "b"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected deadline while queued, got %v", err)
	}
	hold.Release()
	p.Close()
	if _, err := p.Acquire(context.Background(), "a"); !errors.Is(err, ErrPoolClosed) {
		t.Fatalf("expected ErrPoolClosed, got %v", err)
	}
	p.Close() // idempotent
}

func TestCoopConcurrentAcquireReleaseRace(t *testing.T) {
	p := newTestPool(t, 3, Tenant{ID: "a", Weight: 2}, Tenant{ID: "b", Owner: true, Weight: 1})
	defer p.Close()
	var admitted atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			id := "a"
			if i%5 == 0 {
				id = "b"
			}
			lease, err := p.Acquire(context.Background(), id)
			if err != nil {
				return
			}
			admitted.Add(1)
			time.Sleep(time.Millisecond)
			lease.Release()
		}(i)
	}
	wg.Wait()
	if admitted.Load() == 0 {
		t.Fatal("no concurrent leases admitted")
	}
	if st := p.Stats(); st.Active != 0 {
		t.Fatalf("leaked active leases: %+v", st)
	}
}
