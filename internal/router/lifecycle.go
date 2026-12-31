package router

import (
	"context"
	"sync"
	"time"
)

// RequestHooks lets the daemon wire router request lifecycle events into the
// engine supervisor (BeginRequest / EndRequest / MarkUsed). This protects
// active streaming requests and pinned P0 models from LRU eviction and lets a
// draining/re-sharding daemon observe in-flight work. All callbacks are
// optional, invoked synchronously on the request path, and must be
// non-blocking and race-safe.
type RequestHooks struct {
	// BeginRequest is called once when a request begins using a model.
	BeginRequest func(modelID string)
	// EndRequest is called exactly once when the request completes, fails, or
	// is canceled, including after a streaming response finishes or aborts.
	EndRequest func(modelID string)
	// MarkUsed refreshes LRU recency for a model.
	MarkUsed func(modelID string)
}

// InFlightTracker tracks active requests/streams per backend node and model so
// graceful drain, re-sharding, and eviction can stop routing new work to a
// backend and wait a bounded grace period for active streams to finish before
// stopping its worker.
type InFlightTracker struct {
	mu       sync.Mutex
	byNode   map[string]int
	byModel  map[string]int
	draining map[string]bool
	active   int
}

// NewInFlightTracker returns an empty in-flight request tracker.
func NewInFlightTracker() *InFlightTracker {
	return &InFlightTracker{
		byNode:   map[string]int{},
		byModel:  map[string]int{},
		draining: map[string]bool{},
	}
}

func (t *InFlightTracker) ensureLocked() {
	if t.byNode == nil {
		t.byNode = map[string]int{}
	}
	if t.byModel == nil {
		t.byModel = map[string]int{}
	}
	if t.draining == nil {
		t.draining = map[string]bool{}
	}
}

// Begin records the start of an in-flight request/stream for a model and node.
func (t *InFlightTracker) Begin(modelID, nodeID string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ensureLocked()
	t.active++
	if nodeID != "" {
		t.byNode[nodeID]++
	}
	if modelID != "" {
		t.byModel[modelID]++
	}
}

// End records completion of a previously begun request/stream. Extra End calls
// are ignored safely so error paths can never drive counters negative.
func (t *InFlightTracker) End(modelID, nodeID string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ensureLocked()
	if t.active > 0 {
		t.active--
	}
	if nodeID != "" && t.byNode[nodeID] > 0 {
		t.byNode[nodeID]--
		if t.byNode[nodeID] == 0 {
			delete(t.byNode, nodeID)
		}
	}
	if modelID != "" && t.byModel[modelID] > 0 {
		t.byModel[modelID]--
		if t.byModel[modelID] == 0 {
			delete(t.byModel, modelID)
		}
	}
}

// Active returns the total number of in-flight requests/streams.
func (t *InFlightTracker) Active() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.active
}

// ActiveStreams is an alias for Active, used by graceful-drain callers.
func (t *InFlightTracker) ActiveStreams() int { return t.Active() }

// ActiveForNode returns the number of in-flight requests/streams on a backend.
func (t *InFlightTracker) ActiveForNode(nodeID string) int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.byNode[nodeID]
}

// ActiveForModel returns the number of in-flight requests/streams for a model.
func (t *InFlightTracker) ActiveForModel(modelID string) int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.byModel[modelID]
}

// SetDraining marks or unmarks a backend node as draining. While draining, the
// router stops selecting the node for new requests; existing in-flight
// requests continue to completion.
func (t *InFlightTracker) SetDraining(nodeID string, draining bool) {
	if t == nil || nodeID == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ensureLocked()
	if draining {
		t.draining[nodeID] = true
	} else {
		delete(t.draining, nodeID)
	}
}

// IsDraining reports whether a backend node has been marked draining.
func (t *InFlightTracker) IsDraining(nodeID string) bool {
	if t == nil || nodeID == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.draining[nodeID]
}

// Snapshot returns a race-safe diagnostic snapshot of in-flight state.
func (t *InFlightTracker) Snapshot() map[string]any {
	if t == nil {
		return map[string]any{"active": 0, "by_node": map[string]int{}, "by_model": map[string]int{}, "draining": []string{}}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	byNode := make(map[string]int, len(t.byNode))
	for k, v := range t.byNode {
		byNode[k] = v
	}
	byModel := make(map[string]int, len(t.byModel))
	for k, v := range t.byModel {
		byModel[k] = v
	}
	draining := make([]string, 0, len(t.draining))
	for k, v := range t.draining {
		if v {
			draining = append(draining, k)
		}
	}
	return map[string]any{
		"active":   t.active,
		"by_node":  byNode,
		"by_model": byModel,
		"draining": draining,
	}
}

// WaitInFlight waits until every active request/stream completes or ctx is
// canceled/expires. It returns nil when drained, or ctx.Err() on timeout.
func (t *InFlightTracker) WaitInFlight(ctx context.Context) error {
	if t == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	for {
		if t.Active() == 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// WaitInFlightForNode waits until active requests/streams on nodeID complete or
// ctx expires.
func (t *InFlightTracker) WaitInFlightForNode(ctx context.Context, nodeID string) error {
	if t == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	for {
		if t.ActiveForNode(nodeID) == 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// DrainGraceful stops routing new work to nodeID and waits up to grace for its
// active requests/streams to complete. It returns nil once drained or the
// context error if the grace period expires.
func (t *InFlightTracker) DrainGraceful(ctx context.Context, nodeID string) error {
	t.SetDraining(nodeID, true)
	err := t.WaitInFlightForNode(ctx, nodeID)
	if err == nil {
		// Keep the node marked draining: caller decides when it is safe to
		// re-advertise or stop the worker.
		return nil
	}
	return err
}
