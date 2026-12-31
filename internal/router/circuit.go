package router

import (
	"sync"
	"time"
)

// CircuitState is a half-open circuit breaker state.
type CircuitState string

const (
	CircuitClosed   CircuitState = "closed"
	CircuitOpen     CircuitState = "open"
	CircuitHalfOpen CircuitState = "half_open"
)

// CircuitBreaker protects the mesh from repeatedly hammering a failing node.
type CircuitBreaker struct {
	mu           sync.Mutex
	failures     map[string]int
	state        map[string]CircuitState
	openedAt     map[string]time.Time
	lastFailure  map[string]time.Time
	Threshold    int
	Cooldown     time.Duration
	HalfOpenMax  int
	halfOpenUsed map[string]int
}

// NewCircuitBreaker creates a breaker with conservative defaults.
func NewCircuitBreaker() *CircuitBreaker {
	return &CircuitBreaker{
		failures:     map[string]int{},
		state:        map[string]CircuitState{},
		openedAt:     map[string]time.Time{},
		lastFailure:  map[string]time.Time{},
		halfOpenUsed: map[string]int{},
		Threshold:    3,
		Cooldown:     15 * time.Second,
		HalfOpenMax:  1,
	}
}

// Allow reports whether a request may be attempted against nodeID. It
// transitions open -> half_open after cooldown.
func (c *CircuitBreaker) Allow(nodeID string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.state[nodeID]
	if st == CircuitOpen {
		if time.Since(c.openedAt[nodeID]) >= c.Cooldown {
			c.state[nodeID] = CircuitHalfOpen
			c.halfOpenUsed[nodeID] = 0
		} else {
			return false
		}
	}
	if c.state[nodeID] == CircuitHalfOpen {
		if c.halfOpenUsed[nodeID] >= c.HalfOpenMax {
			return false
		}
		c.halfOpenUsed[nodeID]++
	}
	return true
}

// ReleaseProbe returns a half-open probe slot when an allowed request is
// canceled or skipped before observing an upstream outcome, preventing a
// single canceled probe from permanently wedging the circuit in half_open.
func (c *CircuitBreaker) ReleaseProbe(nodeID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state[nodeID] == CircuitHalfOpen && c.halfOpenUsed[nodeID] > 0 {
		c.halfOpenUsed[nodeID]--
	}
}

// RecordSuccess closes the circuit after a successful probe.
func (c *CircuitBreaker) RecordSuccess(nodeID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failures[nodeID] = 0
	c.state[nodeID] = CircuitClosed
	delete(c.openedAt, nodeID)
	delete(c.halfOpenUsed, nodeID)
}

// RecordFailure bumps failures and opens the circuit at threshold.
func (c *CircuitBreaker) RecordFailure(nodeID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failures[nodeID]++
	c.lastFailure[nodeID] = time.Now()
	if c.state[nodeID] == CircuitHalfOpen || c.failures[nodeID] >= c.Threshold {
		c.state[nodeID] = CircuitOpen
		c.openedAt[nodeID] = time.Now()
		delete(c.halfOpenUsed, nodeID)
	}
}

// State returns the current state for a node.
func (c *CircuitBreaker) State(nodeID string) CircuitState {
	c.mu.Lock()
	defer c.mu.Unlock()
	if st, ok := c.state[nodeID]; ok {
		if st == CircuitOpen && time.Since(c.openedAt[nodeID]) >= c.Cooldown {
			return CircuitHalfOpen
		}
		return st
	}
	return CircuitClosed
}

// Snapshot returns per-node breaker state.
func (c *CircuitBreaker) Snapshot() map[string]CircuitSnapshot {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make(map[string]CircuitSnapshot, len(c.state))
	for id, st := range c.state {
		eff := st
		if st == CircuitOpen && time.Since(c.openedAt[id]) >= c.Cooldown {
			eff = CircuitHalfOpen
		}
		out[id] = CircuitSnapshot{
			State:    eff,
			Failures: c.failures[id],
			OpenedAt: c.openedAt[id],
		}
	}
	return out
}

// CircuitSnapshot is a JSON view of one breaker.
type CircuitSnapshot struct {
	State    CircuitState `json:"state"`
	Failures int          `json:"failures"`
	OpenedAt time.Time    `json:"opened_at,omitempty"`
}
