package router

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"sync"
	"time"
)

// PrefixEntry is one cached prompt-prefix affinity record.
type PrefixEntry struct {
	Key       string    `json:"key"`
	NodeID    string    `json:"node_id"`
	Hits      uint64    `json:"hits"`
	UpdatedAt time.Time `json:"updated_at"`
}

// PrefixStats reports prefix-cache routing effectiveness.
type PrefixStats struct {
	Entries    int     `json:"entries"`
	Hits       uint64  `json:"hits"`
	Misses     uint64  `json:"misses"`
	Evictions  uint64  `json:"evictions"`
	HitRate    float64 `json:"hit_rate"`
	MaxEntries int     `json:"max_entries"`
}

type prefixItem struct {
	key  string
	node string
	hits uint64
	at   time.Time
}

// PrefixTable is a bounded LRU affinity table mapping prompt prefix keys to
// the node that most recently served (and cached) that prefix.
type PrefixTable struct {
	mu      sync.Mutex
	max     int
	ttl     time.Duration
	order   *list.List
	items   map[string]*list.Element
	hits    uint64
	misses  uint64
	evicted uint64
}

// NewPrefixTable creates a bounded affinity table.
func NewPrefixTable(max int, ttl time.Duration) *PrefixTable {
	if max <= 0 {
		max = 1024
	}
	if ttl <= 0 {
		ttl = 30 * time.Minute
	}
	return &PrefixTable{
		max:   max,
		ttl:   ttl,
		order: list.New(),
		items: make(map[string]*list.Element, max),
	}
}

// Lookup returns the affinity node for key if present and not expired.
func (t *PrefixTable) Lookup(key string) (string, bool) {
	if key == "" {
		return "", false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	el, ok := t.items[key]
	if !ok {
		return "", false
	}
	it := el.Value.(*prefixItem)
	if t.ttl > 0 && time.Since(it.at) > t.ttl {
		t.removeElementLocked(el)
		return "", false
	}
	t.order.MoveToFront(el)
	return it.node, true
}

// Record stores/updates affinity for key -> node and returns whether the
// previous mapping pointed at a different node.
func (t *PrefixTable) Record(key, node string) (changed bool) {
	if key == "" || node == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	now := time.Now()
	if el, ok := t.items[key]; ok {
		it := el.Value.(*prefixItem)
		changed = it.node != node
		it.node = node
		it.at = now
		t.order.MoveToFront(el)
		return changed
	}
	// Evict oldest if over capacity.
	for t.order.Len() >= t.max {
		back := t.order.Back()
		if back == nil {
			break
		}
		t.removeElementLocked(back)
		t.evicted++
	}
	it := &prefixItem{key: key, node: node, at: now}
	el := t.order.PushFront(it)
	t.items[key] = el
	return false
}

func (t *PrefixTable) removeElementLocked(el *list.Element) {
	it := el.Value.(*prefixItem)
	delete(t.items, it.key)
	t.order.Remove(el)
}

// RecordFeedback consumes upstream cached_tokens feedback. When an existing
// affinity mapping was used for node but cachedTokens == 0 (while the prompt
// was non-trivial), the prefix is considered evicted and the mapping removed.
// It returns (hit, evicted).
func (t *PrefixTable) RecordFeedback(key, node string, cachedTokens, promptTokens int) (bool, bool) {
	if key == "" {
		return false, false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	el, ok := t.items[key]
	if ok {
		it := el.Value.(*prefixItem)
		if it.node == node {
			if cachedTokens > 0 {
				it.hits++
				it.at = time.Now()
				t.order.MoveToFront(el)
				t.hits++
				return true, false
			}
			// No cached tokens observed on an affinity hit: prefix cache was
			// evicted (or never present). Drop the stale mapping.
			t.removeElementLocked(el)
			t.evicted++
			t.misses++
			return false, true
		}
		// Node changed; refresh mapping.
		it.node = node
		it.at = time.Now()
		t.order.MoveToFront(el)
	}
	// No prior mapping.
	t.misses++
	if node != "" {
		// Record this node for future requests.
		t.recordLocked(key, node)
	}
	return false, false
}

func (t *PrefixTable) recordLocked(key, node string) {
	now := time.Now()
	if el, ok := t.items[key]; ok {
		it := el.Value.(*prefixItem)
		it.node = node
		it.at = now
		t.order.MoveToFront(el)
		return
	}
	for t.order.Len() >= t.max {
		back := t.order.Back()
		if back == nil {
			break
		}
		t.removeElementLocked(back)
		t.evicted++
	}
	it := &prefixItem{key: key, node: node, at: now}
	t.items[key] = t.order.PushFront(it)
}

// Evict removes an affinity mapping for key.
func (t *PrefixTable) Evict(key string) bool {
	if key == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	el, ok := t.items[key]
	if !ok {
		return false
	}
	t.removeElementLocked(el)
	t.evicted++
	return true
}

// Stats returns prefix cache statistics.
func (t *PrefixTable) Stats() PrefixStats {
	t.mu.Lock()
	defer t.mu.Unlock()
	total := t.hits + t.misses
	rate := 0.0
	if total > 0 {
		rate = float64(t.hits) / float64(total)
	}
	return PrefixStats{
		Entries:    len(t.items),
		Hits:       t.hits,
		Misses:     t.misses,
		Evictions:  t.evicted,
		HitRate:    rate,
		MaxEntries: t.max,
	}
}

// HashPromptPrefix builds a deterministic fallback prefix key from prompt text.
func HashPromptPrefix(text string) string {
	norm := strings.TrimSpace(text)
	if norm == "" {
		return ""
	}
	// Bound the hashed window; agents often reuse long system prompts.
	if len(norm) > 4096 {
		norm = norm[:4096]
	}
	sum := sha256.Sum256([]byte(norm))
	return "p:" + hex.EncodeToString(sum[:8])
}
