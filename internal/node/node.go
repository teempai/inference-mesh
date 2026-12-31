// Package node implements zero-trust node enrollment, quarantine/approval state
// transitions, and hardware/link metadata for inference-mesh.
package node

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// State is the lifecycle state of a mesh node.
type State string

const (
	StateQuarantined State = "quarantined"
	StateApproved    State = "approved"
	StateDraining    State = "draining"
	StateOffline     State = "offline"
)

// Sentinel errors.
var (
	ErrNotFound        = errors.New("node not found")
	ErrNotApproved     = errors.New("node is not approved")
	ErrAlreadyExists   = errors.New("node already exists")
	ErrInvalidArgument = errors.New("invalid node argument")
)

// Hardware describes probed device capabilities and budgets.
type Hardware struct {
	CPU                string  `json:"cpu"`
	Arch               string  `json:"arch"`
	OS                 string  `json:"os"`
	RAMTotalGB         float64 `json:"ram_total_gb"`
	RAMFreeGB          float64 `json:"ram_free_gb"`
	VRAMTotalGB        float64 `json:"vram_total_gb"`
	VRAMFreeGB         float64 `json:"vram_free_gb"`
	UnifiedMemory      bool    `json:"unified_memory"`
	MemoryBandwidthGBs float64 `json:"memory_bandwidth_gbs"`
	DiskTotalGB        float64 `json:"disk_total_gb"`
	DiskFreeGB         float64 `json:"disk_free_gb"`
	DiskBudgetGB       float64 `json:"disk_budget_gb"`
	MaxDiskGB          float64 `json:"max_disk_gb"`
	AutoDownload       bool    `json:"auto_download"`
	BatteryPct         float64 `json:"battery_pct,omitempty"`
	OnBattery          bool    `json:"on_battery,omitempty"`
	LidClosed          bool    `json:"lid_closed,omitempty"`
}

// Link describes a pairwise link to another node.
type Link struct {
	PeerID         string  `json:"peer_id"`
	Kind           string  `json:"kind"` // rdma, 10gbe, 1gbe, wifi, mesh_vpn
	RTTMs          float64 `json:"rtt_ms"`
	ThroughputGbps float64 `json:"throughput_gbps"`
}

// IsFastInterconnect reports whether the link is suitable for tensor/expert
// parallelism sharding.
func (l Link) IsFastInterconnect() bool {
	switch strings.ToLower(l.Kind) {
	case "rdma", "10gbe":
		return l.ThroughputGbps >= 8 || l.Kind == "rdma"
	}
	return false
}

// Node is a mesh member.
type Node struct {
	ID               string   `json:"id"`
	Name             string   `json:"name,omitempty"`
	Address          string   `json:"address,omitempty"`
	State            State    `json:"state"`
	Role             string   `json:"role,omitempty"`
	Tags             []string `json:"tags"`
	Hardware         Hardware `json:"hardware"`
	Runtimes         []string `json:"runtimes"`
	DownloadedModels []string `json:"downloaded_models,omitempty"`
	LoadedModels     []string `json:"loaded_models,omitempty"`
	// ModelPaths persists resolved local model artifact paths keyed by canonical
	// model ID (e.g. a .gguf file path for llama-server or an HF snapshot dir
	// for vllm-mlx/mlx-lm) so managed engine launches work without manual flags.
	ModelPaths       map[string]string `json:"model_paths,omitempty"`
	Links            []Link            `json:"links,omitempty"`
	QuarantineReason string            `json:"quarantine_reason,omitempty"`
	DrainReason      string            `json:"drain_reason,omitempty"`
	JoinedAt         time.Time         `json:"joined_at"`
	ApprovedAt       *time.Time        `json:"approved_at,omitempty"`
	LastSeen         time.Time         `json:"last_seen"`
}

// Clone returns a deep copy of the node.
func (n Node) Clone() Node {
	c := n
	c.Tags = append([]string(nil), n.Tags...)
	c.Runtimes = append([]string(nil), n.Runtimes...)
	c.DownloadedModels = append([]string(nil), n.DownloadedModels...)
	c.LoadedModels = append([]string(nil), n.LoadedModels...)
	if n.ModelPaths != nil {
		c.ModelPaths = make(map[string]string, len(n.ModelPaths))
		for k, v := range n.ModelPaths {
			c.ModelPaths[k] = v
		}
	}
	c.Links = append([]Link(nil), n.Links...)
	if n.ApprovedAt != nil {
		t := *n.ApprovedAt
		c.ApprovedAt = &t
	}
	return c
}

// HasTag reports whether the node has the given tag.
func (n Node) HasTag(tag string) bool {
	for _, t := range n.Tags {
		if t == tag {
			return true
		}
	}
	return false
}

// HasTags reports whether the node has every required tag.
func (n Node) HasTags(required []string) bool {
	for _, r := range required {
		if !n.HasTag(r) {
			return false
		}
	}
	return true
}

// HasRuntime reports whether the runtime is reported by the node.
func (n Node) HasRuntime(name string) bool {
	for _, r := range n.Runtimes {
		if strings.EqualFold(r, name) {
			return true
		}
	}
	return false
}

// HasModelDownloaded reports whether the model is present locally.
func (n Node) HasModelDownloaded(model string) bool {
	for _, m := range n.DownloadedModels {
		if m == model {
			return true
		}
	}
	return false
}

// ResolveArtifactPath returns the persisted local artifact path for modelID.
func (n Node) ResolveArtifactPath(modelID string) (string, bool) {
	if len(n.ModelPaths) == 0 {
		return "", false
	}
	p, ok := n.ModelPaths[strings.TrimSpace(modelID)]
	if !ok || strings.TrimSpace(p) == "" {
		return "", false
	}
	return p, true
}

// HasLocalArtifactPath reports whether a resolved local artifact path is
// persisted for modelID.
func (n Node) HasLocalArtifactPath(modelID string) bool {
	_, ok := n.ResolveArtifactPath(modelID)
	return ok
}

// IsModelLoaded reports whether the model is currently loaded.
func (n Node) IsModelLoaded(model string) bool {
	for _, m := range n.LoadedModels {
		if m == model {
			return true
		}
	}
	return false
}

// UsableMemoryGB returns currently usable accelerator/unified memory.
func (n Node) UsableMemoryGB() float64 {
	h := n.Hardware
	if h.UnifiedMemory {
		if h.RAMFreeGB > 0 {
			return h.RAMFreeGB
		}
		return h.VRAMFreeGB
	}
	if h.VRAMFreeGB > 0 {
		return h.VRAMFreeGB
	}
	if h.VRAMTotalGB > 0 {
		return 0
	}
	// CPU-only node: use a conservative fraction of free RAM.
	return h.RAMFreeGB * 0.5
}

// Eligible reports whether a node can serve inference traffic at all.
func (n Node) Eligible() bool {
	return n.State == StateApproved
}

// Manager maintains the fleet membership registry safely across goroutines.
type Manager struct {
	mu    sync.RWMutex
	nodes map[string]*Node
	now   func() time.Time
}

// NewManager creates an empty node manager.
func NewManager() *Manager {
	return &Manager{nodes: make(map[string]*Node), now: time.Now}
}

// SetClock overrides the clock (for tests).
func (m *Manager) SetClock(fn func() time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.now = fn
}

// Enroll registers a new node in quarantined state. Nodes can never join as
// approved; zero-trust requires explicit approval with tags.
func (m *Manager) Enroll(n Node) (*Node, error) {
	if strings.TrimSpace(n.ID) == "" {
		return nil, fmt.Errorf("%w: node id is required", ErrInvalidArgument)
	}
	if n.Address != "" {
		if err := policy.ValidateAddress(n.Address); err != nil {
			return nil, err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.nodes[n.ID]; exists {
		return nil, fmt.Errorf("%w: %s", ErrAlreadyExists, n.ID)
	}
	now := m.now().UTC()
	n.State = StateQuarantined
	n.Tags = normalizeTags(n.Tags)
	// Quarantined nodes never carry approval tags.
	n.Tags = removeTag(n.Tags, "approved")
	n.ApprovedAt = nil
	n.JoinedAt = now
	n.LastSeen = now
	n.QuarantineReason = "awaiting_admin_approval"
	cp := n.Clone()
	m.nodes[n.ID] = &cp
	out := cp.Clone()
	return &out, nil
}

// Approve moves a node from quarantined/draining to approved and attaches
// admin-supplied tags. "local" and "approved" tags are always enforced.
func (m *Manager) Approve(id string, tags []string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	merged := append([]string{}, tags...)
	merged = append(merged, "local", "approved")
	n.Tags = normalizeTags(merged)
	n.State = StateApproved
	n.QuarantineReason = ""
	n.DrainReason = ""
	now := m.now().UTC()
	n.ApprovedAt = &now
	n.LastSeen = now
	out := n.Clone()
	return &out, nil
}

// Revoke removes approval and returns the node to quarantine.
func (m *Manager) Revoke(id string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.State = StateQuarantined
	n.Tags = removeTag(removeTag(n.Tags, "approved"), "low_latency")
	n.ApprovedAt = nil
	n.QuarantineReason = "revoked"
	n.DrainReason = ""
	out := n.Clone()
	return &out, nil
}

// Drain gracefully stops scheduling new work to an approved node.
func (m *Manager) Drain(id, reason string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	if n.State != StateApproved && n.State != StateDraining {
		return nil, fmt.Errorf("%w: %s is %s; approve it before draining", ErrNotApproved, id, n.State)
	}
	n.State = StateDraining
	if reason == "" {
		reason = "manual"
	}
	n.DrainReason = reason
	out := n.Clone()
	return &out, nil
}

// Undrain returns a draining node to approved state.
func (m *Manager) Undrain(id string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	if n.State == StateQuarantined || n.State == StateOffline {
		return nil, fmt.Errorf("%w: %s is %s; approve it before undraining", ErrNotApproved, id, n.State)
	}
	n.State = StateApproved
	n.DrainReason = ""
	out := n.Clone()
	return &out, nil
}

// UpdateRole updates a node's assigned placement role (used by `mesh apply`)
// without altering its trust state, tags, approval, or lifecycle status.
func (m *Manager) UpdateRole(id, role string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.Role = strings.TrimSpace(role)
	n.LastSeen = m.now().UTC()
	out := n.Clone()
	return &out, nil
}

// Leave marks a node offline when it leaves the mesh.
func (m *Manager) Leave(id string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.State = StateOffline
	n.DrainReason = "left"
	out := n.Clone()
	return &out, nil
}

// Quarantine forces a node into quarantine with a reason.
func (m *Manager) Quarantine(id, reason string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.State = StateQuarantined
	n.Tags = removeTag(n.Tags, "approved")
	n.ApprovedAt = nil
	if reason == "" {
		reason = "quarantined"
	}
	n.QuarantineReason = reason
	out := n.Clone()
	return &out, nil
}

// ConformanceResult records the outcome of a runtime conformance probe. A
// failed probe quarantines the node fail-closed.
func (m *Manager) ConformanceResult(id string, passed bool, detail string) (*Node, error) {
	if passed {
		m.mu.Lock()
		defer m.mu.Unlock()
		n, ok := m.nodes[id]
		if !ok {
			return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
		}
		n.LastSeen = m.now().UTC()
		if n.QuarantineReason == "conformance_failed" && n.State == StateApproved {
			n.QuarantineReason = ""
		}
		out := n.Clone()
		return &out, nil
	}
	reason := "conformance_failed"
	if detail != "" {
		reason = "conformance_failed: " + detail
	}
	return m.Quarantine(id, reason)
}

// Heartbeat updates live telemetry/runtime metadata for a node.
func (m *Manager) Heartbeat(id string, hw Hardware, runtimes []string) (*Node, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.Hardware = hw
	n.Runtimes = normalizeTags(runtimes)
	n.LastSeen = m.now().UTC()
	out := n.Clone()
	return &out, nil
}

// SetLoadedModels updates the currently loaded model list.
func (m *Manager) SetLoadedModels(id string, models []string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.LoadedModels = append([]string(nil), models...)
	return nil
}

// SetDownloadedModels updates the persisted on-disk downloaded model list.
func (m *Manager) SetDownloadedModels(id string, models []string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.DownloadedModels = append([]string(nil), models...)
	return nil
}

// SetModelPath persists a resolved local artifact path for modelID on node id.
// Empty model IDs or paths are rejected fail-closed.
func (m *Manager) SetModelPath(id, modelID, path string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	mid := strings.TrimSpace(modelID)
	p := strings.TrimSpace(path)
	if mid == "" || p == "" || strings.ContainsRune(p, 0) {
		return fmt.Errorf("%w: model id and artifact path must be non-empty and NUL-free", ErrInvalidArgument)
	}
	if n.ModelPaths == nil {
		n.ModelPaths = map[string]string{}
	}
	n.ModelPaths[mid] = filepath.Clean(p)
	n.LastSeen = m.now().UTC()
	return nil
}

// SetModelPaths replaces all persisted local artifact paths for node id.
func (m *Manager) SetModelPaths(id string, paths map[string]string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	clean := make(map[string]string, len(paths))
	for mid, p := range paths {
		k := strings.TrimSpace(mid)
		v := strings.TrimSpace(p)
		if k == "" || v == "" || strings.ContainsRune(v, 0) {
			return fmt.Errorf("%w: model id and artifact path must be non-empty and NUL-free", ErrInvalidArgument)
		}
		clean[k] = filepath.Clean(v)
	}
	n.ModelPaths = clean
	return nil
}

// ResolveArtifactPath returns the persisted local artifact path for modelID on
// node id.
func (m *Manager) ResolveArtifactPath(id, modelID string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, ok := m.nodes[id]
	if !ok {
		return "", false
	}
	return n.ResolveArtifactPath(modelID)
}

// SetLinks updates measured inter-node links for a node.
func (m *Manager) SetLinks(id string, links []Link) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[id]
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotFound, id)
	}
	n.Links = append([]Link(nil), links...)
	return nil
}

// Get returns a copy of a node.
func (m *Manager) Get(id string) (Node, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, ok := m.nodes[id]
	if !ok {
		return Node{}, false
	}
	return n.Clone(), true
}

// List returns copies of all nodes sorted by ID.
func (m *Manager) List() []Node {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]Node, 0, len(m.nodes))
	for _, n := range m.nodes {
		out = append(out, n.Clone())
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// ApprovedOnline returns approved nodes that are neither draining nor offline.
func (m *Manager) ApprovedOnline() []Node {
	all := m.List()
	out := make([]Node, 0, len(all))
	for _, n := range all {
		if n.State == StateApproved {
			out = append(out, n)
		}
	}
	return out
}

// Snapshot is an alias for List.
func (m *Manager) Snapshot() []Node { return m.List() }

// CountByState returns node counts per state.
func (m *Manager) CountByState() map[string]int {
	out := map[string]int{
		string(StateQuarantined): 0,
		string(StateApproved):    0,
		string(StateDraining):    0,
		string(StateOffline):     0,
	}
	for _, n := range m.List() {
		out[string(n.State)]++
	}
	return out
}

// StateFile is the persisted fleet state format.
type StateFile struct {
	SchemaVersion int       `json:"schema_version"`
	Nodes         []Node    `json:"nodes"`
	SavedAt       time.Time `json:"saved_at"`
}

// SaveState persists nodes atomically with 0600 permissions.
func (m *Manager) SaveState(path string) error {
	if path == "" {
		return errors.New("empty state path")
	}
	nodes := m.List()
	st := StateFile{SchemaVersion: 1, Nodes: nodes, SavedAt: time.Now().UTC()}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(dir, ".state-*.tmp")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	committed := false
	defer func() {
		_ = tmpFile.Close()
		if !committed {
			_ = os.Remove(tmp)
		}
	}()
	if err := tmpFile.Chmod(0o600); err != nil {
		return err
	}
	if _, err := tmpFile.Write(append(b, '\n')); err != nil {
		return err
	}
	if err := tmpFile.Sync(); err != nil {
		return err
	}
	if err := tmpFile.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	committed = true
	return nil
}

// LoadState replaces the manager contents from a persisted state file.
func (m *Manager) LoadState(path string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var st StateFile
	if err := json.Unmarshal(b, &st); err != nil {
		return fmt.Errorf("parse state file: %w", err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nodes = make(map[string]*Node, len(st.Nodes))
	for i := range st.Nodes {
		n := st.Nodes[i].Clone()
		if n.Tags == nil {
			n.Tags = []string{}
		}
		m.nodes[n.ID] = &n
	}
	return nil
}

func normalizeTags(tags []string) []string {
	if len(tags) == 0 {
		return []string{}
	}
	seen := map[string]bool{}
	out := make([]string, 0, len(tags))
	for _, t := range tags {
		t = strings.TrimSpace(strings.ToLower(t))
		if t == "" || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}

func removeTag(tags []string, tag string) []string {
	out := make([]string, 0, len(tags))
	for _, t := range tags {
		if t != tag {
			out = append(out, t)
		}
	}
	sort.Strings(out)
	return out
}
