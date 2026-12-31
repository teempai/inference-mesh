package router

import (
	"sort"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/planner"
)

// NodeView is the router-facing projection of a mesh node. Only nodes in
// StateApproved with Quarantined=false and Healthy=true may receive traffic.
type NodeView struct {
	ID             string   `json:"id"`
	URL            string   `json:"url,omitempty"`
	State          string   `json:"state"`
	Quarantined    bool     `json:"quarantined"`
	Tags           []string `json:"tags,omitempty"`
	Roles          []string `json:"roles,omitempty"`
	Capabilities   []string `json:"capabilities,omitempty"`
	Models         []string `json:"models,omitempty"`
	Runtime        string   `json:"runtime,omitempty"`
	Healthy        bool     `json:"healthy"`
	OwnerBusy      bool     `json:"owner_busy,omitempty"`
	MemoryGB       float64  `json:"memory_gb,omitempty"`
	BandwidthGBs   float64  `json:"bandwidth_gbs,omitempty"`
	ActiveRequests int      `json:"active_requests,omitempty"`
	QueueDepth     int      `json:"queue_depth,omitempty"`
}

// Eligible reports whether the node may receive inference traffic.
func (n NodeView) Eligible() bool {
	return n.State == "approved" && !n.Quarantined && n.Healthy && !n.OwnerBusy && n.URL != ""
}

// RunnableModel describes a model that the live approved fleet can run.
type RunnableModel struct {
	ID                 string                  `json:"id"`
	DisplayName        string                  `json:"display_name,omitempty"`
	Capabilities       []string                `json:"capabilities,omitempty"`
	Roles              []string                `json:"roles,omitempty"`
	ContextLength      int                     `json:"context_length,omitempty"`
	Quantization       string                  `json:"quantization,omitempty"`
	Runtime            string                  `json:"runtime,omitempty"`
	RequiredMemoryGB   float64                 `json:"required_memory_gb"`
	EstimatedTokPerSec float64                 `json:"estimated_tok_per_sec"`
	Strategy           string                  `json:"strategy"`
	EligibleNodes      []string                `json:"eligible_nodes"`
	Replicas           int                     `json:"replicas,omitempty"`
	ReplicaGroups      []planner.ReplicaGroup  `json:"replica_groups,omitempty"`
	LayerSplits        []planner.PipelineStage `json:"layer_splits,omitempty"`
	DiskRequirementGB  float64                 `json:"disk_requirement_gb"`
	Downloaded         bool                    `json:"downloaded"`
	Loaded             bool                    `json:"loaded"`
}

// CapabilitySummary is a resolved logical capability.
type CapabilitySummary struct {
	Name         string   `json:"name"`
	Available    bool     `json:"available"`
	Models       []string `json:"models,omitempty"`
	RequiredTags []string `json:"required_tags,omitempty"`
	Nodes        []string `json:"nodes,omitempty"`
	Default      bool     `json:"default,omitempty"`
}

// FleetSnapshot is the atomic view of the live mesh consumed by the router.
type FleetSnapshot struct {
	Nodes        []NodeView                   `json:"nodes"`
	Runnable     []RunnableModel              `json:"runnable"`
	Capabilities map[string]CapabilitySummary `json:"capabilities"`
	GeneratedAt  time.Time                    `json:"generated_at"`
}

// FleetProvider supplies live fleet snapshots to the router so callers can
// swap in richer placement providers without changing router code.
type FleetProvider interface {
	Snapshot() FleetSnapshot
}

// StaticProvider is a thread-safe in-memory provider used by tests, the CLI
// daemon fallback, and embedding scenarios.
type StaticProvider struct {
	mu   sync.RWMutex
	snap FleetSnapshot
}

// NewStaticProvider creates a provider with an initial snapshot.
func NewStaticProvider(snap FleetSnapshot) *StaticProvider {
	p := &StaticProvider{}
	p.Set(snap)
	return p
}

// Set replaces the snapshot atomically.
func (p *StaticProvider) Set(snap FleetSnapshot) {
	if snap.GeneratedAt.IsZero() {
		snap.GeneratedAt = time.Now().UTC()
	}
	p.mu.Lock()
	p.snap = cloneSnapshot(snap)
	p.mu.Unlock()
}

// Snapshot returns a defensive copy.
func (p *StaticProvider) Snapshot() FleetSnapshot {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return cloneSnapshot(p.snap)
}

func cloneSnapshot(s FleetSnapshot) FleetSnapshot {
	out := s
	out.Nodes = append([]NodeView(nil), s.Nodes...)
	for i := range out.Nodes {
		out.Nodes[i].Tags = append([]string(nil), s.Nodes[i].Tags...)
		out.Nodes[i].Roles = append([]string(nil), s.Nodes[i].Roles...)
		out.Nodes[i].Capabilities = append([]string(nil), s.Nodes[i].Capabilities...)
		out.Nodes[i].Models = append([]string(nil), s.Nodes[i].Models...)
	}
	out.Runnable = append([]RunnableModel(nil), s.Runnable...)
	for i := range out.Runnable {
		out.Runnable[i].Capabilities = append([]string(nil), s.Runnable[i].Capabilities...)
		out.Runnable[i].Roles = append([]string(nil), s.Runnable[i].Roles...)
		out.Runnable[i].EligibleNodes = append([]string(nil), s.Runnable[i].EligibleNodes...)
		out.Runnable[i].ReplicaGroups = append([]planner.ReplicaGroup(nil), s.Runnable[i].ReplicaGroups...)
		out.Runnable[i].LayerSplits = append([]planner.PipelineStage(nil), s.Runnable[i].LayerSplits...)
	}
	if s.Capabilities != nil {
		out.Capabilities = make(map[string]CapabilitySummary, len(s.Capabilities))
		for k, v := range s.Capabilities {
			v.Models = append([]string(nil), v.Models...)
			v.RequiredTags = append([]string(nil), v.RequiredTags...)
			v.Nodes = append([]string(nil), v.Nodes...)
			out.Capabilities[k] = v
		}
	}
	return out
}

// ResolveCapabilities derives capability availability from a snapshot and
// policy, filling in any missing summary entries deterministically.
func ResolveCapabilities(p *Policy, snap FleetSnapshot) []CapabilitySummary {
	names := map[string]struct{}{}
	if p != nil {
		for n := range p.Capabilities {
			names[n] = struct{}{}
		}
		for _, lane := range p.Lanes {
			if lane.DefaultCapability != "" {
				names[lane.DefaultCapability] = struct{}{}
			}
			for _, c := range lane.AllowedCapabilities {
				names[c] = struct{}{}
			}
		}
	}
	for n := range snap.Capabilities {
		names[n] = struct{}{}
	}
	for _, m := range snap.Runnable {
		for _, c := range m.Capabilities {
			names[c] = struct{}{}
		}
	}
	out := make([]CapabilitySummary, 0, len(names))
	for name := range names {
		sum, ok := snap.Capabilities[name]
		if !ok {
			sum = CapabilitySummary{Name: name}
		}
		sum.Name = name
		if p != nil {
			if cp, exists := p.Capabilities[name]; exists {
				sum.RequiredTags = append([]string(nil), cp.RequireTags...)
				// Recompute availability fail-closed from live nodes.
				var nodes []string
				for _, n := range snap.Nodes {
					if !n.Eligible() || !ContainsTags(n.Tags, cp.RequireTags) {
						continue
					}
					if name != "auto" && !supportsCapability(n, name) {
						continue
					}
					nodes = append(nodes, n.ID)
				}
				sum.Nodes = uniqueSorted(nodes)
				mSet := map[string]struct{}{}
				for _, m := range snap.Runnable {
					if containsString(m.Capabilities, name) || name == "auto" {
						for _, en := range m.EligibleNodes {
							if containsString(sum.Nodes, en) {
								mSet[m.ID] = struct{}{}
								break
							}
						}
					}
				}
				for _, n := range snap.Nodes {
					if containsString(sum.Nodes, n.ID) && name != "auto" && containsString(n.Capabilities, name) {
						for _, m := range n.Models {
							mSet[m] = struct{}{}
						}
					}
				}
				sum.Models = uniqueSortedKeys(mSet)
				sum.Available = len(sum.Nodes) > 0 && (name == "auto" || len(sum.Models) > 0 || capabilityNodeOnly(snap, sum.Nodes, name))
			}
		}
		if sum.Models == nil {
			sum.Models = []string{}
		}
		if sum.Nodes == nil {
			sum.Nodes = []string{}
		}
		if sum.RequiredTags == nil {
			sum.RequiredTags = []string{}
		}
		out = append(out, sum)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func capabilityNodeOnly(snap FleetSnapshot, nodes []string, capability string) bool {
	if len(snap.Runnable) == 0 && len(nodes) > 0 {
		return true
	}
	return false
}

func supportsCapability(n NodeView, capability string) bool {
	if capability == "" || capability == "auto" {
		return true
	}
	if containsString(n.Capabilities, capability) {
		return true
	}
	// Nodes may advertise models that map to capabilities via the catalog.
	return false
}

func containsString(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

func uniqueSorted(xs []string) []string {
	if len(xs) == 0 {
		return []string{}
	}
	set := map[string]struct{}{}
	for _, x := range xs {
		set[x] = struct{}{}
	}
	out := make([]string, 0, len(set))
	for x := range set {
		out = append(out, x)
	}
	sort.Strings(out)
	return out
}

func uniqueSortedKeys(m map[string]struct{}) []string {
	if len(m) == 0 {
		return []string{}
	}
	out := make([]string, 0, len(m))
	for x := range m {
		out = append(out, x)
	}
	sort.Strings(out)
	return out
}
