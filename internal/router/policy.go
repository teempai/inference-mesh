// Package router implements the local-only QoS and prefix-cache-aware HTTP
// router for inference-mesh.
package router

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/teempai/inference-mesh/internal/policy"
)

// Policy is the declarative mesh policy. Secrets are never stored here; they
// are supplied through environment variables or 0600 files.
type Policy struct {
	Version                  int                         `json:"version"`
	LocalOnly                bool                        `json:"local_only"`
	HeaderPrefix             string                      `json:"header_prefix"`
	AutoExposeRunnableModels bool                        `json:"auto_expose_runnable_models"`
	Scheduler                SchedulerPolicy             `json:"scheduler"`
	Lanes                    map[string]LanePolicy       `json:"lanes"`
	Capabilities             map[string]CapabilityPolicy `json:"capabilities"`
	Automation               *policy.AutomationConfig    `json:"automation,omitempty"`
	Safety                   *policy.SafetyConfig        `json:"safety,omitempty"`
	Overrides                *policy.OverridesConfig     `json:"overrides,omitempty"`
	Sidecars                 *policy.SidecarsConfig      `json:"sidecars,omitempty"`
	Nodes                    []NodeConfig                `json:"nodes,omitempty"`
	Listen                   string                      `json:"listen,omitempty"`
	MaxBodyBytes             int64                       `json:"max_body_bytes,omitempty"`
}

// EffectiveSidecars returns the sidecars config or disabled defaults.
func (p *Policy) EffectiveSidecars() policy.SidecarsConfig {
	def := policy.DefaultSidecars()
	if p == nil || p.Sidecars == nil {
		return def
	}
	s := *p.Sidecars
	if s.MaxVRAMFraction <= 0 || s.MaxVRAMFraction > 0.8 {
		s.MaxVRAMFraction = def.MaxVRAMFraction
	}
	if s.PinSidecars == nil {
		s.PinSidecars = def.PinSidecars
	}
	return s
}

// EffectiveAutomation returns the automation config or safe defaults.
func (p *Policy) EffectiveAutomation() policy.AutomationConfig {
	if p != nil && p.Automation != nil {
		return *p.Automation
	}
	return policy.DefaultAutomation()
}

// EffectiveSafety returns the safety config or safe defaults.
func (p *Policy) EffectiveSafety() policy.SafetyConfig {
	def := policy.DefaultSafety()
	if p == nil || p.Safety == nil {
		return def
	}
	s := *p.Safety
	if len(s.AllowedManagedRuntimes) == 0 {
		s.AllowedManagedRuntimes = def.AllowedManagedRuntimes
	}
	if s.MaxManagedProcesses <= 0 {
		s.MaxManagedProcesses = def.MaxManagedProcesses
	}
	return s
}

// ModelOverrideFor returns the manual override for a model ID if configured.
func (p *Policy) ModelOverrideFor(modelID string) (policy.ModelOverride, bool) {
	if p == nil || p.Overrides == nil || len(p.Overrides.Models) == 0 {
		return policy.ModelOverride{}, false
	}
	ov, ok := p.Overrides.Models[modelID]
	return ov, ok
}

// SchedulerPolicy tunes admission, deadlines and owner-first yielding.
type SchedulerPolicy struct {
	YieldP2WhenHighActive   bool    `json:"yield_p2_when_high_active"`
	InteractiveHoldMs       int     `json:"interactive_hold_ms"`
	MaxYieldHoldMs          int     `json:"max_yield_hold_ms"`
	P3MaxConcurrentFraction float64 `json:"p3_max_concurrent_fraction"`
	DefaultTimeoutS         float64 `json:"default_timeout_s"`
	MaxDeadlineMs           int     `json:"max_deadline_ms"`
	ChunkedPrefillTokens    int     `json:"chunked_prefill_tokens"`
	P0ReservedSlots         int     `json:"p0_reserved_slots"`
	MaxConcurrent           int     `json:"max_concurrent"`
}

// LanePolicy describes a QoS lane (P0..P3).
type LanePolicy struct {
	Priority            int      `json:"priority"`
	SubPriority         int      `json:"sub_priority"`
	DefaultCapability   string   `json:"default_capability"`
	AllowedCapabilities []string `json:"allowed_capabilities"`
	DefaultDeadlineMs   int      `json:"default_deadline_ms"`
	MaxDeadlineMs       int      `json:"max_deadline_ms"`
	SupersedeEnabled    bool     `json:"supersede_enabled"`
}

// CapabilityPolicy binds a logical capability to trust tags and placement
// preferences.
type CapabilityPolicy struct {
	RequireTags                 []string       `json:"require_tags"`
	PreferRoles                 []string       `json:"prefer_roles"`
	EnforcedParams              map[string]any `json:"enforced_params,omitempty"`
	CascadeEnabled              bool           `json:"cascade_enabled,omitempty"`
	CascadeEscalationCapability string         `json:"cascade_escalation_capability,omitempty"`
	AllowedModels               []string       `json:"allowed_models,omitempty"`
}

// NodeConfig is an explicit local/private-mesh backend declaration.
type NodeConfig struct {
	ID           string   `json:"id"`
	URL          string   `json:"url"`
	Tags         []string `json:"tags,omitempty"`
	Role         string   `json:"role,omitempty"`
	Runtime      string   `json:"runtime,omitempty"`
	MaxDiskGB    float64  `json:"max_disk_gb,omitempty"`
	AutoDownload *bool    `json:"auto_download,omitempty"`
}

// DefaultPolicy returns a conservative, strictly local-only default policy.
func DefaultPolicy() *Policy {
	return &Policy{
		Version:                  1,
		LocalOnly:                true,
		HeaderPrefix:             "X-QoS",
		AutoExposeRunnableModels: true,
		Scheduler: SchedulerPolicy{
			YieldP2WhenHighActive:   true,
			InteractiveHoldMs:       250,
			MaxYieldHoldMs:          15000,
			P3MaxConcurrentFraction: 0.5,
			DefaultTimeoutS:         300,
			MaxDeadlineMs:           300000,
			ChunkedPrefillTokens:    1024,
			P0ReservedSlots:         1,
			MaxConcurrent:           4,
		},
		Lanes: map[string]LanePolicy{
			"realtime": {
				Priority:            0,
				SubPriority:         0,
				DefaultCapability:   "fast",
				AllowedCapabilities: []string{"fast", "guard"},
				DefaultDeadlineMs:   1500,
				MaxDeadlineMs:       4000,
				SupersedeEnabled:    true,
			},
			"interactive": {
				Priority:            1,
				SubPriority:         10,
				DefaultCapability:   "reasoning",
				AllowedCapabilities: []string{"auto", "reasoning", "code", "fast", "vision"},
				SupersedeEnabled:    false,
			},
			"background": {
				Priority:            2,
				SubPriority:         20,
				DefaultCapability:   "reasoning",
				AllowedCapabilities: []string{"auto", "reasoning", "code", "fast"},
				SupersedeEnabled:    false,
			},
			"batch": {
				Priority:            3,
				SubPriority:         40,
				DefaultCapability:   "embed",
				AllowedCapabilities: []string{"embed", "fast"},
				SupersedeEnabled:    false,
			},
		},
		Capabilities: map[string]CapabilityPolicy{
			"reasoning": {
				RequireTags: []string{"local", "approved"},
				PreferRoles: []string{"high_ram_island", "gpu_node"},
			},
			"code": {
				RequireTags:                 []string{"local", "approved"},
				PreferRoles:                 []string{"gpu_node", "high_ram_island"},
				CascadeEnabled:              true,
				CascadeEscalationCapability: "reasoning",
			},
			"fast": {
				RequireTags:    []string{"local", "approved", "low_latency"},
				PreferRoles:    []string{"gpu_node", "high_ram_island"},
				EnforcedParams: map[string]any{"temperature": 0},
			},
			"embed": {
				RequireTags: []string{"local", "approved"},
				PreferRoles: []string{"gpu_node", "control_plane"},
			},
			"auto": {
				RequireTags: []string{"local", "approved"},
				PreferRoles: []string{"gpu_node", "high_ram_island", "control_plane"},
			},
			"vision": {
				RequireTags: []string{"local", "approved"},
				PreferRoles: []string{"gpu_node", "high_ram_island"},
			},
			"guard": {
				RequireTags: []string{"local", "approved"},
				PreferRoles: []string{"gpu_node", "control_plane"},
			},
		},
	}
}

// LoadPolicy reads and validates a policy file.
func LoadPolicy(path string) (*Policy, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read policy: %w", err)
	}
	return ParsePolicy(data)
}

// ParsePolicy parses and validates policy JSON.
func ParsePolicy(data []byte) (*Policy, error) {
	var p Policy
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&p); err != nil {
		return nil, fmt.Errorf("parse policy: %w", err)
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	p.ApplyDefaults()
	return &p, nil
}

// ApplyDefaults fills unset scheduler/lane values after validation.
func (p *Policy) ApplyDefaults() {
	if p.HeaderPrefix == "" {
		p.HeaderPrefix = "X-QoS"
	}
	if p.Version == 0 {
		p.Version = 1
	}
	def := DefaultPolicy()
	if p.Scheduler.MaxConcurrent <= 0 {
		p.Scheduler.MaxConcurrent = def.Scheduler.MaxConcurrent
	}
	if p.Scheduler.P0ReservedSlots < 0 {
		p.Scheduler.P0ReservedSlots = 0
	}
	if p.Scheduler.P0ReservedSlots > p.Scheduler.MaxConcurrent {
		p.Scheduler.P0ReservedSlots = p.Scheduler.MaxConcurrent
	}
	if p.Scheduler.DefaultTimeoutS <= 0 {
		p.Scheduler.DefaultTimeoutS = def.Scheduler.DefaultTimeoutS
	}
	if p.Scheduler.MaxDeadlineMs <= 0 {
		p.Scheduler.MaxDeadlineMs = def.Scheduler.MaxDeadlineMs
	}
	if p.Scheduler.ChunkedPrefillTokens <= 0 {
		p.Scheduler.ChunkedPrefillTokens = def.Scheduler.ChunkedPrefillTokens
	}
	for name, lane := range p.Lanes {
		if lane.DefaultCapability == "" {
			lane.DefaultCapability = "auto"
		}
		if lane.MaxDeadlineMs <= 0 {
			lane.MaxDeadlineMs = p.Scheduler.MaxDeadlineMs
		}
		if lane.DefaultDeadlineMs <= 0 || lane.DefaultDeadlineMs > lane.MaxDeadlineMs {
			lane.DefaultDeadlineMs = lane.MaxDeadlineMs
		}
		if len(lane.AllowedCapabilities) == 0 {
			lane.AllowedCapabilities = []string{lane.DefaultCapability}
		}
		p.Lanes[name] = lane
	}
	for name, cap := range p.Capabilities {
		if cap.RequireTags == nil {
			cap.RequireTags = []string{"local", "approved"}
			p.Capabilities[name] = cap
		}
	}
}

// Validate enforces the non-negotiable local-only invariant and structural
// sanity checks.
func (p *Policy) Validate() error {
	if !p.LocalOnly {
		return errors.New("policy.local_only must be true: cloud overflow is forbidden")
	}
	if len(p.Lanes) == 0 {
		return errors.New("policy.lanes must define at least one lane")
	}
	for name, lane := range p.Lanes {
		if lane.Priority < 0 || lane.Priority > 3 {
			return fmt.Errorf("lane %q priority must be within P0..P3", name)
		}
		if lane.MaxDeadlineMs < 0 || lane.DefaultDeadlineMs < 0 {
			return fmt.Errorf("lane %q deadlines must be non-negative", name)
		}
		if lane.DefaultCapability != "" {
			if _, ok := p.Capabilities[lane.DefaultCapability]; !ok && lane.DefaultCapability != "auto" {
				return fmt.Errorf("lane %q default_capability %q is not defined", name, lane.DefaultCapability)
			}
		}
	}
	if err := policy.ValidateAutomationSafetyOverrides(p.Safety, p.Overrides); err != nil {
		return err
	}
	for name, node := range p.Nodes {
		if node.ID == "" {
			return fmt.Errorf("node[%d] missing id", name)
		}
		if node.URL == "" {
			return fmt.Errorf("node %q missing url", node.ID)
		}
		if err := ValidateInferenceURL(node.URL); err != nil {
			return fmt.Errorf("node %q rejected: %w", node.ID, err)
		}
	}
	if p.Scheduler.P3MaxConcurrentFraction < 0 || p.Scheduler.P3MaxConcurrentFraction > 1 {
		return errors.New("scheduler.p3_max_concurrent_fraction must be within [0,1]")
	}
	return nil
}

// IsLocalIP delegates to policy.IsLocalIP so router and policy validation
// share a single fail-closed local/private/cloud-metadata predicate.
func IsLocalIP(ip net.IP) bool {
	return policy.IsLocalIP(ip)
}

// ValidateInferenceURL rejects any non-local inference endpoint. It accepts
// only loopback, RFC1918, ULA IPv6, CGNAT/private mesh, link-local and
// localhost/.local hostnames that resolve exclusively to local addresses.
func ValidateInferenceURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("invalid url: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("unsupported scheme %q (only http/https to local peers)", u.Scheme)
	}
	host := u.Hostname()
	if host == "" {
		return errors.New("missing host")
	}
	if ip := net.ParseIP(host); ip != nil {
		if !IsLocalIP(ip) {
			return fmt.Errorf("public/non-local address %s rejected by local-only policy", host)
		}
		return nil
	}
	lower := strings.ToLower(strings.TrimSuffix(host, "."))
	if lower == "localhost" {
		return nil
	}
	// Private-mesh DNS names may use .local, .internal, .lan, .home.arpa or
	// .mesh suffixes. Avoid resolving arbitrary public domains to local via
	// DNS rebinding: require resolvable addresses and all must be local.
	isPrivateName := strings.HasSuffix(lower, ".local") || strings.HasSuffix(lower, ".internal") ||
		strings.HasSuffix(lower, ".lan") || strings.HasSuffix(lower, ".home.arpa") || strings.HasSuffix(lower, ".mesh")
	ips, lookupErr := net.LookupIP(host)
	if lookupErr != nil || len(ips) == 0 {
		if isPrivateName {
			// Unresolvable private suffix is allowed only for private suffixes.
			return nil
		}
		return fmt.Errorf("host %q cannot be resolved to a local address (fail-closed)", host)
	}
	for _, ip := range ips {
		if !IsLocalIP(ip) {
			return fmt.Errorf("host %q resolves to non-local address %s (fail-closed)", host, ip)
		}
	}
	return nil
}

// IsLocalHostPort validates a listen address (may be 0.0.0.0 bind only if
// explicitly local binding, which is not an inference target).
func IsLocalHostPort(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if host == "" {
		return false
	}
	ip := net.ParseIP(host)
	return ip != nil && IsLocalIP(ip)
}

// Header returns the configured header name, e.g. "X-QoS-Deadline-Ms".
func (p *Policy) Header(name string) string {
	prefix := p.HeaderPrefix
	if prefix == "" {
		prefix = "X-QoS"
	}
	return prefix + "-" + name
}

// ResolvePolicyPath resolves a policy path for hot reload.
func ResolvePolicyPath(path string) string {
	if path == "" {
		return ""
	}
	if abs, err := filepath.Abs(path); err == nil {
		return abs
	}
	return path
}

// ContainsTag reports whether tags contains all required tags (case-sensitive).
func ContainsTags(have, required []string) bool {
	if len(required) == 0 {
		return true
	}
	set := make(map[string]struct{}, len(have))
	for _, t := range have {
		set[t] = struct{}{}
	}
	for _, r := range required {
		if _, ok := set[r]; !ok {
			return false
		}
	}
	return true
}

// ClonePolicy returns a deep-enough copy for hot reload snapshots.
func ClonePolicy(p *Policy) *Policy {
	if p == nil {
		return nil
	}
	data, err := json.Marshal(p)
	if err != nil {
		return nil
	}
	var out Policy
	if err := json.Unmarshal(data, &out); err != nil {
		return nil
	}
	return &out
}
