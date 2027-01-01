// Package policy implements the fail-closed, strictly-local-only policy model
// and local address validation for inference-mesh.
package policy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// ErrLocalOnly is returned when an endpoint or policy violates local-only mode.
var ErrLocalOnly = errors.New("strictly local-only policy violation")

// Scheduler holds scheduler-wide tuning knobs.
type Scheduler struct {
	YieldP2WhenHighActive   bool    `json:"yield_p2_when_high_active"`
	InteractiveHoldMs       int     `json:"interactive_hold_ms"`
	MaxYieldHoldMs          int     `json:"max_yield_hold_ms"`
	P3MaxConcurrentFraction float64 `json:"p3_max_concurrent_fraction"`
	DefaultTimeoutS         float64 `json:"default_timeout_s"`
	MaxDeadlineMs           int     `json:"max_deadline_ms"`
	ChunkedPrefillTokens    int     `json:"chunked_prefill_tokens"`
}

// Lane defines a QoS lane.
type Lane struct {
	Priority            int      `json:"priority"`
	SubPriority         int      `json:"sub_priority"`
	DefaultCapability   string   `json:"default_capability"`
	AllowedCapabilities []string `json:"allowed_capabilities"`
	DefaultDeadlineMs   int      `json:"default_deadline_ms"`
	MaxDeadlineMs       int      `json:"max_deadline_ms"`
	SupersedeEnabled    bool     `json:"supersede_enabled"`
	PinnedDeterministic bool     `json:"pinned_deterministic,omitempty"`
}

// Capability defines a logical capability mapping.
type Capability struct {
	RequireTags                 []string       `json:"require_tags"`
	PreferRoles                 []string       `json:"prefer_roles"`
	EnforcedParams              map[string]any `json:"enforced_params,omitempty"`
	CascadeEnabled              bool           `json:"cascade_enabled,omitempty"`
	CascadeEscalationCapability string         `json:"cascade_escalation_capability,omitempty"`
}

// AutomationConfig controls plug-and-play discovery, planning, engine
// supervision, and adaptive inference features. Users can adjust every flag
// for safety/privacy and override any individual model or node in Overrides.
type AutomationConfig struct {
	AutoDiscoverLocalRuntimes bool `json:"auto_discover_local_runtimes"`
	AutoPlan                  bool `json:"auto_plan"`
	AutoLaunchEngines         bool `json:"auto_launch_engines"`
	AutoReconfigureShards     bool `json:"auto_reconfigure_shards"`
	AllowPipelineParallel     bool `json:"allow_pipeline_parallel"`
	CascadeAuto               bool `json:"cascade_auto"`
	SpecDecAuto               bool `json:"specdec_auto"`
}

// SafetyConfig defines explicit privacy and operational guardrails for
// automatic configuration and managed local engine processes.
type SafetyConfig struct {
	RequireExplicitPeerApproval    bool     `json:"require_explicit_peer_approval"`
	AutoApproveLocalSelf           bool     `json:"auto_approve_local_self"`
	AllowBatteryNodesForSharding   bool     `json:"allow_battery_nodes_for_sharding"`
	BindManagedEnginesLoopbackOnly bool     `json:"bind_managed_engines_loopback_only"`
	RequireClientAuthOnLAN         *bool    `json:"require_client_auth_on_lan,omitempty"`
	AllowedManagedRuntimes         []string `json:"allowed_managed_runtimes,omitempty"`
	MaxManagedProcesses            int      `json:"max_managed_processes,omitempty"`
}

// RequireClientAuthOnLANEnabled reports whether non-loopback gateways should
// require client credentials on /v1/* by default (defaults to true).
func (s SafetyConfig) RequireClientAuthOnLANEnabled() bool {
	if s.RequireClientAuthOnLAN != nil {
		return *s.RequireClientAuthOnLAN
	}
	return true
}

// ModelOverride lets an operator manually override automatic placement,
// runtime selection, pipeline splits, cascade, or speculative decoding for a
// specific model ID.
type ModelOverride struct {
	Strategy       string     `json:"strategy,omitempty"` // single, dp, tp, hybrid_dp_tp, ep, pp, disabled
	Nodes          []string   `json:"nodes,omitempty"`
	Replicas       [][]string `json:"replicas,omitempty"`
	Runtime        string     `json:"runtime,omitempty"`
	LayerSplits    []int      `json:"layer_splits,omitempty"`
	DraftModel     string     `json:"draft_model,omitempty"`
	DraftNode      string     `json:"draft_node,omitempty"`
	DisableSpecDec bool       `json:"disable_specdec,omitempty"`
	DisableCascade bool       `json:"disable_cascade,omitempty"`
	CascadeTarget  string     `json:"cascade_target,omitempty"`
	// Priority is an optional eviction priority tag ("p0".."p3"). "p0" is
	// treated as non-evictable by the supervisor LRU/priority evictor.
	Priority string `json:"priority,omitempty"`
	// Pinned marks the model non-evictable regardless of priority.
	Pinned bool `json:"pinned,omitempty"`
}

// NodeOverride lets an operator manually override automatic role/sharding
// behavior for a specific node ID.
type NodeOverride struct {
	Role             string  `json:"role,omitempty"`
	Disabled         bool    `json:"disabled,omitempty"`
	AllowSharding    *bool   `json:"allow_sharding,omitempty"`
	MaxMemoryGB      float64 `json:"max_memory_gb,omitempty"`
	PreferredRuntime string  `json:"preferred_runtime,omitempty"`
}

// OverridesConfig holds explicit user overrides that always take precedence
// over automatic discovery and planning.
type OverridesConfig struct {
	Models map[string]ModelOverride `json:"models,omitempty"`
	Nodes  map[string]NodeOverride  `json:"nodes,omitempty"`
}

// DefaultAutomation returns balanced plug-and-play defaults: local discovery,
// optimal planning, cascade, and specdec are enabled, while spawning or
// reconfiguring OS engine processes requires explicit user opt-in.
func DefaultAutomation() AutomationConfig {
	return AutomationConfig{
		AutoDiscoverLocalRuntimes: true,
		AutoPlan:                  true,
		AutoLaunchEngines:         false,
		AutoReconfigureShards:     false,
		AllowPipelineParallel:     true,
		CascadeAuto:               true,
		SpecDecAuto:               true,
	}
}

// DefaultSafety returns privacy-first guardrails for plug-and-play clusters.
func DefaultSafety() SafetyConfig {
	reqLANAuth := true
	return SafetyConfig{
		RequireExplicitPeerApproval:    true,
		AutoApproveLocalSelf:           true,
		AllowBatteryNodesForSharding:   false,
		BindManagedEnginesLoopbackOnly: true,
		RequireClientAuthOnLAN:         &reqLANAuth,
		AllowedManagedRuntimes: []string{
			"llama-server", "rpc-server", "omlx", "vllm-mlx", "mlx-lm", "exo", "ollama", "vllm", "sglang",
			"kokoro-fastapi", "speaches", "whisper-server", "mlx-audio", "flux-server", "mflux", "sd-server",
		},
		MaxManagedProcesses: 4,
	}
}

// SidecarsConfig enables optional small modality sidecars (TTS, STT, and
// ImageGen). Disabled by default; when enabled, inference-mesh automatically
// selects optimal models and nodes for the cluster's hardware. Tiny voice
// sidecars (TTS/STT) default to pinned (always warm), while heavier ImageGen
// defaults to yieldable (stays warm when VRAM fits, yields gracefully to chat
// LLMs under memory pressure unless pin_image is enabled).
type SidecarsConfig struct {
	Enabled         bool    `json:"enabled"`
	TTS             bool    `json:"tts"`
	STT             bool    `json:"stt"`
	Image           bool    `json:"image"`
	PinSidecars     *bool   `json:"pin_sidecars,omitempty"`
	PinImage        *bool   `json:"pin_image,omitempty"`
	MaxVRAMFraction float64 `json:"max_vram_fraction,omitempty"`
}

// PinSidecarsEnabled reports whether lightweight voice sidecars (TTS/STT)
// should be pinned against LRU VRAM eviction (defaults to true).
func (s SidecarsConfig) PinSidecarsEnabled() bool {
	if s.PinSidecars != nil {
		return *s.PinSidecars
	}
	return true
}

// PinImageEnabled reports whether ImageGen sidecars should be pinned against
// LRU VRAM eviction (defaults to false so ImageGen stays warm when VRAM fits
// and yields gracefully to chat LLMs under memory pressure).
func (s SidecarsConfig) PinImageEnabled() bool {
	if s.PinImage != nil {
		return *s.PinImage
	}
	return false
}

// KindEnabled reports whether a specific sidecar modality ("tts", "stt",
// "image") is enabled.
func (s SidecarsConfig) KindEnabled(kind string) bool {
	if !s.Enabled {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "tts":
		return s.TTS
	case "stt":
		return s.STT
	case "image", "imagegen":
		return s.Image
	default:
		return false
	}
}

// DefaultSidecars returns conservative disabled-by-default sidecar settings.
func DefaultSidecars() SidecarsConfig {
	pin := true
	pinImg := false
	return SidecarsConfig{
		Enabled:         false,
		TTS:             false,
		STT:             false,
		Image:           false,
		PinSidecars:     &pin,
		PinImage:        &pinImg,
		MaxVRAMFraction: 0.50,
	}
}

// Policy is the complete mesh policy document.
type Policy struct {
	Version                  int                   `json:"version"`
	LocalOnly                bool                  `json:"local_only"`
	HeaderPrefix             string                `json:"header_prefix"`
	AutoExposeRunnableModels bool                  `json:"auto_expose_runnable_models"`
	Scheduler                Scheduler             `json:"scheduler"`
	Lanes                    map[string]Lane       `json:"lanes"`
	Capabilities             map[string]Capability `json:"capabilities"`
	Automation               *AutomationConfig     `json:"automation,omitempty"`
	Safety                   *SafetyConfig         `json:"safety,omitempty"`
	Overrides                *OverridesConfig      `json:"overrides,omitempty"`
	Sidecars                 *SidecarsConfig       `json:"sidecars,omitempty"`
	P0ReservedSlots          int                   `json:"p0_reserved_slots,omitempty"`
	MaxConcurrent            int                   `json:"max_concurrent,omitempty"`
	AllowLocalHostnames      []string              `json:"allow_local_hostnames,omitempty"`
}

// EffectiveSidecars returns the policy's sidecar config or disabled defaults.
func (p *Policy) EffectiveSidecars() SidecarsConfig {
	def := DefaultSidecars()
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
	if s.PinImage == nil {
		s.PinImage = def.PinImage
	}
	return s
}

// EffectiveAutomation returns the policy's automation config or safe defaults.
func (p *Policy) EffectiveAutomation() AutomationConfig {
	if p != nil && p.Automation != nil {
		return *p.Automation
	}
	return DefaultAutomation()
}

// EffectiveSafety returns the policy's safety guardrails or safe defaults.
func (p *Policy) EffectiveSafety() SafetyConfig {
	def := DefaultSafety()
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
	if s.RequireClientAuthOnLAN == nil {
		s.RequireClientAuthOnLAN = def.RequireClientAuthOnLAN
	}
	return s
}

// ModelOverrideFor returns the manual override for modelID if configured.
func (p *Policy) ModelOverrideFor(modelID string) (ModelOverride, bool) {
	if p == nil || p.Overrides == nil || len(p.Overrides.Models) == 0 {
		return ModelOverride{}, false
	}
	ov, ok := p.Overrides.Models[modelID]
	return ov, ok
}

// NodeOverrideFor returns the manual override for nodeID if configured.
func (p *Policy) NodeOverrideFor(nodeID string) (NodeOverride, bool) {
	if p == nil || p.Overrides == nil || len(p.Overrides.Nodes) == 0 {
		return NodeOverride{}, false
	}
	ov, ok := p.Overrides.Nodes[nodeID]
	return ov, ok
}

// DefaultPolicy returns the built-in conservative local-only policy mirroring
// policy.example.json.
func DefaultPolicy() *Policy {
	auto := DefaultAutomation()
	safety := DefaultSafety()
	return &Policy{
		Version:                  1,
		LocalOnly:                true,
		HeaderPrefix:             "X-QoS",
		AutoExposeRunnableModels: true,
		Automation:               &auto,
		Safety:                   &safety,
		Overrides:                &OverridesConfig{Models: map[string]ModelOverride{}, Nodes: map[string]NodeOverride{}},
		Scheduler: Scheduler{
			YieldP2WhenHighActive:   true,
			InteractiveHoldMs:       250,
			MaxYieldHoldMs:          15000,
			P3MaxConcurrentFraction: 0.5,
			DefaultTimeoutS:         300,
			MaxDeadlineMs:           300000,
			ChunkedPrefillTokens:    1024,
		},
		P0ReservedSlots: 1,
		MaxConcurrent:   4,
		Lanes: map[string]Lane{
			"realtime": {
				Priority: 0, SubPriority: 0, DefaultCapability: "fast",
				AllowedCapabilities: []string{"fast", "guard"},
				DefaultDeadlineMs:   1500, MaxDeadlineMs: 4000, SupersedeEnabled: true,
			},
			"interactive": {
				Priority: 1, SubPriority: 10, DefaultCapability: "reasoning",
				AllowedCapabilities: []string{"auto", "reasoning", "code", "fast", "vision"},
				SupersedeEnabled:    false,
			},
			"background": {
				Priority: 2, SubPriority: 20, DefaultCapability: "reasoning",
				AllowedCapabilities: []string{"auto", "reasoning", "code", "fast"},
				SupersedeEnabled:    false,
			},
			"batch": {
				Priority: 3, SubPriority: 40, DefaultCapability: "embed",
				AllowedCapabilities: []string{"embed", "fast"},
				SupersedeEnabled:    false,
			},
		},
		Capabilities: map[string]Capability{
			"reasoning": {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"high_ram_island", "gpu_node"}},
			"code":      {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"gpu_node", "high_ram_island"}, CascadeEnabled: true, CascadeEscalationCapability: "reasoning"},
			"fast":      {RequireTags: []string{"local", "approved", "low_latency"}, PreferRoles: []string{"gpu_node", "high_ram_island"}, EnforcedParams: map[string]any{"temperature": 0}},
			"embed":     {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"gpu_node", "control_plane"}},
			"vision":    {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"gpu_node", "high_ram_island"}},
			"guard":     {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"gpu_node", "control_plane"}},
			"auto":      {RequireTags: []string{"local", "approved"}, PreferRoles: []string{"high_ram_island", "gpu_node", "control_plane"}},
		},
	}
}

// LoadPolicy reads and validates a policy file.
func LoadPolicy(path string) (*Policy, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read policy: %w", err)
	}
	return ParsePolicy(b)
}

// ParsePolicy parses and validates a JSON policy document.
func ParsePolicy(b []byte) (*Policy, error) {
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, fmt.Errorf("parse policy JSON: %w", err)
	}
	if err := scanForSecrets(raw, ""); err != nil {
		return nil, err
	}
	p := DefaultPolicy()
	// Reset maps so a partial policy does not inherit unrelated defaults.
	p.Lanes = map[string]Lane{}
	p.Capabilities = map[string]Capability{}
	if err := json.Unmarshal(b, p); err != nil {
		return nil, fmt.Errorf("decode policy: %w", err)
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	p.Normalize()
	return p, nil
}

// scanForSecrets rejects plaintext secret material embedded in policy files.
func scanForSecrets(v any, path string) error {
	switch t := v.(type) {
	case map[string]any:
		for k, val := range t {
			lk := strings.ToLower(k)
			if lk == "api_key" || lk == "apikey" || lk == "secret" || lk == "password" || lk == "token" || lk == "bearer" || strings.HasSuffix(lk, "_secret") {
				return fmt.Errorf("policy must not embed secrets (found key %q at %s); use environment variables or 0600 files", k, path)
			}
			if err := scanForSecrets(val, path+"/"+k); err != nil {
				return err
			}
		}
	case []any:
		for i, val := range t {
			if err := scanForSecrets(val, fmt.Sprintf("%s/%d", path, i)); err != nil {
				return err
			}
		}
	}
	return nil
}

// Normalize fills safe defaults for optional fields.
func (p *Policy) Normalize() {
	if p.Version == 0 {
		p.Version = 1
	}
	if p.HeaderPrefix == "" {
		p.HeaderPrefix = "X-QoS"
	} else {
		p.HeaderPrefix = strings.TrimRight(p.HeaderPrefix, "-")
	}
	if p.Scheduler.DefaultTimeoutS <= 0 {
		p.Scheduler.DefaultTimeoutS = 300
	}
	if p.Scheduler.MaxDeadlineMs <= 0 {
		p.Scheduler.MaxDeadlineMs = 300000
	}
	if p.Scheduler.P3MaxConcurrentFraction <= 0 || p.Scheduler.P3MaxConcurrentFraction > 1 {
		p.Scheduler.P3MaxConcurrentFraction = 0.5
	}
	if p.Scheduler.ChunkedPrefillTokens <= 0 {
		p.Scheduler.ChunkedPrefillTokens = 1024
	}
	if p.MaxConcurrent <= 0 {
		p.MaxConcurrent = 4
	}
	if p.P0ReservedSlots < 0 {
		p.P0ReservedSlots = 0
	}
	if p.P0ReservedSlots >= p.MaxConcurrent {
		p.P0ReservedSlots = p.MaxConcurrent - 1
	}
	for name, l := range p.Lanes {
		if l.DefaultDeadlineMs <= 0 && l.MaxDeadlineMs > 0 {
			l.DefaultDeadlineMs = l.MaxDeadlineMs
		}
		if l.MaxDeadlineMs <= 0 {
			l.MaxDeadlineMs = p.Scheduler.MaxDeadlineMs
		}
		if l.DefaultDeadlineMs <= 0 {
			l.DefaultDeadlineMs = 30000
		}
		if l.SubPriority == 0 {
			l.SubPriority = l.Priority * 10
		}
		p.Lanes[name] = l
	}
	for name, c := range p.Capabilities {
		if len(c.RequireTags) == 0 {
			c.RequireTags = []string{"local", "approved"}
		}
		p.Capabilities[name] = c
	}
}

// Validate enforces non-negotiable invariants.
func (p *Policy) Validate() error {
	if p.Version != 1 {
		return fmt.Errorf("unsupported policy version %d", p.Version)
	}
	if !p.LocalOnly {
		return fmt.Errorf("%w: policy.local_only must be true; cloud overflow is forbidden", ErrLocalOnly)
	}
	if len(p.Lanes) == 0 {
		return errors.New("policy must define at least one lane")
	}
	for name, l := range p.Lanes {
		if l.Priority < 0 || l.Priority > 3 {
			return fmt.Errorf("lane %q priority %d out of range P0-P3", name, l.Priority)
		}
		if l.DefaultDeadlineMs > 0 && l.MaxDeadlineMs > 0 && l.DefaultDeadlineMs > l.MaxDeadlineMs {
			return fmt.Errorf("lane %q default_deadline_ms exceeds max_deadline_ms", name)
		}
	}
	if p.AutoExposeRunnableModels {
		// enabled by default; no additional validation needed
	}
	if p.Scheduler.MaxDeadlineMs <= 0 {
		return errors.New("scheduler.max_deadline_ms must be positive")
	}
	if err := ValidateAutomationSafetyOverrides(p.Safety, p.Overrides); err != nil {
		return err
	}
	return nil
}

// ValidateAutomationSafetyOverrides validates safety allowlists and manual
// placement/runtime overrides fail-closed.
func ValidateAutomationSafetyOverrides(safety *SafetyConfig, overrides *OverridesConfig) error {
	knownRuntimes := map[string]bool{
		"llama-server": true, "rpc-server": true, "omlx": true, "vllm-mlx": true, "mlx-lm": true,
		"vllm": true, "sglang": true, "exo": true, "ollama": true, "mock": true,
		// Optional local modality sidecar runtimes (TTS, STT, ImageGen).
		"kokoro-fastapi": true, "speaches": true, "mlx-audio": true, "whisper-server": true,
		"flux-server": true, "sd-server": true, "mflux": true, "comfy-openai": true,
	}
	if safety != nil {
		if safety.MaxManagedProcesses < 0 || safety.MaxManagedProcesses > 64 {
			return fmt.Errorf("safety.max_managed_processes %d out of range 0..64", safety.MaxManagedProcesses)
		}
		for _, rt := range safety.AllowedManagedRuntimes {
			if !knownRuntimes[strings.ToLower(strings.TrimSpace(rt))] {
				return fmt.Errorf("safety.allowed_managed_runtimes contains unsupported runtime %q", rt)
			}
		}
	}
	if overrides != nil {
		validStrategies := map[string]bool{
			"": true, "single": true, "dp": true, "tp": true,
			"hybrid_dp_tp": true, "ep": true, "pp": true, "disabled": true,
		}
		for modelID, ov := range overrides.Models {
			if strings.TrimSpace(modelID) == "" {
				return errors.New("overrides.models key must not be empty")
			}
			if !validStrategies[strings.ToLower(strings.TrimSpace(ov.Strategy))] {
				return fmt.Errorf("overrides.models[%q].strategy %q is invalid", modelID, ov.Strategy)
			}
			if ov.Runtime != "" && !knownRuntimes[strings.ToLower(strings.TrimSpace(ov.Runtime))] {
				return fmt.Errorf("overrides.models[%q].runtime %q is unsupported", modelID, ov.Runtime)
			}
			for _, split := range ov.LayerSplits {
				if split <= 0 {
					return fmt.Errorf("overrides.models[%q].layer_splits values must be positive", modelID)
				}
			}
		}
		for nodeID, ov := range overrides.Nodes {
			if strings.TrimSpace(nodeID) == "" {
				return errors.New("overrides.nodes key must not be empty")
			}
			if ov.MaxMemoryGB < 0 {
				return fmt.Errorf("overrides.nodes[%q].max_memory_gb must be non-negative", nodeID)
			}
			if ov.PreferredRuntime != "" && !knownRuntimes[strings.ToLower(strings.TrimSpace(ov.PreferredRuntime))] {
				return fmt.Errorf("overrides.nodes[%q].preferred_runtime %q is unsupported", nodeID, ov.PreferredRuntime)
			}
		}
	}
	return nil
}

// SavePolicy atomically writes a validated policy document to path (0600).
func SavePolicy(path string, p *Policy) error {
	if p == nil {
		return errors.New("nil policy")
	}
	if err := p.Validate(); err != nil {
		return err
	}
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	dir := filepath.Dir(path)
	if dir == "" {
		dir = "."
	}
	f, err := os.CreateTemp(dir, ".policy-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	cleanup := func() {
		_ = f.Close()
		_ = os.Remove(tmp)
	}
	if err := f.Chmod(0o600); err != nil {
		cleanup()
		return err
	}
	if _, err := f.Write(b); err != nil {
		cleanup()
		return err
	}
	if err := f.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// LaneNames returns lane names sorted by priority then name.
func (p *Policy) LaneNames() []string {
	names := make([]string, 0, len(p.Lanes))
	for n := range p.Lanes {
		names = append(names, n)
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := p.Lanes[names[i]], p.Lanes[names[j]]
		if a.Priority != b.Priority {
			return a.Priority < b.Priority
		}
		return names[i] < names[j]
	})
	return names
}

// CapabilityNames returns sorted capability names.
func (p *Policy) CapabilityNames() []string {
	names := make([]string, 0, len(p.Capabilities))
	for n := range p.Capabilities {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// RequireTags returns the tags required for a capability. Unknown capabilities
// fail closed with the strict default tag set.
func (p *Policy) RequireTags(capability string) []string {
	if c, ok := p.Capabilities[capability]; ok {
		tags := append([]string{}, c.RequireTags...)
		sort.Strings(tags)
		return tags
	}
	return []string{"approved", "local"}
}

// EnforcedParams returns effective forced parameters for a capability.
func (p *Policy) EnforcedParams(capability string) map[string]any {
	c, ok := p.Capabilities[capability]
	if !ok || c.EnforcedParams == nil {
		return nil
	}
	out := make(map[string]any, len(c.EnforcedParams))
	for k, v := range c.EnforcedParams {
		out[k] = v
	}
	return out
}

// PreferRoles returns preferred node roles for a capability.
func (p *Policy) PreferRoles(capability string) []string {
	c, ok := p.Capabilities[capability]
	if !ok {
		return nil
	}
	return append([]string{}, c.PreferRoles...)
}

// EffectiveDeadline computes the enforced request deadline for a lane.
func (p *Policy) EffectiveDeadline(laneName string, requestedMs int) (time.Duration, error) {
	l, ok := p.Lanes[laneName]
	if !ok {
		return 0, fmt.Errorf("unknown lane %q", laneName)
	}
	maxMs := l.MaxDeadlineMs
	if maxMs <= 0 || maxMs > p.Scheduler.MaxDeadlineMs {
		maxMs = p.Scheduler.MaxDeadlineMs
	}
	ms := requestedMs
	if ms <= 0 {
		ms = l.DefaultDeadlineMs
	}
	if ms <= 0 {
		ms = int(p.Scheduler.DefaultTimeoutS * 1000)
	}
	if ms > maxMs {
		ms = maxMs
	}
	return time.Duration(ms) * time.Millisecond, nil
}

// HeaderName builds a header name using the configured prefix.
func (p *Policy) HeaderName(suffix string) string {
	prefix := p.HeaderPrefix
	if prefix == "" {
		prefix = "X-QoS"
	}
	return prefix + "-" + suffix
}

// IsLocalHost reports whether host is loopback, RFC1918, IPv6 ULA, CGNAT,
// link-local, or an explicitly allowed local-only mesh hostname.
func IsLocalHost(host string) bool {
	return isLocalHost(host, nil)
}

func isLocalHost(host string, allowed []string) bool {
	h := strings.TrimSpace(strings.ToLower(host))
	if h == "" {
		return false
	}
	if strings.HasPrefix(h, "[") && strings.HasSuffix(h, "]") {
		h = strings.TrimPrefix(strings.TrimSuffix(h, "]"), "[")
	}
	// Strip zone id only for IPv6 link-local addresses (contains ':').
	if i := strings.IndexByte(h, '%'); i >= 0 {
		if strings.Contains(h[:i], ":") {
			h = h[:i]
		} else {
			return false
		}
	}
	if h == "localhost" {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return IsLocalIP(ip)
	}
	// Local-only mesh hostnames. Never resolve arbitrary DNS to avoid DNS
	// rebinding into public internet addresses; only private suffixes allowed.
	for _, suffix := range []string{".local", ".internal", ".lan", ".ts.net", ".mesh", ".localhost"} {
		if strings.HasSuffix(h, suffix) && len(h) > len(suffix) {
			return true
		}
	}
	for _, a := range allowed {
		if strings.EqualFold(a, h) {
			return true
		}
	}
	return false
}

// isCloudMetadataIP identifies well-known cloud instance/task metadata
// endpoints across AWS, GCP, Azure, ECS/EKS, and Alibaba Cloud.
func isCloudMetadataIP(ip net.IP) bool {
	if ip == nil {
		return false
	}
	if ip4 := ip.To4(); ip4 != nil {
		if ip4[0] == 169 && ip4[1] == 254 {
			// AWS/GCP/Azure IMDS (169.254.169.254), AWS time/DNS (169.254.169.123/.253),
			// and ECS/EKS task metadata (169.254.170.2/.23).
			if (ip4[2] == 169 && (ip4[3] == 254 || ip4[3] == 253 || ip4[3] == 123)) ||
				(ip4[2] == 170 && (ip4[3] == 2 || ip4[3] == 23)) {
				return true
			}
		}
		// Alibaba Cloud metadata endpoint (100.100.100.200 inside CGNAT).
		if ip4[0] == 100 && ip4[1] == 100 && ip4[2] == 100 && ip4[3] == 200 {
			return true
		}
		return false
	}
	// AWS IPv6 IMDS (fd00:ec2::254).
	return ip.Equal(net.ParseIP("fd00:ec2::254"))
}

// IsLocalIP reports whether ip is in a local/private/mesh address range.
// Cloud instance/task metadata endpoints are explicitly denied fail-closed.
func IsLocalIP(ip net.IP) bool {
	if ip == nil || isCloudMetadataIP(ip) {
		return false
	}
	if ip4 := ip.To4(); ip4 != nil {
		if ip4.IsLoopback() || ip4.IsPrivate() || ip4.IsLinkLocalUnicast() {
			return true
		}
		// CGNAT / Tailscale 100.64.0.0/10
		if ip4[0] == 100 && ip4[1] >= 64 && ip4[1] <= 127 {
			return true
		}
		return false
	}
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast()
}

// IsPrivateLANIP reports whether ip is a strictly private LAN or Tailscale
// interface address suitable for distributed shard worker binds: RFC1918 IPv4,
// Tailscale/CGNAT 100.64.0.0/10, or IPv6 ULA fc00::/7. Loopback, unspecified
// (0.0.0.0, ::), link-local, multicast, cloud metadata endpoints, and public
// IPs are rejected fail-closed.
func IsPrivateLANIP(ip net.IP) bool {
	if ip == nil || ip.IsUnspecified() || ip.IsLoopback() || ip.IsMulticast() ||
		ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || isCloudMetadataIP(ip) {
		return false
	}
	if ip4 := ip.To4(); ip4 != nil {
		if ip4.IsPrivate() {
			return true
		}
		// CGNAT / Tailscale 100.64.0.0/10, excluding Alibaba metadata (checked above).
		return ip4[0] == 100 && ip4[1] >= 64 && ip4[1] <= 127
	}
	if len(ip) == net.IPv6len && (ip[0]&0xfe) == 0xfc {
		return true
	}
	return false
}

// IsShardWorkerRuntime reports whether runtimeName is a distributed shard
// worker runtime that may bind a verified private-LAN/Tailscale interface IP
// when automation.auto_reconfigure_shards is enabled.
func IsShardWorkerRuntime(runtimeName string) bool {
	switch strings.ToLower(strings.TrimSpace(runtimeName)) {
	case "rpc-server", "exo", "vllm-mlx", "mlx-lm", "vllm", "sglang":
		return true
	}
	return false
}

// AllowPrivateShardBind reports whether this policy permits a managed engine of
// runtimeName to bind a verified private-LAN/Tailscale interface IP. It is
// fail-closed: it requires automation.auto_reconfigure_shards=true and a shard
// worker runtime. Loopback-only safety remains in force for all managed
// processes when shard auto-reconfiguration is disabled.
func (p *Policy) AllowPrivateShardBind(runtimeName string) bool {
	if p == nil {
		return false
	}
	if !p.EffectiveAutomation().AutoReconfigureShards {
		return false
	}
	return IsShardWorkerRuntime(runtimeName)
}

// ErrShardBindDenied is returned when a managed engine bind address violates
// the strict loopback or private-LAN/Tailscale shard bind policy.
var ErrShardBindDenied = errors.New("bind address rejected by local-only shard bind policy")

// localInterfaceIPs enumerates IP addresses assigned to local network
// interfaces so private shard binds are verified to belong to this host.
func localInterfaceIPs() ([]net.IP, error) {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return nil, err
	}
	out := make([]net.IP, 0, len(addrs))
	for _, a := range addrs {
		var ip net.IP
		switch t := a.(type) {
		case *net.IPNet:
			ip = t.IP
		case *net.IPAddr:
			ip = t.IP
		default:
			continue
		}
		if ip != nil {
			out = append(out, ip)
		}
	}
	return out, nil
}

func ipInList(target net.IP, list []net.IP) bool {
	for _, ip := range list {
		if ip != nil && ip.Equal(target) {
			return true
		}
	}
	return false
}

// ValidateShardBindHost validates host as a bind address for a managed engine.
// Loopback (including "localhost" and an empty host) is always allowed and
// normalized to 127.0.0.1. When allowPrivate is true, host must be a literal
// private-LAN/Tailscale IP that is assigned to a local interface. Unspecified
// addresses (0.0.0.0/::), public IPs, cloud metadata IPs, hostnames, and
// unassigned private IPs are rejected fail-closed.
func ValidateShardBindHost(host string, allowPrivate bool) (string, error) {
	addrs, err := localInterfaceIPs()
	if err != nil {
		return "", fmt.Errorf("%w: cannot enumerate local interfaces: %v", ErrShardBindDenied, err)
	}
	return ValidateShardBindHostWithAddrs(host, allowPrivate, addrs)
}

// ValidateShardBindHostWithAddrs is the deterministic core of
// ValidateShardBindHost with an explicit list of local interface IPs.
func ValidateShardBindHostWithAddrs(host string, allowPrivate bool, localAddrs []net.IP) (string, error) {
	return validateShardBindHost(host, allowPrivate, localAddrs, true)
}

// ValidateShardBindHostLiteral validates a planned/remote shard bind address
// syntactically and by range (loopback always; private-LAN/Tailscale when
// allowPrivate is true). Local interface ownership is intentionally not checked
// here: the executing peer calls ValidateShardBindHost to verify the address is
// assigned to one of its own interfaces before binding.
func ValidateShardBindHostLiteral(host string, allowPrivate bool) (string, error) {
	return validateShardBindHost(host, allowPrivate, nil, false)
}

func validateShardBindHost(host string, allowPrivate bool, localAddrs []net.IP, requireLocalInterface bool) (string, error) {
	h := strings.TrimSpace(strings.ToLower(host))
	if strings.HasPrefix(h, "[") && strings.HasSuffix(h, "]") {
		h = strings.TrimPrefix(strings.TrimSuffix(h, "]"), "[")
	}
	if h == "" || h == "localhost" {
		return "127.0.0.1", nil
	}
	// Strip an IPv6 zone for parsing only; link-local addresses are rejected
	// below regardless.
	if i := strings.IndexByte(h, '%'); i >= 0 {
		if !strings.Contains(h[:i], ":") {
			return "", fmt.Errorf("%w: invalid host %q", ErrShardBindDenied, host)
		}
		h = h[:i]
	}
	ip := net.ParseIP(h)
	if ip == nil {
		return "", fmt.Errorf("%w: host %q must be a literal loopback or private-LAN IP", ErrShardBindDenied, host)
	}
	if ip.IsUnspecified() {
		return "", fmt.Errorf("%w: unspecified bind address %q is forbidden", ErrShardBindDenied, host)
	}
	if ip.IsLoopback() {
		return ip.String(), nil
	}
	if !allowPrivate {
		return "", fmt.Errorf("%w: bind address %q requires loopback (auto_reconfigure_shards disabled or runtime is not a shard worker)", ErrShardBindDenied, host)
	}
	if !IsPrivateLANIP(ip) {
		return "", fmt.Errorf("%w: bind address %q is not a private-LAN/Tailscale IP", ErrShardBindDenied, host)
	}
	if requireLocalInterface && !ipInList(ip, localAddrs) {
		return "", fmt.Errorf("%w: bind address %q is not assigned to a local interface", ErrShardBindDenied, host)
	}
	return ip.String(), nil
}

// ValidateShardBindHost validates host for the supplied runtime using this
// policy's AllowPrivateShardBind decision and verifies interface ownership.
func (p *Policy) ValidateShardBindHost(host, runtimeName string) (string, error) {
	return ValidateShardBindHost(host, p.AllowPrivateShardBind(runtimeName))
}

// ValidateShardBindHostLiteral validates a planned/remote shard bind host for
// the supplied runtime using this policy's AllowPrivateShardBind decision.
func (p *Policy) ValidateShardBindHostLiteral(host, runtimeName string) (string, error) {
	return ValidateShardBindHostLiteral(host, p.AllowPrivateShardBind(runtimeName))
}

// LocalOnlyDialContext dials addr only after resolving DNS and verifying every
// target IP is permitted by IsLocalIP, preventing DNS rebinding to public IPs.
func LocalOnlyDialContext(dialer *net.Dialer) func(ctx context.Context, network, addr string) (net.Conn, error) {
	if dialer == nil {
		dialer = &net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}
	}
	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		host, port, err := net.SplitHostPort(addr)
		if err != nil {
			return nil, fmt.Errorf("local-only dial invalid address %q: %w", addr, err)
		}
		if ip := net.ParseIP(host); ip != nil {
			if !IsLocalIP(ip) {
				return nil, fmt.Errorf("local-only dial rejected non-local IP %s", ip.String())
			}
			return dialer.DialContext(ctx, network, addr)
		}
		ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
		if err != nil {
			return nil, err
		}
		if len(ips) == 0 {
			return nil, fmt.Errorf("local-only dial: no IPs resolved for %q", host)
		}
		for _, ipAddr := range ips {
			if !IsLocalIP(ipAddr.IP) {
				return nil, fmt.Errorf("local-only dial rejected non-local resolved IP %s for %q", ipAddr.IP.String(), host)
			}
		}
		var lastErr error
		for _, ipAddr := range ips {
			target := net.JoinHostPort(ipAddr.IP.String(), port)
			conn, err := dialer.DialContext(ctx, network, target)
			if err == nil {
				return conn, nil
			}
			lastErr = err
		}
		return nil, lastErr
	}
}

// IsLocalURL reports whether rawurl points at a local-only endpoint.
func IsLocalURL(rawurl string) bool {
	return ValidateEndpoint(rawurl) == nil
}

// ValidateEndpoint validates that rawurl is a well-formed http(s) URL whose
// host is local-only. It fails closed for public internet endpoints and for
// non-HTTP schemes.
func ValidateEndpoint(rawurl string) error {
	u, err := url.Parse(strings.TrimSpace(rawurl))
	if err != nil {
		return fmt.Errorf("%w: invalid URL: %v", ErrLocalOnly, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("%w: unsupported scheme %q (only http/https local endpoints allowed)", ErrLocalOnly, u.Scheme)
	}
	if u.User != nil {
		return fmt.Errorf("%w: credentials in URLs are forbidden", ErrLocalOnly)
	}
	host := u.Hostname()
	if !IsLocalHost(host) {
		return fmt.Errorf("%w: host %q is not loopback/private/ULA/CGNAT/local-mesh", ErrLocalOnly, host)
	}
	return nil
}

// ValidateEndpointWithPolicy validates using policy-specific allowed hostnames.
func (p *Policy) ValidateEndpointWithPolicy(rawurl string) error {
	u, err := url.Parse(strings.TrimSpace(rawurl))
	if err != nil {
		return fmt.Errorf("%w: invalid URL: %v", ErrLocalOnly, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("%w: unsupported scheme %q", ErrLocalOnly, u.Scheme)
	}
	if u.User != nil {
		return fmt.Errorf("%w: credentials in URLs are forbidden", ErrLocalOnly)
	}
	if !isLocalHost(u.Hostname(), p.AllowLocalHostnames) {
		return fmt.Errorf("%w: host %q is not local-only", ErrLocalOnly, u.Hostname())
	}
	return nil
}

// ValidateAddress validates host:port for local bind/peer addresses.
func ValidateAddress(addr string) error {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("invalid address %q: %w", addr, err)
	}
	if port == "" {
		return fmt.Errorf("invalid address %q: missing port", addr)
	}
	if !IsLocalHost(host) {
		return fmt.Errorf("%w: address host %q is not local-only", ErrLocalOnly, host)
	}
	return nil
}
