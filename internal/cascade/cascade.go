// Package cascade implements opt-in local tiered cascade routing for
// inference-mesh. Escalation is strictly confined to local tiers and
// is disabled on pinned P0 deterministic lanes.
package cascade

import (
	"errors"
	"fmt"
	"strings"
)

// ErrExternalTier is returned if a tier references a non-local target.
var ErrExternalTier = errors.New("cascade tiers must be local nodes only")

// Tier describes one local serving tier in a cascade.
type Tier struct {
	Name       string   `json:"name"`
	Capability string   `json:"capability"`
	Model      string   `json:"model,omitempty"`
	LocalNodes []string `json:"local_nodes"`
	MaxTokens  int      `json:"max_tokens,omitempty"`
	CostWeight float64  `json:"cost_weight,omitempty"`
}

// Validate checks a tier is non-empty and only targets local nodes.
func (t Tier) Validate() error {
	if strings.TrimSpace(t.Name) == "" {
		return errors.New("tier name is required")
	}
	if strings.TrimSpace(t.Capability) == "" {
		return fmt.Errorf("tier %q capability is required", t.Name)
	}
	if len(t.LocalNodes) == 0 {
		return fmt.Errorf("tier %q must reference at least one local node", t.Name)
	}
	for _, n := range t.LocalNodes {
		ln := strings.ToLower(strings.TrimSpace(n))
		if ln == "" {
			return fmt.Errorf("tier %q has empty node", t.Name)
		}
		if strings.HasPrefix(ln, "http://") || strings.HasPrefix(ln, "https://") || strings.Contains(ln, "cloud") || strings.Contains(ln, "external") {
			return fmt.Errorf("%w: tier %q references %q", ErrExternalTier, t.Name, n)
		}
	}
	return nil
}

// Config configures cascade routing for a single lane/capability.
type Config struct {
	Enabled             bool    `json:"enabled"`
	PinnedDeterministic bool    `json:"pinned_deterministic,omitempty"`
	Tiers               []Tier  `json:"tiers"`
	ComplexityThreshold float64 `json:"complexity_threshold"`
	ContextTokenLimit   int     `json:"context_token_limit"`
	VerifierMinScore    float64 `json:"verifier_min_score"`
}

// Normalize applies safe defaults and validates tiers.
func (c *Config) Normalize() error {
	if len(c.Tiers) == 0 && c.Enabled {
		return errors.New("enabled cascade requires at least one tier")
	}
	if c.ComplexityThreshold <= 0 {
		c.ComplexityThreshold = 0.6
	}
	if c.ContextTokenLimit <= 0 {
		c.ContextTokenLimit = 4096
	}
	if c.VerifierMinScore <= 0 {
		c.VerifierMinScore = 0.75
	}
	for _, t := range c.Tiers {
		if err := t.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// Request captures local heuristics and optional verifier confidence.
type Request struct {
	Lane          string
	PromptTokens  int
	Complexity    float64 // 0..1 heuristic (code, multi-step, long context)
	Confidence    float64 // 0..1 optional verifier confidence
	VerifierScore float64 // 0..1 optional verifier score
	VerifierUsed  bool
}

// Decision is the cascade routing outcome.
type Decision struct {
	UseCascade bool   `json:"use_cascade"`
	Tier       string `json:"tier"`
	Capability string `json:"capability"`
	Model      string `json:"model,omitempty"`
	Escalated  bool   `json:"escalated"`
	Reason     string `json:"reason"`
	LocalOnly  bool   `json:"local_only"`
}

// Router decides tier selection for one cascade config.
type Router struct {
	cfg Config
}

// NewRouter builds a cascade router after validation.
func NewRouter(cfg Config) (*Router, error) {
	if err := cfg.Normalize(); err != nil {
		return nil, err
	}
	return &Router{cfg: cfg}, nil
}

// Decide picks the first tier or escalates to the next local tier when the
// prompt is complex/long or a verifier signals low confidence. Pinned P0
// deterministic lanes never cascade.
func (r *Router) Decide(req Request) Decision {
	cfg := r.cfg
	if len(cfg.Tiers) == 0 {
		return Decision{UseCascade: false, Reason: "no tiers configured", LocalOnly: true}
	}
	first := cfg.Tiers[0]
	if !cfg.Enabled {
		return Decision{UseCascade: false, Tier: first.Name, Capability: first.Capability, Model: first.Model, Reason: "cascade_disabled", LocalOnly: true}
	}
	if cfg.PinnedDeterministic || strings.EqualFold(req.Lane, "realtime") {
		return Decision{UseCascade: false, Tier: first.Name, Capability: first.Capability, Model: first.Model, Reason: "pinned_deterministic_lane", LocalOnly: true}
	}
	needEscalate := false
	reason := "complexity_below_threshold"
	if req.PromptTokens >= cfg.ContextTokenLimit {
		needEscalate = true
		reason = "context_length_escalation"
	} else if req.Complexity >= cfg.ComplexityThreshold {
		needEscalate = true
		reason = "complexity_escalation"
	} else if req.VerifierUsed && (req.VerifierScore > 0 && req.VerifierScore < cfg.VerifierMinScore || req.Confidence > 0 && req.Confidence < cfg.VerifierMinScore) {
		needEscalate = true
		reason = "verifier_low_confidence_escalation"
	}
	if !needEscalate || len(cfg.Tiers) == 1 {
		return Decision{UseCascade: false, Tier: first.Name, Capability: first.Capability, Model: first.Model, Reason: reason, LocalOnly: true}
	}
	// Escalate one tier deterministically (local only).
	tier := cfg.Tiers[1]
	return Decision{UseCascade: true, Tier: tier.Name, Capability: tier.Capability, Model: tier.Model, Escalated: true, Reason: reason, LocalOnly: true}
}
