package cascade

import (
	"errors"
	"testing"
)

func testConfig() Config {
	return Config{
		Enabled: true,
		Tiers: []Tier{
			{Name: "fast-gpu", Capability: "code", Model: "qwen-coder-7b", LocalNodes: []string{"gpu-1", "gpu-2"}},
			{Name: "heavy-island", Capability: "reasoning", Model: "deep-70b", LocalNodes: []string{"mac-highram-1", "mac-highram-2"}},
		},
	}
}

func TestCascadeDisabledWhenNotOptIn(t *testing.T) {
	cfg := testConfig()
	cfg.Enabled = false
	r, err := NewRouter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	d := r.Decide(Request{Lane: "interactive", Complexity: 0.99, PromptTokens: 50000})
	if d.UseCascade || d.Escalated || d.Tier != "fast-gpu" || !d.LocalOnly {
		t.Fatalf("disabled cascade must not escalate: %+v", d)
	}
}

func TestCascadeEscalatesOnComplexityAndContext(t *testing.T) {
	r, err := NewRouter(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	d := r.Decide(Request{Lane: "interactive", Complexity: 0.2, PromptTokens: 100})
	if d.Escalated || d.Tier != "fast-gpu" {
		t.Fatalf("simple prompt should stay on fast tier: %+v", d)
	}
	d = r.Decide(Request{Lane: "interactive", Complexity: 0.9, PromptTokens: 100})
	if !d.UseCascade || !d.Escalated || d.Tier != "heavy-island" || d.Capability != "reasoning" || !d.LocalOnly {
		t.Fatalf("expected local escalation: %+v", d)
	}
	if d.Reason != "complexity_escalation" {
		t.Fatalf("unexpected reason %q", d.Reason)
	}
	d = r.Decide(Request{Lane: "background", Complexity: 0.1, PromptTokens: 8192})
	if !d.Escalated || d.Reason != "context_length_escalation" {
		t.Fatalf("expected context escalation: %+v", d)
	}
}

func TestCascadeVerifierEscalation(t *testing.T) {
	r, _ := NewRouter(testConfig())
	d := r.Decide(Request{Lane: "interactive", Complexity: 0.1, VerifierUsed: true, VerifierScore: 0.4})
	if !d.Escalated || d.Reason != "verifier_low_confidence_escalation" {
		t.Fatalf("expected verifier escalation: %+v", d)
	}
	d = r.Decide(Request{Lane: "interactive", Complexity: 0.1, VerifierUsed: true, VerifierScore: 0.95})
	if d.Escalated {
		t.Fatalf("high verifier score should not escalate: %+v", d)
	}
}

func TestPinnedP0LaneNeverCascades(t *testing.T) {
	cfg := testConfig()
	cfg.PinnedDeterministic = true
	r, _ := NewRouter(cfg)
	d := r.Decide(Request{Lane: "realtime", Complexity: 1, PromptTokens: 100000, VerifierUsed: true, VerifierScore: 0.1})
	if d.UseCascade || d.Escalated || d.Reason != "pinned_deterministic_lane" || !d.LocalOnly {
		t.Fatalf("pinned deterministic lane must never cascade: %+v", d)
	}
	r2, _ := NewRouter(testConfig())
	d2 := r2.Decide(Request{Lane: "realtime", Complexity: 1, PromptTokens: 100000})
	if d2.Escalated {
		t.Fatalf("realtime P0 lane must not cascade: %+v", d2)
	}
}

func TestCascadeRejectsExternalTiersLocalOnly(t *testing.T) {
	cfg := testConfig()
	cfg.Tiers[1].LocalNodes = []string{"https://remote-cloud.example/v1"}
	if _, err := NewRouter(cfg); !errors.Is(err, ErrExternalTier) {
		t.Fatalf("expected ErrExternalTier, got %v", err)
	}
	cfg = testConfig()
	cfg.Tiers[0].LocalNodes = []string{"external-api"}
	if _, err := NewRouter(cfg); !errors.Is(err, ErrExternalTier) {
		t.Fatalf("expected external tier rejected, got %v", err)
	}
	cfg = testConfig()
	cfg.Tiers[0].LocalNodes = nil
	if _, err := NewRouter(cfg); err == nil {
		t.Fatal("expected error for tier without local nodes")
	}
}
