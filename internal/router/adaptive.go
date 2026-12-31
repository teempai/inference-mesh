package router

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/cascade"
	"github.com/teempai/inference-mesh/internal/policy"
	"github.com/teempai/inference-mesh/internal/specdec"
)

type cascadeDecisionView = cascade.Decision

// SpecDecBackend allows live speculative decoding over local HTTP endpoints
// (or an in-process test implementation) on the router request path.
type SpecDecBackend interface {
	Run(ctx context.Context, req SpecDecRequest) (SpecDecOutcome, error)
}

// SpecDecRequest carries the resolved draft and target pair for one request.
type SpecDecRequest struct {
	DraftNode   NodeView
	TargetNode  NodeView
	DraftModel  string
	TargetModel string
	Prompt      string
	MaxTokens   int
	Body        map[string]any
}

// SpecDecOutcome holds speculative decoding output when active.
type SpecDecOutcome struct {
	Used           bool
	Bypassed       bool
	Text           string
	TokenIDs       []int
	AcceptanceRate float64
	DraftSteps     int
	Reason         string
}

// HTTPSpecDecBackend executes cross-node draft-verify speculation using
// internal/specdec over strictly local HTTP endpoints with an adaptive
// controller that bypasses speculation whenever acceptance drops.
type HTTPSpecDecBackend struct {
	mu          sync.Mutex
	controllers map[string]*specdec.AdaptiveController
	tokenizerID string
	vocabSize   int
	decodeFn    func([]int) string
}

// NewHTTPSpecDecBackend creates a live local-HTTP speculative decoding backend.
func NewHTTPSpecDecBackend() *HTTPSpecDecBackend {
	return &HTTPSpecDecBackend{
		controllers: map[string]*specdec.AdaptiveController{},
		tokenizerID: "default-bpe",
		vocabSize:   128256,
	}
}

func (b *HTTPSpecDecBackend) controllerFor(pairKey string) *specdec.AdaptiveController {
	b.mu.Lock()
	defer b.mu.Unlock()
	if c, ok := b.controllers[pairKey]; ok {
		return c
	}
	c := specdec.NewAdaptiveController(4, 1, 8)
	b.controllers[pairKey] = c
	return c
}

// Run executes up to 4 draft-verify rounds between DraftNode and TargetNode
// using internal/specdec over strictly local HTTP endpoints.
func (b *HTTPSpecDecBackend) Run(ctx context.Context, req SpecDecRequest) (SpecDecOutcome, error) {
	if err := policy.ValidateEndpoint(req.DraftNode.URL); err != nil {
		return SpecDecOutcome{}, err
	}
	if err := policy.ValidateEndpoint(req.TargetNode.URL); err != nil {
		return SpecDecOutcome{}, err
	}
	pairKey := req.DraftNode.ID + "->" + req.TargetNode.ID + ":" + req.DraftModel + "->" + req.TargetModel
	ctrl := b.controllerFor(pairKey)
	k, speculate := ctrl.Decide()
	if !speculate {
		return SpecDecOutcome{Bypassed: true, Reason: "adaptive_bypass_low_acceptance"}, nil
	}

	cli := specdec.NewClient(2 * time.Second)
	maxSteps := req.MaxTokens
	if maxSteps <= 0 || maxSteps > 16 {
		maxSteps = 4
	}
	promptTokens := encodeSimplePromptTokens(req.Prompt, b.vocabSize)
	var generated []int
	stepsRun := 0
	for len(generated) < maxSteps && stepsRun < 4 {
		k, speculate = ctrl.Decide()
		if !speculate {
			if len(generated) > 0 {
				break
			}
			return SpecDecOutcome{Bypassed: true, Reason: "adaptive_bypass"}, nil
		}
		roundStart := time.Now()
		draftPayload, _ := json.Marshal(map[string]any{
			"model":        req.DraftModel,
			"prompt":       append(append([]int(nil), promptTokens...), generated...),
			"k":            k,
			"tokenizer_id": b.tokenizerID,
			"vocab_size":   b.vocabSize,
		})
		dReq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(req.DraftNode.URL, "/")+"/v1/specdec/draft", bytes.NewReader(draftPayload))
		if err != nil {
			return SpecDecOutcome{}, err
		}
		dReq.Header.Set("Content-Type", "application/json")
		dResp, err := cli.HTTP.Do(dReq)
		if err != nil {
			return SpecDecOutcome{}, err
		}
		dBody, _ := io.ReadAll(io.LimitReader(dResp.Body, specdec.MaxFrameBytes+4096))
		_ = dResp.Body.Close()
		if dResp.StatusCode != http.StatusOK {
			return SpecDecOutcome{}, fmt.Errorf("specdec draft HTTP %d", dResp.StatusCode)
		}
		frame, err := specdec.DecodeFrame(dBody)
		if err != nil {
			return SpecDecOutcome{}, err
		}
		if err := specdec.CheckTokenizer(frame.VocabSize, frame.TokenizerID, b.vocabSize, b.tokenizerID); err != nil {
			return SpecDecOutcome{}, err
		}
		vres, err := cli.SendDraft(ctx, req.TargetNode.URL, frame)
		if err != nil {
			return SpecDecOutcome{}, err
		}
		ctrl.Update(len(vres.Accepted), len(frame.TokenIDs), time.Since(roundStart))
		stepsRun++
		generated = append(generated, vres.Accepted...)
		if vres.Bonus >= 0 {
			generated = append(generated, vres.Bonus)
		}
		if len(vres.Accepted) == 0 && vres.Bonus < 0 {
			break
		}
	}
	if len(generated) == 0 {
		return SpecDecOutcome{}, fmt.Errorf("specdec produced no tokens")
	}
	text := ""
	if b.decodeFn != nil {
		text = b.decodeFn(generated)
	} else {
		parts := make([]string, len(generated))
		for i, id := range generated {
			parts[i] = strconv.Itoa(id)
		}
		text = "specdec:" + strings.Join(parts, ",")
	}
	return SpecDecOutcome{
		Used:           true,
		Text:           text,
		TokenIDs:       generated,
		AcceptanceRate: ctrl.Acceptance(),
		DraftSteps:     stepsRun,
		Reason:         "specdec_active",
	}, nil
}

func encodeSimplePromptTokens(prompt string, vocab int) []int {
	if vocab <= 1 {
		vocab = 32000
	}
	fields := strings.Fields(prompt)
	if len(fields) == 0 {
		return []int{1}
	}
	if len(fields) > 64 {
		fields = fields[len(fields)-64:]
	}
	out := make([]int, len(fields))
	for i, f := range fields {
		h := 0
		for _, r := range f {
			h = (h*31 + int(r)) % vocab
		}
		if h < 0 {
			h = -h
		}
		out[i] = h
	}
	return out
}

// estimatePromptComplexity returns an approximate token count and heuristic
// complexity score in [0, 1] used for local tiered cascade decisions.
func estimatePromptComplexity(body map[string]any, endpoint string) (int, float64) {
	text := extractPromptText(body, endpoint)
	if text == "" {
		return 0, 0
	}
	words := len(strings.Fields(text))
	approxTokens := int(float64(words)*1.35) + 1
	score := 0.15
	if approxTokens > 300 {
		score += 0.2
	}
	if approxTokens > 1200 {
		score += 0.25
	}
	lower := strings.ToLower(text)
	for _, kw := range []string{"prove", "architect", "refactor", "security audit", "race condition", "step by step", "distributed", "theorem", "```"} {
		if strings.Contains(lower, kw) {
			score += 0.22
		}
	}
	if score > 1.0 {
		score = 1.0
	}
	return approxTokens, score
}

// evaluateLocalCascade decides whether a non-P0 request should escalate to a
// stronger local capability tier using internal/cascade.
func evaluateLocalCascade(p *Policy, laneName string, lane LanePolicy, capability string, capPolicy CapabilityPolicy, model string, explicitRawModel bool, snap FleetSnapshot, body map[string]any, endpoint string, headerMode string) (string, cascade.Decision) {
	mode := strings.ToLower(strings.TrimSpace(headerMode))
	if mode == "off" || mode == "false" || mode == "0" {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "disabled_by_header", LocalOnly: true}
	}
	if endpoint == "/v1/embeddings" {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "embeddings_no_cascade", LocalOnly: true}
	}
	if lane.Priority == 0 || strings.EqualFold(laneName, "realtime") {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "pinned_deterministic_lane", LocalOnly: true}
	}
	if !p.EffectiveAutomation().CascadeAuto && mode != "force" {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "disabled_by_policy", LocalOnly: true}
	}
	targetCap := capPolicy.CascadeEscalationCapability
	if ov, has := p.ModelOverrideFor(model); has {
		if ov.DisableCascade && mode != "force" {
			return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "disabled_by_override", LocalOnly: true}
		}
		if ov.CascadeTarget != "" {
			targetCap = ov.CascadeTarget
		}
	}
	if (!capPolicy.CascadeEnabled && mode != "force") || targetCap == "" || targetCap == capability {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "cascade_not_configured", LocalOnly: true}
	}
	if explicitRawModel && mode != "force" {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "explicit_model_pinned", LocalOnly: true}
	}
	if _, ok := p.Capabilities[targetCap]; !ok {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "escalation_capability_undefined", LocalOnly: true}
	}
	if !containsString(lane.AllowedCapabilities, targetCap) && mode != "force" {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "escalation_not_allowed_on_lane", LocalOnly: true}
	}

	firstNodes, _ := selectCandidates(p, snap, capability, "", capPolicy.RequireTags)
	secondNodes, _ := selectCandidates(p, snap, targetCap, "", p.Capabilities[targetCap].RequireTags)
	if len(secondNodes) == 0 {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "no_local_escalation_nodes", LocalOnly: true}
	}
	tier1IDs := make([]string, 0, len(firstNodes))
	for _, n := range firstNodes {
		tier1IDs = append(tier1IDs, n.ID)
	}
	if len(tier1IDs) == 0 {
		tier1IDs = []string{secondNodes[0].ID}
	}
	tier2IDs := make([]string, 0, len(secondNodes))
	for _, n := range secondNodes {
		tier2IDs = append(tier2IDs, n.ID)
	}

	cr, err := cascade.NewRouter(cascade.Config{
		Enabled:             true,
		PinnedDeterministic: lane.Priority == 0,
		Tiers: []cascade.Tier{
			{Name: "tier-1-" + capability, Capability: capability, LocalNodes: tier1IDs},
			{Name: "tier-2-" + targetCap, Capability: targetCap, LocalNodes: tier2IDs},
		},
		ComplexityThreshold: 0.6,
		ContextTokenLimit:   2048,
		VerifierMinScore:    0.75,
	})
	if err != nil {
		return capability, cascade.Decision{UseCascade: false, Capability: capability, Reason: "cascade_init_error", LocalOnly: true}
	}
	tokens, complexity := estimatePromptComplexity(body, endpoint)
	if mode == "force" {
		complexity = 1.0
	}
	dec := cr.Decide(cascade.Request{
		Lane:         laneName,
		PromptTokens: tokens,
		Complexity:   complexity,
	})
	if dec.UseCascade && dec.Escalated && dec.Capability != "" {
		return dec.Capability, dec
	}
	return capability, dec
}

// selectDraftPair picks a compatible local draft node + draft model on a
// separate node from targetNode for cross-node speculative decoding.
func selectDraftPair(p *Policy, snap FleetSnapshot, targetNode NodeView, targetModel string, headerMode string) (NodeView, string, bool) {
	mode := strings.ToLower(strings.TrimSpace(headerMode))
	if mode == "off" || mode == "false" || mode == "0" {
		return NodeView{}, "", false
	}
	if !p.EffectiveAutomation().SpecDecAuto && mode != "force" {
		return NodeView{}, "", false
	}
	var ov policy.ModelOverride
	hasOv := false
	if targetModel != "" {
		ov, hasOv = p.ModelOverrideFor(targetModel)
		if hasOv && ov.DisableSpecDec && mode != "force" {
			return NodeView{}, "", false
		}
	}

	// Explicit manual draft node/model override first.
	if hasOv && (ov.DraftNode != "" || ov.DraftModel != "") {
		draftModel := ov.DraftModel
		if draftModel == "" {
			draftModel = targetModel
		}
		for _, n := range snap.Nodes {
			if !n.Eligible() || n.ID == targetNode.ID {
				continue
			}
			if ov.DraftNode != "" && n.ID != ov.DraftNode {
				continue
			}
			if err := ValidateInferenceURL(n.URL); err != nil {
				continue
			}
			return n, draftModel, true
		}
		return NodeView{}, "", false
	}

	// Automatic draft pair selection: pick a healthy fast-capable node distinct
	// from targetNode carrying a smaller fast model.
	for _, m := range snap.Runnable {
		if m.ID == targetModel || !containsString(m.Capabilities, "fast") {
			continue
		}
		for _, id := range m.EligibleNodes {
			if id == targetNode.ID {
				continue
			}
			for _, n := range snap.Nodes {
				if n.ID == id && n.Eligible() && ValidateInferenceURL(n.URL) == nil {
					return n, m.ID, true
				}
			}
		}
	}
	return NodeView{}, "", false
}

// buildSpecDecHTTPResponse formats a SpecDecOutcome as a standard
// OpenAI-compatible JSON completion response.
func buildSpecDecHTTPResponse(endpoint, model string, out SpecDecOutcome) UpstreamResponse {
	var payload map[string]any
	if endpoint == "/v1/completions" {
		payload = map[string]any{
			"id":      "cmpl-specdec",
			"object":  "text_completion",
			"model":   model,
			"choices": []map[string]any{{"index": 0, "text": out.Text, "finish_reason": "stop"}},
			"usage":   map[string]any{"prompt_tokens": 1, "completion_tokens": len(out.TokenIDs), "total_tokens": 1 + len(out.TokenIDs)},
		}
	} else {
		payload = map[string]any{
			"id":     "chatcmpl-specdec",
			"object": "chat.completion",
			"model":  model,
			"choices": []map[string]any{{
				"index":         0,
				"message":       map[string]any{"role": "assistant", "content": out.Text},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{"prompt_tokens": 1, "completion_tokens": len(out.TokenIDs), "total_tokens": 1 + len(out.TokenIDs)},
		}
	}
	b, _ := json.Marshal(payload)
	h := http.Header{"Content-Type": []string{"application/json"}}
	return UpstreamResponse{StatusCode: http.StatusOK, Header: h, Body: b}
}
