// Package specdec implements zero-RDMA cross-node speculative decoding for
// inference-mesh: compact draft-verify frames over plain local HTTP,
// exact rejection sampling, tokenizer compatibility guards, and an adaptive
// draft-length controller that bypasses speculation when it is not profitable.
package specdec

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/teempai/inference-mesh/internal/policy"
)

// Errors returned by the speculative decoder.
var (
	ErrTokenizerMismatch = errors.New("tokenizer incompatible with target model")
	ErrFrameTooLarge     = errors.New("speculative frame exceeds compact size budget")
	ErrInvalidFrame      = errors.New("invalid speculative frame")
	ErrNonLocalDraftNode = errors.New("draft/verify node must be local or private mesh")
)

// Frame is a compact draft token frame sent from drafter to target. It carries
// token IDs and draft log-probabilities only — never prompt text or logits.
type Frame struct {
	RequestID   string    `json:"request_id,omitempty"`
	TokenIDs    []int     `json:"token_ids"`
	DraftLogp   []float64 `json:"draft_logprobs"`
	VocabSize   int       `json:"vocab_size"`
	TokenizerID string    `json:"tokenizer_id"`
}

// Validate checks frame consistency.
func (f Frame) Validate() error {
	if len(f.TokenIDs) == 0 {
		return fmt.Errorf("%w: empty token_ids", ErrInvalidFrame)
	}
	if len(f.TokenIDs) != len(f.DraftLogp) {
		return fmt.Errorf("%w: token_ids and draft_logprobs length mismatch", ErrInvalidFrame)
	}
	if f.VocabSize <= 0 {
		return fmt.Errorf("%w: vocab_size must be positive", ErrInvalidFrame)
	}
	for _, t := range f.TokenIDs {
		if t < 0 || t >= f.VocabSize {
			return fmt.Errorf("%w: token id %d out of range", ErrInvalidFrame, t)
		}
	}
	for _, lp := range f.DraftLogp {
		if math.IsNaN(lp) || math.IsInf(lp, 0) || lp > 1e-9 {
			return fmt.Errorf("%w: draft_logprobs must be finite log probabilities <= 0", ErrInvalidFrame)
		}
	}
	if strings.TrimSpace(f.TokenizerID) == "" {
		return fmt.Errorf("%w: tokenizer_id required", ErrInvalidFrame)
	}
	return nil
}

// MaxFrameBytes is the compact frame budget (~16 KB for k<=64 tokens).
const MaxFrameBytes = 16 * 1024

// EncodeFrame serializes a frame and enforces the compact bytes/KB budget.
func EncodeFrame(f Frame) ([]byte, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	b, err := json.Marshal(f)
	if err != nil {
		return nil, err
	}
	if len(b) > MaxFrameBytes {
		return nil, fmt.Errorf("%w: %d bytes > %d", ErrFrameTooLarge, len(b), MaxFrameBytes)
	}
	return b, nil
}

// DecodeFrame parses and validates a frame.
func DecodeFrame(b []byte) (Frame, error) {
	if len(b) > MaxFrameBytes {
		return Frame{}, ErrFrameTooLarge
	}
	var f Frame
	if err := json.Unmarshal(b, &f); err != nil {
		return Frame{}, fmt.Errorf("%w: %v", ErrInvalidFrame, err)
	}
	if err := f.Validate(); err != nil {
		return Frame{}, err
	}
	return f, nil
}

// CheckTokenizer verifies drafter and target share the same tokenizer identity
// and vocabulary size.
func CheckTokenizer(draftVocab int, draftTokenizer string, targetVocab int, targetTokenizer string) error {
	if draftVocab != targetVocab || strings.TrimSpace(draftTokenizer) == "" || draftTokenizer != targetTokenizer {
		return fmt.Errorf("%w: draft=(%s,%d) target=(%s,%d)", ErrTokenizerMismatch, draftTokenizer, draftVocab, targetTokenizer, targetVocab)
	}
	return nil
}

// RNG is the randomness source used by rejection sampling.
type RNG interface {
	Float64() float64
	Intn(n int) int
}

type mathRNG struct{ *rand.Rand }

func (r mathRNG) Float64() float64 { return r.Rand.Float64() }
func (r mathRNG) Intn(n int) int   { return r.Rand.Intn(n) }

// DefaultRNG returns a seeded concurrency-safe-enough RNG for sampling.
func DefaultRNG() RNG { return mathRNG{rand.New(rand.NewSource(time.Now().UnixNano()))} }

// VerifyResult is the batched target verification output.
type VerifyResult struct {
	Accepted   []int `json:"accepted"`
	Bonus      int   `json:"bonus"`       // resampled token on reject, or bonus token on full accept; -1 if unavailable
	RejectedAt int   `json:"rejected_at"` // -1 when all drafts accepted
	Verified   int   `json:"verified"`
}

// VerifyExact verifies draft tokens against target distributions using exact
// rejection sampling. target[i] is the target next-token distribution at draft
// position i; draft[i] is the drafter distribution that produced draftTokens[i].
// target may include one extra row (index len(draftTokens)) to sample the bonus
// token after full acceptance.
func VerifyExact(target [][]float64, draft [][]float64, draftTokens []int, rng RNG) (VerifyResult, error) {
	k := len(draftTokens)
	if k == 0 {
		return VerifyResult{}, fmt.Errorf("%w: no draft tokens", ErrInvalidFrame)
	}
	if len(target) < k || len(draft) < k {
		return VerifyResult{}, fmt.Errorf("%w: need %d distributions, target=%d draft=%d", ErrInvalidFrame, k, len(target), len(draft))
	}
	if rng == nil {
		rng = DefaultRNG()
	}
	for i := 0; i < k; i++ {
		if len(target[i]) == 0 || len(draft[i]) == 0 || len(target[i]) != len(draft[i]) {
			return VerifyResult{}, fmt.Errorf("%w: distribution length mismatch at %d", ErrInvalidFrame, i)
		}
		tok := draftTokens[i]
		if tok < 0 || tok >= len(target[i]) {
			return VerifyResult{}, fmt.Errorf("%w: token id %d out of range at %d", ErrInvalidFrame, tok, i)
		}
		tp := target[i][tok]
		qp := draft[i][tok]
		if tp < 0 || qp < 0 || tp > 1+1e-9 || qp > 1+1e-9 {
			return VerifyResult{}, fmt.Errorf("%w: invalid probability at %d", ErrInvalidFrame, i)
		}
		acceptProb := 1.0
		if qp <= 0 {
			if tp > 0 {
				acceptProb = 1.0
			} else {
				acceptProb = 0
			}
		} else if tp < qp {
			acceptProb = tp / qp
		}
		if rng.Float64() < acceptProb {
			continue
		}
		// Rejection: sample from normalized residual max(0, p - q).
		bonus, err := sampleResidual(target[i], draft[i], rng)
		if err != nil {
			return VerifyResult{}, err
		}
		acc := append([]int(nil), draftTokens[:i]...)
		return VerifyResult{Accepted: acc, Bonus: bonus, RejectedAt: i, Verified: k}, nil
	}
	res := VerifyResult{Accepted: append([]int(nil), draftTokens...), Bonus: -1, RejectedAt: -1, Verified: k}
	if len(target) > k && len(target[k]) > 0 {
		b, err := sampleDist(target[k], rng)
		if err != nil {
			return VerifyResult{}, err
		}
		res.Bonus = b
	}
	return res, nil
}

func sampleResidual(p, q []float64, rng RNG) (int, error) {
	residual := make([]float64, len(p))
	sum := 0.0
	for i := range p {
		v := p[i] - q[i]
		if v > 0 {
			residual[i] = v
			sum += v
		}
	}
	if sum <= 0 {
		// Degenerate case (should not occur after rejection): fall back to target.
		return sampleDist(p, rng)
	}
	for i := range residual {
		residual[i] /= sum
	}
	return sampleDist(residual, rng)
}

func sampleDist(p []float64, rng RNG) (int, error) {
	sum := 0.0
	for _, v := range p {
		if v < 0 || math.IsNaN(v) {
			return 0, fmt.Errorf("%w: negative probability", ErrInvalidFrame)
		}
		sum += v
	}
	if sum <= 0 {
		return 0, fmt.Errorf("%w: zero-mass distribution", ErrInvalidFrame)
	}
	r := rng.Float64() * sum
	acc := 0.0
	for i, v := range p {
		acc += v
		if r < acc {
			return i, nil
		}
	}
	return len(p) - 1, nil
}

// AdaptiveController adjusts draft length k using live acceptance and RTT,
// bypassing speculation when acceptance collapses or latency exceeds break-even.
type AdaptiveController struct {
	K             int
	MinK          int
	MaxK          int
	MinAcceptance float64
	TargetAccept  float64
	MaxRTT        time.Duration
	ByPassBelow   float64
	alpha         float64
	acceptEWMA    float64
	rttEWMA       time.Duration
	bypass        bool
	samples       int
}

// NewAdaptiveController returns a controller with conservative defaults.
func NewAdaptiveController(k, minK, maxK int) *AdaptiveController {
	if minK <= 0 {
		minK = 1
	}
	if maxK < minK {
		maxK = minK
	}
	if k < minK {
		k = minK
	}
	if k > maxK {
		k = maxK
	}
	return &AdaptiveController{
		K: k, MinK: minK, MaxK: maxK,
		MinAcceptance: 0.45, TargetAccept: 0.75, MaxRTT: 250 * time.Millisecond,
		ByPassBelow: 0.2, alpha: 0.35,
	}
}

// Update records one verification outcome and recomputes k/bypass.
func (c *AdaptiveController) Update(accepted, proposed int, rtt time.Duration) {
	if proposed <= 0 {
		return
	}
	acc := float64(accepted) / float64(proposed)
	if acc > 1 {
		acc = 1
	}
	if c.samples == 0 {
		c.acceptEWMA = acc
		c.rttEWMA = rtt
	} else {
		c.acceptEWMA = c.alpha*acc + (1-c.alpha)*c.acceptEWMA
		c.rttEWMA = time.Duration(float64(c.alpha)*float64(rtt) + (1-c.alpha)*float64(c.rttEWMA))
	}
	c.samples++
	if c.rttEWMA > c.MaxRTT*2 || c.acceptEWMA < c.ByPassBelow {
		c.bypass = true
	} else if c.rttEWMA <= c.MaxRTT && c.acceptEWMA >= c.ByPassBelow*1.25 {
		c.bypass = false
	}
	if c.rttEWMA > c.MaxRTT || c.acceptEWMA < c.MinAcceptance {
		if c.K > c.MinK {
			c.K--
		}
	} else if c.acceptEWMA >= c.TargetAccept && c.rttEWMA <= c.MaxRTT/2 && c.K < c.MaxK {
		c.K++
	}
}

// Decide returns the current draft length and whether to speculate.
func (c *AdaptiveController) Decide() (int, bool) {
	return c.K, !c.bypass
}

// Acceptance returns the current EWMA acceptance rate.
func (c *AdaptiveController) Acceptance() float64 { return c.acceptEWMA }

// Bypassed reports whether speculation is currently bypassed.
func (c *AdaptiveController) Bypassed() bool { return c.bypass }

// SpeedModel estimates end-to-end throughput for speculative verification over
// a plain LAN/mesh link.
type SpeedModel struct {
	DraftTokensPerSec  float64
	TargetTokensPerSec float64
	VerifyLatencyMs    float64
	RTTMs              float64
}

// EstimatedSpeedup returns expected throughput multiplier vs. plain target
// generation for draft length k and acceptance rate acc. Exact acceptance
// yields k accepted drafts plus one bonus in a single target pass.
func (m SpeedModel) EstimatedSpeedup(k int, acc float64) float64 {
	if k <= 0 || m.TargetTokensPerSec <= 0 || m.DraftTokensPerSec <= 0 {
		return 1
	}
	if acc < 0 {
		acc = 0
	}
	if acc > 1 {
		acc = 1
	}
	expectedAccepted := 0.0
	p := 1.0
	for i := 0; i < k; i++ {
		p *= acc
		expectedAccepted += p
	}
	// Tokens per second when verifying k drafts: one target forward pass
	// produces expectedAccepted accepted draft tokens (plus bonus).
	draftTimeS := float64(k) / m.DraftTokensPerSec
	verifyTimeS := (m.VerifyLatencyMs + m.RTTMs) / 1000.0
	targetTimeS := 1.0 / m.TargetTokensPerSec
	cycleS := draftTimeS + verifyTimeS + targetTimeS
	if cycleS <= 0 {
		return 1
	}
	specTokS := (expectedAccepted + 1.0) / cycleS
	return specTokS / m.TargetTokensPerSec
}

// Client is a compact draft-verify transport over local HTTP.
type Client struct {
	HTTP  *http.Client
	Local func(rawurl string) error
}

// NewClient returns a client with strict local-only endpoint validation,
// proxies disabled, redirects blocked, and dial-time local IP checks.
func NewClient(timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	return &Client{
		HTTP: &http.Client{
			Timeout: timeout,
			Transport: &http.Transport{
				Proxy:       nil,
				DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: timeout}),
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		Local: ValidateLocalEndpoint,
	}
}

// ValidateLocalEndpoint enforces local-only addresses for draft/verify calls.
func ValidateLocalEndpoint(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return fmt.Errorf("%w: invalid URL %q", ErrNonLocalDraftNode, raw)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("%w: unsupported scheme %q", ErrNonLocalDraftNode, u.Scheme)
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return nil
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return fmt.Errorf("%w: host %q must be loopback/private IP or localhost", ErrNonLocalDraftNode, host)
	}
	if policy.IsLocalIP(ip) {
		return nil
	}
	return fmt.Errorf("%w: %q is not a local/private address", ErrNonLocalDraftNode, host)
}

// SendDraft posts a frame to a local verify node and decodes the result.
func (c *Client) SendDraft(ctx context.Context, endpoint string, f Frame) (VerifyResult, error) {
	localCheck := c.Local
	if localCheck == nil {
		localCheck = ValidateLocalEndpoint
	}
	if err := localCheck(endpoint); err != nil {
		return VerifyResult{}, err
	}
	body, err := EncodeFrame(f)
	if err != nil {
		return VerifyResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(endpoint, "/")+"/v1/specdec/verify", bytes.NewReader(body))
	if err != nil {
		return VerifyResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	cli := c.HTTP
	if cli == nil {
		cli = http.DefaultClient
	}
	resp, err := cli.Do(req)
	if err != nil {
		return VerifyResult{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, MaxFrameBytes+4096))
	if err != nil {
		return VerifyResult{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return VerifyResult{}, fmt.Errorf("specdec verify failed: HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	var out VerifyResult
	if err := json.Unmarshal(data, &out); err != nil {
		return VerifyResult{}, fmt.Errorf("%w: %v", ErrInvalidFrame, err)
	}
	return out, nil
}
