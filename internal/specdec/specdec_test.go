package specdec

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type seededRNG struct{ r *rand.Rand }

func (s seededRNG) Float64() float64 { return s.r.Float64() }
func (s seededRNG) Intn(n int) int   { return s.r.Intn(n) }

// sampleDraft draws a draft token from q and returns its log probability.
func sampleDraft(q []float64, rng RNG) (int, float64) {
	tok, _ := sampleDist(q, rng)
	return tok, math.Log(q[tok])
}

func TestRejectionSamplingPreservesTargetDistribution(t *testing.T) {
	target := []float64{0.15, 0.55, 0.30}
	draft := []float64{0.60, 0.25, 0.15}
	targetNext := []float64{0.2, 0.3, 0.5}
	rng := seededRNG{rand.New(rand.NewSource(42))}
	// Run speculative decoding cycles. For each cycle, sample a draft token
	// x ~ q, build a 1-token frame, verify against p. Record the emitted first
	// token: accepted draft token if accepted, otherwise the resampled bonus.
	counts := make([]int, 3)
	const trials = 60000
	for i := 0; i < trials; i++ {
		x, logq := sampleDraft(draft, rng)
		// Sanity: logq matches q[x].
		if math.Abs(math.Exp(logq)-draft[x]) > 1e-12 {
			t.Fatal("logprob mismatch")
		}
		res, err := VerifyExact([][]float64{target, targetNext}, [][]float64{draft}, []int{x}, rng)
		if err != nil {
			t.Fatalf("verify: %v", err)
		}
		var emitted int
		if len(res.Accepted) == 1 {
			emitted = res.Accepted[0]
			// On full acceptance a bonus token is also emitted.
			if res.Bonus < 0 || res.Bonus >= len(targetNext) {
				t.Fatalf("expected bonus token, got %+v", res)
			}
		} else {
			if res.RejectedAt != 0 || res.Bonus < 0 {
				t.Fatalf("expected rejection at 0 with resampled token, got %+v", res)
			}
			emitted = res.Bonus
		}
		counts[emitted]++
	}
	for i, want := range target {
		got := float64(counts[i]) / float64(trials)
		if math.Abs(got-want) > 0.015 {
			t.Errorf("token %d: empirical=%.4f target=%.4f (counts=%v)", i, got, want, counts)
		}
	}
}

func TestRejectionAllAcceptedAndMultiToken(t *testing.T) {
	target := [][]float64{{0.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}}
	draft := [][]float64{{0.0, 1.0}, {0.0, 1.0}}
	rng := seededRNG{rand.New(rand.NewSource(1))}
	res, err := VerifyExact(target, draft, []int{1, 1}, rng)
	if err != nil {
		t.Fatal(err)
	}
	if res.RejectedAt != -1 || len(res.Accepted) != 2 || res.Accepted[0] != 1 || res.Accepted[1] != 1 || res.Bonus != 0 {
		t.Fatalf("unexpected full accept: %+v", res)
	}
	// Guaranteed rejection at position 1 unless rng draws < 0.25. Use target
	// probability 0 to force rejection deterministically.
	target[1] = []float64{1.0, 0.0}
	res, err = VerifyExact(target, draft, []int{1, 1}, rng)
	if err != nil {
		t.Fatal(err)
	}
	if res.RejectedAt != 1 || len(res.Accepted) != 1 || res.Accepted[0] != 1 || res.Bonus != 0 {
		t.Fatalf("unexpected partial reject: %+v", res)
	}
}

func TestVerifyExactInvalidInputs(t *testing.T) {
	if _, err := VerifyExact(nil, nil, nil, nil); err == nil {
		t.Fatal("expected error for empty draft")
	}
	if _, err := VerifyExact([][]float64{{1}}, nil, []int{0}, nil); err == nil {
		t.Fatal("expected error for missing draft dist")
	}
	if _, err := VerifyExact([][]float64{{1, 0}}, [][]float64{{1, 0}}, []int{5}, nil); err == nil {
		t.Fatal("expected error for token out of range")
	}
}

func TestTokenizerCompatibilityGuard(t *testing.T) {
	if err := CheckTokenizer(32000, "qwen-v1", 32000, "qwen-v1"); err != nil {
		t.Fatalf("compatible tokenizers rejected: %v", err)
	}
	if err := CheckTokenizer(32000, "qwen-v1", 32001, "qwen-v1"); !errors.Is(err, ErrTokenizerMismatch) {
		t.Fatalf("vocab size mismatch must fail: %v", err)
	}
	if err := CheckTokenizer(32000, "llama-v3", 32000, "qwen-v1"); !errors.Is(err, ErrTokenizerMismatch) {
		t.Fatalf("tokenizer identity mismatch must fail: %v", err)
	}
	if err := CheckTokenizer(32000, "", 32000, ""); !errors.Is(err, ErrTokenizerMismatch) {
		t.Fatalf("empty tokenizer id must fail: %v", err)
	}
}

func TestAdaptiveDraftLengthFallback(t *testing.T) {
	c := NewAdaptiveController(4, 1, 8)
	if c.Bypassed() {
		t.Fatal("fresh controller should not bypass")
	}
	// High acceptance + low RTT grows k.
	for i := 0; i < 6; i++ {
		c.Update(4, 4, 5*time.Millisecond)
	}
	if c.K <= 4 {
		t.Fatalf("expected k to grow on strong acceptance, got %d", c.K)
	}
	// Low acceptance triggers shrink + bypass.
	for i := 0; i < 8; i++ {
		c.Update(0, 8, 50*time.Millisecond)
	}
	k, speculate := c.Decide()
	if speculate || !c.Bypassed() || k != c.MinK {
		t.Fatalf("expected bypass at min k after low acceptance: k=%d speculate=%v bypass=%v acc=%.3f", k, speculate, c.Bypassed(), c.Acceptance())
	}
	// Recovery: high acceptance and low RTT restores speculation.
	for i := 0; i < 15; i++ {
		c.Update(4, 4, 5*time.Millisecond)
	}
	k, speculate = c.Decide()
	if !speculate || c.Bypassed() {
		t.Fatalf("expected speculation recovery, k=%d bypass=%v", k, c.Bypassed())
	}
	// Very high RTT triggers bypass even with high acceptance.
	for i := 0; i < 10; i++ {
		c.Update(4, 4, 2*time.Second)
	}
	if !c.Bypassed() {
		t.Fatal("high RTT should bypass speculation")
	}
	c.Update(1, 0, time.Millisecond) // no-op guard
}

func TestSpeedModelLANLatencySpeedup(t *testing.T) {
	m := SpeedModel{DraftTokensPerSec: 400, TargetTokensPerSec: 40, VerifyLatencyMs: 25, RTTMs: 8}
	base := m.EstimatedSpeedup(0, 0.8)
	if base != 1 {
		t.Fatalf("k=0 should be baseline 1.0, got %v", base)
	}
	fast := m.EstimatedSpeedup(4, 0.85)
	if fast <= 1.0 {
		t.Fatalf("expected LAN speculative speedup > 1, got %.2f", fast)
	}
	// High RTT erodes speedup and may fall below break-even.
	mRTT := m
	mRTT.RTTMs = 500
	if mRTT.EstimatedSpeedup(4, 0.85) >= fast {
		t.Fatal("high RTT should reduce speedup")
	}
	if got := m.EstimatedSpeedup(4, 0.0); got >= 1.0 {
		t.Fatalf("zero acceptance k=4 should not beat baseline, got %.2f", got)
	}
}

func TestFrameEncodeDecodeCompactAndValidation(t *testing.T) {
	f := Frame{
		RequestID: "req-1", TokenIDs: []int{1, 2, 3, 4},
		DraftLogp: []float64{-0.1, -0.2, -0.3, -0.4},
		VocabSize: 32000, TokenizerID: "qwen-v1",
	}
	b, err := EncodeFrame(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(b) > 1024 {
		t.Fatalf("frame should be compact bytes/KB, got %d bytes", len(b))
	}
	dec, err := DecodeFrame(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(dec.TokenIDs) != 4 || dec.DraftLogp[1] != -0.2 || dec.TokenizerID != "qwen-v1" {
		t.Fatalf("roundtrip mismatch: %+v", dec)
	}
	bad := f
	bad.DraftLogp = []float64{-0.1}
	if _, err := EncodeFrame(bad); !errors.Is(err, ErrInvalidFrame) {
		t.Fatalf("length mismatch should fail: %v", err)
	}
	bad = f
	bad.DraftLogp = []float64{0.5, -0.2, -0.3, -0.4}
	if _, err := EncodeFrame(bad); !errors.Is(err, ErrInvalidFrame) {
		t.Fatalf("positive logprob should fail: %v", err)
	}
	bad = f
	bad.VocabSize = 2
	if _, err := EncodeFrame(bad); !errors.Is(err, ErrInvalidFrame) {
		t.Fatalf("out of range token should fail: %v", err)
	}
	if _, err := DecodeFrame([]byte("not json")); !errors.Is(err, ErrInvalidFrame) {
		t.Fatalf("bad json should fail: %v", err)
	}
	big := strings.Repeat("x", MaxFrameBytes+1)
	if _, err := DecodeFrame([]byte(big)); !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("oversized frame should fail: %v", err)
	}
}

func TestLocalOnlyDraftTransportRejectsPublic(t *testing.T) {
	local := []string{"http://127.0.0.1:8000", "http://localhost:7000", "http://10.0.0.4:8000", "http://192.168.1.5:8000", "http://100.100.1.1:8000", "https://[::1]:8000"}
	for _, u := range local {
		if err := ValidateLocalEndpoint(u); err != nil {
			t.Errorf("local endpoint %s rejected: %v", u, err)
		}
	}
	remote := []string{"https://api.example.com/v1", "http://8.8.8.8:8000", "http://1.1.1.1", "ftp://127.0.0.1:8000", "not-a-url"}
	for _, u := range remote {
		if err := ValidateLocalEndpoint(u); !errors.Is(err, ErrNonLocalDraftNode) {
			t.Errorf("public endpoint %s should be rejected, got %v", u, err)
		}
	}
}

type rngProvider struct{}

func TestClientSendDraftLocalHTTP(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/specdec/verify" || r.Method != http.MethodPost {
			http.Error(w, "not found", 404)
			return
		}
		var f Frame
		if err := json.NewDecoder(r.Body).Decode(&f); err != nil || f.Validate() != nil {
			http.Error(w, "bad frame", 400)
			return
		}
		_ = json.NewEncoder(w).Encode(VerifyResult{Accepted: f.TokenIDs, Bonus: 0, RejectedAt: -1, Verified: len(f.TokenIDs)})
	}))
	defer srv.Close()
	cli := NewClient(time.Second)
	f := Frame{TokenIDs: []int{1, 2}, DraftLogp: []float64{-0.1, -0.2}, VocabSize: 10, TokenizerID: "qwen"}
	res, err := cli.SendDraft(context.Background(), srv.URL, f)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Accepted) != 2 || res.Bonus != 0 {
		t.Fatalf("unexpected result: %+v", res)
	}
	// Invalid frames are rejected before sending.
	if _, err := cli.SendDraft(context.Background(), srv.URL, Frame{}); err == nil {
		t.Fatal("expected validation failure")
	}
	// Public endpoint rejected fail-closed.
	if _, err := cli.SendDraft(context.Background(), "https://api.example.com", f); !errors.Is(err, ErrNonLocalDraftNode) {
		t.Fatalf("expected non-local rejection, got %v", err)
	}
}
