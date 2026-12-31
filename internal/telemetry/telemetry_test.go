package telemetry

import (
	"sync"
	"testing"
	"time"
)

func TestMeasureMemoryBandwidth(t *testing.T) {
	bw := MeasureMemoryBandwidth(4)
	if bw <= 0.05 {
		t.Fatalf("expected positive measured memory bandwidth, got %v GB/s", bw)
	}
	if bw > 2000 {
		t.Fatalf("unrealistic bandwidth %v GB/s", bw)
	}
}

func TestProbeLocal(t *testing.T) {
	snap := ProbeLocal()
	if snap.OS == "" || snap.Arch == "" {
		t.Fatal("missing os/arch in probe")
	}
	if snap.MemoryBandwidthGBs <= 0 {
		t.Fatalf("expected measured bandwidth, got %v", snap.MemoryBandwidthGBs)
	}
	if snap.Timestamp.IsZero() {
		t.Fatal("missing timestamp")
	}
}

func TestAutoDrainTriggerAndHysteresis(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	var drained, undrained int
	ad := NewAutoDrain(AutoDrainConfig{
		TriggerAfter: 2 * time.Second,
		Cooldown:     10 * time.Second,
		Now:          func() time.Time { return now },
		OnDrain:      func(reason string) { drained++ },
		OnUndrain:    func() { undrained++ },
	})
	// Busy does not immediately drain before trigger threshold.
	if action := ad.Evaluate(Sample{OwnerBusy: true}); action != "none" || ad.Draining() {
		t.Fatalf("premature drain: %s", action)
	}
	now = now.Add(2 * time.Second)
	if action := ad.Evaluate(Sample{YieldProcesses: []string{"game"}}); action != "drain" || !ad.Draining() {
		t.Fatalf("expected drain after trigger, got %s", action)
	}
	if drained != 1 {
		t.Fatalf("expected OnDrain callback once, got %d", drained)
	}
	// Owner activity clears briefly; should not undrain before cooldown.
	now = now.Add(5 * time.Second)
	if action := ad.Evaluate(Sample{}); action != "none" || !ad.Draining() {
		t.Fatalf("premature undrain: %s", action)
	}
	// Busy again resets the clear timer.
	now = now.Add(3 * time.Second)
	if action := ad.Evaluate(Sample{OwnerBusy: true}); action != "none" || !ad.Draining() {
		t.Fatalf("busy node should stay draining: %s", action)
	}
	now = now.Add(5 * time.Second)
	if action := ad.Evaluate(Sample{}); action != "none" {
		t.Fatalf("cooldown should have restarted after re-busy: %s", action)
	}
	now = now.Add(10 * time.Second)
	if action := ad.Evaluate(Sample{}); action != "undrain" || ad.Draining() {
		t.Fatalf("expected undrain after cooldown, got %s", action)
	}
	if undrained != 1 || ad.Transitions() != 2 {
		t.Fatalf("unexpected callback/transition counts: %d %d", undrained, ad.Transitions())
	}
}

func TestAutoDrainImmediateTriggerAndReason(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	ad := NewAutoDrain(AutoDrainConfig{TriggerAfter: 0, Cooldown: time.Second, Now: func() time.Time { return now }})
	if action := ad.Evaluate(Sample{YieldProcesses: []string{"blender"}}); action != "drain" {
		t.Fatalf("expected immediate drain, got %s", action)
	}
	if ad.Reason() != "owner_busy:blender" {
		t.Fatalf("unexpected reason %q", ad.Reason())
	}
	ad.Evaluate(Sample{}) // owner idle observed at drain time
	now = now.Add(2 * time.Second)
	ad.Evaluate(Sample{})
	if ad.Draining() {
		t.Fatal("expected undrain after cooldown")
	}
}

func TestYieldProcessDetection(t *testing.T) {
	hits := DetectYieldProcesses(
		[]string{"Blender", "cargo", "ollama"},
		func() []string { return []string{"bash", "blender", "cargo"} },
	)
	if len(hits) != 2 || hits[0] != "Blender" || hits[1] != "cargo" {
		t.Fatalf("unexpected yield hits: %v", hits)
	}
	if got := DetectYieldProcesses(nil, func() []string { return []string{"x"} }); len(got) != 0 {
		t.Fatalf("empty config should hit nothing: %v", got)
	}
	// Default detector must not panic on any OS.
	_ = DefaultYieldDetector()()
}

func TestEffectiveOwnerBusy(t *testing.T) {
	if (Sample{OnBattery: true}).EffectiveOwnerBusy() {
		t.Fatal("battery alone should not be owner-busy")
	}
	if !(Sample{YieldProcesses: []string{"x"}}).EffectiveOwnerBusy() {
		t.Fatal("yield process should imply owner busy")
	}
	if !(Sample{OwnerBusy: true}).EffectiveOwnerBusy() {
		t.Fatal("explicit owner busy mismatch")
	}
}

func TestAutoDrainConcurrentEvaluate(t *testing.T) {
	ad := NewAutoDrain(AutoDrainConfig{TriggerAfter: 0, Cooldown: 0})
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				ad.Evaluate(Sample{OwnerBusy: j%2 == 0})
				_ = ad.Draining()
			}
		}(i)
	}
	wg.Wait()
}
