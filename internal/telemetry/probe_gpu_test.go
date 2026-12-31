package telemetry

import "testing"

func TestParseNvidiaSMIAndAppleBandwidth(t *testing.T) {
	sample := "NVIDIA GeForce RTX 4080, 16384, 14336, 12\n"
	gpu, ok := parseNvidiaSMIOutput(sample)
	if !ok {
		t.Fatal("expected valid nvidia-smi parse")
	}
	if gpu.TotalGB != 16 || gpu.FreeGB != 14 || gpu.UtilPct != 12 || gpu.BandwidthS != 717 {
		t.Fatalf("unexpected discrete GPU probe: %+v", gpu)
	}

	multi := "NVIDIA RTX 4090, 24576, 20480, 10\nNVIDIA RTX 4090, 24576, 20480, 20\n"
	mgpu, ok := parseNvidiaSMIOutput(multi)
	if !ok || mgpu.TotalGB != 48 || mgpu.FreeGB != 40 || mgpu.UtilPct != 15 || mgpu.BandwidthS != 1008 {
		t.Fatalf("unexpected multi-GPU probe: %+v", mgpu)
	}

	if bw := estimateAppleSiliconBandwidth("Apple M3 Ultra", 256); bw != 800 {
		t.Fatalf("expected 800 GB/s for Apple Ultra silicon, got %v", bw)
	}
	if bw := estimateAppleSiliconBandwidth("Apple M4 Max", 128); bw != 546 {
		t.Fatalf("expected 546 GB/s for Apple Max silicon, got %v", bw)
	}
}
