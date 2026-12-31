//go:build linux

package telemetry

import (
	"os"
	"path/filepath"
	"testing"
)

func TestParseLinuxDRMDevicesAMDAPUAndDiscrete(t *testing.T) {
	// Simulate an AMD APU with 512MB carved VRAM + 32GB GTT shared memory.
	apuDir := filepath.Join(t.TempDir(), "card0", "device")
	if err := os.MkdirAll(apuDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(apuDir, "vendor"), []byte("0x1002\n"), 0o644)
	_ = os.WriteFile(filepath.Join(apuDir, "mem_info_vram_total"), []byte("536870912\n"), 0o644)
	_ = os.WriteFile(filepath.Join(apuDir, "mem_info_vram_used"), []byte("134217728\n"), 0o644)
	_ = os.WriteFile(filepath.Join(apuDir, "mem_info_gtt_total"), []byte("34359738368\n"), 0o644)
	_ = os.WriteFile(filepath.Join(apuDir, "mem_info_gtt_used"), []byte("2147483648\n"), 0o644)

	gpu, ok := parseLinuxDRMDevices([]string{apuDir})
	if !ok {
		t.Fatal("expected AMD APU DRM sysfs probe to succeed")
	}
	if gpu.TotalGB != 32.5 || gpu.FreeGB != 30.38 || gpu.Name != "AMD Radeon GPU" {
		t.Fatalf("unexpected AMD APU probe: %+v", gpu)
	}

	// Simulate a discrete 16GB AMD GPU (dedicated VRAM > 2GB -> report VRAM only).
	dgpuDir := filepath.Join(t.TempDir(), "card1", "device")
	if err := os.MkdirAll(dgpuDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(dgpuDir, "product_name"), []byte("AMD Radeon RX 7900 GRE\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dgpuDir, "mem_info_vram_total"), []byte("17179869184\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dgpuDir, "mem_info_vram_used"), []byte("1073741824\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dgpuDir, "mem_info_gtt_total"), []byte("34359738368\n"), 0o644)

	dgpu, ok := parseLinuxDRMDevices([]string{dgpuDir})
	if !ok || dgpu.TotalGB != 16 || dgpu.FreeGB != 15 || dgpu.Name != "AMD Radeon RX 7900 GRE" {
		t.Fatalf("unexpected discrete AMD GPU probe: %+v", dgpu)
	}
}
