package telemetry

import (
	"context"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type gpuProbeResult struct {
	Name       string
	TotalGB    float64
	FreeGB     float64
	UtilPct    float64
	BandwidthS float64
}

type powerProbeResult struct {
	OnBattery  bool
	BatteryPct float64
	LidClosed  bool
}

func runCmdTimeout(timeout time.Duration, name string, args ...string) (string, error) {
	if _, err := exec.LookPath(name); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// probeNvidiaSMI queries NVIDIA GPUs when nvidia-smi is installed (Linux and
// Windows). Aggregates VRAM across all visible GPUs.
func probeNvidiaSMI() (gpuProbeResult, bool) {
	out, err := runCmdTimeout(1500*time.Millisecond, "nvidia-smi",
		"--query-gpu=name,memory.total,memory.free,utilization.gpu",
		"--format=csv,noheader,nounits")
	if err != nil || out == "" {
		return gpuProbeResult{}, false
	}
	return parseNvidiaSMIOutput(out)
}

func parseNvidiaSMIOutput(out string) (gpuProbeResult, bool) {
	var res gpuProbeResult
	var names []string
	var utilSum float64
	count := 0
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 3 {
			continue
		}
		name := strings.TrimSpace(parts[0])
		totMB, err1 := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
		freeMB, err2 := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
		if err1 != nil || err2 != nil || totMB <= 0 {
			continue
		}
		if name != "" {
			names = append(names, name)
		}
		res.TotalGB += totMB / 1024.0
		res.FreeGB += freeMB / 1024.0
		if len(parts) >= 4 {
			if u, err := strconv.ParseFloat(strings.TrimSpace(parts[3]), 64); err == nil {
				utilSum += u
			}
		}
		if bw := estimateNvidiaBandwidth(name, totMB/1024.0); bw > res.BandwidthS {
			res.BandwidthS = bw
		}
		count++
	}
	if count == 0 {
		return gpuProbeResult{}, false
	}
	res.Name = strings.Join(names, ", ")
	res.UtilPct = round2(utilSum / float64(count))
	res.TotalGB = round2(res.TotalGB)
	res.FreeGB = round2(res.FreeGB)
	return res, true
}

func estimateNvidiaBandwidth(name string, vramGB float64) float64 {
	l := strings.ToLower(name)
	switch {
	case strings.Contains(l, "b200"), strings.Contains(l, "h200"):
		return 4800
	case strings.Contains(l, "h100"):
		return 3350
	case strings.Contains(l, "a100"):
		return 2039
	case strings.Contains(l, "5090"):
		return 1792
	case strings.Contains(l, "4090"):
		return 1008
	case strings.Contains(l, "3090"):
		return 936
	case strings.Contains(l, "5080"):
		return 960
	case strings.Contains(l, "4080"):
		return 717
	case strings.Contains(l, "3080"):
		return 760
	case strings.Contains(l, "l40"), strings.Contains(l, "a6000"), strings.Contains(l, "6000 ada"):
		return 864
	case strings.Contains(l, "4070"), strings.Contains(l, "3070"):
		return 504
	case strings.Contains(l, "4060"), strings.Contains(l, "3060"):
		return 360
	case vramGB >= 24:
		return 800
	case vramGB >= 12:
		return 450
	default:
		return 250
	}
}

func estimateAppleSiliconBandwidth(cpu string, ramGB float64) float64 {
	l := strings.ToLower(cpu)
	if !strings.Contains(l, "apple") && !strings.Contains(l, "m1") && !strings.Contains(l, "m2") &&
		!strings.Contains(l, "m3") && !strings.Contains(l, "m4") && !strings.Contains(l, "m5") {
		return 0
	}
	switch {
	case strings.Contains(l, "ultra"):
		return 800
	case strings.Contains(l, "max"):
		if strings.Contains(l, "m4") || strings.Contains(l, "m5") {
			return 546
		}
		return 400
	case strings.Contains(l, "pro"):
		if strings.Contains(l, "m4") || strings.Contains(l, "m5") {
			return 273
		}
		return 200
	default:
		if ramGB >= 128 {
			return 546
		}
		return 120
	}
}
