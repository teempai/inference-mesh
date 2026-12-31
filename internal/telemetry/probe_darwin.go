//go:build darwin

package telemetry

import (
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func readMemory() (totalGB, freeGB float64) {
	if out, err := runCmdTimeout(1*time.Second, "sysctl", "-n", "hw.memsize"); err == nil {
		if bytes, perr := strconv.ParseFloat(strings.TrimSpace(out), 64); perr == nil && bytes > 0 {
			totalGB = bytes / (1024 * 1024 * 1024)
		}
	}
	if out, err := runCmdTimeout(1*time.Second, "vm_stat"); err == nil && out != "" {
		pageSize := 16384.0
		var freePages float64
		for _, line := range strings.Split(out, "\n") {
			if strings.Contains(line, "page size of") {
				for _, tok := range strings.Fields(line) {
					if v, perr := strconv.ParseFloat(tok, 64); perr == nil && v >= 4096 {
						pageSize = v
						break
					}
				}
				continue
			}
			parts := strings.SplitN(line, ":", 2)
			if len(parts) != 2 {
				continue
			}
			key := strings.TrimSpace(parts[0])
			valStr := strings.TrimSuffix(strings.TrimSpace(parts[1]), ".")
			v, perr := strconv.ParseFloat(valStr, 64)
			if perr != nil {
				continue
			}
			switch key {
			case "Pages free", "Pages inactive", "Pages speculative", "Pages purgeable":
				freePages += v
			}
		}
		if freePages > 0 {
			freeGB = (freePages * pageSize) / (1024 * 1024 * 1024)
		}
	}
	if freeGB == 0 && totalGB > 0 {
		freeGB = totalGB * 0.7
	}
	if totalGB > 0 && freeGB > totalGB {
		freeGB = totalGB
	}
	return totalGB, freeGB
}

func diskUsage(path string) (totalGB, freeGB float64) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, 0
	}
	bsize := float64(st.Bsize)
	total := float64(st.Blocks) * bsize / (1024 * 1024 * 1024)
	free := float64(st.Bavail) * bsize / (1024 * 1024 * 1024)
	return total, free
}

func probeCPUModel() string {
	if out, err := runCmdTimeout(1*time.Second, "sysctl", "-n", "machdep.cpu.brand_string"); err == nil && out != "" {
		return out
	}
	return runtime.GOARCH
}

func probePower() powerProbeResult {
	var res powerProbeResult
	out, err := runCmdTimeout(1*time.Second, "pmset", "-g", "batt")
	if err != nil || out == "" {
		return res
	}
	lower := strings.ToLower(out)
	if strings.Contains(lower, "battery power") {
		res.OnBattery = true
	}
	for _, field := range strings.Fields(out) {
		if strings.HasSuffix(field, "%;") || strings.HasSuffix(field, "%") {
			clean := strings.TrimRight(field, "%;")
			if v, perr := strconv.ParseFloat(clean, 64); perr == nil {
				res.BatteryPct = v
				break
			}
		}
	}
	return res
}

func probePlatformGPU() (gpuProbeResult, bool) {
	return gpuProbeResult{}, false
}
