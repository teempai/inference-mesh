//go:build linux

package telemetry

import (
	"bufio"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
)

func readMemory() (totalGB, freeGB float64) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	var totalKB, availKB float64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		v, _ := strconv.ParseFloat(fields[1], 64)
		switch strings.TrimSuffix(fields[0], ":") {
		case "MemTotal":
			totalKB = v
		case "MemAvailable":
			availKB = v
		}
	}
	return totalKB / 1024 / 1024, availKB / 1024 / 1024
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
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return runtime.GOARCH
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(strings.ToLower(line), "model name") {
			if i := strings.Index(line, ":"); i >= 0 {
				return strings.TrimSpace(line[i+1:])
			}
		}
	}
	return runtime.GOARCH
}

func probePower() powerProbeResult {
	var res powerProbeResult
	entries, err := os.ReadDir("/sys/class/power_supply")
	if err == nil {
		for _, e := range entries {
			base := filepath.Join("/sys/class/power_supply", e.Name())
			typ, err := os.ReadFile(filepath.Join(base, "type"))
			if err != nil || !strings.EqualFold(strings.TrimSpace(string(typ)), "Battery") {
				continue
			}
			if st, err := os.ReadFile(filepath.Join(base, "status")); err == nil {
				if strings.EqualFold(strings.TrimSpace(string(st)), "Discharging") {
					res.OnBattery = true
				}
			}
			if capB, err := os.ReadFile(filepath.Join(base, "capacity")); err == nil {
				if v, perr := strconv.ParseFloat(strings.TrimSpace(string(capB)), 64); perr == nil {
					res.BatteryPct = v
				}
			}
		}
	}
	lids, err := filepath.Glob("/proc/acpi/button/lid/*/state")
	if err == nil {
		for _, lid := range lids {
			if b, err := os.ReadFile(lid); err == nil {
				if strings.Contains(strings.ToLower(string(b)), "closed") {
					res.LidClosed = true
				}
			}
		}
	}
	return res
}

// probePlatformGPU reads Linux DRM sysfs (amdgpu) VRAM/GTT counters as a
// stdlib-only fallback when nvidia-smi is not present (e.g. AMD discrete GPUs
// and Radeon integrated APUs).
func probePlatformGPU() (gpuProbeResult, bool) {
	cards, err := filepath.Glob("/sys/class/drm/card[0-9]*/device")
	if err != nil || len(cards) == 0 {
		return gpuProbeResult{}, false
	}
	return parseLinuxDRMDevices(cards)
}

func parseLinuxDRMDevices(deviceDirs []string) (gpuProbeResult, bool) {
	var res gpuProbeResult
	var names []string
	count := 0
	for _, dev := range deviceDirs {
		vramTotB, err1 := readSysfsInt64(filepath.Join(dev, "mem_info_vram_total"))
		vramUsedB, _ := readSysfsInt64(filepath.Join(dev, "mem_info_vram_used"))
		gttTotB, errGTT := readSysfsInt64(filepath.Join(dev, "mem_info_gtt_total"))
		gttUsedB, _ := readSysfsInt64(filepath.Join(dev, "mem_info_gtt_used"))
		if err1 != nil && errGTT != nil {
			continue
		}
		totB := vramTotB
		usedB := vramUsedB
		// On AMD APUs with tiny carved-out VRAM (<=2GB) and large shared GTT,
		// report combined usable GPU-accessible memory.
		if errGTT == nil && gttTotB > vramTotB && vramTotB <= 2<<30 {
			totB = vramTotB + gttTotB
			usedB = vramUsedB + gttUsedB
		}
		if totB <= 0 {
			continue
		}
		freeB := totB - usedB
		if freeB < 0 {
			freeB = 0
		}
		res.TotalGB += float64(totB) / (1024 * 1024 * 1024)
		res.FreeGB += float64(freeB) / (1024 * 1024 * 1024)
		if prod, err := os.ReadFile(filepath.Join(dev, "product_name")); err == nil && strings.TrimSpace(string(prod)) != "" {
			names = append(names, strings.TrimSpace(string(prod)))
		} else if vend, err := os.ReadFile(filepath.Join(dev, "vendor")); err == nil && strings.EqualFold(strings.TrimSpace(string(vend)), "0x1002") {
			names = append(names, "AMD Radeon GPU")
		}
		count++
	}
	if count == 0 {
		return gpuProbeResult{}, false
	}
	res.TotalGB = round2(res.TotalGB)
	res.FreeGB = round2(res.FreeGB)
	if len(names) > 0 {
		res.Name = strings.Join(names, ", ")
	}
	return res, true
}

func readSysfsInt64(path string) (int64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
}
