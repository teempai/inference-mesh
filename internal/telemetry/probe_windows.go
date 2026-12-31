//go:build windows

package telemetry

import (
	"encoding/json"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

func runPowerShellJSON(script string, out any) bool {
	raw, err := runCmdTimeout(2500*time.Millisecond, "powershell", "-NoProfile", "-NonInteractive", "-Command", script)
	if err != nil || raw == "" {
		return false
	}
	return json.Unmarshal([]byte(raw), out) == nil
}

func readMemory() (totalGB, freeGB float64) {
	var osInfo struct {
		TotalVisibleMemorySize float64 `json:"TotalVisibleMemorySize"`
		FreePhysicalMemory     float64 `json:"FreePhysicalMemory"`
	}
	if runPowerShellJSON("Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json -Compress", &osInfo) {
		return osInfo.TotalVisibleMemorySize / 1024 / 1024, osInfo.FreePhysicalMemory / 1024 / 1024
	}
	return 0, 0
}

func diskUsage(path string) (totalGB, freeGB float64) {
	drive := "C:"
	if abs, err := filepath.Abs(path); err == nil && len(abs) >= 2 && abs[1] == ':' {
		drive = strings.ToUpper(abs[:2])
	}
	var disk struct {
		Size      float64 `json:"Size"`
		FreeSpace float64 `json:"FreeSpace"`
	}
	script := "Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='" + drive + "'\" | Select-Object Size,FreeSpace | ConvertTo-Json -Compress"
	if runPowerShellJSON(script, &disk) && disk.Size > 0 {
		return disk.Size / (1024 * 1024 * 1024), disk.FreeSpace / (1024 * 1024 * 1024)
	}
	return 0, 0
}

func probeCPUModel() string {
	var cpu struct {
		Name string `json:"Name"`
	}
	if runPowerShellJSON("Get-CimInstance Win32_Processor | Select-Object -First 1 Name | ConvertTo-Json -Compress", &cpu) && strings.TrimSpace(cpu.Name) != "" {
		return strings.TrimSpace(cpu.Name)
	}
	return runtime.GOARCH
}

func probePower() powerProbeResult {
	var res powerProbeResult
	var batt struct {
		BatteryStatus            int     `json:"BatteryStatus"`
		EstimatedChargeRemaining float64 `json:"EstimatedChargeRemaining"`
	}
	if runPowerShellJSON("Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress", &batt) {
		if batt.BatteryStatus == 1 {
			res.OnBattery = true
		}
		res.BatteryPct = batt.EstimatedChargeRemaining
	}
	return res
}

func probePlatformGPU() (gpuProbeResult, bool) {
	return gpuProbeResult{}, false
}
