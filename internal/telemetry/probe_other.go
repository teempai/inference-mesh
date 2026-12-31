//go:build !linux && !darwin && !windows

package telemetry

import "runtime"

func readMemory() (totalGB, freeGB float64) {
	return 0, 0
}

func diskUsage(path string) (totalGB, freeGB float64) {
	return 0, 0
}

func probeCPUModel() string {
	return runtime.GOARCH
}

func probePower() powerProbeResult {
	return powerProbeResult{}
}

func probePlatformGPU() (gpuProbeResult, bool) {
	return gpuProbeResult{}, false
}
