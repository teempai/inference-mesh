// Package telemetry implements live hardware telemetry, memory-bandwidth
// micro-benchmarking, owner-busy detection, and auto-drain with hysteresis.
package telemetry

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Snapshot is a point-in-time device telemetry sample.
type Snapshot struct {
	Timestamp          time.Time `json:"timestamp"`
	OS                 string    `json:"os"`
	Arch               string    `json:"arch"`
	CPU                string    `json:"cpu"`
	GPU                string    `json:"gpu,omitempty"`
	RAMTotalGB         float64   `json:"ram_total_gb"`
	RAMFreeGB          float64   `json:"ram_free_gb"`
	VRAMTotalGB        float64   `json:"vram_total_gb"`
	VRAMFreeGB         float64   `json:"vram_free_gb"`
	UnifiedMemory      bool      `json:"unified_memory"`
	MemoryBandwidthGBs float64   `json:"memory_bandwidth_gbs"`
	DiskTotalGB        float64   `json:"disk_total_gb"`
	DiskFreeGB         float64   `json:"disk_free_gb"`
	DiskBudgetGB       float64   `json:"disk_budget_gb"`
	MaxDiskGB          float64   `json:"max_disk_gb"`
	AutoDownload       bool      `json:"auto_download"`
	GPUUtilPct         float64   `json:"gpu_util_pct"`
	BatteryPct         float64   `json:"battery_pct"`
	OnBattery          bool      `json:"on_battery"`
	LidClosed          bool      `json:"lid_closed"`
	YieldProcesses     []string  `json:"yield_processes"`
	OwnerBusy          bool      `json:"owner_busy"`
}

// Sample is the input to the auto-drain hysteresis controller.
type Sample struct {
	OwnerBusy      bool
	YieldProcesses []string
	BatteryPct     float64
	OnBattery      bool
	LidClosed      bool
	VRAMFreeGB     float64
}

// EffectiveOwnerBusy determines whether the device owner is busy.
func (s Sample) EffectiveOwnerBusy() bool {
	if s.OwnerBusy {
		return true
	}
	if len(s.YieldProcesses) > 0 {
		return true
	}
	return false
}

// AutoDrainConfig configures the owner-busy auto-drain state machine.
type AutoDrainConfig struct {
	TriggerAfter time.Duration
	Cooldown     time.Duration
	Now          func() time.Time
	OnDrain      func(reason string)
	OnUndrain    func()
}

// AutoDrain implements owner-busy auto-drain with hysteresis cooldown before
// a drained node is allowed to rejoin.
type AutoDrain struct {
	mu          sync.Mutex
	cfg         AutoDrainConfig
	draining    bool
	busySince   time.Time
	clearSince  time.Time
	lastReason  string
	transitions int
}

// NewAutoDrain creates an auto-drain controller.
func NewAutoDrain(cfg AutoDrainConfig) *AutoDrain {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.TriggerAfter < 0 {
		cfg.TriggerAfter = 0
	}
	if cfg.Cooldown < 0 {
		cfg.Cooldown = 0
	}
	return &AutoDrain{cfg: cfg}
}

// Evaluate feeds a telemetry sample and returns the resulting action:
// "none", "drain", or "undrain".
func (a *AutoDrain) Evaluate(s Sample) string {
	a.mu.Lock()
	now := a.cfg.Now()
	busy := s.EffectiveOwnerBusy()
	action := "none"
	if busy {
		a.clearSince = time.Time{}
		if !a.draining {
			if a.busySince.IsZero() {
				a.busySince = now
			}
			if now.Sub(a.busySince) >= a.cfg.TriggerAfter {
				a.draining = true
				a.lastReason = "owner_busy"
				if len(s.YieldProcesses) > 0 {
					a.lastReason = "owner_busy:" + strings.Join(s.YieldProcesses, ",")
				}
				a.busySince = time.Time{}
				action = "drain"
				a.transitions++
			}
		}
	} else {
		a.busySince = time.Time{}
		if a.draining {
			if a.clearSince.IsZero() {
				a.clearSince = now
			}
			if now.Sub(a.clearSince) >= a.cfg.Cooldown {
				a.draining = false
				a.clearSince = time.Time{}
				a.lastReason = ""
				action = "undrain"
				a.transitions++
			}
		}
	}
	onDrain := a.cfg.OnDrain
	onUndrain := a.cfg.OnUndrain
	actionCopy := action
	reason := a.lastReason
	a.mu.Unlock()
	if actionCopy == "drain" && onDrain != nil {
		onDrain(reason)
	} else if actionCopy == "undrain" && onUndrain != nil {
		onUndrain()
	}
	return action
}

// Draining reports whether the controller is currently draining.
func (a *AutoDrain) Draining() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.draining
}

// Reason returns the current drain reason.
func (a *AutoDrain) Reason() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.lastReason
}

// Transitions returns the number of state transitions observed.
func (a *AutoDrain) Transitions() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.transitions
}

// ProcessLister returns currently running process names.
type ProcessLister func() []string

// DefaultYieldDetector returns a lister that scans /proc on Linux.
func DefaultYieldDetector() ProcessLister {
	return func() []string {
		var names []string
		entries, err := os.ReadDir("/proc")
		if err != nil {
			return names
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			name := e.Name()
			if name == "" || name[0] < '0' || name[0] > '9' {
				continue
			}
			b, err := os.ReadFile(filepath.Join("/proc", name, "comm"))
			if err != nil {
				continue
			}
			names = append(names, strings.TrimSpace(string(b)))
		}
		return names
	}
}

// DetectYieldProcesses returns configured yield process names that are running.
func DetectYieldProcesses(configured []string, lister ProcessLister) []string {
	if len(configured) == 0 || lister == nil {
		return nil
	}
	want := make(map[string]bool, len(configured))
	for _, c := range configured {
		want[strings.ToLower(strings.TrimSpace(c))] = true
	}
	running := map[string]bool{}
	for _, name := range lister() {
		running[strings.ToLower(strings.TrimSpace(name))] = true
	}
	var hits []string
	for _, c := range configured {
		lc := strings.ToLower(strings.TrimSpace(c))
		if want[lc] && running[lc] {
			hits = append(hits, c)
		}
	}
	return hits
}

// memory bandwidth sink to prevent compiler elimination without races or leaks.
var bandwidthSink atomic.Uint64

// MeasureMemoryBandwidth runs a short memory-copy micro-benchmark and returns
// measured gigabytes per second.
func MeasureMemoryBandwidth(sampleMB int) float64 {
	if sampleMB <= 0 {
		sampleMB = 8
	}
	if sampleMB > 64 {
		sampleMB = 64
	}
	n := sampleMB * 1024 * 1024
	src := make([]byte, n)
	dst := make([]byte, n)
	for i := range src {
		src[i] = byte(i)
	}
	// Warm up.
	copy(dst, src)
	const passes = 4
	start := time.Now()
	for i := 0; i < passes; i++ {
		copy(dst, src)
	}
	elapsed := time.Since(start).Seconds()
	if len(dst) > 0 {
		bandwidthSink.Store(uint64(dst[0]) | uint64(dst[len(dst)-1])<<8)
	}
	if elapsed <= 0 {
		return 0
	}
	// Each copy reads + writes n bytes.
	bytesMoved := float64(n) * 2 * passes
	gbps := bytesMoved / elapsed / 1e9
	return round2(gbps)
}

func round2(v float64) float64 {
	return float64(int64(v*100+0.5)) / 100
}

// ProbeLocal gathers local hardware telemetry using stdlib-only probes across
// Linux, macOS, and Windows (including NVIDIA VRAM via nvidia-smi and Apple
// Silicon unified memory + bandwidth estimation).
func ProbeLocal() Snapshot {
	now := time.Now().UTC()
	cpu := probeCPUModel()
	ramTotal, ramFree := readMemory()
	diskTarget := "."
	if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
		diskTarget = home
	}
	diskTotal, diskFree := diskUsage(diskTarget)
	power := probePower()
	bw := MeasureMemoryBandwidth(8)
	snap := Snapshot{
		Timestamp:          now,
		OS:                 runtime.GOOS,
		Arch:               runtime.GOARCH,
		CPU:                cpu,
		RAMTotalGB:         round2(ramTotal),
		RAMFreeGB:          round2(ramFree),
		MemoryBandwidthGBs: bw,
		DiskTotalGB:        round2(diskTotal),
		DiskFreeGB:         round2(diskFree),
		DiskBudgetGB:       round2(diskFree * 0.8),
		MaxDiskGB:          round2(diskFree * 0.5),
		AutoDownload:       true,
		BatteryPct:         power.BatteryPct,
		OnBattery:          power.OnBattery,
		LidClosed:          power.LidClosed,
		YieldProcesses:     []string{},
	}
	if runtime.GOOS == "darwin" {
		snap.UnifiedMemory = true
		snap.VRAMTotalGB = round2(ramTotal * 0.75)
		if ramFree > 0 && ramFree < snap.VRAMTotalGB {
			snap.VRAMFreeGB = round2(ramFree)
		} else {
			snap.VRAMFreeGB = snap.VRAMTotalGB
		}
		if appleBW := estimateAppleSiliconBandwidth(cpu, ramTotal); appleBW > snap.MemoryBandwidthGBs {
			snap.MemoryBandwidthGBs = appleBW
		}
	} else if gpu, ok := probeNvidiaSMI(); ok {
		snap.GPU = gpu.Name
		snap.VRAMTotalGB = gpu.TotalGB
		snap.VRAMFreeGB = gpu.FreeGB
		snap.GPUUtilPct = gpu.UtilPct
		if gpu.BandwidthS > snap.MemoryBandwidthGBs {
			snap.MemoryBandwidthGBs = gpu.BandwidthS
		}
	} else if gpu, ok := probePlatformGPU(); ok {
		snap.GPU = gpu.Name
		snap.VRAMTotalGB = gpu.TotalGB
		snap.VRAMFreeGB = gpu.FreeGB
		if gpu.TotalGB >= snap.RAMTotalGB*0.4 && snap.RAMTotalGB > 0 {
			snap.UnifiedMemory = true
		}
	}
	return snap
}
