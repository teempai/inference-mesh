package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teempai/inference-mesh/internal/node"
	"github.com/teempai/inference-mesh/internal/policy"
)

// Supervisor policy/safety errors.
var (
	ErrAutoLaunchDisabled      = errors.New("engine auto-launch is disabled by policy.automation.auto_launch_engines")
	ErrAutoReconfigureDisabled = errors.New("shard auto-reconfigure is disabled by policy.automation.auto_reconfigure_shards")
	ErrRuntimeNotAllowed       = errors.New("runtime is not permitted by policy.safety.allowed_managed_runtimes")
	ErrNonLoopbackBind         = errors.New("managed engine bind address must be loopback when policy.safety.bind_managed_engines_loopback_only is true")
	ErrMaxProcessesReached     = errors.New("maximum managed engine process limit reached")
	ErrInvalidLaunchSpec       = errors.New("invalid managed engine launch specification")
	ErrCrashLoopOpen           = errors.New("managed engine crash-loop circuit breaker is open")
	ErrMemoryBudgetExceeded    = errors.New("managed engine memory budget exceeded")
)

// DiscoveredEngine reports a local inference engine found via installed binary
// detection and/or a loopback port probe.
type DiscoveredEngine struct {
	Runtime      string   `json:"runtime"`
	Binary       string   `json:"binary,omitempty"`
	BinaryPath   string   `json:"binary_path,omitempty"`
	Address      string   `json:"address"`
	Running      bool     `json:"running"`
	LoadedModels []string `json:"loaded_models,omitempty"`
}

// DiscoverLocalEndpoints safely inspects only loopback (127.0.0.1) well-known
// local inference engine ports and installed host binaries. It never probes
// remote LAN or public internet hosts.
func DiscoverLocalEndpoints(ctx context.Context) []DiscoveredEngine {
	type probeDef struct {
		runtime string
		binary  string
		port    int
		path    string
	}
	defs := []probeDef{
		{runtime: "ollama", binary: "ollama", port: 11434, path: "/api/tags"},
		{runtime: "llama-server", binary: "llama-server", port: 8081, path: "/v1/models"},
		{runtime: "omlx", binary: "omlx", port: 8000, path: "/v1/models"},
		{runtime: "vllm-mlx", binary: "vllm-mlx", port: 8000, path: "/v1/models"},
		{runtime: "mlx-lm", binary: "mlx_lm.server", port: 8080, path: "/v1/models"},
		{runtime: "exo", binary: "exo", port: 52415, path: "/v1/models"},
		{runtime: "vllm", binary: "vllm", port: 8000, path: "/v1/models"},
		{runtime: "sglang", binary: "sglang", port: 30000, path: "/v1/models"},
	}

	client := &http.Client{
		Timeout: 350 * time.Millisecond,
		Transport: &http.Transport{
			Proxy:       nil,
			DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 300 * time.Millisecond}),
		},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	// Resolve binaries first so that when multiple engines share a default port
	// (e.g., omlx / vllm-mlx / vllm on :8000), an installed binary claims the
	// live port before an uninstalled fallback does.
	binPaths := make([]string, len(defs))
	for i, d := range defs {
		binPaths[i], _ = exec.LookPath(d.binary)
	}
	running := make([]bool, len(defs))
	models := make([][]string, len(defs))
	claimedPort := map[int]bool{}
	probePass := func(requireBin bool) {
		for i, d := range defs {
			if ctx != nil && ctx.Err() != nil {
				return
			}
			hasBin := binPaths[i] != ""
			if hasBin != requireBin || claimedPort[d.port] {
				continue
			}
			addr := fmt.Sprintf("http://127.0.0.1:%d", d.port)
			pctx, cancel := context.WithTimeout(ctx, 350*time.Millisecond)
			req, err := http.NewRequestWithContext(pctx, http.MethodGet, addr+d.path, nil)
			if err == nil {
				resp, rerr := client.Do(req)
				if rerr == nil {
					body, _ := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
					_ = resp.Body.Close()
					if resp.StatusCode >= 200 && resp.StatusCode < 300 {
						running[i] = true
						claimedPort[d.port] = true
						models[i] = extractDiscoveredModels(body)
					}
				}
			}
			cancel()
		}
	}
	probePass(true)
	probePass(false)

	var out []DiscoveredEngine
	for i, d := range defs {
		if binPaths[i] == "" && !running[i] {
			continue
		}
		out = append(out, DiscoveredEngine{
			Runtime:      d.runtime,
			Binary:       d.binary,
			BinaryPath:   binPaths[i],
			Address:      fmt.Sprintf("http://127.0.0.1:%d", d.port),
			Running:      running[i],
			LoadedModels: models[i],
		})
	}
	return out
}

// DiscoverLocalSidecars safely probes well-known loopback-only ports for
// optional local TTS, STT, and ImageGen sidecar servers. Called only when
// policy.sidecars.enabled is true.
func DiscoverLocalSidecars(ctx context.Context) []DiscoveredEngine {
	type sidecarDef struct {
		runtime string
		port    int
		path    string
	}
	defs := []sidecarDef{
		{runtime: "kokoro-fastapi", port: 8880, path: "/v1/models"},
		{runtime: "speaches", port: 8001, path: "/v1/models"},
		{runtime: "flux-server", port: 7860, path: "/v1/models"},
	}
	client := &http.Client{
		Timeout: 350 * time.Millisecond,
		Transport: &http.Transport{
			Proxy:       nil,
			DialContext: policy.LocalOnlyDialContext(&net.Dialer{Timeout: 300 * time.Millisecond}),
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	var out []DiscoveredEngine
	for _, d := range defs {
		addr := fmt.Sprintf("http://127.0.0.1:%d", d.port)
		pctx, cancel := context.WithTimeout(ctx, 350*time.Millisecond)
		req, err := http.NewRequestWithContext(pctx, http.MethodGet, addr+d.path, nil)
		if err == nil {
			resp, rerr := client.Do(req)
			if rerr == nil {
				body, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
				_ = resp.Body.Close()
				if resp.StatusCode >= 200 && resp.StatusCode < 300 {
					out = append(out, DiscoveredEngine{
						Runtime:      d.runtime,
						Address:      addr,
						Running:      true,
						LoadedModels: extractDiscoveredModels(body),
					})
				}
			}
		}
		cancel()
	}
	return out
}

func extractDiscoveredModels(body []byte) []string {
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	add := func(id string) {
		id = strings.TrimSpace(id)
		if id != "" && !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	if data, ok := payload["data"].([]any); ok {
		for _, item := range data {
			if m, ok := item.(map[string]any); ok {
				if id, ok := m["id"].(string); ok {
					add(id)
				}
			}
		}
	}
	if models, ok := payload["models"].([]any); ok {
		for _, item := range models {
			if m, ok := item.(map[string]any); ok {
				if id, ok := m["name"].(string); ok {
					add(id)
				} else if id, ok := m["model"].(string); ok {
					add(id)
				}
			}
		}
	}
	sort.Strings(out)
	return out
}

// LaunchSpec describes a managed local inference engine instance to start or
// reconfigure. All fields are structured and validated; no shell interpolation
// is ever performed.
type LaunchSpec struct {
	ModelID string `json:"model_id"`
	// ModelPath is an optional resolved local artifact path passed to the
	// engine while ModelID remains the canonical supervisor/eviction key.
	ModelPath     string   `json:"model_path,omitempty"`
	Runtime       string   `json:"runtime"`
	Strategy      string   `json:"strategy"` // single, dp, tp, hybrid_dp_tp, ep, pp
	Host          string   `json:"host,omitempty"`
	Port          int      `json:"port,omitempty"`
	TPShards      int      `json:"tp_shards,omitempty"`
	PPStages      int      `json:"pp_stages,omitempty"`
	LayerSplits   []int    `json:"layer_splits,omitempty"`
	RPCPeers      []string `json:"rpc_peers,omitempty"` // host:port entries for llama-server --rpc
	EPPeers       []string `json:"ep_peers,omitempty"`
	ContextLength int      `json:"context_length,omitempty"`
	// Memory estimates drive automatic LRU/priority VRAM/RAM eviction. When
	// EstimatedVRAMGB/EstimatedRAMGB are zero EstimatedMemoryGB is used for
	// both budgets.
	EstimatedMemoryGB float64 `json:"estimated_memory_gb,omitempty"`
	EstimatedVRAMGB   float64 `json:"estimated_vram_gb,omitempty"`
	EstimatedRAMGB    float64 `json:"estimated_ram_gb,omitempty"`
	// Pinned marks a model as non-evictable; Priority "p0" is likewise treated
	// as a pinned P0 override that must never be evicted.
	Pinned   bool   `json:"pinned,omitempty"`
	Priority string `json:"priority,omitempty"`
}

func (s LaunchSpec) signature() string {
	peers := append([]string(nil), s.EPPeers...)
	sort.Strings(peers)
	rpcPeers := append([]string(nil), s.RPCPeers...)
	sort.Strings(rpcPeers)
	splits := make([]string, len(s.LayerSplits))
	for i, n := range s.LayerSplits {
		splits[i] = strconv.Itoa(n)
	}
	return strings.Join([]string{
		s.ModelID, s.ModelPath, strings.ToLower(s.Runtime), strings.ToLower(s.Strategy),
		s.Host, strconv.Itoa(s.Port), strconv.Itoa(s.TPShards), strconv.Itoa(s.PPStages),
		strings.Join(splits, ","), strings.Join(rpcPeers, ","), strings.Join(peers, ","), strconv.Itoa(s.ContextLength),
	}, "|")
}

// BuildLaunchCommand validates spec and builds an injection-safe argv command
// plus minimal extra env vars for the requested local engine.
func BuildLaunchCommand(spec LaunchSpec) (string, []string, map[string]string, error) {
	rt := strings.ToLower(strings.TrimSpace(spec.Runtime))
	if rt == "" {
		return "", nil, nil, fmt.Errorf("%w: runtime is required", ErrInvalidLaunchSpec)
	}
	model := strings.TrimSpace(spec.ModelID)
	if !isSafeArgValue(model) {
		return "", nil, nil, fmt.Errorf("%w: invalid model_id %q", ErrInvalidLaunchSpec, spec.ModelID)
	}
	modelArg := model
	if mp := strings.TrimSpace(spec.ModelPath); mp != "" {
		if len(mp) > 4096 || !isSafeArgValue(mp) {
			return "", nil, nil, fmt.Errorf("%w: invalid model_path %q", ErrInvalidLaunchSpec, spec.ModelPath)
		}
		modelArg = mp
	}
	host := strings.TrimSpace(spec.Host)
	if host == "" {
		host = "127.0.0.1"
	}
	if !isSafeArgValue(host) {
		return "", nil, nil, fmt.Errorf("%w: invalid host %q", ErrInvalidLaunchSpec, host)
	}
	port := spec.Port
	if port <= 0 {
		port = defaultPortForRuntime(rt)
	}
	if port < 1024 || port > 65535 {
		return "", nil, nil, fmt.Errorf("%w: port %d out of range 1024..65535", ErrInvalidLaunchSpec, port)
	}
	if err := policy.ValidateAddress(net.JoinHostPort(host, strconv.Itoa(port))); err != nil {
		return "", nil, nil, fmt.Errorf("%w: %v", ErrInvalidLaunchSpec, err)
	}
	for _, peer := range spec.RPCPeers {
		if !isSafeArgValue(peer) {
			return "", nil, nil, fmt.Errorf("%w: invalid rpc peer %q", ErrInvalidLaunchSpec, peer)
		}
		if err := policy.ValidateAddress(peer); err != nil {
			return "", nil, nil, fmt.Errorf("%w: rpc peer %q must be local host:port: %v", ErrInvalidLaunchSpec, peer, err)
		}
	}
	for _, peer := range spec.EPPeers {
		if err := policy.ValidateAddress(peer); err != nil {
			if err2 := policy.ValidateEndpoint(peer); err2 != nil {
				return "", nil, nil, fmt.Errorf("%w: peer %q must be local: %v", ErrInvalidLaunchSpec, peer, err2)
			}
		}
	}
	for _, l := range spec.LayerSplits {
		if l <= 0 {
			return "", nil, nil, fmt.Errorf("%w: layer_splits must be positive", ErrInvalidLaunchSpec)
		}
	}

	portStr := strconv.Itoa(port)
	extraEnv := map[string]string{}
	strat := strings.ToLower(strings.TrimSpace(spec.Strategy))

	switch rt {
	case "rpc-server":
		// llama.cpp distributed RPC worker for heterogeneous cross-OS splitting.
		args := []string{"-H", host, "-p", portStr}
		return "rpc-server", args, extraEnv, nil

	case "llama-server":
		args := []string{"-m", modelArg, "--host", host, "--port", portStr}
		if spec.ContextLength > 0 {
			args = append(args, "--ctx-size", strconv.Itoa(spec.ContextLength))
		}
		if len(spec.RPCPeers) > 0 {
			args = append(args, "--rpc", strings.Join(spec.RPCPeers, ","))
		}
		if (strat == "pp" || len(spec.RPCPeers) > 0) && len(spec.LayerSplits) > 1 {
			parts := make([]string, len(spec.LayerSplits))
			for i, v := range spec.LayerSplits {
				parts[i] = strconv.Itoa(v)
			}
			args = append(args, "--tensor-split", strings.Join(parts, ","))
		}
		return "llama-server", args, extraEnv, nil

	case "omlx":
		// omlx scans immediate subdirectories inside --model-dir, so when given
		// a resolved model snapshot path (e.g. ~/.inference-mesh/models/mlx/mlx-community/<model>)
		// point --model-dir at its parent container directory.
		modelDir := modelArg
		if strings.TrimSpace(spec.ModelPath) != "" {
			if parent := filepath.Dir(filepath.Clean(modelArg)); parent != "" && parent != "." && parent != string(filepath.Separator) {
				modelDir = parent
			}
		}
		args := []string{"serve", "--model-dir", modelDir, "--host", host, "--port", portStr}
		return "omlx", args, extraEnv, nil

	case "vllm-mlx":
		args := []string{"serve", modelArg, "--host", host, "--port", portStr}
		if spec.TPShards >= 2 {
			args = append(args, "--tensor-parallel-size", strconv.Itoa(spec.TPShards))
		}
		if strat == "pp" && spec.PPStages >= 2 {
			args = append(args, "--pipeline-parallel-size", strconv.Itoa(spec.PPStages))
		}
		if spec.ContextLength > 0 {
			args = append(args, "--max-model-len", strconv.Itoa(spec.ContextLength))
		}
		return "vllm-mlx", args, extraEnv, nil

	case "mlx-lm":
		args := []string{"--model", modelArg, "--host", host, "--port", portStr}
		return "mlx_lm.server", args, extraEnv, nil

	case "vllm":
		args := []string{"serve", modelArg, "--host", host, "--port", portStr}
		if spec.TPShards >= 2 {
			args = append(args, "--tensor-parallel-size", strconv.Itoa(spec.TPShards))
		}
		if strat == "pp" && spec.PPStages >= 2 {
			args = append(args, "--pipeline-parallel-size", strconv.Itoa(spec.PPStages))
		}
		if strat == "ep" {
			args = append(args, "--enable-expert-parallel")
		}
		if spec.ContextLength > 0 {
			args = append(args, "--max-model-len", strconv.Itoa(spec.ContextLength))
		}
		return "vllm", args, extraEnv, nil

	case "sglang":
		args := []string{"-m", "sglang.launch_server", "--model-path", modelArg, "--host", host, "--port", portStr}
		if spec.TPShards >= 2 {
			args = append(args, "--tp", strconv.Itoa(spec.TPShards))
		}
		if strat == "pp" && spec.PPStages >= 2 {
			args = append(args, "--pp-size", strconv.Itoa(spec.PPStages))
		}
		if strat == "ep" && len(spec.EPPeers) >= 2 {
			args = append(args, "--ep-size", strconv.Itoa(len(spec.EPPeers)))
		}
		return "python3", args, extraEnv, nil

	case "exo":
		args := []string{"--chatgpt-api-host", host, "--chatgpt-api-port", portStr, "--default-model", modelArg}
		if strat == "ep" || strat == "pp" || strat == "tp" {
			args = append(args, "--inference-engine", "mlx")
		}
		return "exo", args, extraEnv, nil

	case "ollama":
		extraEnv["OLLAMA_HOST"] = net.JoinHostPort(host, portStr)
		return "ollama", []string{"serve"}, extraEnv, nil

	case "kokoro-fastapi":
		extraEnv["KOKORO_MODEL"] = modelArg
		return "kokoro-fastapi", []string{"--host", host, "--port", portStr}, extraEnv, nil

	case "speaches":
		extraEnv["SPEACHES_DEFAULT_MODEL"] = modelArg
		return "speaches", []string{"--host", host, "--port", portStr}, extraEnv, nil

	case "whisper-server":
		return "whisper-server", []string{"--model", modelArg, "--host", host, "--port", portStr}, extraEnv, nil

	case "mlx-audio":
		return "mlx_audio.server", []string{"--model", modelArg, "--host", host, "--port", portStr}, extraEnv, nil

	case "flux-server":
		return "flux-server", []string{"--model", modelArg, "--host", host, "--port", portStr}, extraEnv, nil

	case "mflux":
		return "mflux-serve", []string{"--model", modelArg, "--host", host, "--port", portStr}, extraEnv, nil

	case "sd-server":
		return "sd-server", []string{"--model", modelArg, "--host", host, "--port", portStr}, extraEnv, nil

	default:
		return "", nil, nil, fmt.Errorf("%w: unsupported runtime %q", ErrRuntimeNotAllowed, spec.Runtime)
	}
}

func defaultPortForRuntime(rt string) int {
	switch rt {
	case "ollama":
		return 11434
	case "llama-server":
		return 8081
	case "rpc-server":
		return 50052
	case "omlx", "vllm-mlx", "vllm":
		return 8000
	case "mlx-lm":
		return 8080
	case "exo":
		return 52415
	case "sglang":
		return 30000
	case "kokoro-fastapi":
		return 8880
	case "speaches", "whisper-server", "mlx-audio":
		return 8001
	case "flux-server", "mflux", "sd-server":
		return 7860
	default:
		return 8081
	}
}

func isSafeArgValue(v string) bool {
	if v == "" || len(v) > 256 || strings.HasPrefix(v, "-") {
		return false
	}
	for _, r := range v {
		if r < 0x20 || r == 0x7f || strings.ContainsRune(" \t\r\n;|&$`<>\"'\\", r) {
			return false
		}
	}
	return true
}

// ScrubbedEnv builds a minimal non-secret environment for managed local engine
// subprocesses so daemon secrets (MESH_ADMIN_KEY, MESH_CLUSTER_KEY, etc.) are
// never leaked into child processes.
func ScrubbedEnv(extra map[string]string) []string {
	allow := []string{
		"PATH", "HOME", "USER", "TMPDIR", "LANG", "LC_ALL",
		"HF_HOME", "HUGGINGFACE_HUB_CACHE", "OLLAMA_MODELS",
		"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
		"MLX_METAL_MEMORY_BUDGET", "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
	}
	env := make([]string, 0, len(allow)+len(extra))
	for _, k := range allow {
		if v, ok := os.LookupEnv(k); ok {
			env = append(env, k+"="+v)
		}
	}
	keys := make([]string, 0, len(extra))
	for k := range extra {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		env = append(env, k+"="+extra[k])
	}
	return env
}

// ProcessHandle represents a running managed engine process.
type ProcessHandle interface {
	PID() int
	Stop(ctx context.Context) error
	Wait() error
}

// CommandRunner starts managed local engine processes.
type CommandRunner interface {
	Start(ctx context.Context, binary string, args []string, env []string) (ProcessHandle, error)
}

type osProcessHandle struct {
	cmd  *exec.Cmd
	done chan error
	once sync.Once
	err  error
}

func (h *osProcessHandle) PID() int {
	if h.cmd != nil && h.cmd.Process != nil {
		return h.cmd.Process.Pid
	}
	return 0
}

func (h *osProcessHandle) Wait() error {
	h.once.Do(func() {
		h.err = <-h.done
	})
	return h.err
}

func (h *osProcessHandle) Stop(ctx context.Context) error {
	if h.cmd == nil || h.cmd.Process == nil {
		return nil
	}
	_ = h.cmd.Process.Signal(os.Interrupt)
	select {
	case <-h.done:
		return nil
	case <-time.After(1500 * time.Millisecond):
		_ = h.cmd.Process.Kill()
		<-h.done
		return nil
	case <-ctx.Done():
		_ = h.cmd.Process.Kill()
		return ctx.Err()
	}
}

// OSCommandRunner executes real local engine binaries without shell invocation.
type OSCommandRunner struct{}

// Start spawns binary directly with scrubbed environment.
func (OSCommandRunner) Start(ctx context.Context, binary string, args []string, env []string) (ProcessHandle, error) {
	path, err := exec.LookPath(binary)
	if err != nil {
		return nil, fmt.Errorf("engine binary %q not found on PATH: %w", binary, err)
	}
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.Env = env
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()
	return &osProcessHandle{cmd: cmd, done: done}, nil
}

// SupervisorConfig governs safety and automation limits for live engine
// supervision.
type SupervisorConfig struct {
	AutoLaunch       bool
	AutoReconfigure  bool
	BindLoopbackOnly bool
	AllowedRuntimes  []string
	MaxProcesses     int
	Runner           CommandRunner

	// VRAMBudgetGB / RAMBudgetGB enable automatic LRU/priority eviction when
	// launching a model would exceed the node's usable memory budget.
	VRAMBudgetGB float64
	RAMBudgetGB  float64

	// Crash watchdog tuning. Zero values receive safe defaults:
	// base=500ms, max=30s, threshold=3 rapid crashes, window=2m, cooldown=60s.
	CrashBackoffBase   time.Duration
	CrashBackoffMax    time.Duration
	CrashLoopThreshold int
	CrashLoopWindow    time.Duration
	CrashLoopCooldown  time.Duration
	// RestartOnCleanExit also treats a nil exit status as an unexpected exit.
	// By default real crashes (non-nil exit errors) are restarted.
	RestartOnCleanExit bool
	// OnReplan, when set, is invoked when a crash-loop circuit opens so the
	// cluster leader can re-plan placement onto surviving nodes.
	OnReplan func(ReplanEvent)

	// Active health probing & graceful drain tuning. Zero values receive safe
	// defaults (probe interval 5s, timeout 1s, fail threshold 1, drain grace 2s).
	HealthProbeInterval time.Duration
	HealthProbeTimeout  time.Duration
	HealthFailThreshold int
	MinFreeVRAMGB       float64
	DrainGraceTimeout   time.Duration
	// HardwareHealth optionally supplies live battery/lid state so the health
	// probe can proactively drain workloads before a laptop sleeps/unplugs.
	HardwareHealth func() HardwarePowerState
	// HealthPIDAlive optionally overrides PID liveness checks (tests).
	HealthPIDAlive func(int) bool
}

// SupervisorConfigFromPolicyAndHardware derives a SupervisorConfig from
// policy plus live local hardware telemetry so LRU/priority eviction budgets
// (VRAM/RAM) are populated in production.
func SupervisorConfigFromPolicyAndHardware(pol *policy.Policy, hw node.Hardware) SupervisorConfig {
	cfg := SupervisorConfigFromPolicy(pol)
	if hw.UnifiedMemory {
		if hw.RAMFreeGB > 0 {
			cfg.VRAMBudgetGB = hw.RAMFreeGB
		}
	} else if hw.VRAMFreeGB > 0 {
		cfg.VRAMBudgetGB = hw.VRAMFreeGB
	} else if hw.VRAMTotalGB > 0 {
		cfg.VRAMBudgetGB = hw.VRAMTotalGB
	}
	if hw.RAMFreeGB > 0 {
		cfg.RAMBudgetGB = hw.RAMFreeGB
	}
	return cfg
}

// SupervisorConfigFromPolicy derives a safe SupervisorConfig from a Policy.
func SupervisorConfigFromPolicy(pol *policy.Policy) SupervisorConfig {
	auto := policy.DefaultAutomation()
	safety := policy.DefaultSafety()
	if pol != nil {
		auto = pol.EffectiveAutomation()
		safety = pol.EffectiveSafety()
	}
	return SupervisorConfig{
		AutoLaunch:          auto.AutoLaunchEngines,
		AutoReconfigure:     auto.AutoReconfigureShards,
		BindLoopbackOnly:    safety.BindManagedEnginesLoopbackOnly,
		AllowedRuntimes:     append([]string(nil), safety.AllowedManagedRuntimes...),
		MaxProcesses:        safety.MaxManagedProcesses,
		Runner:              OSCommandRunner{},
		HealthProbeInterval: 5 * time.Second,
		HealthProbeTimeout:  time.Second,
		HealthFailThreshold: 1,
		DrainGraceTimeout:   2 * time.Second,
	}
}

// ManagedProcess describes a currently supervised local engine process.
type ManagedProcess struct {
	ModelID           string     `json:"model_id"`
	Runtime           string     `json:"runtime"`
	Strategy          string     `json:"strategy"`
	Address           string     `json:"address"`
	PID               int        `json:"pid"`
	StartedAt         time.Time  `json:"started_at"`
	Restarts          int        `json:"restarts"`
	Spec              LaunchSpec `json:"spec"`
	LastUsed          time.Time  `json:"last_used"`
	ActiveRequests    int        `json:"active_requests"`
	Pinned            bool       `json:"pinned,omitempty"`
	Priority          string     `json:"priority,omitempty"`
	EstimatedMemoryGB float64    `json:"estimated_memory_gb,omitempty"`
	State             string     `json:"state,omitempty"`
	Draining          bool       `json:"draining,omitempty"`
	DrainReason       string     `json:"drain_reason,omitempty"`
	signature         string
	handle            ProcessHandle
	cancel            context.CancelFunc
	gen               uint64
}

// CrashLoopInfo reports a model's crash watchdog state, including open
// crash-loop circuit breakers and pending exponential-backoff restarts.
type CrashLoopInfo struct {
	ModelID        string `json:"model_id"`
	Crashes        int    `json:"crashes"`
	RestartCount   int    `json:"restart_count"`
	LastError      string `json:"last_error,omitempty"`
	BackoffMs      int64  `json:"backoff_ms,omitempty"`
	PendingRestart bool   `json:"pending_restart,omitempty"`
	CircuitOpen    bool   `json:"circuit_open,omitempty"`
	OpenedAt       string `json:"opened_at,omitempty"`
}

// ReplanEvent is emitted when the crash watchdog opens a circuit breaker and
// asks the cluster leader to re-plan placement.
type ReplanEvent struct {
	ModelID  string    `json:"model_id"`
	Reason   string    `json:"reason"`
	Error    string    `json:"error,omitempty"`
	Restarts int       `json:"restarts,omitempty"`
	At       time.Time `json:"at"`
}

// SupervisorStatus is a safe snapshot of supervised engine state.
type SupervisorStatus struct {
	AutoLaunch       bool             `json:"auto_launch"`
	AutoReconfigure  bool             `json:"auto_reconfigure"`
	BindLoopbackOnly bool             `json:"bind_loopback_only"`
	MaxProcesses     int              `json:"max_processes"`
	RunningCount     int              `json:"running_count"`
	Processes        []ManagedProcess `json:"processes"`
	VRAMBudgetGB     float64          `json:"vram_budget_gb,omitempty"`
	RAMBudgetGB      float64          `json:"ram_budget_gb,omitempty"`
	VRAMUsedGB       float64          `json:"vram_used_gb"`
	RAMUsedGB        float64          `json:"ram_used_gb"`
	TotalRestarts    int              `json:"total_restarts"`
	EvictionCount    int              `json:"eviction_count"`
	CrashLoops       []CrashLoopInfo  `json:"crash_loops,omitempty"`
	ReplanPending    int              `json:"replan_pending,omitempty"`
	ActiveRequests   int              `json:"active_requests"`
	Health           []EngineHealth   `json:"health,omitempty"`
}

// ReconcileReport summarizes actions taken by ReconcilePlan.
type ReconcileReport struct {
	Started      []string          `json:"started,omitempty"`
	Reconfigured []string          `json:"reconfigured,omitempty"`
	Unchanged    []string          `json:"unchanged,omitempty"`
	Stopped      []string          `json:"stopped,omitempty"`
	Skipped      map[string]string `json:"skipped,omitempty"`
}

// Supervisor manages local engine child processes under strict safety
// guardrails.
type Supervisor struct {
	mu             sync.Mutex
	cfg            SupervisorConfig
	allowed        map[string]bool
	procs          map[string]*ManagedProcess
	epochs         map[string]uint64
	crashStates    map[string]*crashState
	circuitOpen    map[string]time.Time
	evictions      int
	totalRestarts  int
	replanCh       chan ReplanEvent
	stopCh         chan struct{}
	stopOnce       sync.Once
	health         map[string]EngineHealth
	healthFailures map[string]int
	starting       map[string]bool
	activeChanged  chan struct{}
	healthStarted  bool
	wg             sync.WaitGroup
}

// NewSupervisor creates a guarded local engine supervisor.
func NewSupervisor(cfg SupervisorConfig) *Supervisor {
	if cfg.Runner == nil {
		cfg.Runner = OSCommandRunner{}
	}
	if cfg.MaxProcesses <= 0 {
		cfg.MaxProcesses = 4
	}
	if cfg.CrashBackoffBase <= 0 {
		cfg.CrashBackoffBase = 500 * time.Millisecond
	}
	if cfg.CrashBackoffMax <= 0 {
		cfg.CrashBackoffMax = 30 * time.Second
	}
	if cfg.CrashBackoffMax < cfg.CrashBackoffBase {
		cfg.CrashBackoffMax = cfg.CrashBackoffBase
	}
	if cfg.CrashLoopThreshold <= 0 {
		cfg.CrashLoopThreshold = 3
	}
	if cfg.CrashLoopWindow <= 0 {
		cfg.CrashLoopWindow = 2 * time.Minute
	}
	if cfg.CrashLoopCooldown <= 0 {
		cfg.CrashLoopCooldown = 60 * time.Second
	}
	if cfg.HealthProbeInterval <= 0 {
		cfg.HealthProbeInterval = 5 * time.Second
	}
	if cfg.HealthProbeTimeout <= 0 {
		cfg.HealthProbeTimeout = time.Second
	}
	if cfg.HealthFailThreshold <= 0 {
		cfg.HealthFailThreshold = 1
	}
	if cfg.DrainGraceTimeout <= 0 {
		cfg.DrainGraceTimeout = 2 * time.Second
	}
	allowed := map[string]bool{}
	if len(cfg.AllowedRuntimes) == 0 {
		for _, rt := range policy.DefaultSafety().AllowedManagedRuntimes {
			allowed[strings.ToLower(rt)] = true
		}
	} else {
		for _, rt := range cfg.AllowedRuntimes {
			allowed[strings.ToLower(strings.TrimSpace(rt))] = true
		}
	}
	return &Supervisor{
		cfg:            cfg,
		allowed:        allowed,
		procs:          map[string]*ManagedProcess{},
		epochs:         map[string]uint64{},
		crashStates:    map[string]*crashState{},
		circuitOpen:    map[string]time.Time{},
		replanCh:       make(chan ReplanEvent, 64),
		stopCh:         make(chan struct{}),
		health:         map[string]EngineHealth{},
		healthFailures: map[string]int{},
		starting:       map[string]bool{},
		activeChanged:  make(chan struct{}),
	}
}

// validatePolicy enforces the fail-closed launch allowlist and bind-address
// policy. Loopback binds (including localhost/empty) are normalized to
// 127.0.0.1. Private-LAN/Tailscale shard binds are permitted only for shard
// worker runtimes when AutoReconfigure is enabled and the address is assigned
// to a local interface; 0.0.0.0, public IPs, metadata IPs and hostnames are
// always rejected. BindLoopbackOnly retains its stricter loopback-only check.
func (s *Supervisor) validatePolicy(spec LaunchSpec) (string, error) {
	if !s.cfg.AutoLaunch {
		return "", ErrAutoLaunchDisabled
	}
	rt := strings.ToLower(strings.TrimSpace(spec.Runtime))
	if !s.allowed[rt] {
		return "", fmt.Errorf("%w: %q", ErrRuntimeNotAllowed, spec.Runtime)
	}
	host := strings.TrimSpace(spec.Host)
	if s.cfg.BindLoopbackOnly && !allowPrivateShardBindForSupervisor(rt, s.cfg.AutoReconfigure) {
		// Preserve the historical loopback-only rejection path and sentinel
		// error for ordinary (non-shard) launches.
		ip := net.ParseIP(host)
		if host != "" && host != "localhost" && (ip == nil || !ip.IsLoopback()) {
			return "", fmt.Errorf("%w: got %q", ErrNonLoopbackBind, host)
		}
	}
	allowPrivate := s.cfg.AutoReconfigure && policy.IsShardWorkerRuntime(rt)
	normalized, err := policy.ValidateShardBindHost(host, allowPrivate)
	if err != nil {
		if s.cfg.BindLoopbackOnly {
			return "", fmt.Errorf("%w: %v", ErrNonLoopbackBind, err)
		}
		return "", err
	}
	return normalized, nil
}

func allowPrivateShardBindForSupervisor(rt string, autoReconfigure bool) bool {
	return autoReconfigure && policy.IsShardWorkerRuntime(rt)
}

func normalizeLaunchSpec(spec LaunchSpec) LaunchSpec {
	if spec.Host == "" {
		spec.Host = "127.0.0.1"
	}
	if spec.Port <= 0 {
		spec.Port = defaultPortForRuntime(strings.ToLower(strings.TrimSpace(spec.Runtime)))
	}
	return spec
}

// EnsureModel ensures a managed local engine is running for spec. If a process
// is already running for spec.ModelID with a different shard/runtime layout,
// AutoReconfigure must be enabled to replace it. When memory budgets are
// configured, idle least-recently-used models are evicted first (active and
// pinned/P0 models are never evicted).
func (s *Supervisor) EnsureModel(ctx context.Context, spec LaunchSpec) (ManagedProcess, bool, error) {
	spec = normalizeLaunchSpec(spec)
	host, err := s.validatePolicy(spec)
	if err != nil {
		return ManagedProcess{}, false, err
	}
	spec.Host = host
	binary, args, extraEnv, err := BuildLaunchCommand(spec)
	if err != nil {
		return ManagedProcess{}, false, err
	}

	s.mu.Lock()
	sig := spec.signature()
	existing, exists := s.procs[spec.ModelID]
	if exists && existing.signature == sig {
		existing.LastUsed = time.Now().UTC()
		existing.Spec = spec
		existing.Pinned = spec.Pinned
		existing.Priority = spec.Priority
		cp := *existing
		s.mu.Unlock()
		return cp, false, nil
	}
	if exists && !s.cfg.AutoReconfigure {
		s.mu.Unlock()
		return ManagedProcess{}, false, ErrAutoReconfigureDisabled
	}
	if !exists {
		if openedAt, open := s.circuitOpen[spec.ModelID]; open {
			if time.Since(openedAt) < s.cfg.CrashLoopCooldown {
				s.mu.Unlock()
				return ManagedProcess{}, false, fmt.Errorf("%w: model %q crashed repeatedly; retry after cooldown or call ResetCrashLoop", ErrCrashLoopOpen, spec.ModelID)
			}
			delete(s.circuitOpen, spec.ModelID)
			delete(s.crashStates, spec.ModelID)
		}
	}
	if !exists && len(s.procs)+len(s.starting) >= s.cfg.MaxProcesses && !s.hasIdleEvictableLocked(spec.ModelID) {
		s.mu.Unlock()
		return ManagedProcess{}, false, fmt.Errorf("%w: limit=%d", ErrMaxProcessesReached, s.cfg.MaxProcesses)
	}
	evictedIDs, evictedProcs, memErr := s.prepareMemoryLocked(spec)
	if memErr != nil {
		s.mu.Unlock()
		return ManagedProcess{}, false, memErr
	}
	if !exists && len(s.procs)+len(s.starting) >= s.cfg.MaxProcesses {
		// Try evicting one idle non-pinned LRU process to free a process slot.
		if slotVictim := s.evictOneIdleLocked(spec.ModelID); slotVictim != nil {
			evictedProcs = append(evictedProcs, slotVictim)
		} else {
			s.mu.Unlock()
			for _, ep := range evictedProcs {
				stopManagedProcess(context.Background(), ep)
			}
			return ManagedProcess{}, false, fmt.Errorf("%w: limit=%d", ErrMaxProcessesReached, s.cfg.MaxProcesses)
		}
	}
	_ = evictedIDs
	if !exists {
		s.starting[spec.ModelID] = true
	}
	restarts := 0
	if exists {
		restarts = existing.Restarts + 1
		// Re-sharding/reconfiguration drains active streams before stopping the
		// old worker so in-flight requests can finish within a bounded grace.
		existing.State = "draining"
		existing.Draining = true
		existing.DrainReason = "reconfigure"
		s.notifyActiveChangedLocked()
		s.mu.Unlock()
		drainCtx := ctx
		if drainCtx == nil {
			drainCtx = context.Background()
		}
		_ = s.WaitInFlight(drainCtx, spec.ModelID, s.defaultDrainGrace())
		s.mu.Lock()
		cur, still := s.procs[spec.ModelID]
		if !still || cur != existing {
			s.mu.Unlock()
			for _, ep := range evictedProcs {
				stopManagedProcess(context.Background(), ep)
			}
			if still && cur != nil {
				return *cur, true, nil
			}
			return ManagedProcess{}, false, errors.New("managed engine launch superseded")
		}
		delete(s.procs, spec.ModelID)
		s.health[spec.ModelID] = EngineHealth{}
		delete(s.health, spec.ModelID)
	}
	s.epochs[spec.ModelID]++
	epoch := s.epochs[spec.ModelID]
	s.mu.Unlock()

	for _, ep := range evictedProcs {
		stopManagedProcess(ctx, ep)
	}
	if exists {
		stopManagedProcess(ctx, existing)
	}

	pctx, cancel := context.WithCancel(context.Background())
	handle, err := s.cfg.Runner.Start(pctx, binary, args, ScrubbedEnv(extraEnv))
	if err != nil {
		cancel()
		s.mu.Lock()
		delete(s.starting, spec.ModelID)
		s.mu.Unlock()
		if exists {
			// The old process was replaced; restore nothing and fail closed.
			return ManagedProcess{}, false, err
		}
		return ManagedProcess{}, false, err
	}

	now := time.Now().UTC()
	vram, _ := memoryForSpec(spec)
	mp := &ManagedProcess{
		ModelID:           spec.ModelID,
		Runtime:           strings.ToLower(strings.TrimSpace(spec.Runtime)),
		Strategy:          strings.ToLower(strings.TrimSpace(spec.Strategy)),
		Address:           fmt.Sprintf("http://%s", net.JoinHostPort(spec.Host, strconv.Itoa(spec.Port))),
		PID:               handle.PID(),
		StartedAt:         now,
		Restarts:          restarts,
		Spec:              spec,
		LastUsed:          now,
		Pinned:            spec.Pinned,
		Priority:          spec.Priority,
		EstimatedMemoryGB: vram,
		State:             "running",
		signature:         sig,
		handle:            handle,
		cancel:            cancel,
		gen:               epoch,
	}
	s.mu.Lock()
	delete(s.starting, spec.ModelID)
	if s.epochs[spec.ModelID] != epoch {
		s.mu.Unlock()
		_ = handle.Stop(context.Background())
		cancel()
		s.mu.Lock()
		cur, ok := s.procs[spec.ModelID]
		s.mu.Unlock()
		if ok {
			return *cur, true, nil
		}
		return ManagedProcess{}, false, errors.New("managed engine launch superseded")
	}
	s.procs[spec.ModelID] = mp
	delete(s.health, spec.ModelID)
	delete(s.healthFailures, spec.ModelID)
	cp := *mp
	s.mu.Unlock()
	s.wg.Add(1)
	go s.watchProcess(spec.ModelID, epoch, handle)
	return cp, exists, nil
}

func stopManagedProcess(ctx context.Context, mp *ManagedProcess) {
	if mp == nil {
		return
	}
	if mp.handle != nil {
		_ = mp.handle.Stop(ctx)
	}
	if mp.cancel != nil {
		mp.cancel()
	}
}

// ReconcilePlan converges managed local engine processes toward desired specs.
func (s *Supervisor) ReconcilePlan(ctx context.Context, desired []LaunchSpec) ReconcileReport {
	rep := ReconcileReport{Skipped: map[string]string{}}
	want := map[string]LaunchSpec{}
	for _, spec := range desired {
		want[spec.ModelID] = spec
	}

	// Stop processes no longer in the desired plan.
	s.mu.Lock()
	var toStop []string
	for id := range s.procs {
		if _, ok := want[id]; !ok {
			toStop = append(toStop, id)
		}
	}
	s.mu.Unlock()
	sort.Strings(toStop)
	for _, id := range toStop {
		if err := s.DrainGraceful(ctx, id, s.defaultDrainGrace()); err == nil {
			rep.Stopped = append(rep.Stopped, id)
		} else {
			// Bounded grace expired; the worker was force-stopped. Report it and
			// surface the drain timeout in the plan's skipped map for diagnostics.
			rep.Stopped = append(rep.Stopped, id)
			if rep.Skipped == nil {
				rep.Skipped = map[string]string{}
			}
			rep.Skipped[id] = err.Error()
		}
	}

	for _, spec := range desired {
		s.mu.Lock()
		existing, had := s.procs[spec.ModelID]
		same := had && existing.signature == spec.signature()
		s.mu.Unlock()
		if same {
			rep.Unchanged = append(rep.Unchanged, spec.ModelID)
			continue
		}
		_, reconf, err := s.EnsureModel(ctx, spec)
		if err != nil {
			rep.Skipped[spec.ModelID] = err.Error()
			continue
		}
		if reconf {
			rep.Reconfigured = append(rep.Reconfigured, spec.ModelID)
		} else {
			rep.Started = append(rep.Started, spec.ModelID)
		}
	}
	if len(rep.Skipped) == 0 {
		rep.Skipped = nil
	}
	return rep
}

// StopModel gracefully stops one supervised engine process and cancels any
// pending crash-watchdog restart for that model.
func (s *Supervisor) StopModel(ctx context.Context, modelID string) error {
	s.mu.Lock()
	mp, ok := s.procs[modelID]
	s.epochs[modelID]++
	delete(s.procs, modelID)
	delete(s.health, modelID)
	delete(s.healthFailures, modelID)
	delete(s.starting, modelID)
	delete(s.crashStates, modelID)
	delete(s.circuitOpen, modelID)
	s.notifyActiveChangedLocked()
	s.mu.Unlock()
	if !ok {
		return nil
	}
	var err error
	if mp.handle != nil {
		err = mp.handle.Stop(ctx)
	}
	if mp.cancel != nil {
		mp.cancel()
	}
	return err
}

// StopAll gracefully shuts down all managed engine processes.
func (s *Supervisor) StopAll(ctx context.Context) {
	s.mu.Lock()
	ids := make([]string, 0, len(s.procs))
	for id := range s.procs {
		ids = append(ids, id)
	}
	for id := range s.epochs {
		s.epochs[id]++
	}
	for id := range s.crashStates {
		delete(s.crashStates, id)
	}
	for id := range s.circuitOpen {
		delete(s.circuitOpen, id)
	}
	s.mu.Unlock()
	for _, id := range ids {
		_ = s.StopModel(ctx, id)
	}
}

// Close permanently stops watchdog activity and running processes.
func (s *Supervisor) Close(ctx context.Context) {
	s.stopOnce.Do(func() { close(s.stopCh) })
	if ctx == nil {
		ctx = context.Background()
	}
	_ = s.DrainAllGraceful(ctx, s.defaultDrainGrace())
	s.StopAll(ctx)
	// Wait bounded for watchdog/restart/health goroutines to exit so callers
	// (and t.TempDir cleanup) never race with background engine activity.
	done := make(chan struct{})
	go func() {
		s.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-ctx.Done():
	}
}

// WaitBackground waits (bounded by ctx) for tracked background engine/health
// goroutines to exit.
func (s *Supervisor) WaitBackground(ctx context.Context) error {
	if s == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	done := make(chan struct{})
	go func() {
		s.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Status returns a snapshot of supervisor policy settings and running engines.
func (s *Supervisor) Status() SupervisorStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	procs := make([]ManagedProcess, 0, len(s.procs))
	var usedV, usedR float64
	activeTotal := 0
	for _, p := range s.procs {
		procs = append(procs, *p)
		v, r := memoryForSpec(p.Spec)
		usedV += v
		usedR += r
		activeTotal += p.ActiveRequests
	}
	sort.Slice(procs, func(i, j int) bool { return procs[i].ModelID < procs[j].ModelID })
	var loops []CrashLoopInfo
	for id, st := range s.crashStates {
		open := false
		openedAt := ""
		if _, ok := s.circuitOpen[id]; ok {
			open = true
			openedAt = st.circuitOpenAt.UTC().Format(time.RFC3339Nano)
		}
		if !open && !st.pendingRestart && len(st.crashes) == 0 {
			continue
		}
		loops = append(loops, CrashLoopInfo{
			ModelID:        id,
			Crashes:        len(st.crashes),
			RestartCount:   st.restarts,
			LastError:      st.lastError,
			BackoffMs:      st.lastBackoffMs,
			PendingRestart: st.pendingRestart,
			CircuitOpen:    open,
			OpenedAt:       openedAt,
		})
	}
	sort.Slice(loops, func(i, j int) bool { return loops[i].ModelID < loops[j].ModelID })
	healths := make([]EngineHealth, 0, len(s.health))
	for _, h := range s.health {
		if h.ModelID != "" || h.State != "" {
			healths = append(healths, h)
		}
	}
	sort.Slice(healths, func(i, j int) bool { return healths[i].ModelID < healths[j].ModelID })
	return SupervisorStatus{
		AutoLaunch:       s.cfg.AutoLaunch,
		AutoReconfigure:  s.cfg.AutoReconfigure,
		BindLoopbackOnly: s.cfg.BindLoopbackOnly,
		MaxProcesses:     s.cfg.MaxProcesses,
		RunningCount:     len(procs),
		Processes:        procs,
		VRAMBudgetGB:     s.cfg.VRAMBudgetGB,
		RAMBudgetGB:      s.cfg.RAMBudgetGB,
		VRAMUsedGB:       usedV,
		RAMUsedGB:        usedR,
		TotalRestarts:    s.totalRestarts,
		EvictionCount:    s.evictions,
		CrashLoops:       loops,
		ReplanPending:    len(s.replanCh),
		ActiveRequests:   activeTotal,
		Health:           healths,
	}
}
