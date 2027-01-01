package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/teempai/inference-mesh/internal/telemetry"
)

// BootstrapCommand is one documented, reviewable action surfaced by `mesh
// bootstrap`. Commands are never executed by bootstrap itself; they are printed
// for the operator/agent to run explicitly.
type BootstrapCommand struct {
	Description string `json:"description"`
	Command     string `json:"command"`
	Safety      string `json:"safety"`
}

// BootstrapEngine describes one locally supported inference engine.
type BootstrapEngine struct {
	Name           string `json:"name"`
	Installed      bool   `json:"installed"`
	Path           string `json:"path,omitempty"`
	Recommended    bool   `json:"recommended"`
	Role           string `json:"role"`
	InstallCommand string `json:"install_command,omitempty"`
	Notes          string `json:"notes,omitempty"`
}

// EngineInstallResult reports the outcome (or dry-run preview) of
// `mesh bootstrap --install`.
type EngineInstallResult struct {
	Engine           string   `json:"engine"`
	Manager          string   `json:"manager"`
	Binary           string   `json:"binary,omitempty"`
	Args             []string `json:"args,omitempty"`
	Command          string   `json:"command"`
	AlreadyInstalled bool     `json:"already_installed,omitempty"`
	Executed         bool     `json:"executed"`
	DryRun           bool     `json:"dry_run,omitempty"`
	Output           string   `json:"output,omitempty"`
	Error            string   `json:"error,omitempty"`
}

// BootstrapPlan is the structured safe plan returned by `mesh bootstrap`.
type BootstrapPlan struct {
	SchemaVersion         int                  `json:"schema_version"`
	LocalOnly             bool                 `json:"local_only"`
	ReadOnly              bool                 `json:"read_only"`
	Applied               bool                 `json:"applied"`
	DryRun                bool                 `json:"dry_run"`
	OS                    string               `json:"os"`
	Arch                  string               `json:"arch"`
	GPU                   string               `json:"gpu,omitempty"`
	CPU                   string               `json:"cpu,omitempty"`
	RAMTotalGB            float64              `json:"ram_total_gb,omitempty"`
	VRAMTotalGB           float64              `json:"vram_total_gb,omitempty"`
	UnifiedMemory         bool                 `json:"unified_memory,omitempty"`
	DetectedEngines       []string             `json:"detected_engines"`
	Engines               []BootstrapEngine    `json:"engines"`
	RecommendedStack      []string             `json:"recommended_stack"`
	MissingEngines        []string             `json:"missing_engines"`
	InstallCommands       []BootstrapCommand   `json:"install_commands"`
	FirewallCommands      []BootstrapCommand   `json:"firewall_commands"`
	TailscaleCommands     []BootstrapCommand   `json:"tailscale_commands"`
	PolicyRecommendations []string             `json:"policy_recommendations"`
	VerificationCommands  []BootstrapCommand   `json:"verification_commands"`
	InstallResult         *EngineInstallResult `json:"install_result,omitempty"`
	PlanPath              string               `json:"plan_path,omitempty"`
	Notes                 []string             `json:"notes,omitempty"`
}

// BootstrapOptions allows deterministic testing of hardware/engine detection
// and plan persistence.
type BootstrapOptions struct {
	GOOS       string
	GOARCH     string
	LookPath   func(string) (string, error)
	Probe      func() telemetry.Snapshot
	RunCommand func(ctx context.Context, bin string, args []string) (string, error)
	Apply      bool
	Install    bool
	Engine     string // auto, llama.cpp, ollama, mlx-lm
	DryRun     bool
	HomeDir    string
	StatePath  string
	PolicyPath string
}

func normalizeBootstrapOptions(opts BootstrapOptions) BootstrapOptions {
	if strings.TrimSpace(opts.GOOS) == "" {
		opts.GOOS = runtime.GOOS
	}
	if strings.TrimSpace(opts.GOARCH) == "" {
		opts.GOARCH = runtime.GOARCH
	}
	if opts.LookPath == nil {
		opts.LookPath = exec.LookPath
	}
	if opts.Probe == nil {
		opts.Probe = telemetry.ProbeLocal
	}
	if strings.TrimSpace(opts.HomeDir) == "" {
		if h, err := os.UserHomeDir(); err == nil {
			opts.HomeDir = h
		}
	}
	if strings.TrimSpace(opts.StatePath) == "" && opts.HomeDir != "" {
		opts.StatePath = filepath.Join(opts.HomeDir, ".inference-mesh", "state.json")
	}
	return opts
}

func bootstrapEngineCatalog(goos string) []BootstrapEngine {
	return []BootstrapEngine{
		{Name: "llama-server", Role: "OpenAI-compatible GGUF inference (loopback)",
			InstallCommand: "Build llama.cpp locally (cmake -B build && cmake --build build --target llama-server rpc-server) and put llama-server on PATH.",
			Notes:          "Launch with resolved local .gguf artifact paths; bind 127.0.0.1 by default."},
		{Name: "rpc-server", Role: "Distributed GGUF shard worker (private-LAN/Tailscale only when auto_reconfigure_shards=true)",
			InstallCommand: "Build llama.cpp locally (cmake -B build && cmake --build build --target llama-server rpc-server) and put rpc-server on PATH.",
			Notes:          "Never bind 0.0.0.0 or public IPs; only a verified local private-LAN/Tailscale IP is allowed, or expose through the authenticated cluster tunnel."},
		{Name: "ollama", Role: "Local model runner (loopback API)",
			InstallCommand: "Install Ollama with your OS package manager or the official local installer, then run `ollama serve` on 127.0.0.1:11434.",
			Notes:          "Keep OLLAMA_HOST bound to 127.0.0.1; never expose it on 0.0.0.0."},
		{Name: "omlx", Role: "Apple Silicon MLX inference with continuous batching & tiered RAM+SSD KV cache",
			InstallCommand: "brew install jundot/omlx/omlx",
			Notes:          "Uses local MLX snapshot directories persisted in node state; single-node Apple Silicon macOS only."},
		{Name: "vllm-mlx", Role: "Apple Silicon MLX snapshot inference",
			InstallCommand: "python3 -m pip install --user vllm-mlx",
			Notes:          "Uses local MLX snapshot directories persisted in node state."},
		{Name: "mlx-lm", Role: "Apple Silicon MLX inference",
			InstallCommand: "python3 -m pip install --user mlx-lm",
			Notes:          "Uses local MLX snapshot directories persisted in node state."},
		{Name: "exo", Role: "Private-LAN distributed shard runtime",
			InstallCommand: "Install exo on each participating node and start it bound to loopback or a verified private-LAN/Tailscale IP.",
			Notes:          "Respects policy.auto_reconfigure_shards and per-peer vetoes."},
	}
}

// BuildBootstrapPlan inspects OS/arch/GPU/engines read-only and produces safe
// install, firewall, policy, and verification guidance.
func BuildBootstrapPlan(opts BootstrapOptions) BootstrapPlan {
	opts = normalizeBootstrapOptions(opts)
	snap := opts.Probe()
	plan := BootstrapPlan{
		SchemaVersion:   1,
		LocalOnly:       true,
		ReadOnly:        !opts.Apply,
		Applied:         false,
		DryRun:          opts.DryRun,
		OS:              opts.GOOS,
		Arch:            opts.GOARCH,
		GPU:             snap.GPU,
		CPU:             snap.CPU,
		RAMTotalGB:      snap.RAMTotalGB,
		VRAMTotalGB:     snap.VRAMTotalGB,
		UnifiedMemory:   snap.UnifiedMemory,
		DetectedEngines: []string{},
		MissingEngines:  []string{},
	}

	recommendedSet := map[string]bool{}
	if opts.GOOS == "darwin" && opts.GOARCH == "arm64" {
		for _, e := range []string{"omlx", "vllm-mlx", "mlx-lm", "llama-server"} {
			recommendedSet[e] = true
		}
	} else if snap.GPU != "" || snap.VRAMTotalGB > 0 {
		for _, e := range []string{"llama-server", "rpc-server", "ollama"} {
			recommendedSet[e] = true
		}
	} else {
		for _, e := range []string{"llama-server", "ollama"} {
			recommendedSet[e] = true
		}
	}
	if opts.GOOS == "windows" {
		recommendedSet["llama-server"] = true
		recommendedSet["ollama"] = true
	}

	catalog := bootstrapEngineCatalog(opts.GOOS)
	for i := range catalog {
		eng := &catalog[i]
		if p, err := opts.LookPath(eng.Name); err == nil && strings.TrimSpace(p) != "" {
			eng.Installed = true
			eng.Path = p
			plan.DetectedEngines = append(plan.DetectedEngines, eng.Name)
		}
		eng.Recommended = recommendedSet[eng.Name]
		if eng.Recommended {
			plan.RecommendedStack = append(plan.RecommendedStack, eng.Name)
			if !eng.Installed {
				plan.MissingEngines = append(plan.MissingEngines, eng.Name)
			}
		}
	}
	plan.Engines = catalog

	for _, eng := range catalog {
		if !eng.Recommended || eng.Installed {
			continue
		}
		plan.InstallCommands = append(plan.InstallCommands, BootstrapCommand{
			Description: "Install " + eng.Name + " (" + eng.Role + ")",
			Command:     eng.InstallCommand,
			Safety:      "Install only from trusted local packages/builds; inference stays local-only, no cloud credentials required.",
		})
	}

	port := "4000"
	plan.FirewallCommands = bootstrapFirewallCommands(opts.GOOS, port)
	plan.TailscaleCommands = []BootstrapCommand{
		{Description: "Connect this node to your private Tailscale tailnet",
			Command: "tailscale up", Safety: "Private mesh VPN only; never advertise the daemon to the public internet."},
		{Description: "Verify Tailscale interface address (100.64.0.0/10)",
			Command: "tailscale ip -4", Safety: "Shard workers may bind only this verified local Tailscale IP when auto_reconfigure_shards=true."},
	}
	plan.PolicyRecommendations = []string{
		"policy.local_only=true: all inference and control-plane traffic stays loopback/private-LAN/Tailscale.",
		"policy.safety.bind_managed_engines_loopback_only=true: managed engines bind 127.0.0.1 by default.",
		"Set automation.auto_reconfigure_shards=true only to allow shard workers (rpc-server, exo, etc.) to bind a verified local private-LAN/Tailscale interface IP; 0.0.0.0 and public IPs stay rejected fail-closed.",
		"automation.auto_download is gated by disk_budget_gb; auto_launch_engines gates on-demand cold-start loading.",
		"Keep remote nodes quarantined until explicitly approved with trust tags (policy.require_tags is fail-closed).",
	}
	plan.VerificationCommands = []BootstrapCommand{
		{Description: "Verify local runtimes, hardware, ports, and policy", Command: "mesh doctor --json", Safety: "Read-only diagnostics."},
		{Description: "Start the local-only daemon on loopback", Command: "mesh up --listen 127.0.0.1:4000 --json", Safety: "Loopback-only bind; no wildcard/public listener."},
		{Description: "Inspect enrolled fleet and runnable catalog", Command: "mesh status --json", Safety: "Read-only status."},
	}
	plan.Notes = append(plan.Notes, "Safe read-only plan by default. Pass --apply to persist this plan under ~/.inference-mesh/bootstrap-plan.json; bootstrap never runs install or firewall commands automatically.")
	return plan
}

func bootstrapFirewallCommands(goos, port string) []BootstrapCommand {
	privates := []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10"}
	switch goos {
	case "linux":
		out := []BootstrapCommand{
			{Description: "Allow mesh traffic only on the Tailscale interface (ufw)",
				Command: fmt.Sprintf("sudo ufw allow in on tailscale0 to any port %s proto tcp", port),
				Safety:  "Tailscale interface only; never open the port to the public internet or 0.0.0.0/0."},
		}
		for _, cidr := range privates[:3] {
			out = append(out, BootstrapCommand{
				Description: "Allow mesh traffic only from private LAN " + cidr + " (ufw)",
				Command:     fmt.Sprintf("sudo ufw allow from %s to any port %s proto tcp", cidr, port),
				Safety:      "RFC1918 private LAN only; public source addresses remain blocked.",
			})
		}
		out = append(out, BootstrapCommand{
			Description: "firewalld equivalent restricted to the internal zone",
			Command:     fmt.Sprintf("sudo firewall-cmd --zone=internal --add-port=%s/tcp --permanent && sudo firewall-cmd --reload", port),
			Safety:      "Internal (private LAN/Tailscale) zone only; never add the port to the public zone.",
		})
		return out
	case "darwin":
		return []BootstrapCommand{
			{Description: "Allow inbound mesh port only on the private LAN/Tailscale anchor",
				Command: fmt.Sprintf("printf 'pass in proto tcp from 10.0.0.0/8 to any port %s\\npass in proto tcp from 192.168.0.0/16 to any port %s\\npass in proto tcp from 100.64.0.0/10 to any port %s\\n' | sudo pfctl -a inference-mesh -f -", port, port, port),
				Safety:  "Private RFC1918 + Tailscale CGNAT sources only; public inbound traffic stays blocked."},
			{Description: "Alternative: macOS Application Firewall",
				Command: "Open System Settings -> Network -> Firewall and allow incoming connections only for `mesh` on private networks.",
				Safety:  "Do not expose the daemon on public networks."},
		}
	case "windows":
		return []BootstrapCommand{
			{Description: "Allow inbound mesh port only from private/Tailscale networks",
				Command: fmt.Sprintf("New-NetFirewallRule -DisplayName 'inference-mesh' -Direction Inbound -Protocol TCP -LocalPort %s -Profile Private -RemoteAddress LocalSubnet,100.64.0.0/10 -Action Allow", port),
				Safety:  "Private profile and LocalSubnet/Tailscale CGNAT (100.64.0.0/10) sources only; public profile traffic stays blocked."},
		}
	default:
		return nil
	}
}

// ResolveEngineInstallAction chooses a safe, non-shell native package-manager
// invocation to install the recommended local inference engine for opts.GOOS.
func ResolveEngineInstallAction(opts BootstrapOptions) (EngineInstallResult, error) {
	opts = normalizeBootstrapOptions(opts)
	eng := strings.ToLower(strings.TrimSpace(opts.Engine))
	if eng == "" || eng == "auto" {
		eng = "llama.cpp"
	}
	if eng != "llama.cpp" && eng != "ollama" && eng != "mlx-lm" && eng != "omlx" {
		return EngineInstallResult{}, fmt.Errorf("unsupported --engine %q (want auto, llama.cpp, ollama, omlx, or mlx-lm)", opts.Engine)
	}
	// Check if already installed.
	checkBin := "llama-server"
	switch eng {
	case "ollama":
		checkBin = "ollama"
	case "mlx-lm":
		checkBin = "mlx_lm.server"
	case "omlx":
		checkBin = "omlx"
	}
	if p, err := opts.LookPath(checkBin); err == nil && strings.TrimSpace(p) != "" {
		return EngineInstallResult{
			Engine: eng, Manager: "already-present", Binary: p, Command: p,
			AlreadyInstalled: true, Executed: false, DryRun: opts.DryRun,
		}, nil
	}

	switch opts.GOOS {
	case "darwin":
		if eng == "omlx" && opts.GOARCH != "arm64" {
			return EngineInstallResult{}, fmt.Errorf("omlx requires Apple Silicon (darwin/arm64)")
		}
		if eng == "mlx-lm" {
			py, err := opts.LookPath("python3")
			if err != nil {
				return EngineInstallResult{}, fmt.Errorf("python3 not found on PATH; install Python 3 first to install mlx-lm")
			}
			args := []string{"-m", "pip", "install", "--user", "mlx-lm"}
			return EngineInstallResult{
				Engine: eng, Manager: "pip", Binary: py, Args: args,
				Command: py + " " + strings.Join(args, " "), DryRun: opts.DryRun,
			}, nil
		}
		if brew, err := opts.LookPath("brew"); err == nil {
			pkg := "llama.cpp"
			switch eng {
			case "ollama":
				pkg = "ollama"
			case "omlx":
				pkg = "jundot/omlx/omlx"
			}
			args := []string{"install", pkg}
			return EngineInstallResult{
				Engine: eng, Manager: "homebrew", Binary: brew, Args: args,
				Command: brew + " " + strings.Join(args, " "), DryRun: opts.DryRun,
			}, nil
		}
		if opts.GOARCH == "arm64" && (strings.TrimSpace(opts.Engine) == "" || strings.EqualFold(strings.TrimSpace(opts.Engine), "auto")) {
			if py, err := opts.LookPath("python3"); err == nil {
				args := []string{"-m", "pip", "install", "--user", "mlx-lm"}
				return EngineInstallResult{
					Engine: "mlx-lm", Manager: "pip", Binary: py, Args: args,
					Command: py + " " + strings.Join(args, " "), DryRun: opts.DryRun,
				}, nil
			}
		}
		return EngineInstallResult{}, fmt.Errorf("Homebrew (`brew`) not found; install Homebrew from https://brew.sh then re-run `mesh bootstrap --install`")

	case "windows":
		if eng == "mlx-lm" || eng == "omlx" {
			return EngineInstallResult{}, fmt.Errorf("%s is only supported on Apple Silicon macOS", eng)
		}
		if winget, err := opts.LookPath("winget"); err == nil {
			pkgID := "ggml-org.llama.cpp"
			if eng == "ollama" {
				pkgID = "Ollama.Ollama"
			}
			args := []string{"install", "--id", pkgID, "--exact", "--accept-source-agreements", "--accept-package-agreements"}
			return EngineInstallResult{
				Engine: eng, Manager: "winget", Binary: winget, Args: args,
				Command: winget + " " + strings.Join(args, " "), DryRun: opts.DryRun,
			}, nil
		}
		return EngineInstallResult{}, fmt.Errorf("`winget` not found on Windows; install App Installer (winget) or download llama.cpp from https://github.com/ggml-org/llama.cpp/releases")

	case "linux":
		if eng == "mlx-lm" || eng == "omlx" {
			return EngineInstallResult{}, fmt.Errorf("%s is only supported on Apple Silicon macOS", eng)
		}
		if brew, err := opts.LookPath("brew"); err == nil {
			pkg := "llama.cpp"
			switch eng {
			case "ollama":
				pkg = "ollama"
			case "omlx":
				pkg = "jundot/omlx/omlx"
			}
			args := []string{"install", pkg}
			return EngineInstallResult{
				Engine: eng, Manager: "homebrew", Binary: brew, Args: args,
				Command: brew + " " + strings.Join(args, " "), DryRun: opts.DryRun,
			}, nil
		}
		if nix, err := opts.LookPath("nix"); err == nil {
			pkg := "nixpkgs#llama-cpp"
			if eng == "ollama" {
				pkg = "nixpkgs#ollama"
			}
			args := []string{"profile", "install", pkg}
			return EngineInstallResult{
				Engine: eng, Manager: "nix", Binary: nix, Args: args,
				Command: nix + " " + strings.Join(args, " "), DryRun: opts.DryRun,
			}, nil
		}
		return EngineInstallResult{}, fmt.Errorf("no user-space package manager (`brew` or `nix`) found on Linux; install Homebrew (https://brew.sh) or download a prebuilt llama.cpp release into ~/.inference-mesh/bin")

	default:
		return EngineInstallResult{}, fmt.Errorf("automatic engine install is not supported on OS %q", opts.GOOS)
	}
}

// RunEngineInstall executes (or previews when DryRun=true) the native package
// manager install command without any shell interpolation.
func RunEngineInstall(ctx context.Context, opts BootstrapOptions) (EngineInstallResult, error) {
	opts = normalizeBootstrapOptions(opts)
	res, err := ResolveEngineInstallAction(opts)
	if err != nil {
		return EngineInstallResult{Engine: opts.Engine, Error: err.Error(), DryRun: opts.DryRun}, err
	}
	if res.AlreadyInstalled || opts.DryRun {
		return res, nil
	}
	runner := opts.RunCommand
	if runner == nil {
		runner = func(c context.Context, bin string, args []string) (string, error) {
			out, rerr := exec.CommandContext(c, bin, args...).CombinedOutput()
			return strings.TrimSpace(string(out)), rerr
		}
	}
	out, rerr := runner(ctx, res.Binary, res.Args)
	res.Executed = true
	if len(out) > 4096 {
		out = out[len(out)-4096:]
	}
	res.Output = out
	if rerr != nil {
		res.Error = rerr.Error()
		return res, rerr
	}
	return res, nil
}

func cmdBootstrap(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	spec := commonSpec("os", "home", "engine")
	spec.bools = append(spec.bools, "apply", "dry-run", "install")
	p, cerr := parseFlags(args, spec)
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("bootstrap", "bootstrap takes no positional arguments")
	}
	goos := strings.TrimSpace(p.vals["os"])
	goarch := ""
	if strings.Contains(goos, "/") {
		parts := strings.SplitN(goos, "/", 2)
		goos, goarch = parts[0], parts[1]
	}
	if goos == "" {
		goos = runtime.GOOS
	}
	home := strings.TrimSpace(p.vals["home"])
	if home == "" {
		home = strings.TrimSpace(streams.Getenv("HOME"))
	}
	if home == "" {
		home = strings.TrimSpace(streams.Getenv("USERPROFILE"))
	}
	opts := BootstrapOptions{
		GOOS:       goos,
		GOARCH:     goarch,
		Apply:      p.bools["apply"] && !p.bools["dry-run"],
		Install:    p.bools["install"],
		Engine:     strings.TrimSpace(p.vals["engine"]),
		DryRun:     p.bools["dry-run"],
		HomeDir:    home,
		StatePath:  statePath(streams, p),
		PolicyPath: strings.TrimSpace(p.vals["policy"]),
	}
	plan := BuildBootstrapPlan(opts)
	if opts.Install {
		ires, ierr := RunEngineInstall(ctx, opts)
		plan.InstallResult = &ires
		if ierr != nil {
			return 0, nil, newErr(ExitMissingDep, "ENGINE_INSTALL_FAILED", "bootstrap", ierr.Error(),
				"Run `mesh bootstrap --json` to inspect manual install commands for your OS.")
		}
		if ires.Executed {
			plan.ReadOnly = false
			// Re-probe detected engines after successful install.
			refreshed := BuildBootstrapPlan(opts)
			plan.DetectedEngines = refreshed.DetectedEngines
			plan.MissingEngines = refreshed.MissingEngines
			plan.Engines = refreshed.Engines
		}
	}
	if opts.Apply {
		base := opts.HomeDir
		if strings.TrimSpace(base) == "" {
			base = "."
		}
		dir := filepath.Join(base, ".inference-mesh")
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return 0, nil, internalErr("bootstrap", err)
		}
		path := filepath.Join(dir, "bootstrap-plan.json")
		plan.PlanPath = path
		plan.Applied = true
		plan.ReadOnly = false
		blob, err := json.MarshalIndent(plan, "", "  ")
		if err != nil {
			return 0, nil, internalErr("bootstrap", err)
		}
		blob = append(blob, '\n')
		tmpFile, err := os.CreateTemp(dir, "bootstrap-plan-*.tmp")
		if err != nil {
			return 0, nil, internalErr("bootstrap", err)
		}
		tmp := tmpFile.Name()
		if err := tmpFile.Chmod(0o600); err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmp)
			return 0, nil, internalErr("bootstrap", err)
		}
		if _, err := tmpFile.Write(blob); err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmp)
			return 0, nil, internalErr("bootstrap", err)
		}
		if err := tmpFile.Sync(); err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmp)
			return 0, nil, internalErr("bootstrap", err)
		}
		if err := tmpFile.Close(); err != nil {
			_ = os.Remove(tmp)
			return 0, nil, internalErr("bootstrap", err)
		}
		if err := os.Rename(tmp, path); err != nil {
			_ = os.Remove(tmp)
			return 0, nil, internalErr("bootstrap", err)
		}
	}
	return ExitOK, plan, nil
}
