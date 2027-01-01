package cli

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/teempai/inference-mesh/internal/telemetry"
)

func TestServiceManifestsForSystemdLaunchdWindows(t *testing.T) {
	unit, err := GenerateSystemdUnit(ServiceOptions{GOOS: "linux", HomeDir: t.TempDir()})
	if err != nil {
		t.Fatalf("systemd unit: %v", err)
	}
	for _, want := range []string{"[Unit]", "[Service]", "[Install]", "ExecStart=mesh up --listen 127.0.0.1:4000", "Restart=on-failure", "RestartSec=", "WantedBy=default.target"} {
		if !strings.Contains(unit, want) {
			t.Fatalf("systemd unit missing %q:\n%s", want, unit)
		}
	}
	if strings.Contains(unit, "0.0.0.0") {
		t.Fatalf("service unit must never bind wildcard:\n%s", unit)
	}
	sysUnit, err := GenerateSystemdUnit(ServiceOptions{GOOS: "linux", HomeDir: t.TempDir(), System: true})
	if err != nil {
		t.Fatalf("system systemd unit: %v", err)
	}
	if !strings.Contains(sysUnit, "WantedBy=multi-user.target") {
		t.Fatalf("system unit missing multi-user target:\n%s", sysUnit)
	}

	plist, err := GenerateLaunchdPlist(ServiceOptions{GOOS: "darwin", HomeDir: t.TempDir()})
	if err != nil {
		t.Fatalf("launchd plist: %v", err)
	}
	for _, want := range []string{"<?xml version=\"1.0\"", "<key>Label</key>", "com.inferencemesh.daemon", "<key>KeepAlive</key>", "<key>RunAtLoad</key>", "SuccessfulExit", "ThrottleInterval"} {
		if !strings.Contains(plist, want) {
			t.Fatalf("launchd plist missing %q:\n%s", want, plist)
		}
	}

	win, err := GenerateWindowsServiceManifest(ServiceOptions{GOOS: "windows", HomeDir: t.TempDir()})
	if err != nil {
		t.Fatalf("windows manifest: %v", err)
	}
	for _, want := range []string{"sc.exe create", "sc.exe failure", "New-Service", "schtasks", "Restart"} {
		if !strings.Contains(win, want) && !(want == "Restart" && strings.Contains(win, "restart")) {
			t.Fatalf("windows service manifest missing %q:\n%s", want, win)
		}
	}

	// Unsupported OS fails closed.
	if _, err := BuildServiceResult("install", ServiceOptions{GOOS: "plan9", HomeDir: t.TempDir()}); err == nil {
		t.Fatal("expected error for unsupported OS")
	}
}

func TestServiceCLIInstallStatusUninstall(t *testing.T) {
	home := t.TempDir()
	for _, goos := range []string{"linux", "darwin", "windows"} {
		// Dry-run never writes to disk.
		rc, out, errOut := runCLI(t, "", "service", "install", "--os", goos, "--home", home, "--dry-run", "--json")
		if rc != ExitOK {
			t.Fatalf("dry-run %s rc=%d out=%s err=%s", goos, rc, out, errOut)
		}
		env := parseEnvelope(t, out)
		if !env.OK || env.Error != nil {
			t.Fatalf("dry-run %s envelope: %+v", goos, env)
		}
		var res ServiceResult
		if err := json.Unmarshal(env.Data, &res); err != nil {
			t.Fatal(err)
		}
		if res.Installed || res.Applied || !res.DryRun || !res.LocalOnly {
			t.Fatalf("dry-run %s unexpected result: %+v", goos, res)
		}
		if res.ManifestContent == "" || res.ManifestPath == "" || len(res.InstallCommands) == 0 {
			t.Fatalf("dry-run %s missing manifest or commands: %+v", goos, res)
		}
		if _, statErr := os.Stat(res.ManifestPath); !os.IsNotExist(statErr) {
			t.Fatalf("dry-run %s must not create manifest %s", goos, res.ManifestPath)
		}

		// Install writes the manifest; status detects it; uninstall removes it.
		rc, out, _ = runCLI(t, "", "service", "install", "--os", goos, "--home", home, "--json")
		if rc != ExitOK {
			t.Fatalf("install %s rc=%d out=%s", goos, rc, out)
		}
		env = parseEnvelope(t, out)
		if err := json.Unmarshal(env.Data, &res); err != nil {
			t.Fatal(err)
		}
		if !res.Installed || !res.Applied {
			t.Fatalf("install %s expected installed=true: %+v", goos, res)
		}
		if data, err := os.ReadFile(res.ManifestPath); err != nil || string(data) != res.ManifestContent {
			t.Fatalf("install %s manifest mismatch: err=%v", goos, err)
		}

		rc, out, _ = runCLI(t, "", "service", "status", "--os", goos, "--home", home, "--json")
		if rc != ExitOK {
			t.Fatalf("status %s rc=%d out=%s", goos, rc, out)
		}
		env = parseEnvelope(t, out)
		if err := json.Unmarshal(env.Data, &res); err != nil {
			t.Fatal(err)
		}
		if !res.Installed || res.ManifestContent == "" {
			t.Fatalf("status %s expected installed manifest: %+v", goos, res)
		}

		rc, out, _ = runCLI(t, "", "service", "uninstall", "--os", goos, "--home", home, "--json")
		if rc != ExitOK {
			t.Fatalf("uninstall %s rc=%d out=%s", goos, rc, out)
		}
		if _, statErr := os.Stat(res.ManifestPath); !os.IsNotExist(statErr) {
			t.Fatalf("uninstall %s left manifest behind: %s", goos, res.ManifestPath)
		}
	}
	// Usage errors for bad action/args.
	if rc, _, _ := runCLI(t, "", "service", "bogus", "--json"); rc != ExitUsage {
		t.Fatalf("bad service action rc=%d want %d", rc, ExitUsage)
	}
	if rc, _, _ := runCLI(t, "", "service", "install", "--os", "plan9", "--home", home, "--json"); rc != ExitInternal {
		t.Fatalf("unsupported OS rc=%d want %d", rc, ExitInternal)
	}
}

func TestBootstrapPlanReadOnlyAndApply(t *testing.T) {
	home := t.TempDir()
	probe := func() telemetry.Snapshot {
		return telemetry.Snapshot{GPU: "Test GPU", CPU: "Test CPU", RAMTotalGB: 32, VRAMTotalGB: 16}
	}
	look := func(name string) (string, error) {
		if name == "llama-server" {
			return "/usr/local/bin/llama-server", nil
		}
		return "", os.ErrNotExist
	}
	opts := BootstrapOptions{
		GOOS: "linux", GOARCH: "amd64", HomeDir: home,
		LookPath: look, Probe: probe,
	}
	plan := BuildBootstrapPlan(opts)
	if !plan.ReadOnly || plan.Applied || !plan.LocalOnly {
		t.Fatalf("default bootstrap must be read-only and not applied: %+v", plan)
	}
	if len(plan.DetectedEngines) != 1 || plan.DetectedEngines[0] != "llama-server" {
		t.Fatalf("detected engines = %v", plan.DetectedEngines)
	}
	if len(plan.MissingEngines) == 0 || len(plan.InstallCommands) == 0 {
		t.Fatalf("expected missing engine guidance: %+v", plan)
	}
	if len(plan.FirewallCommands) == 0 || len(plan.VerificationCommands) == 0 {
		t.Fatalf("expected firewall and verification guidance")
	}
	for _, c := range plan.FirewallCommands {
		if strings.Contains(c.Command, "0.0.0.0/0") {
			t.Fatalf("firewall guidance must not open public internet: %s", c.Command)
		}
		if !strings.Contains(c.Safety, "private") && !strings.Contains(c.Safety, "Tailscale") && !strings.Contains(c.Safety, "public") {
			t.Fatalf("firewall guidance missing safety note: %+v", c)
		}
	}
	if _, err := os.Stat(filepath.Join(home, ".inference-mesh", "bootstrap-plan.json")); !os.IsNotExist(err) {
		t.Fatal("read-only plan must not be persisted")
	}
	planFile := filepath.Join(home, ".inference-mesh", "bootstrap-plan.json")
	if _, err := os.Stat(planFile); !os.IsNotExist(err) {
		t.Fatal("unexpected pre-existing plan file")
	}
}

func TestBootstrapCLIReadOnlyAndApply(t *testing.T) {
	home := t.TempDir()
	rc, out, errOut := runCLI(t, "", "bootstrap", "--home", home, "--os", "linux", "--json")
	if rc != ExitOK {
		t.Fatalf("bootstrap read-only rc=%d out=%s err=%s", rc, out, errOut)
	}
	env := parseEnvelope(t, out)
	if !env.OK || env.Error != nil {
		t.Fatalf("bootstrap envelope: %+v", env)
	}
	var plan BootstrapPlan
	if err := json.Unmarshal(env.Data, &plan); err != nil {
		t.Fatal(err)
	}
	if !plan.ReadOnly || plan.Applied {
		t.Fatalf("bootstrap default must be read-only: %+v", plan)
	}
	planFile := filepath.Join(home, ".inference-mesh", "bootstrap-plan.json")
	if _, err := os.Stat(planFile); !os.IsNotExist(err) {
		t.Fatal("bootstrap without --apply must not write plan file")
	}

	// --apply persists the plan under the user's home with 0600 perms.
	rc, out, _ = runCLI(t, "", "bootstrap", "--home", home, "--os", "linux", "--apply", "--json")
	if rc != ExitOK {
		t.Fatalf("bootstrap apply rc=%d out=%s", rc, out)
	}
	env = parseEnvelope(t, out)
	if err := json.Unmarshal(env.Data, &plan); err != nil {
		t.Fatal(err)
	}
	if !plan.Applied || plan.ReadOnly || plan.PlanPath != planFile {
		t.Fatalf("bootstrap apply unexpected result: %+v", plan)
	}
	st, err := os.Stat(planFile)
	if err != nil {
		t.Fatalf("plan file not written: %v", err)
	}
	if st.Mode().Perm()&0o077 != 0 {
		t.Fatalf("plan file perms too open: %o", st.Mode().Perm())
	}
}

func TestServiceRejectsControlCharacterInjection(t *testing.T) {
	if _, err := GenerateSystemdUnit(ServiceOptions{
		GOOS: "linux", HomeDir: t.TempDir(), BinaryPath: "/usr/bin/mesh\nExecStartPost=/bin/evil",
	}); err == nil {
		t.Fatal("expected newline injection in systemd binary path to fail closed")
	}
	unit, err := GenerateSystemdUnit(ServiceOptions{
		GOOS: "linux", HomeDir: t.TempDir(), BinaryPath: "/opt/my mesh/mesh",
		StatePath: "/tmp/my state/state.json",
	})
	if err != nil {
		t.Fatalf("spaced path systemd unit failed: %v", err)
	}
	if !strings.Contains(unit, `ExecStart="/opt/my mesh/mesh"`) {
		t.Fatalf("expected quoted spaced binary in ExecStart, got:\n%s", unit)
	}
}

func TestBootstrapEngineInstallAcrossOSesDryRunAndExec(t *testing.T) {
	// macOS with Homebrew -> brew install llama.cpp
	var ranBin string
	var ranArgs []string
	res, err := RunEngineInstall(context.Background(), BootstrapOptions{
		GOOS: "darwin", GOARCH: "arm64", Engine: "auto",
		LookPath: func(name string) (string, error) {
			if name == "brew" {
				return "/opt/homebrew/bin/brew", nil
			}
			return "", os.ErrNotExist
		},
		RunCommand: func(_ context.Context, bin string, args []string) (string, error) {
			ranBin, ranArgs = bin, args
			return "installed llama.cpp", nil
		},
	})
	if err != nil || !res.Executed || ranBin != "/opt/homebrew/bin/brew" || strings.Join(ranArgs, " ") != "install llama.cpp" {
		t.Fatalf("macOS bootstrap --install mismatch: err=%v res=%+v bin=%q args=%v", err, res, ranBin, ranArgs)
	}

	// Windows with winget (dry-run) -> ggml-org.llama.cpp without executing
	ranBin = ""
	resWin, err := RunEngineInstall(context.Background(), BootstrapOptions{
		GOOS: "windows", GOARCH: "amd64", Engine: "auto", DryRun: true,
		LookPath: func(name string) (string, error) {
			if name == "winget" {
				return "winget.exe", nil
			}
			return "", os.ErrNotExist
		},
		RunCommand: func(_ context.Context, bin string, args []string) (string, error) {
			ranBin = bin
			return "", nil
		},
	})
	if err != nil || resWin.Executed || ranBin != "" || !strings.Contains(resWin.Command, "ggml-org.llama.cpp") {
		t.Fatalf("Windows bootstrap --install --dry-run mismatch: err=%v res=%+v ran=%q", err, resWin, ranBin)
	}

	// macOS arm64 --engine omlx -> brew install jundot/omlx/omlx (and rejected on linux/windows)
	resOMLX, err := RunEngineInstall(context.Background(), BootstrapOptions{
		GOOS: "darwin", GOARCH: "arm64", Engine: "omlx", DryRun: true,
		LookPath: func(name string) (string, error) {
			if name == "brew" {
				return "/opt/homebrew/bin/brew", nil
			}
			return "", os.ErrNotExist
		},
	})
	if err != nil || resOMLX.Executed || !strings.Contains(resOMLX.Command, "install jundot/omlx/omlx") {
		t.Fatalf("macOS omlx bootstrap --install --dry-run mismatch: err=%v res=%+v", err, resOMLX)
	}
	if _, err := ResolveEngineInstallAction(BootstrapOptions{GOOS: "linux", GOARCH: "amd64", Engine: "omlx"}); err == nil {
		t.Fatal("expected omlx install on linux to fail")
	}
	if _, err := ResolveEngineInstallAction(BootstrapOptions{GOOS: "windows", GOARCH: "amd64", Engine: "omlx"}); err == nil {
		t.Fatal("expected omlx install on windows to fail")
	}
}
