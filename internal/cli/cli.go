// Package cli implements the agent-first `mesh` command-line interface.
// Every command supports `--json` with a versioned envelope and deterministic
// exit codes, structured errors with remediation hints, and strictly
// local-only fail-closed behavior.
package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/teempai/inference-mesh/internal/node"
)

// Version is the inference-mesh build version.
const Version = "0.5.1"

// Exit codes (stable agent contract).
const (
	ExitOK           = 0
	ExitInternal     = 1
	ExitUsage        = 2
	ExitPolicy       = 3
	ExitNoCapacity   = 4
	ExitMissingDep   = 5
	EnvelopeSchemaV1 = 1
)

// ErrorDetail is the structured error object required on every failure.
type ErrorDetail struct {
	Code        string `json:"code"`
	Message     string `json:"message"`
	Component   string `json:"component"`
	Remediation string `json:"remediation"`
}

// Envelope is the versioned JSON response contract.
type Envelope struct {
	SchemaVersion int          `json:"schema_version"`
	OK            bool         `json:"ok"`
	Data          any          `json:"data"`
	Error         *ErrorDetail `json:"error"`
}

// CLIError carries a structured error plus its deterministic exit code.
type CLIError struct {
	Detail ErrorDetail
	Exit   int
}

func (e *CLIError) Error() string { return e.Detail.Code + ": " + e.Detail.Message }

func newErr(exit int, code, component, message, remediation string) *CLIError {
	return &CLIError{
		Exit: exit,
		Detail: ErrorDetail{
			Code: code, Message: message, Component: component, Remediation: remediation,
		},
	}
}

func usageErr(component, message string) *CLIError {
	return newErr(ExitUsage, "USAGE", component, message,
		"Run `mesh --help` to inspect valid commands, flags, and examples.")
}

func policyErr(component string, err error) *CLIError {
	return newErr(ExitPolicy, "POLICY_VIOLATION", component, err.Error(),
		"Use only loopback, RFC1918 LAN, IPv6 ULA, CGNAT/mesh VPN, or link-local endpoints and keep policy.local_only=true. Remove any public cloud endpoint.")
}

func internalErr(component string, err error) *CLIError {
	return newErr(ExitInternal, "INTERNAL", component, err.Error(),
		"Inspect the error detail, run `mesh doctor --json`, and retry.")
}

// IO bundles process streams and environment for testability.
type IO struct {
	Stdin  io.Reader
	Stdout io.Writer
	Stderr io.Writer
	Getenv func(string) string
}

// Run executes a CLI invocation and returns the process exit code.
func Run(ctx context.Context, args []string, streams IO) int {
	if streams.Stdin == nil {
		streams.Stdin = strings.NewReader("")
	}
	if streams.Stdout == nil {
		streams.Stdout = io.Discard
	}
	if streams.Stderr == nil {
		streams.Stderr = io.Discard
	}
	if streams.Getenv == nil {
		streams.Getenv = os.Getenv
	}
	if ctx == nil {
		ctx = context.Background()
	}
	// Global --json may appear before the subcommand.
	jsonOut := false
	clean := make([]string, 0, len(args))
	for _, a := range args {
		if a == "--json" || a == "-json" {
			jsonOut = true
			continue
		}
		clean = append(clean, a)
	}
	if len(clean) == 0 || clean[0] == "help" || clean[0] == "--help" || clean[0] == "-h" {
		if jsonOut {
			writeEnvelope(streams.Stdout, true, map[string]any{
				"version": Version, "local_only": true, "usage": usageText(),
			}, nil)
			return ExitOK
		}
		fmt.Fprint(streams.Stdout, usageText())
		return ExitOK
	}
	cmd := clean[0]
	rest := clean[1:]
	for _, a := range rest {
		if a == "--" {
			break
		}
		if a == "--help" || a == "-h" {
			if jsonOut {
				writeEnvelope(streams.Stdout, true, map[string]any{
					"version": Version, "command": cmd, "local_only": true, "usage": usageText(),
				}, nil)
				return ExitOK
			}
			fmt.Fprint(streams.Stdout, usageText())
			return ExitOK
		}
	}
	rc, data, cerr := dispatch(ctx, cmd, rest, streams, &jsonOut)
	if cerr != nil {
		if jsonOut {
			writeEnvelope(streams.Stdout, false, nil, &cerr.Detail)
		} else {
			fmt.Fprintf(streams.Stderr, "error [%s]: %s\ncomponent: %s\nremediation: %s\n",
				cerr.Detail.Code, cerr.Detail.Message, cerr.Detail.Component, cerr.Detail.Remediation)
		}
		return cerr.Exit
	}
	if rc != ExitOK {
		// Non-zero without error detail (rare). Emit structured usage error.
		e := newErr(rc, "FAILED", "cli", "command failed", "Run `mesh doctor --json`.")
		if jsonOut {
			writeEnvelope(streams.Stdout, false, nil, &e.Detail)
		}
		return rc
	}
	if _, alreadyEmitted := data.(emittedData); alreadyEmitted {
		return ExitOK
	}
	if jsonOut {
		writeEnvelope(streams.Stdout, true, data, nil)
	} else {
		writeHuman(streams.Stdout, cmd, data)
	}
	return ExitOK
}

func writeEnvelope(w io.Writer, ok bool, data any, err *ErrorDetail) {
	env := Envelope{SchemaVersion: EnvelopeSchemaV1, OK: ok, Data: data, Error: err}
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(env)
}

func usageText() string {
	return `inference-mesh (mesh) — strictly local-only AI inference mesh

Usage: mesh <command> [flags] [--json]

Core commands:
  version                         Print version and local-only guarantee
  up [--listen host:port]         Start local-only router + UI daemon
  join --id ID [--address URL]    Enroll a local node (quarantined by default)
  approve <node> [--tags a,b]     Approve a quarantined node with trust tags
  revoke <node>                   Revoke approval and return node to quarantine
  drain <node> [--reason R]       Gracefully drain a node
  undrain <node>                  Return a draining node to approved service
  status                          Show fleet, policy, and router status
  nodes                           List all registered mesh nodes
  catalog [--runnable] [--capability C]
                                  Compute runnable models for the live fleet
  doctor                          Run environment, runtime, disk and policy checks
  inspect [node]                  Inspect a node or the whole mesh
  models [--capability C]         List currently runnable models (OpenAI-style)
  metrics                         Show local fleet/catalog/runtime metrics
  plan [--moe]                    Preview physics-aware placement (hybrid DP+TP, EP, PP)
  apply [--dry-run] [--moe]       Validate and apply declarative placement/roles
  auto [--apply] [--launch]       Auto-discover local engines and compute optimal config
  pair [--advertise URL]          Generate a 1-command pairing token to add another device
  probe-links [--save]            Measure RTT and throughput (Gbps) to paired peers
  pull <model> [--runtime RT]     Resolve & pull a model within node disk budget guardrails
  load <model> [--execute]        Plan or launch single-node / peer-split model execution
  override <list|set|clear> ...   Inspect, set, or clear manual model/node overrides
  service <install|uninstall|status> [--dry-run]
                                  Generate or inspect native OS service manifests
  bootstrap [--install] [--apply] [--dry-run]
                                  Inspect setup or install recommended local engine
  sidecars <status|plan|enable|disable> [--tts|--stt|--image|--all] [--apply]
                                  Manage optional TTS, STT, and ImageGen sidecars
  mcp                             Start stdio MCP server for coding agents
  help                            Show this help

Global flags:
  --json                          Emit versioned JSON envelope
  --state <path>                  Fleet state file (default $MESH_STATE or ~/.inference-mesh/state.json)
  --policy <path>                 Policy JSON file (default policy.example.json if present)
`
}

// emittedData signals that a command already wrote its output (e.g. `up --json`).
type emittedData struct{}

func writeHuman(w io.Writer, cmd string, data any) {
	if _, ok := data.(emittedData); ok {
		return
	}
	switch d := data.(type) {
	case string:
		fmt.Fprintln(w, d)
		return
	case map[string]any:
		if s, ok := d["text"].(string); ok && len(d) == 1 {
			fmt.Fprintln(w, s)
			return
		}
	}
	b, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		fmt.Fprintf(w, "%v\n", data)
		return
	}
	fmt.Fprintln(w, string(b))
}

// flagSpec describes accepted flags for one subcommand.
type flagSpec struct {
	bools []string
	vals  []string
}

type parsed struct {
	positional []string
	bools      map[string]bool
	vals       map[string]string
}

func parseFlags(args []string, spec flagSpec) (*parsed, *CLIError) {
	p := &parsed{bools: map[string]bool{}, vals: map[string]string{}}
	isBool := map[string]bool{}
	for _, b := range append([]string{"json", "help", "h"}, spec.bools...) {
		isBool[b] = true
	}
	isVal := map[string]bool{}
	for _, v := range spec.vals {
		isVal[v] = true
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			p.positional = append(p.positional, args[i+1:]...)
			break
		}
		if a == "-h" || a == "--help" {
			p.bools["help"] = true
			continue
		}
		if strings.HasPrefix(a, "--") || (strings.HasPrefix(a, "-") && len(a) > 1) {
			name := strings.TrimLeft(a, "-")
			hasEq := false
			val := ""
			if idx := strings.Index(name, "="); idx >= 0 {
				val = name[idx+1:]
				name = name[:idx]
				hasEq = true
			}
			if isBool[name] {
				if hasEq {
					switch strings.ToLower(val) {
					case "true", "1", "yes":
						p.bools[name] = true
					case "false", "0", "no":
						p.bools[name] = false
					default:
						return nil, usageErr("cli", fmt.Sprintf("invalid boolean value %q for --%s", val, name))
					}
				} else {
					p.bools[name] = true
				}
				continue
			}
			if isVal[name] {
				if !hasEq {
					if i+1 >= len(args) {
						return nil, usageErr("cli", fmt.Sprintf("flag --%s requires a value", name))
					}
					i++
					val = args[i]
				}
				p.vals[name] = val
				continue
			}
			return nil, usageErr("cli", fmt.Sprintf("unknown flag --%s", name))
		}
		p.positional = append(p.positional, a)
	}
	if p.bools["help"] {
		return p, nil
	}
	return p, nil
}

func statePath(streams IO, p *parsed) string {
	if v := p.vals["state"]; v != "" {
		return v
	}
	if s := streams.Getenv("MESH_STATE"); s != "" {
		return s
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "mesh-state.json"
	}
	return filepath.Join(home, ".inference-mesh", "state.json")
}

func loadManager(path string) (*node.Manager, bool, error) {
	m := node.NewManager()
	if path == "" {
		return m, false, nil
	}
	info, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return m, false, nil
		}
		return nil, false, err
	}
	if info.IsDir() {
		return nil, false, fmt.Errorf("state path %s is a directory", path)
	}
	if err := m.LoadState(path); err != nil {
		return nil, false, err
	}
	return m, true, nil
}

// mapNodeError converts node package errors into deterministic CLI errors.
func mapNodeError(id string, err error) *CLIError {
	switch {
	case errors.Is(err, node.ErrNotFound):
		return newErr(ExitUsage, "NODE_NOT_FOUND", "node", err.Error(),
			fmt.Sprintf("Enroll the node first with `mesh join --id %s --address http://127.0.0.1:8080`, then `mesh approve %s --tags local,approved`.", id, id))
	case errors.Is(err, node.ErrNotApproved):
		return newErr(ExitPolicy, "TRUST_DENIED", "node", err.Error(),
			fmt.Sprintf("Approve the node first with `mesh approve %s --tags local,approved`; quarantined/draining nodes fail closed.", id))
	case errors.Is(err, node.ErrAlreadyExists):
		return newErr(ExitUsage, "NODE_ALREADY_EXISTS", "node", err.Error(),
			fmt.Sprintf("Node %q is already enrolled; inspect with `mesh nodes --json` or update with `mesh approve`/`mesh drain`.", id))
	case errors.Is(err, node.ErrInvalidArgument):
		return usageErr("node", err.Error())
	default:
		// Local-only validation or trust policy failures surface as exit 3.
		return newErr(ExitPolicy, "POLICY_VIOLATION", "node", err.Error(),
			"Use only local/private-mesh addresses and valid trust tags.")
	}
}

func splitCSV(s string) []string {
	var out []string
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}
