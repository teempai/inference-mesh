package cli

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type mcpTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

func mcpTools() []mcpTool {
	nodeIDProp := map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"node_id": map[string]any{"type": "string", "description": "Mesh node identifier"}},
		"required":             []string{"node_id"},
		"additionalProperties": false,
	}
	return []mcpTool{
		{
			Name: "mesh_status", Description: "Inspect live mesh nodes, trust states, runnable catalog counts, and local-only policy status.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name: "mesh_doctor", Description: "Run local environment, runtime, disk, port, and policy diagnostics with remediation hints.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name: "mesh_catalog", Description: "Compute the automatic runnable-model catalog for the live approved local fleet.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"runnable_only": map[string]any{"type": "boolean"},
					"capability":    map[string]any{"type": "string"},
				},
			},
		},
		{
			Name: "mesh_plan", Description: "Preview physics-aware local placement plans without applying changes.",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"moe": map[string]any{"type": "boolean"}},
			},
		},
		{
			Name: "mesh_apply_dry_run", Description: "Validate declarative policy and placement changes in dry-run mode (never mutates state).",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name: "mesh_join", Description: "Enroll a local-only node into the mesh in quarantined state (receives zero traffic until approved).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"node_id":  map[string]any{"type": "string"},
					"address":  map[string]any{"type": "string", "description": "Local/private-mesh URL (loopback, RFC1918, ULA, CGNAT, link-local)"},
					"role":     map[string]any{"type": "string"},
					"tags":     map[string]any{"type": "string"},
					"ram_gb":   map[string]any{"type": "number"},
					"vram_gb":  map[string]any{"type": "number"},
					"runtimes": map[string]any{"type": "string"},
				},
				"required": []string{"node_id"},
			},
		},
		{
			Name: "mesh_approve", Description: "Approve a quarantined local node with explicit trust tags.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"node_id": map[string]any{"type": "string"},
					"tags":    map[string]any{"type": "string", "description": "Comma-separated trust tags, e.g. local,approved,low_latency"},
				},
				"required": []string{"node_id"},
			},
		},
		{
			Name: "mesh_revoke", Description: "Revoke a node's approval and return it to quarantined state.",
			InputSchema: nodeIDProp,
		},
		{
			Name: "mesh_drain", Description: "Gracefully drain a node so it receives no new inference traffic.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"node_id": map[string]any{"type": "string"},
					"reason":  map[string]any{"type": "string"},
				},
				"required": []string{"node_id"},
			},
		},
		{
			Name: "mesh_undrain", Description: "Return a draining node to approved service.",
			InputSchema: nodeIDProp,
		},
		{
			Name: "mesh_auto", Description: "Auto-discover local loopback engines and preview or apply the optimal cluster configuration while honoring safety guardrails.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"apply": map[string]any{"type": "boolean", "description": "Persist auto-discovered local engines and optimal layout"},
					"moe":   map[string]any{"type": "boolean", "description": "Include sparse-MoE EP plans"},
				},
			},
		},
		{
			Name: "mesh_override", Description: "List, set, or clear manual model/node placement, runtime, cascade, or specdec overrides.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action":       map[string]any{"type": "string", "description": "list, set, or clear"},
					"model":        map[string]any{"type": "string"},
					"node":         map[string]any{"type": "string"},
					"strategy":     map[string]any{"type": "string"},
					"nodes":        map[string]any{"type": "string"},
					"replicas":     map[string]any{"type": "string", "description": "Semicolon-separated replica groups, e.g. node-large;node-a,node-b"},
					"runtime":      map[string]any{"type": "string"},
					"layer_splits": map[string]any{"type": "string"},
					"all":          map[string]any{"type": "boolean"},
				},
				"required": []string{"action"},
			},
		},
		{
			Name: "mesh_probe_links", Description: "Measure live RTT (ms) and throughput (Gbps) to paired peers and classify links (rdma, 10gbe, 1gbe, wifi, mesh_vpn).",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"save": map[string]any{"type": "boolean"}},
			},
		},
		{
			Name: "mesh_pull", Description: "Resolve an engine-native model artifact and pull (or dry-run) within node disk budget and auto_download guardrails.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"model":   map[string]any{"type": "string"},
					"runtime": map[string]any{"type": "string"},
					"dry_run": map[string]any{"type": "boolean"},
				},
				"required": []string{"model"},
			},
		},
		{
			Name: "mesh_load", Description: "Compute optimal placement and build/execute single-node or peer-coordinated shard launch plans (llama.cpp RPC, exo, vllm-mlx).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"model":   map[string]any{"type": "string"},
					"runtime": map[string]any{"type": "string"},
					"execute": map[string]any{"type": "boolean"},
				},
				"required": []string{"model"},
			},
		},
		{
			Name: "mesh_bootstrap", Description: "Inspect local hardware and engines read-only and produce guided install, firewall, policy, and verification recommendations.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"apply":   map[string]any{"type": "boolean", "description": "Persist the reviewable plan under ~/.inference-mesh/bootstrap-plan.json"},
					"dry_run": map[string]any{"type": "boolean"},
				},
			},
		},
		{
			Name: "mesh_service", Description: "Generate, inspect, or remove native OS service manifests (systemd, launchd, Windows service) for the local-only daemon.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action":  map[string]any{"type": "string", "enum": []string{"install", "uninstall", "status"}},
					"os":      map[string]any{"type": "string", "enum": []string{"linux", "darwin", "windows"}},
					"dry_run": map[string]any{"type": "boolean"},
					"system":  map[string]any{"type": "boolean"},
				},
				"required": []string{"action"},
			},
		},
		{
			Name: "mesh_sidecars", Description: "Inspect, plan, enable, or disable optional local TTS, STT, and ImageGen sidecars with automatic optimal hardware placement.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action":    map[string]any{"type": "string", "enum": []string{"status", "plan", "enable", "disable"}},
					"tts":       map[string]any{"type": "boolean"},
					"stt":       map[string]any{"type": "boolean"},
					"image":     map[string]any{"type": "boolean"},
					"all":       map[string]any{"type": "boolean"},
					"pin_image": map[string]any{"type": "boolean"},
					"no_pin":    map[string]any{"type": "boolean"},
					"apply":     map[string]any{"type": "boolean"},
				},
				"required": []string{"action"},
			},
		},
	}
}

func cmdMCP(ctx context.Context, args []string, streams IO) (int, any, *CLIError) {
	p, cerr := parseFlags(args, commonSpec())
	if cerr != nil {
		return 0, nil, cerr
	}
	if len(p.positional) > 0 {
		return 0, nil, usageErr("mcp", "mcp takes no positional arguments")
	}
	// State/policy path flags apply to every tool invocation.
	baseArgs := []string{}
	if v := p.vals["state"]; v != "" {
		baseArgs = append(baseArgs, "--state", v)
	}
	if v := p.vals["policy"]; v != "" {
		baseArgs = append(baseArgs, "--policy", v)
	}
	if err := serveMCP(ctx, streams.Stdin, streams.Stdout, streams, baseArgs); err != nil {
		return 0, nil, internalErr("mcp", err)
	}
	return ExitOK, emittedData{}, nil
}

func serveMCP(ctx context.Context, in io.Reader, out io.Writer, streams IO, baseArgs []string) error {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	writeResp := func(id json.RawMessage, result any) error {
		if len(id) == 0 {
			id = json.RawMessage("null")
		}
		return enc.Encode(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
	}
	writeErr := func(id json.RawMessage, code int, msg string) error {
		if len(id) == 0 {
			id = json.RawMessage("null")
		}
		return enc.Encode(map[string]any{
			"jsonrpc": "2.0", "id": id,
			"error": map[string]any{"code": code, "message": msg},
		})
	}
	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var req rpcRequest
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			if werr := writeErr(nil, -32700, "parse error: "+err.Error()); werr != nil {
				return werr
			}
			continue
		}
		// Notifications carry no id and expect no response.
		isNotification := len(req.ID) == 0
		switch req.Method {
		case "initialize":
			var params struct {
				ProtocolVersion string `json:"protocolVersion"`
			}
			_ = json.Unmarshal(req.Params, &params)
			proto := params.ProtocolVersion
			if proto == "" {
				proto = "2024-11-05"
			}
			if isNotification {
				continue
			}
			res := map[string]any{
				"protocolVersion": proto,
				"capabilities":    map[string]any{"tools": map[string]any{"listChanged": false}},
				"serverInfo":      map[string]any{"name": "inference-mesh", "version": Version},
				"instructions":    "Strictly local-only inference mesh control plane. Never routes to cloud providers. Quarantined nodes receive zero traffic until explicitly approved with tags.",
			}
			if err := writeResp(req.ID, res); err != nil {
				return err
			}
		case "notifications/initialized", "initialized":
			continue
		case "ping":
			if !isNotification {
				if err := writeResp(req.ID, map[string]any{}); err != nil {
					return err
				}
			}
		case "tools/list":
			if isNotification {
				continue
			}
			if err := writeResp(req.ID, map[string]any{"tools": mcpTools()}); err != nil {
				return err
			}
		case "tools/call":
			if isNotification {
				continue
			}
			var call struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			}
			if err := json.Unmarshal(req.Params, &call); err != nil {
				if werr := writeErr(req.ID, -32602, "invalid params: "+err.Error()); werr != nil {
					return werr
				}
				continue
			}
			data, cerr := invokeMCPTool(ctx, call.Name, call.Arguments, streams, baseArgs)
			if cerr != nil {
				payload, _ := json.Marshal(map[string]any{
					"schema_version": 1, "ok": false, "data": nil, "error": cerr.Detail,
				})
				res := map[string]any{
					"content": []map[string]any{{"type": "text", "text": string(payload)}},
					"isError": true,
				}
				if err := writeResp(req.ID, res); err != nil {
					return err
				}
				continue
			}
			payload, _ := json.Marshal(map[string]any{
				"schema_version": 1, "ok": true, "data": data, "error": nil,
			})
			res := map[string]any{
				"content": []map[string]any{{"type": "text", "text": string(payload)}},
				"isError": false,
			}
			if err := writeResp(req.ID, res); err != nil {
				return err
			}
		default:
			if isNotification {
				continue
			}
			if err := writeErr(req.ID, -32601, "method not found: "+req.Method); err != nil {
				return err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("read MCP stdin: %w", err)
	}
	return nil
}

func strArg(args map[string]any, key string) string {
	if args == nil {
		return ""
	}
	v, ok := args[key]
	if !ok || v == nil {
		return ""
	}
	switch t := v.(type) {
	case string:
		return t
	case float64:
		if t == float64(int64(t)) {
			return fmt.Sprintf("%d", int64(t))
		}
		return fmt.Sprintf("%v", t)
	default:
		return fmt.Sprintf("%v", t)
	}
}

func boolArg(args map[string]any, key string) bool {
	if args == nil {
		return false
	}
	v, ok := args[key]
	if !ok {
		return false
	}
	switch t := v.(type) {
	case bool:
		return t
	case string:
		return t == "true" || t == "1" || t == "yes"
	default:
		return false
	}
}

func invokeMCPTool(ctx context.Context, name string, args map[string]any, streams IO, baseArgs []string) (any, *CLIError) {
	build := func(extra ...string) []string {
		out := append([]string{}, baseArgs...)
		return append(out, extra...)
	}
	var cmd string
	var cmdArgs []string
	switch name {
	case "mesh_status":
		cmd, cmdArgs = "status", build()
	case "mesh_doctor":
		cmd, cmdArgs = "doctor", build()
	case "mesh_catalog":
		cmd = "catalog"
		extra := []string{}
		if v, exists := args["runnable_only"]; exists {
			if b, ok := v.(bool); ok && !b {
				extra = append(extra, "--all")
			} else if boolArg(args, "runnable_only") {
				extra = append(extra, "--runnable")
			}
		} else {
			extra = append(extra, "--runnable")
		}
		if c := strArg(args, "capability"); c != "" {
			extra = append(extra, "--capability", c)
		}
		cmdArgs = build(extra...)
	case "mesh_plan":
		cmd = "plan"
		extra := []string{}
		if boolArg(args, "moe") {
			extra = append(extra, "--moe")
		}
		cmdArgs = build(extra...)
	case "mesh_apply_dry_run":
		cmd, cmdArgs = "apply", build("--dry-run")
	case "mesh_join":
		id := strArg(args, "node_id")
		if id == "" {
			id = strArg(args, "id")
		}
		if id == "" || strings.HasPrefix(id, "-") || strings.ContainsAny(id, " \t\r\n") {
			return nil, usageErr("mcp", "mesh_join requires a valid non-flag node_id")
		}
		extra := []string{"--id", id}
		if v := strArg(args, "address"); v != "" {
			if strings.HasPrefix(v, "-") {
				return nil, usageErr("mcp", "invalid address")
			}
			extra = append(extra, "--address", v)
		}
		if v := strArg(args, "role"); v != "" {
			extra = append(extra, "--role", v)
		}
		if v := strArg(args, "tags"); v != "" {
			extra = append(extra, "--tags", v)
		}
		if v := strArg(args, "ram_gb"); v != "" {
			extra = append(extra, "--ram-gb", v)
		}
		if v := strArg(args, "vram_gb"); v != "" {
			extra = append(extra, "--vram-gb", v)
		}
		if v := strArg(args, "runtimes"); v != "" {
			extra = append(extra, "--runtimes", v)
		}
		cmd, cmdArgs = "join", build(extra...)
	case "mesh_approve":
		id := strArg(args, "node_id")
		if id == "" || strings.HasPrefix(id, "-") || strings.ContainsAny(id, " \t\r\n") {
			return nil, usageErr("mcp", "mesh_approve requires a valid non-flag node_id")
		}
		extra := []string{id}
		if v := strArg(args, "tags"); v != "" {
			extra = append(extra, "--tags", v)
		}
		cmd, cmdArgs = "approve", build(extra...)
	case "mesh_revoke":
		id := strArg(args, "node_id")
		if id == "" || strings.HasPrefix(id, "-") || strings.ContainsAny(id, " \t\r\n") {
			return nil, usageErr("mcp", "mesh_revoke requires a valid non-flag node_id")
		}
		cmd, cmdArgs = "revoke", build(id)
	case "mesh_drain":
		id := strArg(args, "node_id")
		if id == "" || strings.HasPrefix(id, "-") || strings.ContainsAny(id, " \t\r\n") {
			return nil, usageErr("mcp", "mesh_drain requires a valid non-flag node_id")
		}
		extra := []string{id}
		if v := strArg(args, "reason"); v != "" {
			extra = append(extra, "--reason", v)
		}
		cmd, cmdArgs = "drain", build(extra...)
	case "mesh_undrain":
		id := strArg(args, "node_id")
		if id == "" || strings.HasPrefix(id, "-") || strings.ContainsAny(id, " \t\r\n") {
			return nil, usageErr("mcp", "mesh_undrain requires a valid non-flag node_id")
		}
		cmd, cmdArgs = "undrain", build(id)
	case "mesh_auto":
		cmd = "auto"
		extra := []string{}
		if boolArg(args, "apply") {
			extra = append(extra, "--apply")
		}
		if boolArg(args, "moe") {
			extra = append(extra, "--moe")
		}
		cmdArgs = build(extra...)
	case "mesh_override":
		action := strings.ToLower(strings.TrimSpace(strArg(args, "action")))
		if action != "list" && action != "set" && action != "clear" {
			return nil, usageErr("mcp", "mesh_override action must be list, set, or clear")
		}
		rawArgs := append([]string{action}, baseArgs...)
		addVal := func(flag, key string) *CLIError {
			if v := strings.TrimSpace(strArg(args, key)); v != "" {
				if strings.HasPrefix(v, "-") {
					return usageErr("mcp", fmt.Sprintf("invalid %s value", key))
				}
				rawArgs = append(rawArgs, flag, v)
			}
			return nil
		}
		for _, pair := range [][2]string{
			{"--model", "model"}, {"--node", "node"}, {"--strategy", "strategy"},
			{"--nodes", "nodes"}, {"--replicas", "replicas"}, {"--runtime", "runtime"},
			{"--layer-splits", "layer_splits"},
		} {
			if cerr := addVal(pair[0], pair[1]); cerr != nil {
				return nil, cerr
			}
		}
		if boolArg(args, "all") {
			rawArgs = append(rawArgs, "--all")
		}
		j := false
		_, data, derr := dispatch(ctx, "override", rawArgs, streams, &j)
		return data, derr
	case "mesh_probe_links":
		rawArgs := append([]string{}, baseArgs...)
		if boolArg(args, "save") {
			rawArgs = append(rawArgs, "--save")
		}
		j := false
		_, data, derr := dispatch(ctx, "probe-links", rawArgs, streams, &j)
		return data, derr
	case "mesh_pull":
		model := strings.TrimSpace(strArg(args, "model"))
		if model == "" || strings.HasPrefix(model, "-") {
			return nil, usageErr("mcp", "mesh_pull requires a valid model id")
		}
		rawArgs := append([]string{}, baseArgs...)
		if rt := strings.TrimSpace(strArg(args, "runtime")); rt != "" && !strings.HasPrefix(rt, "-") {
			rawArgs = append(rawArgs, "--runtime", rt)
		}
		if v, exists := args["dry_run"]; !exists || boolArg(args, "dry_run") || v == nil {
			rawArgs = append(rawArgs, "--dry-run")
		}
		rawArgs = append(rawArgs, model)
		j := false
		_, data, derr := dispatch(ctx, "pull", rawArgs, streams, &j)
		return data, derr
	case "mesh_load":
		model := strings.TrimSpace(strArg(args, "model"))
		if model == "" || strings.HasPrefix(model, "-") {
			return nil, usageErr("mcp", "mesh_load requires a valid model id")
		}
		rawArgs := append([]string{}, baseArgs...)
		if rt := strings.TrimSpace(strArg(args, "runtime")); rt != "" && !strings.HasPrefix(rt, "-") {
			rawArgs = append(rawArgs, "--runtime", rt)
		}
		if boolArg(args, "execute") {
			rawArgs = append(rawArgs, "--execute")
		} else {
			rawArgs = append(rawArgs, "--dry-run")
		}
		rawArgs = append(rawArgs, model)
		j := false
		_, data, derr := dispatch(ctx, "load", rawArgs, streams, &j)
		return data, derr
	case "mesh_bootstrap":
		rawArgs := append([]string{}, baseArgs...)
		if boolArg(args, "apply") {
			rawArgs = append(rawArgs, "--apply")
		}
		if boolArg(args, "dry_run") {
			rawArgs = append(rawArgs, "--dry-run")
		}
		j := false
		_, data, derr := dispatch(ctx, "bootstrap", rawArgs, streams, &j)
		return data, derr
	case "mesh_service":
		action := strings.ToLower(strings.TrimSpace(strArg(args, "action")))
		if action != "install" && action != "uninstall" && action != "status" {
			return nil, usageErr("mcp", "mesh_service action must be install, uninstall, or status")
		}
		rawArgs := append([]string{}, baseArgs...)
		rawArgs = append(rawArgs, action)
		if v := strings.TrimSpace(strArg(args, "os")); v != "" && !strings.HasPrefix(v, "-") {
			rawArgs = append(rawArgs, "--os", v)
		}
		if boolArg(args, "dry_run") {
			rawArgs = append(rawArgs, "--dry-run")
		}
		if boolArg(args, "system") {
			rawArgs = append(rawArgs, "--system")
		}
		j := false
		_, data, derr := dispatch(ctx, "service", rawArgs, streams, &j)
		return data, derr
	case "mesh_sidecars":
		action := strings.ToLower(strings.TrimSpace(strArg(args, "action")))
		if action != "status" && action != "plan" && action != "enable" && action != "disable" {
			return nil, usageErr("mcp", "mesh_sidecars action must be status, plan, enable, or disable")
		}
		rawArgs := append([]string{}, baseArgs...)
		rawArgs = append(rawArgs, action)
		for _, flag := range []string{"tts", "stt", "image", "all", "apply"} {
			if boolArg(args, flag) {
				rawArgs = append(rawArgs, "--"+flag)
			}
		}
		if boolArg(args, "pin_image") {
			rawArgs = append(rawArgs, "--pin-image")
		}
		if boolArg(args, "no_pin") {
			rawArgs = append(rawArgs, "--no-pin")
		}
		j := false
		_, data, derr := dispatch(ctx, "sidecars", rawArgs, streams, &j)
		return data, derr
	default:
		return nil, usageErr("mcp", "unknown tool "+name)
	}
	p, cerr := parseFlags(cmdArgs, commonSpecFor(cmd))
	if cerr != nil {
		return nil, cerr
	}
	// Reuse dispatch with a boolean json flag; capture data without writing.
	j := false
	_, data, derr := dispatch(ctx, cmd, rebuildArgs(cmd, p), streams, &j)
	return data, derr
}

// commonSpecFor returns the flag spec matching the internal tool call.
func commonSpecFor(cmd string) flagSpec {
	switch cmd {
	case "catalog":
		s := commonSpec("capability")
		s.bools = append(s.bools, "runnable", "all", "capabilities")
		return s
	case "doctor":
		return commonSpec("listen")
	case "plan":
		s := commonSpec()
		s.bools = append(s.bools, "moe")
		return s
	case "apply":
		s := commonSpec()
		s.bools = append(s.bools, "dry-run", "moe")
		return s
	case "auto":
		s := commonSpec()
		s.bools = append(s.bools, "apply", "launch", "moe")
		return s
	case "join":
		s := commonSpec("id", "address", "name", "role", "tags", "ram-gb", "vram-gb", "bw-gbs", "disk-gb", "runtimes", "max-disk-gb")
		s.bools = append(s.bools, "unified", "auto-download")
		return s
	case "approve", "revoke", "drain", "undrain":
		return commonSpec("tags", "reason")
	case "status", "nodes":
		return commonSpec()
	}
	return commonSpec("tags", "reason", "id", "address", "name", "role", "ram-gb", "vram-gb", "bw-gbs", "disk-gb", "runtimes", "max-disk-gb", "capability", "listen")
}

// rebuildArgs converts parsed flags back to argv for dispatch.
func rebuildArgs(cmd string, p *parsed) []string {
	if p == nil {
		return nil
	}
	out := append([]string{}, p.positional...)
	for _, b := range []string{"runnable", "all", "capabilities", "moe", "dry-run", "unified", "auto-download", "apply", "launch"} {
		if p.bools[b] {
			out = append(out, "--"+b)
		}
	}
	for k, v := range p.vals {
		if v != "" {
			out = append(out, "--"+k, v)
		}
	}
	return out
}
