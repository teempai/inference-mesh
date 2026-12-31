# AGENTS.md — AI Agent Guide for `inference-mesh`

This repository is designed to be developed, set up, operated, and maintained with AI agents.

## Core Rules

1. **Strictly Local Only:** Never add cloud API overflow, remote SaaS inference fallbacks, or external telemetry. All inference backends must be local or private-mesh peers.
2. **Automatic Runnable-Model Exposure:** Any change to node probing, runtime supervision, or placement must keep `/v1/models`, `/v1/capabilities`, and `/v1/catalog/runnable` accurate for the live approved fleet.
3. **Agent-First Interfaces:**
   - Every CLI command must support `--json` with the versioned envelope `{"schema_version":1,"ok":...,"data":...,"error":...}` and deterministic exit codes (`0` ok, `1` internal, `2` usage/config, `3` policy/auth/trust, `4` no local capacity, `5` missing dependency).
   - Every error must provide `code`, `message`, `component`, and `remediation`.
   - Keep `/llms.txt`, `/openapi.json`, `/v1/introspect`, `mesh doctor --json`, and `mesh mcp` synchronized with code changes.
4. **Zero-Trust Security:** New nodes start `quarantined` and receive no traffic until explicitly approved with tags. Policy `require_tags` is always fail-closed. Never embed secrets in config files or git history.
5. **Clean-Room Hygiene:** Keep this repository generic and sanitized. Never include private hostnames, IP addresses, personal identifiers, or deployment-specific secrets.

## Build & Verification

```bash
gofmt -w .
go vet ./...
go test -race ./...
```

## Quick Agent Operations Reference

```bash
mesh doctor --json                             # Verify local runtimes, hardware, ports, and config
mesh bootstrap --json                          # Inspect recommended local runtimes and OS firewall commands
mesh bootstrap --install --json                # Install the recommended local inference engine
mesh pair --json                               # Generate a 1-command mTLS pairing token for another device
mesh join --token <token> --json               # Pair this device into an existing cluster
mesh probe-links --save --json                 # Measure live peer RTT/throughput and save link topology
mesh status --json                             # Inspect live nodes, roles, drain states, and queues
mesh catalog --runnable --json                 # List models runnable on the current fleet
mesh pull <model> --dry-run --json             # Check model artifact resolution and disk budget
mesh load <model> --dry-run --json             # Preview single-node or multi-machine shard launch plan
mesh plan --json                               # Preview placement changes without applying
mesh apply --dry-run --json                    # Validate declarative policy/placement diff
mesh override list --json                      # Inspect manual model/node overrides
mesh sidecars status --json                    # Inspect or enable optional TTS/STT/ImageGen sidecars
mesh service install --dry-run --json          # Preview native OS background service config
mesh mcp                                       # Start stdio MCP server for direct agent tool calls
```
