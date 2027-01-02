<div align="center">

![inference-mesh — Turn the computers you already own into a dynamic local AI cluster](docs/assets/banner.png)

# inference-mesh

**Inference Mesh turns your existing computers into a dynamic, self-healing local AI inference cluster.**

[![CI](https://github.com/teempai/inference-mesh/actions/workflows/ci.yml/badge.svg)](https://github.com/teempai/inference-mesh/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/teempai/inference-mesh)](https://github.com/teempai/inference-mesh/releases)
[![Go](https://img.shields.io/badge/Go-1.26+-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Dependencies](https://img.shields.io/badge/external%20dependencies-0-2ea44f)](go.mod)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

## Overview

Most people and small teams already have capable hardware sitting around—a desktop with a GPU, an Apple Silicon Mac, a home server, a laptop. `inference-mesh` links those machines into one shared, self-healing inference cluster behind a single OpenAI-compatible API.

Devices can join, sleep, reboot, or leave at any time. The cluster continuously adapts to whatever hardware is online and routes every request to the best machine for the job.

```mermaid
flowchart LR
  subgraph Clients["Your Apps & Agents"]
    OW["Open WebUI\n(Desktop & Mobile)"]
    IDE["Coding Agents\n(Cursor, Claude Code, MCP)"]
    UI["Built-in /ui\nDashboard & Chat"]
  end

  GW["Self-Healing Gateway\nmesh.local:4000/v1\n(mTLS · Auto Failover · Prefix-Sticky Routing)"]

  subgraph Fleet["Your Mixed Hardware (LAN / Tailscale)"]
    M["Apple Silicon Mac\noMLX · vllm-mlx · exo"]
    W["Windows / Linux GPU\nllama.cpp · Ollama"]
    S["Linux Server\nvLLM · SGLang · Sidecars"]
  end

  OW --> GW
  IDE --> GW
  UI --> GW
  GW <--> M
  GW <--> W
  GW <--> S
```

## What It Does

- **Pools your existing hardware:** Unites Macs, Linux machines, and Windows PCs—running engines like `llama.cpp`, `Ollama`, `oMLX`, `vllm-mlx`, `vLLM`, `SGLang`, or `exo`—into one shared AI cluster instead of isolated islands.
- **Adapts as devices come and go:** Every machine runs a local gateway and shares cluster state with its peers. If one machine goes offline or reboots, another automatically takes over the shared endpoint (`mesh.local`) so your apps and chat keep working.
- **Automatically exposes models your setup can run:** Continuously checks the memory, speed, and disk space across your online devices and publishes the models your cluster can actually serve right now.
- **Keeps live chat fast and responsive:** Prioritizes interactive conversations ahead of background workloads, routes follow-up turns back to machines with warm prompt caches, and respects each machine's owner when they need their device back.
- **Easy for both humans and AI assistants to run:** Designed on the assumption that you may ask an AI assistant to set up, expand, and maintain your cluster—complete with self-describing endpoints (`/llms.txt`, `/openapi.json`), structured `--json` CLI output, clear fix hints, and a built-in MCP server.
- **Private by design on your own network:** Runs entirely on your hardware and local/private network so your prompts and models stay under your roof.

## How It Compares

`inference-mesh` doesn't replace your inference engines—it **unites them** across mixed operating systems and hardware behind one self-healing control plane.

| Tool | Best For | Multi-Machine & Engines | Dynamic Devices & Failover | Footprint |
|---|---|---|---|---|
| **`inference-mesh`** | Uniting mixed everyday hardware behind one self-healing API | Auto-discovers & orchestrates `oMLX`, `exo`, `llama.cpp`, `Ollama`, `vLLM`, `SGLang` across Mac/Win/Linux | Peer-to-peer leader failover (`mesh.local`), battery/owner-busy aware, pre-token retry | Single Go binary, **0 external deps**, mTLS by default |
| **`GPUStack`** | Dedicated on-prem GPU server clusters (LLMaaS) | Multi-node GPU orchestration (`vLLM`, `SGLang`, `llama-box`) | Centralized server + worker architecture (best for always-on racks) | Python / Docker server + DB & monitoring stack |
| **`exo`** | Splitting oversized models across consumer devices | P2P tensor/pipeline sharding (especially Apple Silicon TB5 RDMA) | Dynamic peer discovery for its own sharded runtime | Python cluster runtime |
| **`llama-swap`** | Hot-swapping multiple models on one GPU | Single-machine YAML proxy for `llama.cpp` / local servers | Single host (VRAM TTL swapping, no multi-node failover) | Single Go binary |
| **`LiteLLM`** | Unified proxy across cloud APIs & static local endpoints | API gateway / budget / rate-limit layer (no local discovery) | Static configured fallbacks & health checks | Python + optional DB / Redis |
| **`Ollama`** | Simple single-machine local model runner | Single-host daemon (own GGUF runtime) | Single host | Local daemon |

## How It Works

1. **Run `mesh up` on your machine.** It automatically detects your hardware (CPU, RAM, GPU VRAM, unified memory, disk, and power state), discovers any running local inference engines (`Ollama`, `llama-server`, `oMLX`, `vllm-mlx`, `mlx-lm`, `vLLM`, `SGLang`, `exo`), and immediately exposes their live models—no manual engine wiring required.
2. **Add another computer in one command.** Run `mesh pair` on an existing machine and paste the single `mesh join --token ...` command on the new device. Pairing credentials are saved locally (`0600`) and peers connect automatically.
3. **Point any OpenAI-compatible app—or open `/ui` in your browser—at the mesh.** Responses stream live token-by-token, the cluster picks the right model and machine for each request, traffic shifts seamlessly as devices sleep or reboot, and you can override any automatic choice whenever you like.

## Quickstart

### One-Line Install (macOS, Linux, Windows)

```bash
# macOS / Linux — latest release (verified SHA-256)
curl -fsSL https://raw.githubusercontent.com/teempai/inference-mesh/v0.5.2/scripts/install.sh | MESH_VERSION=v0.5.2 sh
```

```powershell
# Windows (PowerShell) — pinned release (verified SHA-256)
$env:MESH_VERSION="v0.5.2"; irm https://raw.githubusercontent.com/teempai/inference-mesh/v0.5.2/scripts/install.ps1 | iex
```

*(Release binaries also publish GitHub build-provenance attestations—verify offline with `gh attestation verify ./mesh -R teempai/inference-mesh` or `sha256sum -c SHA256SUMS.txt`. Pass `MESH_ALLOW_GO_FALLBACK=1` to explicitly build via `go install` when no prebuilt binary exists.)*

Or build directly from source (**Go 1.26+**, zero external dependencies):

```bash
git clone https://github.com/teempai/inference-mesh.git
cd inference-mesh
go build -o ./mesh ./cmd/mesh
```

Then start immediately:

```bash
# Automatically discovers your hardware and any running local engines
./mesh up

# (Or try it with no local engine installed yet using the built-in mock runtime)
./mesh up --mock
```

Open the URL printed by `mesh up` in your browser to view your live cluster dashboard and built-in chat:
- **Single-machine local setup (before pairing):** `http://127.0.0.1:4000/ui` (API at `http://127.0.0.1:4000/v1`)
- **Paired multi-machine cluster:** `https://<your-lan-or-tailscale-ip>:4000/ui` (or `https://mesh.local:4000/ui` on the same LAN — your browser will prompt once for the self-signed cluster CA unless you trust `ca.crt`, or use Open WebUI over Tailscale below for automatic HTTPS).

### Add Another Machine in One Command

On your first machine:

```bash
./mesh pair
# Prints a ready-to-paste command:
# mesh join --token meshpair1_...
```

On the second machine (Mac, Linux, or Windows):

```bash
./mesh join --token meshpair1_...
./mesh up
```

`mesh up` automatically binds to the private LAN/Tailscale address saved during pairing (so you don't have to pass `--listen` or risk binding `0.0.0.0` on public Wi-Fi). For non-loopback binds, `mesh pair` auto-generates a client API key in `0600` `cluster.json` (replicated to joined peers) and requires it on `/v1/*` by default—pass `--allow-unauthenticated-lan` (or set `safety.require_client_auth_on_lan: false`) only on trusted home LANs where you want open access. If a host firewall blocks inbound port `4000`, `mesh pair` and `mesh join --token` print the exact source-scoped firewall command for your OS.

### Recommended Frontend: Open WebUI via Tailscale (Desktop & Mobile)

`inference-mesh` includes a zero-dependency built-in `/ui` for fleet monitoring and quick fallback chat (with `sessionStorage`-only API key auth and an optional ephemeral chat mode), but for everyday use across desktop and mobile we recommend pairing it with **[Open WebUI](https://github.com/open-webui/open-webui)** over **[Tailscale](https://tailscale.com)** so your whole cluster is privately reachable from anywhere without opening public ports:

1. **Connect Open WebUI (Desktop / Home Server) to `inference-mesh`:**
   - Open **Admin Panel → Settings → Connections → OpenAI API**.
   - Add your mesh gateway URL: `http://127.0.0.1:4000/v1` (single-host loopback) or `https://<tailscale-ip>:4000/v1` / `https://mesh.local:4000/v1` (paired HTTPS cluster; trust `tls/ca.crt` from your mesh state directory on clients).
   - Set your API key to the auto-generated `client_key` from `mesh pair` / `cluster.json` (or `MESH_CLIENT_KEYS`) and click **Verify**. All runnable models (plus `auto`, `fast`, `reasoning`, `code`) appear automatically.
   - *(Optional)* If you enable sidecars below, point **Settings → Audio** (TTS/STT) and **Settings → Images** to the **same** `/v1` OpenAI base URL.
2. **Use from Mobile (iOS & Android) via Tailscale:**
   - Install **Tailscale** on your phone and sign into the same tailnet.
   - Open `http://<open-webui-tailscale-ip>:3000` (or `https://<your-host>.ts.net` if using `tailscale serve`) in Safari or Chrome and tap **Share → Add to Home Screen** for a native-feeling app experience with chat history, voice (TTS/STT), and image generation.
   - *(Optional)* You can also point any mobile OpenAI-compatible chat app directly at your mesh gateway (`https://<tailscale-ip>:4000/v1`) for direct access even if your Open WebUI host is rebooting.

### Optional Sidecars: Voice (TTS / STT) & Image Generation

Small sidecar models (text-to-speech, speech-to-text, and image generation) are **off by default** so your cluster stays lean if you only want LLMs. Turn them on whenever you want and `inference-mesh` automatically picks the best models and machines for your hardware (e.g., placing Flux/SDXL on your fastest discrete GPU or unified-memory node and keeping lightweight Kokoro TTS / Whisper STT off your primary LLM island). Lightweight voice sidecars (TTS/STT) stay pinned for instant response, while ImageGen stays warm whenever VRAM is free and yields automatically to chat LLMs under memory pressure (pass `--pin-image` if you want ImageGen locked hot permanently):

```bash
# Preview the automatic optimal sidecar layout for your online hardware
./mesh sidecars plan --all

# Enable all (or pick individual modalities: --tts, --stt, --image; add --pin-image to keep ImageGen pinned)
./mesh sidecars enable --all --apply
```

Once enabled, `inference-mesh` serves OpenAI-compatible `/v1/audio/speech`, `/v1/audio/transcriptions`, and `/v1/images/generations` on the same gateway URL—and you can still override any sidecar's node or runtime manually via `mesh override`.

### Safety, Privacy & Manual Overrides

`inference-mesh` automatically picks the best layout for your online hardware—including combining single-node replicas with multi-node tensor-parallel islands (`hybrid_dp_tp`), sparse-MoE expert parallelism (`ep`), asymmetric pipeline parallelism (`pp`) for huge dense models over wired links, local tiered cascades, and cross-node speculative decoding—while keeping you firmly in control:

- **Safety & privacy guardrails (`policy.safety` / `policy.automation`):** Remote peers always require explicit approval before receiving traffic, managed engine auto-launching is opt-in (`auto_launch_engines`), managed processes bind to loopback with scrubbed environments, battery laptops are excluded from sharding by default, and browser CORS/Host checks block untrusted external websites.
- **Override anything manually (`mesh override`):** Pin a model's strategy, exact replica groups, runtime, pipeline layer splits, or toggle cascade/speculative decoding at any time:

```bash
# Example: pin a 400GB model to 1 single-node replica + 1 TP=2 island replica
./mesh override set --model my-400b-model --replicas "node-large;node-a,node-b" --runtime exo --policy ./policy.example.json

# Inspect or clear overrides to return to automatic planning
./mesh override list --policy ./policy.example.json --json
./mesh override clear --model my-400b-model --policy ./policy.example.json
```

### Advanced: Manual Engine Registration or Environment Config

If you prefer not to rely on automatic discovery, you can always register any local OpenAI-compatible server or configure cluster peers explicitly:

```bash
./mesh join --id gpu-box --address http://127.0.0.1:8081 --runtimes llama-server --json
./mesh approve gpu-box --tags local,approved,low_latency --json
./mesh up --no-auto --listen 127.0.0.1:4000 --policy ./policy.example.json
```

## CLI & Configuration

All CLI commands support `--json` and `--help`.

- `mesh up [--listen host:port] [--policy path] [--state path] [--auto] [--no-auto] [--allow-unauthenticated-lan] [--mock]` — Start the local gateway, automatic engine discovery, peer sync, `:5353` mDNS responder, and `/ui` (`--auto` enables plug-and-play cold-start load/pull & shard reconciliation)
- `mesh pair [--advertise URL] [--ttl 10m] [--insecure-plaintext]` — Generate a 1-command mTLS-by-default pairing token to add another machine
- `mesh join --token <token> [--no-auto]` — Pair this machine to an existing cluster in one command (auto-enrolling a CA-signed mTLS cert via CSR)
- `mesh sidecars <status|plan|enable|disable> [--tts|--stt|--image|--all] [--pin-image] [--no-pin] [--apply]` — Enable and auto-configure optional local TTS, STT, and ImageGen sidecars
- `mesh service <install|uninstall|status> [--dry-run]` — Generate or inspect native OS background services (`systemd`, `launchd`, Windows Service)
- `mesh bootstrap [--install] [--engine llama.cpp|ollama|omlx|mlx-lm] [--apply] [--dry-run]` — Inspect local hardware/engines, print OS firewall commands, or install the recommended local inference engine (`--install`)
- `mesh probe-links [--save]` — Measure live RTT (ms) and throughput (Gbps) between paired peers (`rdma`, `10gbe`, `1gbe`, `wifi`, `mesh_vpn`)
- `mesh pull <model> [--runtime RT] [--dry-run]` — Resolve engine-native model artifacts (`Ollama`, GGUF, MLX, HF) and pull within node disk budget guardrails
- `mesh load <model> [--runtime RT] [--dry-run|--execute]` — Plan or launch single-node or peer-coordinated multi-machine splits (`llama.cpp` RPC, `exo`, `vllm-mlx`)
- `mesh auto [--apply] [--launch] [--moe]` — Preview or apply local auto-discovery and optimal placement plans
- `mesh override <list|set|clear> ...` — Inspect, set, or clear manual model/node placement, runtime, or routing overrides
- `mesh join --id ID [--address URL] ...` — Manually register an external local server
- `mesh approve <id> [--tags local,approved]` / `mesh revoke <id>` — Approve or revoke a device
- `mesh drain <id> [--reason TEXT]` / `mesh undrain <id>` — Gracefully take a device offline for maintenance
- `mesh status` / `mesh nodes` / `mesh models` / `mesh catalog [--runnable|--all] [--capability CAP]` — View cluster health and runnable models
- `mesh plan [--moe]` / `mesh apply [--dry-run]` — Preview or save model placement plans
- `mesh doctor [--listen host:port]` / `mesh inspect` / `mesh metrics` — Run diagnostics and inspect live metrics
- `mesh mcp` — Launch the built-in stdio MCP server for AI assistants

| Environment Variable | Purpose |
|---|---|
| `MESH_ADMIN_KEY` | Secret key for `/admin/*` management routes and metrics |
| `MESH_CLIENT_KEYS` | Optional comma-separated API keys for `/v1/*` clients |
| `MESH_CLUSTER_KEY` | Shared secret authenticating peer-to-peer cluster sync |
| `MESH_CLUSTER_PEERS` | Comma-separated peer list (`id=http://10.x.x.x:4000,...`) |
| `MESH_NODE_ID` | Name of this node in the cluster |
| `MESH_ADVERTISE_ENDPOINT` | Address advertised when this node serves the shared endpoint |
| `MESH_MESH_NAME` | Shared mDNS name (default `mesh.local`) |
| `MESH_STATE` / `MESH_POLICY` | Paths to persisted cluster state and policy JSON |

## Project Status (`v0.5.2`)

`inference-mesh` is a complete, zero-external-dependency, self-healing local distributed inference stack tested live across macOS, Linux, and Windows:

- **Live & verified:** Zero-setup local engine & hardware auto-discovery (Apple Silicon, NVIDIA, AMD APU), mTLS-by-default 1-command pairing (`mesh pair` → `mesh join --token` with leaf-only PKCS#10 CSR enrollment), unified host enrollment, adaptive WAN link probing (`mesh probe-links`), real model weight downloading (`mesh pull` & cold-start auto-load with GGUF magic validation & disk-budget caps), LRU/P0-protected VRAM eviction, leader-driven cluster shard reconciliation & crash-loop watchdog, authenticated `/cluster/rpc-proxy` loopback tunneling for `llama.cpp` `rpc-server`, active engine health probing & transparent pre-first-token SSE retry, optional auto-configured TTS/STT/ImageGen sidecars (`/v1/audio/*`, `/v1/images/generations`), native OS service & bootstrap generators (`mesh service`, `mesh bootstrap`), stdlib `:5353` mDNS responder, embedded `/ui` dashboard & chat, and 18 MCP tools.

## Learn More

- [AGENTS.md](AGENTS.md) — Operating guide for AI assistants
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to contribute
- [SECURITY.md](SECURITY.md) — Security model and reporting

## License

MIT — see [LICENSE](LICENSE).
