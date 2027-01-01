# Security Policy

## Threat Model & Local-Only Guarantee

`inference-mesh` is designed for **local LAN and private mesh networks** (loopback, RFC1918 LAN, IPv6 ULA, and private VPN/mesh ranges such as WireGuard or Tailscale).

Key built-in guardrails:

- **Strictly Local Only:** Public internet inference endpoints, external HTTP proxies, HTTP redirects, `0.0.0.0` wildcard binds, and cloud instance metadata IPs (`169.254.169.254`, `fd00:ec2::254`) are rejected fail-closed at both URL validation and dial time.
- **Zero-Trust Node Quarantine:** Newly enrolled nodes start in `quarantined` state and receive zero inference traffic until explicitly approved with trust tags (`mesh approve <node> --tags ...`).
- **mTLS-by-Default Cluster Peering:** `mesh pair` generates a local cluster CA (`0700` dir / `0600` keys) and embeds its SHA-256 fingerprint (`ca_fp`) in short-lived pairing tokens so pairing works offline even before `mesh up` starts. Treat pairing tokens as sensitive secrets (they carry the cluster key; rotate `cluster_key` in `cluster.json` if a token is leaked). Joining peers enroll a CA-signed leaf certificate via PKCS#10 CSR over `/cluster/pair-join` without ever copying `ca.key`. Cluster RPCs (`/cluster/rpc`, `/cluster/link-probe`, `/cluster/shard-worker`, `/cluster/rpc-proxy`) require verified mTLS peer certificates and the cluster key, while `/ui` and `/v1/*` remain reachable over HTTPS without client certificates.
- **Loopback Isolation for Shard Workers:** Managed inference engines and distributed `llama.cpp` `rpc-server` workers bind loopback (`127.0.0.1`) by default; cross-node shard traffic tunnels through the authenticated, peer-allowlisted `/cluster/rpc-proxy` endpoint.
- **Fail-Closed Gates & Browser Protection:**
  - Single-machine loopback (`127.0.0.1`) runs friction-free without client keys; non-loopback / paired gateways require client credentials on `/v1/*` by default using an auto-generated `client_key` in `0600` `cluster.json` (or `MESH_CLIENT_KEYS`), with explicit opt-out via `--allow-unauthenticated-lan` / `safety.require_client_auth_on_lan: false` for trusted home LANs.
  - Set `MESH_ADMIN_KEY` before exposing `/admin/*` beyond loopback. Client keys are never accepted as admin keys.
  - Curated single-file direct-GGUF downloads with pinned revisions verify full-file SHA-256 digests and sizes (including resumed downloads) before atomic install; unpinned, multi-part, and custom models explicitly report `"verification_status": "unverified"`.
  - Managed engine auto-launching, disk-budgeted model downloads, and optional TTS/STT/ImageGen sidecars (`/v1/audio/*`, `/v1/images/generations`) are opt-in and fail closed when disabled.
  - Built-in `/ui` keeps any entered client key in `sessionStorage` only (never `localStorage`) and offers an ephemeral chat mode.
  - Daemon HTTP handlers validate `Host` headers against DNS rebinding and reject cross-origin requests on `/admin/*` and `/cluster/*` routes.
  - Secrets are stored via environment variables or `0600` files—never inside `policy.json`.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for a suspected security vulnerability.

Use GitHub Security Advisories (Private Vulnerability Reporting) on this repository, including:

- Affected commit or version
- Impact and realistic attack scenario
- Minimal safe reproduction steps (with no personal secrets or private addresses)
