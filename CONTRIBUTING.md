# Contributing to `inference-mesh`

Contributions are welcome—especially focused bug fixes, runtime adapter improvements, OS-specific hardware probing (macOS/Windows/GPU), and tests.

## Core Invariants

Before submitting a pull request, make sure your change preserves these non-negotiable rules:

1. **Strictly Local Only:** Never add cloud API overflow, remote SaaS inference fallbacks, or external telemetry. All inference endpoints must remain local or private-mesh peers and fail closed on public internet addresses or redirects.
2. **Zero-Trust Node Enrollment:** New nodes always join in `quarantined` state until explicitly approved with trust tags. Policy `require_tags` is fail-closed.
3. **Agent-First Ergonomics:** Keep CLI `--json` envelopes (`schema_version: 1`), deterministic exit codes (`0`–`5`), actionable remediation hints, `/llms.txt`, `/openapi.json`, and `mesh mcp` accurate and tested.
4. **Zero Mandatory External Dependencies:** Keep the core Go binary self-contained using the Go standard library unless there is a strong, reviewed reason for a dependency.

## Local Checks

```bash
gofmt -w .
go vet ./...
go test -race -count=1 ./...
GOOS=darwin GOARCH=arm64 go build ./cmd/mesh
GOOS=windows GOARCH=amd64 go build ./cmd/mesh
```

## Pull Request Guidelines

- Keep PRs small and focused on one problem.
- Include unit or integration tests that fail before the fix and pass after.
- Do not include private hostnames, personal network addresses, credentials, or real secrets in code, tests, or fixtures.
