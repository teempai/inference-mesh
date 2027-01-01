#!/usr/bin/env sh
set -eu

REPO="teempai/inference-mesh"
INSTALL_DIR="${MESH_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${MESH_VERSION:-latest}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ARCH="amd64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

case "$OS" in
  linux|darwin) ;;
  *) echo "Unsupported OS: $OS (use scripts/install.ps1 on Windows)" >&2; exit 1 ;;
esac

ASSET="mesh-${OS}-${ARCH}"
mkdir -p "$INSTALL_DIR"

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Installing inference-mesh (${ASSET}) into ${INSTALL_DIR}..."
if curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/mesh" && curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"; then
  MATCH_COUNT="$(grep -cE "^[0-9a-fA-F]{64}[[:space:]]+${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" || true)"
  if [ "$MATCH_COUNT" != "1" ]; then
    echo "SHA-256 verification failed: expected exactly 1 checksum entry for ${ASSET} in SHA256SUMS.txt, found ${MATCH_COUNT}" >&2
    exit 1
  fi
  EXPECTED="$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print tolower($1)}')"
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "${TMP_DIR}/mesh" | awk '{print tolower($1)}')"
  else
    ACTUAL="$(shasum -a 256 "${TMP_DIR}/mesh" | awk '{print tolower($1)}')"
  fi
  if [ -z "$ACTUAL" ] || [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "SHA-256 verification failed: expected ${EXPECTED}, got ${ACTUAL}" >&2
    exit 1
  fi
  chmod +x "${TMP_DIR}/mesh"
  mv "${TMP_DIR}/mesh" "${INSTALL_DIR}/mesh"
  echo "Installed ${INSTALL_DIR}/mesh (verified SHA-256)."
elif [ "${MESH_ALLOW_GO_FALLBACK:-0}" = "1" ] && command -v go >/dev/null 2>&1; then
  echo "Prebuilt release not available; building via go install (${VERSION})..."
  GOBIN="$INSTALL_DIR" go install "github.com/${REPO}/cmd/mesh@${VERSION}"
  echo "Installed ${INSTALL_DIR}/mesh via Go (${VERSION})."
else
  echo "Could not download verified release binary for ${VERSION} (${ASSET})." >&2
  echo "To explicitly build from source with Go, re-run with MESH_ALLOW_GO_FALLBACK=1." >&2
  exit 1
fi

echo "Run '${INSTALL_DIR}/mesh up' to start your local AI cluster."
