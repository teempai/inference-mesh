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
  EXPECTED="$(grep " ${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}')"
  if [ -n "$EXPECTED" ]; then
    if command -v sha256sum >/dev/null 2>&1; then
      ACTUAL="$(sha256sum "${TMP_DIR}/mesh" | awk '{print $1}')"
    else
      ACTUAL="$(shasum -a 256 "${TMP_DIR}/mesh" | awk '{print $1}')"
    fi
    if [ "$ACTUAL" != "$EXPECTED" ]; then
      echo "SHA-256 verification failed: expected ${EXPECTED}, got ${ACTUAL}" >&2
      exit 1
    fi
  fi
  chmod +x "${TMP_DIR}/mesh"
  mv "${TMP_DIR}/mesh" "${INSTALL_DIR}/mesh"
  echo "Installed ${INSTALL_DIR}/mesh (verified SHA-256)."
elif command -v go >/dev/null 2>&1; then
  echo "Prebuilt release not available yet; falling back to go install..."
  GOBIN="$INSTALL_DIR" go install "github.com/${REPO}/cmd/mesh@latest"
  echo "Installed ${INSTALL_DIR}/mesh via Go."
else
  echo "Could not download release binary and Go is not installed." >&2
  exit 1
fi

echo "Run '${INSTALL_DIR}/mesh up' to start your local AI cluster."
