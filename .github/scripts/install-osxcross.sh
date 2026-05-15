#!/usr/bin/env bash
# install-osxcross.sh — provision osxcross + Apple SDK + rcodesign on a
# Linux build runner (or inside a debian:bookworm container).
#
# Approach (Phase 2): inline-install per job. Slow on cold cache, but
# self-contained and requires no separate image-build infra.
#
# Phase 3 (production): bake this into ghcr.io/luxfi/osxcross-runner so
# jobs pull a pre-warmed image. See CI-PREMORTEM.md §1 Phase 3.
#
# REQUIRED ENV
#   OSXCROSS_SDK_URL   — URL to a tarball of MacOSX<ver>.sdk (e.g. .tar.xz)
#                        the SDK MUST be obtained from a licensed Apple
#                        developer's Xcode install. Hosting it requires
#                        respecting Apple's SDK license.
#
# OPTIONAL ENV
#   OSXCROSS_SDK_VERSION  — default "13.3" (matches Xcode 14.3, darwin22)
#   OSXCROSS_TARGET_OS    — default "darwin22"
#   OSXCROSS_PREFIX       — default "$HOME/osxcross"
#   RCODESIGN_VERSION     — default "0.27.0"
#
# OUTPUT
#   Writes "$OSXCROSS_PREFIX/osxcrossenv" — bash-source it from later
#   workflow steps to put osxcross binaries on $PATH and export
#   OSXCROSS_ROOT / OSXCROSS_TARGET / OSXCROSS_SDK for cmake toolchains.

set -euo pipefail

if [ -z "${OSXCROSS_SDK_URL:-}" ]; then
  echo "FATAL: OSXCROSS_SDK_URL must be set." >&2
  echo "       See CI-PREMORTEM.md §1 Phase 2 for SDK provisioning." >&2
  exit 2
fi

OSXCROSS_SDK_VERSION="${OSXCROSS_SDK_VERSION:-13.3}"
OSXCROSS_TARGET_OS="${OSXCROSS_TARGET_OS:-darwin22}"
OSXCROSS_PREFIX="${OSXCROSS_PREFIX:-$HOME/osxcross}"
RCODESIGN_VERSION="${RCODESIGN_VERSION:-0.27.0}"

echo "==> apt deps"
apt-get update -q
apt-get install -qy --no-install-recommends \
  ca-certificates curl xz-utils bzip2 git make cmake ninja-build \
  patch python3 \
  clang llvm libxml2-dev libssl-dev liblzma-dev zlib1g-dev libbz2-dev \
  cpio uuid-dev

echo "==> clone osxcross"
if [ ! -d "${OSXCROSS_PREFIX}/src/.git" ]; then
  git clone --depth=1 https://github.com/tpoechtrager/osxcross.git \
    "${OSXCROSS_PREFIX}/src"
fi

echo "==> stage Apple SDK from ${OSXCROSS_SDK_URL}"
SDK_FILENAME="MacOSX${OSXCROSS_SDK_VERSION}.sdk.tar.xz"
SDK_DEST="${OSXCROSS_PREFIX}/src/tarballs/${SDK_FILENAME}"
mkdir -p "${OSXCROSS_PREFIX}/src/tarballs"
if [ ! -f "${SDK_DEST}" ]; then
  curl -fsSL --retry 3 -o "${SDK_DEST}" "${OSXCROSS_SDK_URL}"
fi
ls -la "${SDK_DEST}"

echo "==> build osxcross"
cd "${OSXCROSS_PREFIX}/src"
# UNATTENDED=1 skips the EULA prompt
# TARGET_DIR puts the toolchain at $OSXCROSS_PREFIX/target
UNATTENDED=1 \
TARGET_DIR="${OSXCROSS_PREFIX}/target" \
./build.sh

# Sanity: clang for both architectures must exist
"${OSXCROSS_PREFIX}/target/bin/x86_64-apple-${OSXCROSS_TARGET_OS}-clang" --version
"${OSXCROSS_PREFIX}/target/bin/arm64-apple-${OSXCROSS_TARGET_OS}-clang"  --version

echo "==> install rcodesign ${RCODESIGN_VERSION}"
RCODESIGN_TARBALL="apple-codesign-${RCODESIGN_VERSION}-x86_64-unknown-linux-musl.tar.gz"
RCODESIGN_URL="https://github.com/indygreg/apple-platform-rs/releases/download/apple-codesign%2F${RCODESIGN_VERSION}/${RCODESIGN_TARBALL}"
curl -fsSL --retry 3 -o "/tmp/${RCODESIGN_TARBALL}" "${RCODESIGN_URL}"
tar -xzf "/tmp/${RCODESIGN_TARBALL}" -C /tmp
install -m 0755 \
  "/tmp/apple-codesign-${RCODESIGN_VERSION}-x86_64-unknown-linux-musl/rcodesign" \
  "${OSXCROSS_PREFIX}/target/bin/rcodesign"
"${OSXCROSS_PREFIX}/target/bin/rcodesign" --version

echo "==> emit osxcrossenv"
SDK_DIR=$(ls -d "${OSXCROSS_PREFIX}/target/SDK/MacOSX"*.sdk | sort | tail -1)
cat > "${OSXCROSS_PREFIX}/osxcrossenv" <<EOF
# Source me to use osxcross.
export OSXCROSS_ROOT="${OSXCROSS_PREFIX}"
export OSXCROSS_SDK="${SDK_DIR}"
export PATH="${OSXCROSS_PREFIX}/target/bin:\${PATH}"
EOF
cat "${OSXCROSS_PREFIX}/osxcrossenv"

echo "==> done"
