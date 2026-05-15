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
# SDK distribution
# ----------------
# The Apple SDK is hosted as an OCI artifact on GHCR under the lux org:
#   ghcr.io/luxcpp/osxcross-sdk:<tag>
# It is fetched with `oras pull`. There is exactly one canonical recipe
# (see docs/SDK-PROVISIONING.md). No curl-from-URL alternative.
#
# REQUIRED ENV
#   OSXCROSS_SDK_REF   — OCI ref to the SDK artifact, e.g.
#                        ghcr.io/luxcpp/osxcross-sdk:macosx13.3
#   GHCR_TOKEN         — GitHub PAT with read:packages scope, used to
#                        authenticate `oras pull` against ghcr.io.
#   GHCR_USER          — GitHub username matching the PAT.
#
# OPTIONAL ENV
#   OSXCROSS_SDK_VERSION  — default "13.3" (matches Xcode 14.3, darwin22).
#                           Used only to compute the expected tarball
#                           filename inside the pulled artifact.
#   OSXCROSS_TARGET_OS    — default "darwin22"
#   OSXCROSS_PREFIX       — default "$HOME/osxcross"
#   ORAS_VERSION          — default "1.3.2" (latest stable, pinned)
#   RCODESIGN_VERSION     — default "0.27.0"
#
# OUTPUT
#   Writes "$OSXCROSS_PREFIX/osxcrossenv" — bash-source it from later
#   workflow steps to put osxcross binaries on $PATH and export
#   OSXCROSS_ROOT / OSXCROSS_TARGET / OSXCROSS_SDK for cmake toolchains.

set -euo pipefail

if [ -z "${OSXCROSS_SDK_REF:-}" ]; then
  echo "FATAL: OSXCROSS_SDK_REF must be set." >&2
  echo "       Expected an OCI ref like ghcr.io/luxcpp/osxcross-sdk:macosx13.3" >&2
  echo "       See CI-PREMORTEM.md §1a and docs/SDK-PROVISIONING.md." >&2
  exit 2
fi
if [ -z "${GHCR_TOKEN:-}" ]; then
  echo "FATAL: GHCR_TOKEN must be set (PAT with read:packages)." >&2
  echo "       See CI-PREMORTEM.md §1a and docs/SDK-PROVISIONING.md." >&2
  exit 2
fi
if [ -z "${GHCR_USER:-}" ]; then
  echo "FATAL: GHCR_USER must be set (GitHub username for the PAT)." >&2
  echo "       See CI-PREMORTEM.md §1a and docs/SDK-PROVISIONING.md." >&2
  exit 2
fi

OSXCROSS_SDK_VERSION="${OSXCROSS_SDK_VERSION:-13.3}"
OSXCROSS_TARGET_OS="${OSXCROSS_TARGET_OS:-darwin22}"
OSXCROSS_PREFIX="${OSXCROSS_PREFIX:-$HOME/osxcross}"
ORAS_VERSION="${ORAS_VERSION:-1.3.2}"
RCODESIGN_VERSION="${RCODESIGN_VERSION:-0.27.0}"

echo "==> apt deps"
apt-get update -q
apt-get install -qy --no-install-recommends \
  ca-certificates curl xz-utils bzip2 git make cmake ninja-build \
  patch python3 \
  clang llvm libxml2-dev libssl-dev liblzma-dev zlib1g-dev libbz2-dev \
  cpio uuid-dev

echo "==> install oras ${ORAS_VERSION}"
if ! command -v oras >/dev/null 2>&1; then
  ORAS_TARBALL="oras_${ORAS_VERSION}_linux_amd64.tar.gz"
  ORAS_URL="https://github.com/oras-project/oras/releases/download/v${ORAS_VERSION}/${ORAS_TARBALL}"
  curl -fsSL --retry 3 -o "/tmp/${ORAS_TARBALL}" "${ORAS_URL}"
  tar -xzf "/tmp/${ORAS_TARBALL}" -C /usr/local/bin oras
  chmod 0755 /usr/local/bin/oras
fi
oras version

echo "==> clone osxcross"
if [ ! -d "${OSXCROSS_PREFIX}/src/.git" ]; then
  git clone --depth=1 https://github.com/tpoechtrager/osxcross.git \
    "${OSXCROSS_PREFIX}/src"
fi

echo "==> stage Apple SDK from ${OSXCROSS_SDK_REF}"
SDK_FILENAME="MacOSX${OSXCROSS_SDK_VERSION}.sdk.tar.xz"
TARBALLS_DIR="${OSXCROSS_PREFIX}/src/tarballs"
SDK_DEST="${TARBALLS_DIR}/${SDK_FILENAME}"
mkdir -p "${TARBALLS_DIR}"
if [ ! -f "${SDK_DEST}" ]; then
  echo "${GHCR_TOKEN}" | oras login ghcr.io \
    --username "${GHCR_USER}" --password-stdin
  oras pull "${OSXCROSS_SDK_REF}" --output "${TARBALLS_DIR}"
  # The pulled artifact MUST contain MacOSX*.sdk.tar.xz directly. If a
  # different tag/filename was published, fail loudly so we surface the
  # mismatch instead of silently building against the wrong SDK.
  if [ ! -f "${SDK_DEST}" ]; then
    PULLED=$(ls -1 "${TARBALLS_DIR}"/MacOSX*.sdk.tar.xz 2>/dev/null | head -1 || true)
    if [ -z "${PULLED}" ]; then
      echo "FATAL: oras pull ${OSXCROSS_SDK_REF} did not yield MacOSX*.sdk.tar.xz" >&2
      echo "       in ${TARBALLS_DIR}. Contents:" >&2
      ls -la "${TARBALLS_DIR}" >&2
      exit 3
    fi
    echo "FATAL: pulled SDK filename ${PULLED##*/} does not match expected" >&2
    echo "       ${SDK_FILENAME}. Either republish ${OSXCROSS_SDK_REF} with the" >&2
    echo "       expected filename, or set OSXCROSS_SDK_VERSION to match." >&2
    exit 3
  fi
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
