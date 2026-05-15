# Apple SDK Provisioning for darwin cross-builds

The cevm-plugin release workflow's darwin/{amd64,arm64} osxcross jobs require
the Apple MacOSX SDK. Apple's SDK license forbids redistribution publicly, so
the SDK is hosted as a private OCI artifact on GHCR under the lux org and
pulled at build time with `oras`.

There is exactly one canonical way to provision and consume this SDK. No
curl-from-URL alternative, no GCS bucket alternative, no hanzo.space
alternative.

- Storage:  `ghcr.io/luxcpp/osxcross-sdk:<tag>`
- Push:     `oras push` from a Mac with a licensed Xcode install
- Pull:     `oras pull` from the CI runner via `install-osxcross.sh`
- Auth:     GitHub PAT with `read:packages` (pull) / `write:packages` (push)

Until the SDK is provisioned, the darwin osxcross jobs are gated off via
`vars.LUX_BUILD_DARWIN_AMD64_OSXCROSS=false` and
`vars.LUX_BUILD_DARWIN_ARM64_OSXCROSS=false`. The release tarball ships
linux-only.

## One-time provisioning recipe

On a Mac with Xcode 14.3+ installed and `oras` (`brew install oras`):

```sh
# 1. Pack the SDK from a licensed Xcode install.
cd /tmp
curl -L https://github.com/tpoechtrager/osxcross/raw/master/tools/gen_sdk_package.sh \
  -o gen_sdk_package.sh
chmod +x gen_sdk_package.sh
./gen_sdk_package.sh
# Produces MacOSX13.3.sdk.tar.xz (or matching version) in the current dir.

# 2. Push to GHCR as a private OCI artifact.
HANZO_TOKEN=$(env -u GH_TOKEN gh auth token --user hanzo-dev)
echo "$HANZO_TOKEN" | oras login ghcr.io --username hanzo-dev --password-stdin
oras push ghcr.io/luxcpp/osxcross-sdk:macosx13.3 \
  --artifact-type application/vnd.apple.sdk.v1+tar+xz \
  MacOSX13.3.sdk.tar.xz:application/x-xz

# 3. Set repo secrets + variables on luxcpp/cevm.
GH_TOKEN=$HANZO_TOKEN gh secret set GHCR_TOKEN \
  --repo luxcpp/cevm --body "$HANZO_TOKEN"
GH_TOKEN=$HANZO_TOKEN gh variable set GHCR_USER \
  --repo luxcpp/cevm --body "hanzo-dev"
GH_TOKEN=$HANZO_TOKEN gh variable set OSXCROSS_SDK_REF \
  --repo luxcpp/cevm --body "ghcr.io/luxcpp/osxcross-sdk:macosx13.3"
GH_TOKEN=$HANZO_TOKEN gh variable set LUX_BUILD_DARWIN_AMD64_OSXCROSS \
  --repo luxcpp/cevm --body true
GH_TOKEN=$HANZO_TOKEN gh variable set LUX_BUILD_DARWIN_ARM64_OSXCROSS \
  --repo luxcpp/cevm --body true

# 4. Re-trigger the workflow on the latest tag.
GH_TOKEN=$HANZO_TOKEN gh workflow run "cevm plugin release" \
  --repo luxcpp/cevm --ref v0.48.2 -f tag=v0.48.2 -f release=true
```

### Required CI inputs (summary)

| Name                              | Type   | Example                                             |
|-----------------------------------|--------|-----------------------------------------------------|
| `secrets.GHCR_TOKEN`              | secret | GitHub PAT with `read:packages`                     |
| `vars.GHCR_USER`                  | var    | `hanzo-dev`                                         |
| `vars.OSXCROSS_SDK_REF`           | var    | `ghcr.io/luxcpp/osxcross-sdk:macosx13.3`            |
| `vars.OSXCROSS_SDK_VERSION`       | var    | `13.3` (default; matches tarball name in artifact)  |
| `vars.OSXCROSS_TARGET_OS`         | var    | `darwin22` (default; matches Xcode 14.3)            |
| `vars.LUX_BUILD_DARWIN_AMD64_OSXCROSS` | var | `true` to enable                                  |
| `vars.LUX_BUILD_DARWIN_ARM64_OSXCROSS` | var | `true` to enable                                  |

## What the workflow does with it

`.github/scripts/install-osxcross.sh`:

1. Installs `oras` (pinned via `ORAS_VERSION`, default `1.3.2`).
2. `oras login ghcr.io` with `${GHCR_USER}` / `${GHCR_TOKEN}`.
3. `oras pull "${OSXCROSS_SDK_REF}" --output ${OSXCROSS_PREFIX}/src/tarballs`.
4. Verifies `MacOSX${OSXCROSS_SDK_VERSION}.sdk.tar.xz` is now present in
   the tarballs dir; fails loudly otherwise.
5. Runs osxcross's `build.sh` which extracts the SDK and builds the cross
   toolchain (clang/ld) for both `x86_64-apple-darwin22` and
   `arm64-apple-darwin22`.
6. Installs `rcodesign` for ad-hoc Mach-O signing on Linux.
7. Writes `$OSXCROSS_PREFIX/osxcrossenv` for downstream `cmake` steps.

The CMake toolchain files at `cmake/toolchains/darwin-{amd64,arm64}-osxcross.cmake`
then drive a static `cmake --build` against `$OSXCROSS_TARGET-clang++`,
producing a darwin Mach-O `cevm` binary that the workflow tarballs and
attaches to the GitHub Release.

## Bumping the SDK version

When Xcode bumps and you want a newer SDK:

```sh
# Repack from the new Xcode:
./gen_sdk_package.sh   # produces MacOSX14.0.sdk.tar.xz, etc.

# Push under a new tag:
oras push ghcr.io/luxcpp/osxcross-sdk:macosx14.0 \
  --artifact-type application/vnd.apple.sdk.v1+tar+xz \
  MacOSX14.0.sdk.tar.xz:application/x-xz

# Flip the var:
gh variable set OSXCROSS_SDK_REF \
  --repo luxcpp/cevm --body "ghcr.io/luxcpp/osxcross-sdk:macosx14.0"
gh variable set OSXCROSS_SDK_VERSION --repo luxcpp/cevm --body "14.0"
gh variable set OSXCROSS_TARGET_OS   --repo luxcpp/cevm --body "darwin23"
```

The cache key in the workflow includes `vars.OSXCROSS_SDK_VERSION`, so the
osxcross cache invalidates automatically on a version bump.

## License hygiene

The SDK is Apple-licensed. The OCI artifact MUST stay private (the
`luxcpp` org's GHCR packages default to private; verify this is so). Do
not push it to a public GHCR namespace, do not bake it into a public
image. Hosting must be access-controlled to parties bound by the Xcode
license — Lux Industries' Apple Developer account covers our CI usage.
