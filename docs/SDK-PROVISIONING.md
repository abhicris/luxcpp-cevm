# Apple SDK Provisioning for darwin cross-builds

The cevm-plugin release workflow's darwin/{amd64,arm64} osxcross jobs require
a hosted Apple MacOSX SDK tarball. Apple's SDK license forbids redistribution,
so the SDK lives in a private location that the workflow fetches at build
time via `secrets.OSXCROSS_SDK_URL`.

Until that secret is set, the darwin osxcross jobs are gated off via
`vars.LUX_BUILD_DARWIN_AMD64_OSXCROSS=false` and
`vars.LUX_BUILD_DARWIN_ARM64_OSXCROSS=false`. The release tarball ships
linux-only.

## Provisioning steps

On a Mac with Xcode 14.3+ installed:

```sh
# 1. Pack the SDK from a licensed Xcode install.
git clone https://github.com/tpoechtrager/osxcross.git
cd osxcross
./tools/gen_sdk_package.sh
# Produces MacOSX13.3.sdk.tar.xz in the current dir.

# 2. Upload to a private location reachable by the runner.
#    Pick one — whichever hosts your other private build assets.
#
#    a) Hanzo Space (hanzo.space) — preferred for Lux CI:
#       hanzo space upload --bucket lux-build-assets MacOSX13.3.sdk.tar.xz
#       URL: https://hanzo.space/lux-build-assets/MacOSX13.3.sdk.tar.xz
#
#    b) GHCR via oras:
#       oras push ghcr.io/luxfi/osxcross-sdk:13.3 MacOSX13.3.sdk.tar.xz:application/x-xz
#       URL: oras://ghcr.io/luxfi/osxcross-sdk:13.3
#       (install-osxcross.sh would need an oras path; today it expects http(s).)
#
#    c) GCS bucket (private):
#       gsutil cp MacOSX13.3.sdk.tar.xz gs://lux-build-private/MacOSX13.3.sdk.tar.xz
#       Generate a signed URL with gsutil signurl.

# 3. Set the repo secret + variables on luxcpp/cevm.
gh secret set OSXCROSS_SDK_URL --repo luxcpp/cevm --body "https://hanzo.space/lux-build-assets/MacOSX13.3.sdk.tar.xz"
gh variable set LUX_BUILD_DARWIN_AMD64_OSXCROSS --repo luxcpp/cevm --body true
gh variable set LUX_BUILD_DARWIN_ARM64_OSXCROSS --repo luxcpp/cevm --body true
gh variable set OSXCROSS_SDK_VERSION --repo luxcpp/cevm --body 13.3

# 4. Re-trigger the workflow on the latest tag, or push the next tag.
gh workflow run "cevm plugin release" --repo luxcpp/cevm \
  --ref v0.48.0 -f tag=v0.48.0 -f release=true
```

## What the workflow does with it

`.github/scripts/install-osxcross.sh` fetches `OSXCROSS_SDK_URL`, drops the
tarball into `$OSXCROSS_PREFIX/tarballs/`, runs osxcross's `build.sh`, and
writes a sourceable env file at `$OSXCROSS_PREFIX/osxcrossenv` that puts
the cross toolchain on `$PATH`.

The CMake toolchain files at `cmake/toolchains/darwin-{amd64,arm64}-osxcross.cmake`
then drive a static `cmake --build` against `$OSXCROSS_TARGET-clang++`,
producing a darwin Mach-O `cevm` binary that the workflow tarballs and
attaches to the GitHub Release.

## License hygiene

The SDK is Apple-licensed. Don't push it to GHCR public, don't bake it into
a public image. Hosting must be access-controlled.
