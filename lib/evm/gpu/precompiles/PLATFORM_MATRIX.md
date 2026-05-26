# Precompile platform matrix

3-platform target: **M4 Max (Metal)**, **DGX Spark (CUDA)**, **EVO-v2 AMD Ryzen (WGSL via Vulkan/wgpu-native)**.

## Wrapper architecture — one and only one way

Each GPU-aware precompile has **one** `<name>_gpu.cpp` wrapper that:

1. probes `LUX_BACKEND_AUTO` at install time (env override: `LUX_BACKEND=metal|cuda|wgpu|dawn|cpu|auto`)
2. dispatches every per-call invocation through `<lux/gpu.h>`
3. records the bound backend in the dispatcher's `Backend` tag (Metal=2 / Cuda=3 / WebGpu=4)
4. falls back to the CPU baseline byte-equally on backend rejection

The lux-gpu library handles backend selection: M4 Max → Metal, DGX Spark → CUDA, EVO-v2 → WebGPU via wgpu-native (Vulkan under the hood on AMD).

## Status

| Addr | Precompile | Wrapper | Metal | CUDA | WGSL | GPU dispatch today? |
|---|---|---|---|---|---|---|
| `0x01` | ECRECOVER | `ecrecover_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_gpu_ecrecover_batch` |
| `0x02` | SHA256 | — | — | — | — | CPU wins (per-call too cheap) |
| `0x03` | RIPEMD160 | — | — | — | — | CPU wins |
| `0x04` | IDENTITY | — | — | — | — | memcpy |
| `0x05` | MODEXP | `modexp_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_modexp` (ABI v6) |
| `0x06` | BN256_ADD | — | — | — | — | 150 gas, kernel launch dominates |
| `0x07` | BN256_MUL | — | — | — | — | 6000 gas, same |
| `0x08` | BN256_PAIRING | `bn256_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_bn254_pairing` (ABI v6) |
| `0x09` | BLAKE2F | — | — | — | — | per-call too cheap |
| `0x0a` | POINT_EVAL | `point_eval_gpu.cpp` | ✓ | ✓ | ✓ | GPU-probe today; CPU-forward until EIP-4844 SRS lands in `<lux/gpu.h>` |
| `0x0b..0x11` | BLS12-381 | `bls12_381_gpu.cpp` | ✓ | ✓ | ✓ | GPU-probe today; CPU-forward until EIP-2537 verifier lands in `<lux/gpu.h>` |
| `0x100` | DEX_MATCH | `dex_match_gpu.cpp` | ✓ | ✓ | ✓ | GPU-probe today; Apple uses lux::accel CLOB session, non-Apple CPU-forwards until `lux_dex_match_clob` lands in `<lux/gpu.h>` |

**Legend**
- ✓ — wrapper binds this backend at install time (probe succeeded)
- — — intentionally not wrapped (CPU is faster)
- **yes** in "GPU dispatch today?" — actual per-call work happens on GPU when backend specialises the slot, CPU fallback ensures consensus correctness if it doesn't
- "GPU-probe today; CPU-forward" — wrapper exists and reports Backend tag (Metal/Cuda/WebGpu) for telemetry, but per-call work still goes through CPU baseline. Structural seam for the future GPU dispatch.

## Specialised kernel coverage (luxcpp/{metal,cuda,webgpu})

Per-kernel parity across the 3 platforms (file inventory):

| Domain | Metal | CUDA | WGSL |
|---|---|---|---|
| cevm (EVM kernel + Block-STM + Keccak + Quasar wave) | ✓ | ✓ | ✓ |
| crypto (BLS12-381, BN254, Keccak, MSM, KZG, ringtail, secp256k1, frost_*, mldsa, blake3) | ✓ | ✓ | ✓ |
| dex (amm_xyk + dex_swap) | ✓ | ✓ | ✓ |
| fhe (TFHE bootstrap chain, NTT variants, external products) | ✓ | ✓ | ✓ |
| lattice (ntt, ntt_negacyclic, poly_*, sample_ntt, twiddle) | ✓ | ✓ | ✓ |
| gpu tensor ops (gemv, conv, reduce, scan, sort, attention) | ✓ | ✓ | ✓ |
| aivm / bridgevm / mpcvm / platformvm / xvm | ✓ | ✓ | ✓ |
| steel (high-perf attention/conv/gemm) | ✓ | ✓ | ✓ |

**Kernel-level parity is complete.** All work shipping in this matrix is at the cevm wrapper layer, which is now uniform across the 3 platforms.

## Test status — M4 Max (verified)

```
cevm ctest -j8 -E "fuzz|stress":                28/28 PASS
  ↑ includes WGSL when -DLUX_CEVM_ENABLE_WGSL=ON
cevm ctest without WGSL:                        26/26 PASS
evm-parity-test: 133 vectors × 3 backends → all agree
luxcpp/gpu ctest -j8:                           11/11 PASS
```

## How to run on each platform

### M4 Max (this machine) — Metal + WebGPU
```bash
cmake -B build -DLUX_CEVM_ENABLE_WGSL=ON
cmake --build build -j$(sysctl -n hw.ncpu)
ctest --test-dir build -j8 --output-on-failure

# Force a specific backend at runtime:
LUX_BACKEND=metal ctest --test-dir build
LUX_BACKEND=wgpu  ctest --test-dir build   # exercises wgpu-native (Vulkan on Mac == Metal)
```

### DGX Spark — CUDA
```bash
cmake -B build -DCEVM_CUDA=ON
cmake --build build -j$(nproc)
ctest --test-dir build -j8 --output-on-failure

LUX_BACKEND=cuda ctest --test-dir build   # asserts CUDA path was taken
LUX_BACKEND=cpu  ctest --test-dir build   # parity check
```

### EVO-v2 (AMD Ryzen) — WebGPU/WGSL via Vulkan
```bash
# Install wgpu-native (uses Vulkan on AMD):
#   pacman -S wgpu-native    # Arch
#   apt install wgpu-native  # Debian/Ubuntu (when packaged)
#   cargo install wgpu-native  # fallback

cmake -B build -DLUX_CEVM_ENABLE_WGSL=ON -DCEVM_CUDA=OFF
cmake --build build -j$(nproc)
ctest --test-dir build -j8 --output-on-failure

LUX_BACKEND=wgpu ctest --test-dir build   # forces Vulkan path
```

## Remaining work to make every "GPU-probe today" wrapper "GPU dispatch today"

| Wrapper | Blocker | Effort |
|---|---|---|
| `point_eval_gpu` | Add EIP-4844 KZG verifier with canonical SRS to `<lux/gpu.h>` (e.g. `lux_kzg_verify_eip4844(commitment[48], proof[48], z[32], y[32], &result)` that bakes the trusted-setup G2) | small — kernel exists, plumb the SRS |
| `bls12_381_gpu` | Add EIP-2537-compatible entry points to `<lux/gpu.h>` with the 16-byte zero padding + R-subgroup checks. 7 functions (one per address). | medium — input format work, kernels need subgroup checks |
| `dex_match_gpu` | Add `lux_dex_match_clob` to `<lux/gpu.h>` wrapping the existing kernels in `luxcpp/{cuda,metal,webgpu}/kernels/gpu/dex_swap.*` | small — kernels exist on all 3 platforms, just need the C API shim |

Once each surface lands, replace the CPU-forward in the corresponding `*_gpu.cpp` wrapper with the `lux_*` call. No other file changes; the dispatcher / Backend tag / probe logic stays the same.
