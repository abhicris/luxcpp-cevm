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
| `0x0a` | POINT_EVAL | `point_eval_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_kzg_verify_eip4844` (ABI v7) — vtbl-or-CPU-fallback |
| `0x0b..0x11` | BLS12-381 | `bls12_381_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_bls12_381_*_eip2537` (7 entries, ABI v7) — vtbl-or-CPU-fallback |
| `0x100` | DEX_MATCH | `dex_match_gpu.cpp` | ✓ | ✓ | ✓ | **yes** — `lux_dex_match_clob` (ABI v7) — vtbl, then Apple lux::accel, then CPU |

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

## ABI v7 — all 6 GPU-aware precompiles dispatch through lux/gpu.h

The remaining work is on the **backend plugin** side, not the wrapper side. To
make a precompile actually run on GPU rather than CPU-fall-back, the bound
backend plugin needs to specialise the relevant op_* vtbl slot:

| Precompile | Vtbl slot to specialise | What the plugin must implement |
|---|---|---|
| `0x0a` POINT_EVAL | `op_kzg_verify_eip4844` | KZG pairing equality check with the canonical EIP-4844 trusted-setup G2 baked in. Input is 4×32/48-byte arrays. |
| `0x0b..0x11` BLS12-381 | `op_bls12_381_*_eip2537` (7 slots) | EIP-2537-format input parsing (16-byte zero padding per 48-byte Fp element) + R-subgroup checks + the curve op. CPU baseline (blst-backed) in cevm sets the byte-equal target. |
| `0x100` DEX_MATCH | `op_dex_match_clob` | CLOB matching against the supplied book snapshot. Output buffer is caller-allocated; backend writes `*out_len` bytes. Match the CPU baseline byte-for-byte for consensus. |

The CPU vtbl slots in lux-gpu's cpu_backend currently return
`LUX_BACKEND_ERROR_NOT_SUPPORTED` — the cevm wrapper falls back to the
blst-backed CPU baseline (consensus-correct, same output bytes). When a
backend plugin (CUDA in lux-private, future Metal/WebGPU) implements the
vtbl slot, the GPU path lights up with no cevm-side change.
