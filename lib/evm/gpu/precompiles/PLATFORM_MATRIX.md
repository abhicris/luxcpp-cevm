# Precompile platform matrix

3-platform target: **M4 Max (Metal)**, **DGX Spark (CUDA)**, **EVO-v2 AMD Ryzen (WGSL via Vulkan/wgpu-native)**.

## Wrapper architecture

Each GPU-aware precompile has **one** `<name>_gpu.cpp` wrapper that:

1. probes `LUX_BACKEND_AUTO` at install time (env override: `LUX_BACKEND=metal|cuda|wgpu|dawn|cpu|auto`)
2. dispatches every per-call invocation through `<lux/gpu.h>`
3. records the bound backend in the dispatcher's `Backend` tag (Metal=2 / Cuda=3 / WebGpu=4)
4. falls back to the CPU baseline byte-equally on backend rejection

The lux-gpu library handles backend selection: M4 Max → Metal, DGX Spark → CUDA, EVO-v2 → WebGPU via wgpu-native (Vulkan under the hood on AMD).

## Status

| Addr | Precompile | Wrapper | Metal | CUDA | WGSL | Notes |
|---|---|---|---|---|---|---|
| `0x01` | ECRECOVER | `ecrecover_gpu.cpp` | ✓ | ✓ | ✓ | `lux_gpu_ecrecover_batch` |
| `0x02` | SHA256 | — (CPU only) | — | — | — | per-call too cheap, CPU wins |
| `0x03` | RIPEMD160 | — (CPU only) | — | — | — | same |
| `0x04` | IDENTITY | — (CPU only) | — | — | — | memcpy |
| `0x05` | MODEXP | `modexp_gpu.cpp` | ✓ | ✓ | ✓ | `lux_modexp` (v6 ABI) |
| `0x06` | BN256_ADD | — (CPU only) | — | — | — | 150 gas, kernel launch dominates |
| `0x07` | BN256_MUL | — (CPU only) | — | — | — | 6000 gas, same |
| `0x08` | BN256_PAIRING | `bn256_gpu.cpp` | ✓ | ✓ | ✓ | `lux_bn254_pairing` (v6 ABI) |
| `0x09` | BLAKE2F | — (CPU only) | — | — | — | per-call too cheap |
| `0x0a` | POINT_EVAL | `point_eval_metal.mm` | ✓ | ✗ | ✗ | needs `lux_kzg_verify` routing |
| `0x0b..0x11` | BLS12-381 | `bls12_381_{metal,cuda}` | ✓ | stub | ✗ | EIP-2537 subgroup checks missing |
| `0x100` | DEX_MATCH | `dex_match_metal.mm` | ✓ | ✗ | ✗ | CLOB kernel in luxcpp/dex |

✓ = wrapper dispatches through this backend
stub = wrapper exists, probes backend, but always falls through to CPU
— = intentionally not wrapped (CPU is faster)
✗ = wrapper missing

## Specialised kernel coverage (lux-private/gpu-kernels + luxcpp/{metal,cuda,webgpu})

Per-kernel parity across the 3 platforms (file inventory under
`luxcpp/{metal/src/shaders,cuda/kernels,webgpu/kernels/wgsl}/`):

| Domain | Metal | CUDA | WGSL | Real gaps |
|---|---|---|---|---|
| cevm (EVM kernel + Block-STM + Keccak + Quasar wave) | ✓ | ✓ | ✓ | none |
| crypto (BLS12-381, BN254, Keccak, MSM, KZG, ringtail, secp256k1, frost_*, mldsa, blake3) | ✓ | ✓ | ✓ | none |
| dex (amm_xyk + dex_swap) | ✓ | ✓ | ✓ | none |
| fhe (TFHE bootstrap chain, NTT variants, external products) | ✓ | ✓ | ✓ | CUDA has fhe/dag_executor, lazy_carry, multi_gpu — Metal/WGSL alternatives via different scheduling |
| lattice (ntt, ntt_negacyclic, poly_*, sample_ntt, twiddle) | ✓ | ✓ | ✓ | none |
| gpu (tensor ops: gemv, conv, reduce, scan, sort, attention) | ✓ | ✓ | ✓ | none |
| aivm / bridgevm / mpcvm / platformvm / xvm (per-VM kernels) | ✓ | ✓ | ✓ | platform-specific launchers (CUDA-only by definition) |
| steel (high-perf attention/conv/gemm) | ✓ | ✓ | ✓ | none |

**Conclusion**: kernel-level parity is essentially complete. The gaps live in the EVM-precompile wrapper layer (`cevm/lib/evm/gpu/precompiles/`), which is what the unified `*_gpu.cpp` refactor closes.

## Test status on this M4 Max

```
cevm ctest (no WGSL):                26/26 passing
cevm ctest -DLUX_CEVM_ENABLE_WGSL=ON: 28/28 passing
  + cevm-wgsl-syntax   (validates every cevm WGSL kernel through naga/dawn)
  + cevm-wgsl-keccak-smoke (keccak256 KAT through wgpu-native dispatch)
evm-parity-test: 133 vectors × CPU_Sequential / CPU_Parallel (Block-STM) / GPU_Metal — all agree
```

## How to run on each platform

### M4 Max (this machine)
```bash
cmake -B build && cmake --build build
ctest --test-dir build -j8
# WGSL parity:
cmake -B build -DLUX_CEVM_ENABLE_WGSL=ON
cmake --build build && ctest --test-dir build -j8
```

### DGX Spark (NVIDIA + CUDA)
```bash
cmake -B build -DCEVM_CUDA=ON
cmake --build build && ctest --test-dir build -j8
# Force CUDA at runtime to assert CUDA path was actually taken:
LUX_BACKEND=cuda ctest --test-dir build
```

### EVO-v2 (AMD Ryzen, no NVIDIA)
```bash
# Install wgpu-native (Vulkan backend on AMD):
#   linux: pacman/apt install wgpu-native  OR  cargo install wgpu-native
cmake -B build -DLUX_CEVM_ENABLE_WGSL=ON -DCEVM_CUDA=OFF
cmake --build build && ctest --test-dir build -j8
# Force WGPU to assert Vulkan path was taken:
LUX_BACKEND=wgpu ctest --test-dir build
```

## Remaining wrapper work (follow-ups)

* `point_eval_gpu.cpp` — fold `point_eval_metal.mm` into the unified pattern using `lux_kzg_verify` from `<lux/gpu.h>`. Adds CUDA + WGSL parity.
* `bls12_381_gpu.cpp` — fold `bls12_381_metal.mm` + `bls12_381_cuda.cpp` (stub) into the unified pattern using `lux_bls12_381_{add,mul,pairing}`. EIP-2537 subgroup checks remain CPU until the GPU kernels add them.
* `dex_match_gpu.cpp` — requires adding a `lux_dex_match_clob` C API to `<lux/gpu.h>` so the wrapper isn't tied to the `lux::accel` Metal-only library. CLOB kernels exist in all 3 platforms (`luxcpp/{metal,cuda,webgpu}/kernels/{cevm,gpu}/dex_swap.*`) and `luxcpp/dex/gpu/cuda/`.
