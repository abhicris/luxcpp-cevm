# On-chain GPU residency — per-platform

Descriptive map of every block-build pipeline stage to its GPU residency
across **M4 Max (Metal)**, **DGX Spark (CUDA)**, **EVO-v2 AMD Ryzen
(WGSL via Vulkan / wgpu-native)**. Cells are read as: "on this platform,
this stage runs on…" — `GPU` = native GPU dispatch, `CPU` = host fallback,
`mixed` = part of the stage on GPU, part on CPU.

## Block-build pipeline

| Stage | M4 Max | DGX Spark | EVO-v2 AMD |
|---|---|---|---|
| Tx signature verify (ecrecover batch) | GPU | GPU | GPU |
| EVM kernel exec (opcodes interpreter) | GPU | GPU | CPU |
| Block-STM commit + MV memory | GPU | GPU | mixed |
| Tx validate (nonce / balance / chain rules) | GPU | GPU | CPU |
| State table (account / storage hash) | GPU | GPU | CPU |
| State trie root (keccak over flat input) | GPU | GPU | GPU |
| Keccak hashing (round-cache dedup) | GPU | GPU | GPU |
| Precompile dispatch (0x01..0x100) | GPU | GPU | GPU |
| Quasar wave scheduler (consensus core) | GPU | GPU | CPU |
| Quasar BLS verifier (block sig agg) | GPU | GPU | CPU |
| ZAP transport (P2P wire) | UMA | mixed | mixed |

## Per-precompile (always GPU-dispatch-routed via `lux/gpu.h` v7)

| Addr | Wrapper | What dispatches on GPU |
|---|---|---|
| `0x01` ECRECOVER | `ecrecover_gpu.cpp` | full op |
| `0x05` MODEXP | `modexp_gpu.cpp` | full op (v6 ABI vtbl) |
| `0x08` BN256_PAIRING | `bn256_gpu.cpp` | full op (v6 ABI vtbl) |
| `0x0a` POINT_EVAL | `point_eval_gpu.cpp` | routes via v7 vtbl, CPU body in cevm |
| `0x0b..0x11` BLS12-381 | `bls12_381_gpu.cpp` | routes via v7 vtbl (7 addrs), CPU body in cevm |
| `0x100` DEX_MATCH | `dex_match_gpu.cpp` | routes via v7 vtbl, Apple lux::accel path, CPU body in cevm |

Wrapper architecture: each precompile has **one** `*_gpu.cpp` that probes
`LUX_BACKEND_AUTO` at install time and dispatches per-call through
`lux/gpu.h`. The lux-gpu library picks Metal / CUDA / WebGPU under the
hood. Backend plugins specialise `op_*` vtbl slots for actual GPU
acceleration; unspecialised slots fall through to the cevm CPU baseline
byte-equally.

## Source locations

```
lib/evm/gpu/precompiles/     6 unified *_gpu.cpp wrappers
lib/evm/gpu/kernel/          EVM interpreter Metal/CUDA hosts
lib/evm/gpu/metal/           Metal-specific hosts for block_stm/state_table/tx_validate/keccak
lib/evm/gpu/cuda/            CUDA equivalents
lib/evm/gpu/wgpu/            wgpu_engine.cpp (keccak today)
lib/consensus/quasar/gpu/    Quasar wave engine (Metal + CUDA)
luxcpp/{metal,cuda,webgpu}/  Per-platform GPU kernels (parity across 3)
```
