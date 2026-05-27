# On-chain GPU residency audit

Every code path that participates in **block production / validation /
consensus** mapped to its GPU coverage across the three target platforms:
**M4 Max (Metal)**, **DGX Spark (CUDA)**, **EVO-v2 AMD Ryzen (WGSL via
Vulkan / wgpu-native)**.

## Block-build pipeline (per round)

| # | Stage | Metal | CUDA | WGSL | Owner |
|---|---|---|---|---|---|
| 1 | Tx signature verify (secp256k1 ecrecover batch) | ✓ | ✓ | ✓ | `gpu/precompiles/ecrecover_gpu.cpp` → `lux_gpu_ecrecover_batch` |
| 2 | Tx kernel exec (EVM opcodes interpreter) | ✓ | ✓ | **partial** | `gpu/kernel/evm_kernel_host.mm` (Metal), CUDA wired in `gpu_dispatch.cpp`. WGSL kernel exists at `webgpu/kernels/wgsl/cevm/evm_kernel.wgsl` but **no host shim** — falls back to cevm CPU. |
| 3 | Tx commit + Block-STM MV memory | ✓ | ✓ | **partial** | `gpu/metal/block_stm_host.mm` + `gpu/cuda/block_stm_host.cpp`. WGSL kernel has **5/11 drains** implemented per file header. Missing drains fall back to CPU. |
| 4 | Tx state table (account / storage hash) | ✓ | ✓ | ✗ | `gpu/metal/state_table_host.mm` + `gpu/cuda/state_table_host.cpp`. WGSL kernel exists, **no host shim**. |
| 5 | Tx validate (nonce + balance + chain rules) | ✓ | ✓ | ✗ | `gpu/metal/tx_validate_host.mm` + `gpu/cuda/tx_validate_host.cpp`. WGSL kernel exists, **no host shim**. |
| 6 | Keccak hashing (with round-cache dedup) | ✓ | ✓ | ✓ | `gpu/metal/keccak_host.mm` + `gpu/cuda/keccak_host.cpp` + `gpu/wgpu/wgpu_engine.cpp::keccak256_*`. |
| 7 | State trie root | ✓ | ✓ | ✓ | `gpu_dispatch.cpp::compute_state_root_{metal,cuda,wgpu}_direct` — WGSL via `wgpu_backend::keccak256_single`. |
| 8 | Precompile dispatch (0x01..0x11, 0x100) | ✓ | ✓ | ✓ | `gpu/precompiles/*_gpu.cpp` — 6 unified wrappers route through `lux/gpu.h` v7. |
| 9 | Quasar wave scheduler (consensus core) | ✓ | ✓ | ✗ | `lib/consensus/quasar/gpu/quasar_gpu_engine.mm` + `_cuda.cpp`. **No `_wgpu.cpp`** — quasar_gpu_runtime.cpp returns nullptr on non-Apple/non-CUDA → CPU reference (`quasar_cpu_reference.cpp`). |
| 10 | Quasar BLS verifier (sig aggregate over block) | ✓ | ✓ | **CPU** | `quasar_bls_verifier.cpp` uses Metal partial-GPU agg verify on Apple; CUDA via lux/gpu.h pairing. WGSL uses CPU baseline. |
| 11 | Quasar ringtail/groth16 (threshold + ZK) | ✓ | ✓ | **CPU** | `quasar_ringtail_verifier.cpp` + `quasar_groth16_verifier.cpp` link the lux/gpu.h ringtail / groth16 ops. WGSL has the WGSL kernels but no plugin spec yet. |
| 12 | Block gossip (ZAP wire protocol) | UMA | GPUDirect-stub | DPDK-stub | `lux/zap/transport/uma_*.go`. GPUDirect-RDMA + DPDK paths return sentinel-error today; UMA (unified memory) is the only one live. |

## EVM precompile detail (`gpu/precompiles/`)

| Addr | Wrapper | Metal | CUDA | WGSL | GPU dispatch today |
|---|---|---|---|---|---|
| `0x01` ECRECOVER | `ecrecover_gpu` | ✓ | ✓ | ✓ | full — `lux_gpu_ecrecover_batch` |
| `0x02` SHA256 | — | — | — | — | CPU wins (per-call too cheap) |
| `0x03` RIPEMD160 | — | — | — | — | CPU wins |
| `0x04` IDENTITY | — | — | — | — | memcpy |
| `0x05` MODEXP | `modexp_gpu` | ✓ | ✓ | ✓ | full — `lux_modexp` (ABI v6) |
| `0x06` BN256_ADD | — | — | — | — | 150 gas, CPU wins |
| `0x07` BN256_MUL | — | — | — | — | 6000 gas, CPU wins |
| `0x08` BN256_PAIRING | `bn256_gpu` | ✓ | ✓ | ✓ | full — `lux_bn254_pairing` (ABI v6) |
| `0x09` BLAKE2F | — | — | — | — | CPU wins |
| `0x0a` POINT_EVAL (EIP-4844) | `point_eval_gpu` | ✓ | ✓ | ✓ | wrapper routes through `lux_kzg_verify_eip4844` (ABI v7) — vtbl-or-CPU-fallback. CPU body lives in cevm (cevm::crypto::kzg_verify_proof). |
| `0x0b..0x11` BLS12-381 (EIP-2537, 7 addrs) | `bls12_381_gpu` | ✓ | ✓ | ✓ | wrapper routes through `lux_bls12_381_*_eip2537` (ABI v7) — vtbl-or-CPU-fallback. CPU body in cevm (blst-backed). |
| `0x100` DEX_MATCH | `dex_match_gpu` | ✓ | ✓ | ✓ | wrapper routes through `lux_dex_match_clob` (ABI v7) + Apple lux::accel + CPU fallback. |

## Gaps for full EVO-v2 native-GPU validator

These are the on-chain paths that today fall back to CPU on AMD Ryzen +
Vulkan. Each item closes independently — none blocks the others.

### **G1** — `evm_kernel.wgsl` host shim (priority: HIGH)

Needs the WGSL host shim that mirrors `gpu/metal/evm_kernel_host.mm` and
`gpu/cuda/evm_kernel_host.cpp`. The WGSL kernel already exists; the
missing pieces are:

* `kernel::HostTx` shape parity (input buffer layout)
* Per-tx output buffer marshalling
* Frame-stack management compatible with `GpuHostBridge`

Estimated: 800–1200 LOC, mirrors the Metal host. Closes the `run_wgpu`
"falls through to CPU" path in `gpu_dispatch.cpp:980`.

### **G2** — Quasar GPU engine WGPU (priority: HIGH)

Need `lib/consensus/quasar/gpu/quasar_gpu_engine_wgpu.cpp` implementing
the 13 virtual methods of `QuasarGPUEngine`. The WGSL wave kernel exists
at `webgpu/kernels/wgsl/cevm/quasar/quasar_wave.wgsl`; the host shim
(ring queues, MVCC tables, state-request demux, vote aggregation, cert
output) is the heavy lift.

Estimated: ~1500 LOC, mirrors `quasar_gpu_engine_cuda.cpp` (637 LOC) +
WGSL-specific buffer layout work. Closes the `quasar_gpu_runtime.cpp`
nullptr return on non-Apple/non-CUDA.

### **G3** — `block_stm.wgsl` remaining 6 drains (priority: MEDIUM)

The WGSL Block-STM kernel implements 5 of 11 drains. The remaining 6
need to be ported from the Metal `block_stm.metal` reference. The
existing test infrastructure (`evm-parity-test`) will catch divergence.

Estimated: ~600 LOC of WGSL + small host integration.

### **G4** — `tx_validate.wgsl` + `state_table.wgsl` host shims (priority: MEDIUM)

Both WGSL kernels exist; host shims need Transaction-batch + nonce-table
+ account/storage-hash-table layouts. Mirrors the Metal hosts under
`gpu/metal/`.

Estimated: ~500 LOC combined.

### **G5** — Quasar BLS / ringtail / groth16 plugin v7 vtbl wiring (priority: LOW)

The lux/gpu.h v7 ABI exposes `lux_bls12_381_pairing_eip2537` and the
ringtail / groth16 entry points. Quasar's BLS verifier currently calls
into Metal directly on Apple. Routing it through the v7 vtbl means
EVO-v2's wgpu plugin can specialise the slot once written.

Estimated: ~200 LOC — refactor `quasar_bls_verifier.cpp` to use the v7
public API instead of the per-backend impl directly.

### **G6** — DPDK + GPUDirect RDMA transports (priority: hardware-dependent)

`lux/zap/transport/dpdk_linux.go` and `gpudirect_linux.go` return
sentinel errors. UMA (`uma_*.go`) is live for unified-memory boxes
(M4 Max). For multi-node validator clusters on Linux+CUDA+Mellanox or
Linux+DPDK, these need the real impl (rte_eal_init + cudaHostRegister
for DPDK; nvidia-peermem + ucx for GPUDirect).

Not blocking single-node validator operation on any platform.

## What's live on each platform today

| Pipeline stage | M4 Max | DGX Spark | EVO-v2 AMD |
|---|---|---|---|
| EVM kernel exec | **GPU** | **GPU** | CPU |
| Block-STM commit | **GPU** | **GPU** | partial (5/11 drains) |
| State trie root | **GPU** | **GPU** | **GPU** |
| Keccak (round-cache) | **GPU** | **GPU** | **GPU** |
| Tx signature verify | **GPU** | **GPU** | **GPU** |
| EVM precompiles 0x01/0x05/0x08 | **GPU** | **GPU** | **GPU** |
| EVM precompiles 0x0a/0x0b..0x11/0x100 | wrapper + CPU body | wrapper + CPU body | wrapper + CPU body |
| Quasar wave scheduler | **GPU** | **GPU** | CPU |
| Quasar BLS verifier | **GPU** (partial) | **GPU** | CPU |

**Result**: M4 Max and DGX Spark run the full on-chain pipeline on GPU
today. **EVO-v2** has the state-root + Keccak + precompile-dispatch +
ecrecover paths on GPU; the EVM kernel + Block-STM commit + Quasar
consensus paths still bounce to CPU until G1, G2, G3, G4 land.

## Closing G1+G2+G3+G4 on EVO-v2

The work is bounded: WGSL kernels for everything already exist
(`webgpu/kernels/wgsl/cevm/*.wgsl` + `quasar/quasar_wave.wgsl`). The
gap is the C++ host-side dispatch code that submits the WGSL compute
pipeline against wgpu-native. Each piece mirrors the Metal host's
shape line-for-line because the lux-gpu plugin abstraction was
designed exactly for this kind of substrate substitution.

Realistic engagement: one focused week to land all four against
wgpu-native (Dawn fallback) with the existing parity-test suite as
the byte-equality oracle.
