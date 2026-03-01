# Performance analysis — v0.23.0

## Headline numbers (M1 Max, 2026-02-28)

### Direct kernel API (`bench_kernel.cpp` — proven GPU-win path)
- **10K txs × 100 iters = 11M opcodes**
- CPU: 69.8 ms — 159 M ops/sec
- GPU V1: **38.0 ms — 339 M ops/sec — 1.84× faster than CPU** ✅
- GPU V1 vs CPU: gas_used MATCHES — verified via bench-kernel pass

### Dispatcher API (`gpu_dispatch.cpp` — production path via cevm)
- 100-iter compute loop bytecode through `cevm.ExecuteBlock(GPUMetal, txs)`
- N=4K:  CPU=8.5ms  GPU=27.4ms  → 0.31×
- N=16K: CPU=30.7ms GPU=66.6ms  → 0.46×
- N=32K: CPU=60.0ms GPU=114.1ms → 0.53× (peak)
- N=64K: CPU=119.7ms GPU=249.3ms → 0.48×

## Diagnosis: dispatcher loses where direct API wins

### Where the difference comes from

The dispatcher path calls `EvmKernelHost::execute()` exactly the same way `bench-kernel` does. Identical kernel, identical buffers (after recent caching commit). **What's different is the workload size**.

`bench-kernel` runs 10K txs × 100-iter loops = **11M opcodes** in one dispatch.
A typical `ExecuteBlock` call sends 64–4K txs × 50-iter = 2K–600K opcodes.

GPU launch + wait_until_completed has a fixed ~6–9 ms cost on M1 Max. To
amortize that, we need at least ~5M opcodes per dispatch. Below that,
CPU evmone wins by being a tight register-allocated interpreter with
cache-resident state.

### The V2 kernel that would close the gap is missing

`evm_kernel_host.mm` looks for `evm_execute_v2` (32 threads/tx SIMD-
cooperative) but the Metal source only defines `evm_execute` (1
thread/tx). `pipeline_v2_` is always nil; `has_v2()` returns false; all
calls run the V1 single-threaded-per-tx kernel.

V1 at 64K txs uses 64K threads — well below M1 Max's 4096 simultaneous
SIMD lanes × multiple slots. We're under-saturating the GPU.

V2 with 32 threads/tx would use 64K × 32 = 2M threads — full GPU
saturation. Per-thread workload (1/32 of an opcode dispatch) would also
reduce warp divergence.

## Crossover analysis

GPU/CPU-Par speedup vs N:
```
N=4K:    0.31x  (CPU wins by 3×)
N=16K:   0.46x  (CPU wins by 2.2×)
N=32K:   0.53x  (CPU wins by 1.9×)
N=64K:   0.48x  (slight regression — likely L1 cache pressure)
```

Curve plateaus around N=32K. The bench-kernel direct path crosses 1.0×
at 10K txs × 100 iters because each tx is 600+ ops vs the dispatcher
test's 50-iter × 6-op = 300 ops. **Workload size matters more than
batch size.**

## Path to GPU > CPU in production

Priority-ordered fixes (estimated impact on N=2K speedup):

1. **Implement `evm_execute_v2` Metal kernel** — 32 threads/tx
   cooperative dispatch. Estimated: 3–5× speedup for typical workloads.
   File: `lib/evm/gpu/kernel/evm_kernel.metal`.

2. **Async dispatch (commitAndContinue)** — overlap CPU tx-prep for
   block N+1 with GPU execution of block N. Estimated: ~1.5× for
   pipelined workloads. File: `lib/evm/gpu/kernel/evm_kernel_host.mm`.

3. **Indirect command buffers** — reduce per-call dispatch overhead
   from ~6ms to ~1ms by submitting precompiled command sequences.
   Estimated: 2× at small batches.

4. **Persistent state** — reuse storage hash table across blocks
   instead of zeroing per-call. File: `lib/evm/gpu/persistent_pool.hpp`
   exists but isn't wired into `evm_kernel_host.mm` yet.

## What we DO have

- 4-way parity: identical gas/status/output across CPU-Seq, CPU-Par,
  GPU-Metal, GPU-CUDA on 133-vector corpus (`parity_test.cpp`).
- 90.87% line / 100% function coverage on kernel CPU interpreter.
- 1.84× GPU win at large workloads (`bench-kernel`).
- Zero consensus divergence in any of the 19 precompile vectors,
  7 host-bridge call scenarios, 147 opcode tests.

The kernel is correct. The dispatcher is correct. The performance
shape needs V2 kernel + async dispatch to make GPU win at typical
block sizes (1K–10K txs).
