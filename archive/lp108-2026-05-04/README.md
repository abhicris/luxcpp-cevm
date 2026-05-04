# LP-108 Archive — 2026-05-04

Vapor / scaffold files removed from production paths.

## evm_kernel_v2.metal + execute_v2 surface
`evm_kernel_v2.metal` was a 32-thread-per-tx fan-out kernel that
unconditionally wrote `status=255` (NEEDS_V1_RETRY); the host always
re-ran V1. The "V2 fan-out" was buffer-zeroing only, not real
parallelism.

LP-108: collapsed to one EVM kernel — V1 (`evm_kernel.metal`).
Removed `EvmKernelHost::execute_v2`, `has_v2`, `pipeline_v2_`,
`load_evm_v2_library`, `bench_kernel.cpp` V2 timing block.

## v3_persistent.metal + v3_persistent_host
`v3_persistent.metal`'s own header (lines 8-19) admitted: "v0.29
attempted a true persistent kernel and it failed because Apple
Silicon's compute scheduler does not preempt hot-spinning workgroups;
v0.30 reverted to one-dispatch-per-host-wave." The kernel produced
synthetic results keyed by code_size, not real EVM execution.

LP-108: removed. Future persistent-kernel work belongs as a
separate PR with a working compute-scheduler design, not a stub
returning synthetic results.

## frame_metal.mm + frame_cuda.cu
Frame-call manager scaffolds. `frame_metal.mm` (43 LoC) explicitly
said "Today the kernel only runs leaf-pure frames." `frame_cuda.cu`
(29 LoC) said "no device code yet" — comments only.

LP-108: archived. CALL/CREATE on GPU is a future workstream; not
in scope of v0.1.x.

## v3_persistent_test.mm
Test for v3_persistent kernel; archived alongside the kernel.

## What still works in cevm

- `evm_kernel.metal` — Cancun-spec V1 interpreter, 1231 LoC, 147/147
  opcode parity (CALL/CREATE family returns status=5 fallback).
- `block_stm.metal` — Block-STM scheduler, 600 LoC, 1000/1000 match.
- `quasar_wave.metal` — 17-service Quasar substrate, 2718 LoC.
- `keccak256.metal`, `tx_validate.metal`, `state_table.metal` —
  domain support kernels.
- CUDA mirrors of all of the above.

The CALL/CREATE gap and the 0/133 evm-parity-test failures are the
real consensus blockers; they remain open and tracked.
