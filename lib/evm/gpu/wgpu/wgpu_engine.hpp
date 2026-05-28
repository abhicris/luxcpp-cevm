// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// WGPU (WebGPU / wgpu-native) host engine for cevm.
//
// Lazily acquires a process-wide (Instance, Adapter, Device, Queue) tuple and
// dispatches WGSL kernels from luxcpp/webgpu/kernels/wgsl/cevm/. Mirrors the
// shape of cevm/lib/evm/gpu/metal/ host shims:
//   metal::keccak256_cpu(...)  →  wgpu::keccak256_batch(...)
//
// Phase 1 coverage (kernels actually dispatched here):
//   * keccak256.wgsl — variable-length batch Keccak (cornerstone of the
//     state-root computation used by gpu_dispatch's compute_state_root_gpu).
//
// Phase 1 gated-to-CPU (kernel exists but host shim deferred — these have
// richer binding contracts that mirror the Metal hosts and need their own
// driver-equivalence tests before they can be wired in):
//   * tx_validate.wgsl       — needs Transaction batch + nonce table.
//   * state_table.wgsl       — needs account/storage hash-table layouts.
//   * block_stm.wgsl         — partial (only 5 of 11 drains implemented);
//                              the task spec explicitly says fall back to CPU
//                              for the missing drains.
//   * evm_kernel.wgsl        — full EVM interpreter; needs kernel::HostTx
//                              shape parity which lives in the Metal host.
//
// All gated kernels remain on the cevm CPU path via run_wgpu's existing
// host-fallback / kernel::execute_cpu route, so behaviour is identical to
// the pre-WGSL run_wgpu — just with the WGSL backend actively dispatching
// the kernels we have host shims for.
//
// Build:
//   -DLUX_CEVM_ENABLE_WGSL=ON  → enables the option.
//   wgpu-native auto-detected via find_path(webgpu/webgpu.h) +
//   find_library(wgpu_native).
//
// When LUX_CEVM_HAS_WGPU_RUNTIME is undefined, the entry points return false
// and the gpu_dispatch fallback runs the CPU path unchanged.

#pragma once

#include <cstddef>
#include <cstdint>

namespace evm::gpu::wgpu_backend
{

/// True when the wgpu-native runtime is present and a Device was acquired.
/// Safe to call from any thread; cheap after the first call.
bool runtime_available();

/// Variable-length Keccak-256 batch — Ethereum-keccak (0x01,0x80 padding).
/// `inputs`  : packed input bytes addressed by per-hash (offset, length).
/// `offsets` : byte offset of each hash's input inside `inputs`.
/// `lengths` : byte length of each hash's input.
/// `outputs` : 32 bytes per hash, in batch order.
///
/// Returns true on successful GPU dispatch; false on any runtime error
/// (caller MUST then fall back to CPU keccak so callers always see a digest).
bool keccak256_batch(const uint8_t* inputs,
                     std::size_t inputs_len,
                     const uint32_t* offsets,
                     const uint32_t* lengths,
                     std::size_t num_inputs,
                     uint8_t* outputs);

/// Convenience wrapper for a single contiguous buffer — mirrors the
/// `metal::keccak256_cpu(data, len, out)` shape called from gpu_dispatch's
/// compute_state_root_gpu helper. Returns true on success.
bool keccak256_single(const uint8_t* data,
                      std::size_t len,
                      uint8_t* digest32);

// ─────────────────────────────────────────────────────────────────────────
// tx_validate — GPU-resident transaction validation against an account
// state table. Mirrors metal::tx_validate_host: dispatches the
// validate_transactions WGSL kernel followed by validate_nonce_ordering
// over the same buffer set, writing per-tx valid_flag + error_code.
//
// Buffer layouts match the WGSL kernel's @group(0) bindings — which in
// turn match metal/cuda byte-for-byte:
//   * TxValidate input record: 80 bytes (20 u32 words) — see TxValidateInput
//     in lib/evm/gpu/metal/tx_validate_host.hpp.
//   * Account record:          40 bytes (10 u32 words) — see AccountLookup.
//   * valid_flags / error_codes: 4 bytes per tx (output).
//
// Returns true on successful GPU dispatch. On runtime failure (no
// adapter, OOM, etc.) returns false — caller falls back to the cevm
// CPU validator for byte-equal consensus output.
// ─────────────────────────────────────────────────────────────────────────
bool tx_validate_batch(
    const void* tx_records,    std::size_t num_txs,    // each rec = 80 B
    const void* acct_records,  std::size_t table_size, // each rec = 40 B
    uint32_t* valid_flags,    // num_txs entries
    uint32_t* error_codes);   // num_txs entries

// ─────────────────────────────────────────────────────────────────────────
// state_table — GPU-resident open-addressing hash table for full account
// state. Two compute entries:
//
//   * account_insert_batch — insert (addr, AccountData) records into the
//     table. Uses atomicCAS on key_valid to claim empty slots. Re-insert
//     of an existing key updates in place.
//   * account_lookup_batch — find data for a batch of 20-byte addresses,
//     returns AccountData (104 B = 26 u32) + found flag per address.
//
// Table entry format (132 B = 33 u32):
//   [0..4]   addr key   (5 u32 — 20-byte address, big-endian-packed-as-LE)
//   [5]      key_valid  (1 u32 — 0 = empty, 1 = occupied)
//   [6]      pad        (1 u32)
//   [7..32]  AccountData (26 u32 — nonce/balance/code_hash/storage_root)
//
// Capacity must be a power of two. The table buffer is read+written
// atomically by the kernel — caller must pass a pre-allocated zeroed
// (or last-block) table buffer.
// ─────────────────────────────────────────────────────────────────────────
bool state_table_insert(
    void* table,            std::size_t capacity,        // each entry 132 B
    const uint8_t* keys,    std::size_t num_inserts,     // each key 20 B
    const uint8_t* data);                                // each data 104 B

bool state_table_lookup(
    const void* table,      std::size_t capacity,        // each entry 132 B
    const uint8_t* keys,    std::size_t num_lookups,     // each key 20 B
    uint8_t* data_out,                                   // each data 104 B
    uint32_t* found_out);                                // num_lookups entries

// ─────────────────────────────────────────────────────────────────────────
// block_stm — GPU-resident Block-STM optimistic concurrency loop. Mirrors
// the metal/cuda host shims: dispatches the full execute/validate/re-execute
// scheduler on the GPU and returns per-tx (TxState, Result) once the kernel
// has driven SS_DONE_COUNT to num_txs.
//
// Buffer layouts are byte-identical to the metal/cuda paths:
//
//   tx_records[num_txs * 80]
//       Mirrors GpuTransaction in lib/evm/gpu/metal/block_stm_host.hpp —
//       from[20], to[20], gas_limit(u64), value(u64), nonce(u64),
//       gas_price(u64), calldata_offset(u32), calldata_size(u32).
//
//   tx_states_out[num_txs * 32]
//       Mirrors GpuTxState — incarnation(u32), validated(u32), executed(u32),
//       status(u32), gas_used(u64), read_count(u32), write_count(u32).
//
//   results_out[num_txs * 16]
//       Mirrors GpuBlockStmResult — gas_used(u64), status(u32), incarnation(u32).
//
// max_iterations caps the per-phase scheduler loop. The WGSL kernel
// internally clamps to MAX_SCHEDULER_LOOPS (65536). Two-phase host
// dispatch — phase 1 lets workers execute, phase 2 resets the
// scheduler so workers fall straight into validation — works around
// the wgpu-native single-pass races on small num_txs that would
// otherwise leave validation tasks unclaimed when the 64-thread
// workgroup outnumbers num_txs.
//
// Returns true on successful GPU dispatch with all txs validated.
// Returns false on runtime failure — caller falls back to the CPU
// Block-STM scheduler for byte-equal consensus output.
// ─────────────────────────────────────────────────────────────────────────
bool block_stm_execute(
    const void* tx_records,   std::size_t num_txs,     // each rec 80 B
    uint32_t    max_iterations,
    uint8_t*    tx_states_out,                          // num_txs * 32 B
    uint8_t*    results_out);                           // num_txs * 16 B

// ─────────────────────────────────────────────────────────────────────────
// evm_kernel — native dispatch of the WGSL EVM opcode interpreter from
// luxcpp/webgpu/kernels/wgsl/cevm/evm_kernel.wgsl. One GPU thread per tx.
//
// Scope (matches the WGSL kernel's documented coverage): pure-EVM opcodes
// — arithmetic (ADD/SUB/MUL/DIV/MOD), comparison (LT/GT/EQ/ISZERO),
// bitwise (AND/OR/XOR/NOT/SHL/SHR), PUSH0..PUSH32, POP, DUP1..DUP16,
// SWAP1..SWAP16, control flow (JUMP/JUMPI/JUMPDEST/PC/GAS/MSIZE/STOP),
// memory (MLOAD/MSTORE/MSTORE8), RETURN, REVERT.
//
// Everything else (KECCAK256, env opcodes 0x30..0x4f, SLOAD/SSTORE,
// TLOAD/TSTORE, LOG0..LOG4, CALL family, CREATE family, SELFDESTRUCT)
// sets the WGSL status field to ST_CALL_NOT_SUPPORTED (5) so the
// dispatcher routes the tx to the cevm CPU fallback.
//
// Buffer layouts match the WGSL @group(0) bindings byte-for-byte:
//   host_txs            : num_txs * sizeof(kernel::TxInput)   = num_txs * 136 B
//                         (matches WGSL TX_STRIDE_U32 = 34 u32 records).
//                         Same wire shape as the Metal / CUDA host driver
//                         feeds into evm_kernel.{metal,cu} — caller fills
//                         code_offset / code_size / calldata_* / gas_limit;
//                         caller / address / value / warm_* are ignored
//                         by the WGSL kernel but must be present so the
//                         stride stays at 136 B.
//   bytecode            : flat byte stream addressed by TxInput::code_offset.
//                         Also holds calldata + warm sets in the same layout
//                         the Metal driver packs; WGSL ignores them.
//   results_out         : num_txs records of result_record_size bytes each.
//                         The first 32 bytes of each record are the WGSL
//                         TxOutput (8 u32):
//                           [0]   status        (TxStatus enum)
//                           [1]   gas_used_lo   (low  32 bits of gas spent)
//                           [2]   gas_used_hi   (high 32 bits — always 0 here
//                                                because the WGSL kernel
//                                                runs with u32 gas budgets)
//                           [3]   gas_refund_lo (always 0 — no SSTORE here)
//                           [4]   gas_refund_hi (always 0)
//                           [5]   output_size   (bytes written into the
//                                                per-tx out_data slot)
//                           [6..7] pad
//                         Bytes [32 .. min(result_record_size, 32+1024)) of
//                         each record are the per-tx RETURN/REVERT data
//                         (MAX_OUTPUT_PER_TX = 1024 in the WGSL).
//                         result_record_size must be >= 32. Pass 32+1024 =
//                         1056 to receive the full return data.
//
// Returns true on successful GPU dispatch; false on runtime failure (no
// adapter, OOM, mapping error). Callers MUST fall back to the CPU
// kernel::execute_cpu reference on false to preserve consensus semantics.
// ─────────────────────────────────────────────────────────────────────────
bool evm_kernel_execute(
    const void* host_txs,      std::size_t num_txs,    // HostTx records
    const uint8_t* bytecode,   std::size_t bytecode_len,
    uint8_t*    results_out,                            // per-tx result bytes
    std::size_t result_record_size);

}  // namespace evm::gpu::wgpu_backend
