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

}  // namespace evm::gpu::wgpu_backend
