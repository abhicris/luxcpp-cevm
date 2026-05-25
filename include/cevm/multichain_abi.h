// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Public ABI for the cross-chain in-VRAM block builder.
//
// The implementation is proprietary (lives in lux-private/luxcpp-multichain).
// This header is the *only* thing public callers depend on. Wire-stable —
// every field's offset is fixed at the ABI version baked in CEVM_MC_ABI.

#ifndef CEVM_MULTICHAIN_ABI_H
#define CEVM_MULTICHAIN_ABI_H

#include <stddef.h>
#include <stdint.h>

#include "mvmem_layout.h"

#if __cplusplus
extern "C" {
#endif

// ABI version. Bump the major when a field is renamed/removed; bump the
// minor when a field is appended. The private implementation checks this
// at builder_create() and rejects mismatched callers.
#define CEVM_MC_ABI_MAJOR 1
#define CEVM_MC_ABI_MINOR 0
#define CEVM_MC_ABI ((uint32_t)((CEVM_MC_ABI_MAJOR << 16) | CEVM_MC_ABI_MINOR))

// Status returned by every coordinator entry point.
// Typed as int32_t for wire-stable sizeof() across compilers.
typedef int32_t cevm_mc_status;
#define CEVM_MC_OK              ((cevm_mc_status)0)
#define CEVM_MC_ERR_ABI         ((cevm_mc_status)1)  // ABI mismatch — rebuild the caller
#define CEVM_MC_ERR_NO_GPU      ((cevm_mc_status)2)  // no compatible GPU device found
#define CEVM_MC_ERR_OOM         ((cevm_mc_status)3)  // VRAM allocation failed
#define CEVM_MC_ERR_OVERFLOW    ((cevm_mc_status)4)  // batch exceeds frame capacity
#define CEVM_MC_ERR_KERNEL_FAIL ((cevm_mc_status)5)  // a chain kernel reported failure
#define CEVM_MC_ERR_VERIFY_FAIL ((cevm_mc_status)6)  // post-seal CrossRef check disagreed
#define CEVM_MC_ERR_NOT_READY   ((cevm_mc_status)7)  // builder closed or not initialized

// CrossRef record. A kernel emits one of these every time it produces a
// value that another chain's kernel later consumes. The coordinator
// post-checks that every cross-chain dependency was satisfied at seal
// time; mismatches return CEVM_MC_ERR_VERIFY_FAIL.
typedef struct
{
    cevm_chain_tag from_chain;
    cevm_chain_tag to_chain;
    uint8_t        _pad[2];
    uint64_t       from_tx;        // tx index within the batch
    uint64_t       to_tx;          // expected target tx (UINT64_MAX = any)
    uint8_t        payload[32];    // chain-defined payload (e.g. order hash)
} cevm_mc_crossref;

// Builder handle. Opaque — the private layout is owned by the coordinator.
typedef struct cevm_mc_builder cevm_mc_builder;

// Configuration. Pinned at builder_create; cannot change for the life of
// the builder. Field offsets are part of the ABI — append only.
typedef struct
{
    uint32_t abi;              // set to CEVM_MC_ABI
    uint32_t mvmem_slots;      // CEVM_MVMEM_MIN_SLOTS..CEVM_MVMEM_MAX_SLOTS
    uint32_t max_frames;       // concurrent kernels in flight (1..256)
    uint32_t max_crossrefs;    // ring size for CrossRef emit (>= 1024)
    int32_t  gpu_index;        // -1 = auto-select; else CUDA device id
    uint32_t _pad;
} cevm_mc_config;

// Per-chain batch descriptor. The caller hands the coordinator one of
// these per chain; the coordinator launches the matching kernel.
typedef struct
{
    cevm_chain_tag chain;
    uint8_t        _pad[3];
    const void*    input;      // chain-specific input (txs/orders/circuits)
    size_t         input_len;  // input byte length
    void*          output;     // caller-allocated output buffer
    size_t         output_cap; // output buffer capacity
    size_t         output_len; // (out) bytes written by the kernel
} cevm_mc_chain_batch;

// Create the builder. Validates ABI + initialises VRAM. cfg.abi must
// equal CEVM_MC_ABI; out_builder is set to NULL on any non-OK status.
cevm_mc_status cevm_mc_builder_create(
    const cevm_mc_config* cfg,
    cevm_mc_builder**     out_builder);

// Execute a batch across all participating chains. Returns once every
// kernel has signalled completion AND every CrossRef has been resolved.
// The batches array must be ordered by chain (EVM, then DEX, then FHE);
// chains absent from the batch list are skipped.
cevm_mc_status cevm_mc_execute_batch(
    cevm_mc_builder*           b,
    cevm_mc_chain_batch*       batches,
    size_t                     n_batches,
    const cevm_mc_crossref*    expected,
    size_t                     n_expected);

// Seal the frame: snapshot MV memory, hash the delta log, and stage the
// result for gossip. After seal, the builder is reusable for the next
// block. out_root receives a 32-byte root commitment.
cevm_mc_status cevm_mc_seal(
    cevm_mc_builder* b,
    uint8_t          out_root[32]);

// Destroy the builder and free VRAM.
void cevm_mc_builder_destroy(cevm_mc_builder* b);

// Human-readable status string. Returns a static literal — do not free.
const char* cevm_mc_status_str(cevm_mc_status s);

// ABI guard. cevm_mc_config / cevm_mc_chain_batch / cevm_mc_crossref are
// all part of the wire protocol — sizes pinned here, drift caught at
// compile time.
#if defined(__cplusplus)
  static_assert(sizeof(cevm_mc_config)     == 24, "cevm_mc_config ABI drift");
  static_assert(sizeof(cevm_mc_chain_batch)== 48, "cevm_mc_chain_batch ABI drift");
  static_assert(sizeof(cevm_mc_crossref)   == 56, "cevm_mc_crossref ABI drift");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
  _Static_assert(sizeof(cevm_mc_config)     == 24, "cevm_mc_config ABI drift");
  _Static_assert(sizeof(cevm_mc_chain_batch)== 48, "cevm_mc_chain_batch ABI drift");
  _Static_assert(sizeof(cevm_mc_crossref)   == 56, "cevm_mc_crossref ABI drift");
#endif

#if __cplusplus
}
#endif

#endif  // CEVM_MULTICHAIN_ABI_H
