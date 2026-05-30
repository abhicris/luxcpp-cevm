// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Public ABI for the cross-chain in-VRAM block builder.
//
// The implementation is proprietary; it lives at
// https://github.com/lux-private/luxcpp-multichain (private repo).
// This header is the *only* thing public callers depend on. Wire-stable —
// every struct has explicit padding + a compile-time size assert. ABI
// version baked in CEVM_MC_ABI; the implementation rejects mismatched
// callers at builder_create.
//
// Threat model: chains do not trust each other. Every inbound cross-chain
// message carries a verification kind (BLS signature, Merkle inclusion,
// ZK proof, …) plus proof bytes. The receiving chain's kernel validates
// the proof before consuming the message. A chain producing a CrossRef
// proves nothing about the message body — only the verified inclusion of
// the message in a sealed block of the source chain does.
//
// Two execution modes, one ABI:
//
//   Atomic-flow mode  — `cevm_mc_execute_batch`. Convenience for the
//                       "user tx routes EVM → DEX → FHE in one block"
//                       case. The coordinator runs the chains in the
//                       listed order, GPU-side routes outbound messages
//                       to inbound queues between calls, and seals once.
//                       Useful when a single user tx must commit
//                       atomically across chains.
//
//   Async-settle mode — `cevm_mc_execute_chain` + `cevm_mc_route` +
//                       `cevm_mc_seal_chain`. Each chain runs on its
//                       own cadence; cross-chain messages persist
//                       between executions and are re-injected as
//                       inbound when the destination chain runs next.
//                       Useful when EVM (2s blocks), DEX (sub-ms
//                       matches), and FHE (seconds) settle on different
//                       schedules.
//
// The atomic-flow function is sugar over the per-chain primitives —
// "one and only one way" applies to the implementation; callers can use
// whichever shape fits their flow.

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
//
// v1.0 (initial)  — synchronous batch only.
// v2.0 (current)  — adds per-chain execute/seal + verified cross-chain
//                    message queues. Breaks v1 layout (CrossRef gained
//                    verification fields).
#define CEVM_MC_ABI_MAJOR 2
#define CEVM_MC_ABI_MINOR 0
#define CEVM_MC_ABI ((uint32_t)((CEVM_MC_ABI_MAJOR << 16) | CEVM_MC_ABI_MINOR))

// Status returned by every coordinator entry point.
typedef int32_t cevm_mc_status;
#define CEVM_MC_OK              ((cevm_mc_status)0)
#define CEVM_MC_ERR_ABI         ((cevm_mc_status)1)   // ABI mismatch — rebuild caller
#define CEVM_MC_ERR_NO_GPU      ((cevm_mc_status)2)   // no compatible GPU device
#define CEVM_MC_ERR_OOM         ((cevm_mc_status)3)   // VRAM allocation failed
#define CEVM_MC_ERR_OVERFLOW    ((cevm_mc_status)4)   // batch exceeds frame capacity
#define CEVM_MC_ERR_KERNEL_FAIL ((cevm_mc_status)5)   // chain kernel reported failure
#define CEVM_MC_ERR_VERIFY_FAIL ((cevm_mc_status)6)   // inbound message proof rejected
#define CEVM_MC_ERR_NOT_READY   ((cevm_mc_status)7)   // builder closed / not initialised
#define CEVM_MC_ERR_BAD_CHAIN   ((cevm_mc_status)8)   // chain tag not registered
#define CEVM_MC_ERR_BAD_PROOF   ((cevm_mc_status)9)   // proof bytes don't fit verify_kind
#define CEVM_MC_ERR_NO_MESSAGE  ((cevm_mc_status)10)  // pop on empty queue

// Verification kind for inbound cross-chain messages. The receiving
// chain's kernel runs the proof check before consuming the payload.
// Trusted = "this builder produced both chains in one atomic flow, no
// proof needed" — only valid in atomic-flow mode within a single
// execute_batch call.
typedef uint8_t cevm_mc_verify_kind;
#define CEVM_MC_VERIFY_TRUSTED  ((cevm_mc_verify_kind)0)   // intra-builder atomic flow
#define CEVM_MC_VERIFY_BLS      ((cevm_mc_verify_kind)1)   // BLS12-381 signature
#define CEVM_MC_VERIFY_MERKLE   ((cevm_mc_verify_kind)2)   // inclusion proof against root
#define CEVM_MC_VERIFY_ZK       ((cevm_mc_verify_kind)3)   // SNARK / STARK proof

// CrossRef record. Emitted by a chain when it produces a value destined
// for another chain. The coordinator routes outbound CrossRefs into the
// destination chain's inbound queue.
//
// In atomic-flow mode (CEVM_MC_VERIFY_TRUSTED), the coordinator copies
// the payload directly. In async mode, the caller must populate
// verify_kind + proof bytes (kept out-of-band via cevm_mc_proof_attach
// to keep this struct fixed-size).
typedef struct
{
    cevm_chain_tag      from_chain;
    cevm_chain_tag      to_chain;
    cevm_mc_verify_kind verify_kind;
    uint8_t             _pad0[5];      // align from_height to 8
    uint64_t            from_height;   // sealed block height on from_chain
    uint64_t            from_tx;       // tx index in from_chain's block
    uint64_t            to_tx;         // target tx index (UINT64_MAX = any)
    uint64_t            proof_id;      // 0 if verify_kind == TRUSTED;
                                       // else opaque handle from cevm_mc_proof_attach
    uint8_t             payload[32];   // chain-defined payload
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
    uint32_t max_crossrefs;    // ring size per chain pair (>= 1024)
    int32_t  gpu_index;        // -1 = auto-select; else CUDA device id
    uint32_t proof_arena_kb;   // VRAM reserved for proof bytes (KB)
} cevm_mc_config;

// Per-chain batch descriptor. Used by both execute_batch (atomic) and
// execute_chain (async). Input/output buffers stay caller-owned; the
// coordinator writes output_len with the number of bytes the kernel
// produced.
typedef struct
{
    cevm_chain_tag chain;
    uint8_t        _pad[3];
    const void*    input;      // chain-specific input (txs/orders/circuits)
    size_t         input_len;
    void*          output;     // caller-allocated output buffer
    size_t         output_cap;
    size_t         output_len; // (out) bytes written by the kernel
} cevm_mc_chain_batch;

// ─────────────────────────────────────────────────────────────────────────
// Builder lifecycle.
// ─────────────────────────────────────────────────────────────────────────

cevm_mc_status cevm_mc_builder_create(
    const cevm_mc_config* cfg,
    cevm_mc_builder**     out_builder);

void cevm_mc_builder_destroy(cevm_mc_builder* b);

// ─────────────────────────────────────────────────────────────────────────
// Async-settle primitives. Each chain advances on its own cadence.
// ─────────────────────────────────────────────────────────────────────────

// Execute one chain. Drains the inbound queue (verifying proofs per
// verify_kind), runs the kernel, captures outbound CrossRefs into the
// per-(from,to)-pair outbound ring. Each chain has its own VRAM-resident
// state and its own logical block height.
cevm_mc_status cevm_mc_execute_chain(
    cevm_mc_builder*     b,
    cevm_mc_chain_batch* batch);

// Drain outbound CrossRefs from src destined for dst. Returns up to cap
// records in out and writes the count to *n_out. Records are removed
// from the outbound ring on success. The caller is responsible for
// gossiping these to dst's operator unless dst is also loaded in the
// same builder, in which case cevm_mc_route_intrabuilder is preferred.
cevm_mc_status cevm_mc_drain_outbound(
    cevm_mc_builder*  b,
    cevm_chain_tag    from_chain,
    cevm_chain_tag    to_chain,
    cevm_mc_crossref* out,
    size_t            cap,
    size_t*           n_out);

// Push verified CrossRefs into a chain's inbound queue. proof_id (in
// each record) must reference a proof previously attached via
// cevm_mc_proof_attach unless verify_kind == TRUSTED. The chain's
// kernel runs the verification when it next executes.
cevm_mc_status cevm_mc_push_inbound(
    cevm_mc_builder*        b,
    cevm_chain_tag          to_chain,
    const cevm_mc_crossref* in,
    size_t                  n_in);

// Route outbound→inbound entirely inside the builder. Atomic-flow uses
// this between chain kernels to avoid copying through host memory.
// Equivalent to drain_outbound followed by push_inbound but skips the
// proof step (records are tagged TRUSTED in transit).
cevm_mc_status cevm_mc_route_intrabuilder(
    cevm_mc_builder* b,
    cevm_chain_tag   from_chain,
    cevm_chain_tag   to_chain);

// Attach proof bytes for an inbound message. Returns a proof_id the
// caller stamps into the CrossRef.proof_id field. Proofs are owned by
// the builder until consumed (at chain execution) or until builder_
// destroy. Use this rather than embedding proofs in the CrossRef so
// the on-wire CrossRef stays fixed-size.
cevm_mc_status cevm_mc_proof_attach(
    cevm_mc_builder*    b,
    cevm_mc_verify_kind kind,
    const uint8_t*      proof,
    size_t              proof_len,
    uint64_t*           out_proof_id);

// Seal one chain. Snapshots that chain's MV memory slice, hashes its
// delta log, advances its block height, and stages the root for
// gossip. Other chains in the builder are unaffected.
cevm_mc_status cevm_mc_seal_chain(
    cevm_mc_builder* b,
    cevm_chain_tag   chain,
    uint8_t          out_root[32],
    uint64_t*        out_height);

// ─────────────────────────────────────────────────────────────────────────
// Atomic-flow convenience. Composed entirely from the primitives above.
// ─────────────────────────────────────────────────────────────────────────

// Execute multiple chains in one GPU residency. The coordinator runs
// each batch in order, routes outbound→inbound between consecutive
// chains as CEVM_MC_VERIFY_TRUSTED (no proofs — they're all in this
// builder this instant), and seals all of them. out_roots receives one
// 32-byte root per batch in the order batches were given.
//
// Pre-existing inbound messages on any of these chains are also drained
// during their execution — atomic-flow does not skip the verified queue.
cevm_mc_status cevm_mc_execute_batch(
    cevm_mc_builder*     b,
    cevm_mc_chain_batch* batches,
    size_t               n_batches,
    uint8_t              out_roots[/* n_batches */][32],
    uint64_t             out_heights[/* n_batches */]);

// Human-readable status string. Returns a static literal — do not free.
const char* cevm_mc_status_str(cevm_mc_status s);

// ABI guard.
#if defined(__cplusplus)
  static_assert(sizeof(cevm_mc_config)     == 24, "cevm_mc_config ABI drift");
  static_assert(sizeof(cevm_mc_chain_batch)== 48, "cevm_mc_chain_batch ABI drift");
  static_assert(sizeof(cevm_mc_crossref)   == 72, "cevm_mc_crossref ABI drift");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
  _Static_assert(sizeof(cevm_mc_config)     == 24, "cevm_mc_config ABI drift");
  _Static_assert(sizeof(cevm_mc_chain_batch)== 48, "cevm_mc_chain_batch ABI drift");
  _Static_assert(sizeof(cevm_mc_crossref)   == 72, "cevm_mc_crossref ABI drift");
#endif

#if __cplusplus
}
#endif

#endif  // CEVM_MULTICHAIN_ABI_H
