// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Multi-version memory layout for the cross-chain in-VRAM block builder.
//
// Public ABI surface. The implementation lives behind the lux-private
// luxcpp-multichain coordinator — this header defines only the data shapes
// that cross the public/private boundary so the private code can evolve
// without breaking public callers.
//
// Concept: one Robin Hood hash table holds state for all chains in one
// VRAM allocation, keyed by (chain_tag, namespace, key). Frames record
// per-call deltas; the coordinator commits a frame atomically when its
// owning kernel signals completion.

#ifndef CEVM_MVMEM_LAYOUT_H
#define CEVM_MVMEM_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

#if __cplusplus
extern "C" {
#endif

// Chain identifier. Stable wire value — do not renumber. Typed as uint8_t
// (not an enum) so sizeof() is pinned on every compiler and the on-wire
// layout matches the documented byte offsets.
// EVM/DEX/FHE are the canonical three chains of the v1 multichain builder.
// 0 is reserved as "none" so a zeroed key reads as unbound.
typedef uint8_t cevm_chain_tag;
#define CEVM_CHAIN_NONE ((cevm_chain_tag)0)
#define CEVM_CHAIN_EVM  ((cevm_chain_tag)1)   // C-chain EVM state
#define CEVM_CHAIN_DEX  ((cevm_chain_tag)2)   // CLOB / AMM book state
#define CEVM_CHAIN_FHE  ((cevm_chain_tag)3)   // FHE accumulator state

// Namespace within a chain. Lets one chain partition its key space without
// reserving 8 bits of the key for that purpose. Wire-stable; namespace 0
// is each chain's primary state.
typedef uint8_t cevm_namespace;

// Key for a multi-version memory record. 256-bit user key plus
// (chain_tag, namespace) discriminator. Hashed by Robin Hood; not sorted.
typedef struct
{
    uint8_t        key[32];      // user-facing key bytes (big-endian)
    cevm_chain_tag chain;        // which chain owns this key
    cevm_namespace ns;           // namespace within the chain
    uint8_t        _pad[2];      // explicit padding for ABI stability
} cevm_mvmem_key;

// Delta record. Written by a kernel into its frame's delta ring; the
// coordinator promotes deltas into the MV memory at frame commit time.
// Layout pinned for wire stability: offsets are key=0, _pad0=36, value=40,
// version=72, op=80, _pad1=81. Total 88 bytes (8-byte aligned).
typedef struct
{
    cevm_mvmem_key key;
    uint8_t        _pad0[4];     // align value to 8 (no semantic content)
    uint8_t        value[32];    // new value (big-endian)
    uint64_t       version;      // logical timestamp (frame.version + slot)
    uint8_t        op;           // 0=write, 1=delete, 2=cross-chain-emit
    uint8_t        _pad1[7];
} cevm_mvmem_delta;

// Read record. Returned by the dispatcher on a load; carries the version
// at which the value was committed so the validator can check the read
// set on conflict resolution. Same layout as cevm_mvmem_delta minus the op,
// total 88 bytes.
typedef struct
{
    cevm_mvmem_key key;
    uint8_t        _pad0[4];
    uint8_t        value[32];
    uint64_t       version;
    uint8_t        found;        // 0 = key absent, 1 = present
    uint8_t        _pad1[7];
} cevm_mvmem_read;

// Sizing the table. Power-of-two slot counts only — the Robin Hood probe
// mask depends on it. The coordinator picks a slot count >= 1.5×
// (expected_writes + expected_reads).
#define CEVM_MVMEM_MIN_SLOTS  (1u << 16)   //  65536 slots (~3 MB)
#define CEVM_MVMEM_MAX_SLOTS  (1u << 28)   // 268M slots (~12 GB)

// ABI guard. Any drift between caller and implementation here is a wire
// protocol break; catching it at compile time beats catching it at the
// first cross-process miscommunication.
#if defined(_Static_assert) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || defined(__cplusplus)
  #if defined(__cplusplus)
    static_assert(sizeof(cevm_mvmem_key)   == 36, "cevm_mvmem_key ABI drift");
    static_assert(sizeof(cevm_mvmem_delta) == 88, "cevm_mvmem_delta ABI drift");
    static_assert(sizeof(cevm_mvmem_read)  == 88, "cevm_mvmem_read ABI drift");
  #else
    _Static_assert(sizeof(cevm_mvmem_key)   == 36, "cevm_mvmem_key ABI drift");
    _Static_assert(sizeof(cevm_mvmem_delta) == 88, "cevm_mvmem_delta ABI drift");
    _Static_assert(sizeof(cevm_mvmem_read)  == 88, "cevm_mvmem_read ABI drift");
  #endif
#endif

#if __cplusplus
}
#endif

#endif  // CEVM_MVMEM_LAYOUT_H
