// Copyright (C) 2026, Lux Industries Inc. All rights reserved.
// See the file LICENSE for licensing terms.
//
// C-linkage header for Go CGo bridge to evm::gpu.

#ifndef EVM_GPU_GO_BRIDGE_H
#define EVM_GPU_GO_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVM_GPU_ABI_VERSION 7

// Backend constants — must match evm::gpu::Backend.
#define EVM_GPU_BACKEND_CPU_SEQUENTIAL 0
#define EVM_GPU_BACKEND_CPU_PARALLEL   1
#define EVM_GPU_BACKEND_METAL          2
#define EVM_GPU_BACKEND_CUDA           3

// Per-tx status codes — must match the kernel's TxOutput.status.
#define EVM_GPU_TX_OK              0
#define EVM_GPU_TX_RETURN          1
#define EVM_GPU_TX_REVERT          2
#define EVM_GPU_TX_OOG             3
#define EVM_GPU_TX_ERROR           4
#define EVM_GPU_TX_CALL_NOT_SUPP   5

// EVM revision constants — numeric values match enum evmc_revision in
// evmc/evmc.h. Listed for completeness; Go callers should pass the raw
// uint8 from the evmc binding's Revision constants.
#define EVM_GPU_REV_FRONTIER         0
#define EVM_GPU_REV_HOMESTEAD        1
#define EVM_GPU_REV_TANGERINE        2
#define EVM_GPU_REV_SPURIOUS         3
#define EVM_GPU_REV_BYZANTIUM        4
#define EVM_GPU_REV_CONSTANTINOPLE   5
#define EVM_GPU_REV_PETERSBURG       6
#define EVM_GPU_REV_ISTANBUL         7
#define EVM_GPU_REV_BERLIN           8
#define EVM_GPU_REV_LONDON           9
#define EVM_GPU_REV_PARIS           10
#define EVM_GPU_REV_SHANGHAI        11
#define EVM_GPU_REV_CANCUN          12
#define EVM_GPU_REV_DEFAULT         EVM_GPU_REV_CANCUN

typedef struct {
    uint8_t  from[20];
    uint8_t  to[20];
    uint8_t* data;       // calldata
    uint32_t data_len;
    uint8_t* code;       // EVM bytecode (NULL/0 ⇒ scheduler-only path, no opcode execution)
    uint32_t code_len;
    uint64_t gas_limit;
    uint64_t value;
    uint64_t nonce;
    uint64_t gas_price;
    uint8_t  has_to;
} CGpuTx;

// Cross-chain reference tag values. Encodes the receiving chain when
// a tx's `to` is one of the registered cross-chain precompile addresses
// (see go_bridge.cpp / gpu_dispatch.cpp precompile_dst_tag). Stays in
// sync with the multichain ChainTag enum on the consumer side.
#define EVM_GPU_CROSSREF_TAG_DEX 1
#define EVM_GPU_CROSSREF_TAG_FHE 2

// CGpuBlockResultV2 — the canonical result wire shape. The smaller V1
// shape (CGpuBlockResult) was removed when gpu_execute_block / _v2 / _v3
// were deleted; the Go-side ExecuteBlockV1 shim downcasts from this V2
// shape into its narrower test-compat struct.
//
// ABI v7 appends the `crossref_*` arrays. They are populated by
// gpu_execute_block_v4 (and freed by gpu_free_result_v2) when at least
// one tx in the block targets a cross-chain precompile address; the
// dispatcher detects 0x9010/0x9012/0x9020 → DEX (tag=1) and
// 0x9300..0x93FF → FHE (tag=2). `num_crossrefs == 0` means no cross-chain
// calls in this block; the pointer fields are NULL in that case.
// Appended fields only — older callers that read the V2 struct by the
// pre-v7 layout still see correct values up through `ok`.
typedef struct {
    uint8_t   state_root[32];   // post-execution state root (Keccak-256)
    uint64_t* gas_used;          // per-tx, length=num_txs
    uint8_t*  status;            // per-tx, EVM_GPU_TX_*
    uint32_t  num_txs;
    uint64_t  total_gas;
    double    exec_time_ms;
    uint32_t  conflicts;
    uint32_t  re_executions;
    uint32_t  abi_version;
    int       ok;
    // ABI v7 — cross-chain reference tuples emitted by the kernel.
    uint8_t*  crossref_dst_tags;      // num_crossrefs bytes (chain tags)
    uint8_t*  crossref_payload_hash;  // num_crossrefs * 32 bytes (keccak256 of tx.data)
    uint32_t* crossref_src_tx;        // num_crossrefs (tx index that emitted)
    uint32_t  num_crossrefs;
} CGpuBlockResultV2;

// Block-level context shared by every tx in a block. Field layout matches
// evm::gpu::BlockContext (gpu_dispatch.hpp) byte-for-byte. All-zero ⇒
// "no context provided", matching the dispatcher's default Config behaviour.
typedef struct {
    uint8_t  origin[20];
    uint64_t gas_price;
    uint64_t timestamp;
    uint64_t number;
    uint8_t  prevrandao[32];
    uint64_t gas_limit;
    uint64_t chain_id;
    uint64_t base_fee;
    uint64_t blob_base_fee;
    uint8_t  coinbase[20];
    uint8_t  blob_hashes[8][32];
    uint32_t num_blob_hashes;
} CBlockContext;

// State snapshot account entry. Layout matches the dispatch-layer
// StateAccount byte-for-byte. `code_off`/`code_size` index into the flat
// `code_blob` argument of gpu_execute_block_v4. `code_size == 0` means EOA
// (no contract code). `balance` is little-endian limbs, w[0] = low 64 bits.
typedef struct {
    uint8_t  address[20];
    uint64_t nonce;
    uint64_t balance[4];
    uint32_t code_off;
    uint32_t code_size;
    uint8_t  code_hash[32];
    uint8_t  storage_root[32];
} CGpuStateAccount;

// gpu_execute_block_v4 — the canonical block-execution entry.
//
//   num_threads=0 selects hardware concurrency for CPU_PARALLEL.
//   revision is an evmc_revision value (use EVM_GPU_REV_DEFAULT for Cancun).
//   block_ctx==NULL → zero-initialised block context.
//   accounts==NULL or n_accounts==0 → no state snapshot (CALL/CREATE returns
//     CallNotSupported; caller falls back to cevm CPU per its own policy).
//   code_blob may be NULL when every account is EOA.
//
// Result struct: CGpuBlockResultV2 (state_root + per-tx gas + per-tx status).
//
// The prior gpu_execute_block / _v2 / _v3 entries were thin wrappers around
// this same C++ dispatch. They've been removed; Go-side test-compat shims
// (ExecuteBlockV1 / V2 / V3) all call this entry with appropriate defaults.
CGpuBlockResultV2 gpu_execute_block_v4(
    const CGpuTx*           txs,
    uint32_t                num_txs,
    uint8_t                 backend,
    uint32_t                num_threads,
    uint8_t                 revision,
    const CBlockContext*    block_ctx,
    const CGpuStateAccount* accounts,
    uint32_t                n_accounts,
    const uint8_t*          code_blob,
    uint32_t                code_blob_size
);

void gpu_free_result_v2(CGpuBlockResultV2* result);

uint8_t gpu_auto_detect_backend(void);

// Returns a NUL-terminated static string for the given backend ID.
// Static lifetime — caller must NOT free.
const char* gpu_backend_name(uint8_t backend);

// Fills `out` with up to `max` available backend IDs and returns the
// number written. If out==NULL or max==0, returns the available count
// without writing.
uint32_t gpu_available_backends(uint8_t* out, uint32_t max);

// ABI version of this build. Go side compares against a known constant
// to detect mismatched libraries.
uint32_t gpu_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif  // EVM_GPU_GO_BRIDGE_H
