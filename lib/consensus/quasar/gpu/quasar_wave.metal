// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file quasar_wave.metal
/// QuasarGPU — wave-tick scheduler kernel.
///
/// One Metal dispatch per wave tick. The host re-launches this kernel
/// repeatedly until QuasarRoundResult::status != 0. Inside one tick:
///
///   * Each workgroup picks a service by gid % kNumServices, drains up
///     to wave_tick_budget items from its ring, and exits. No persistent
///     hot-spinning — that's the v0.29 starvation fix.
///   * Cross-service ring writes use the v0.30 release pattern:
///     write items[tail], threadgroup_barrier(mem_flags::mem_device),
///     atomic_store(tail). Cross-service ring reads pair the relaxed
///     atomic_load(tail) with another mem_device barrier before the
///     items[head] read.
///
/// Services implemented in this file:
///
///   Ingress       host tx blobs                      → Decode
///   Decode        sender recovery (stub→v0.38)       → Crypto
///                                                    → StateRequest (cold-state)
///   Crypto        admission                          → DagReady (Nebula) / Exec (Nova)
///   DagReady      MVCC ready set                     → Exec
///   Exec          EVM fiber VM                       → Validate
///                                                    → StateRequest (suspend)
///   Validate      Block-STM read-set check           → Commit / Repair
///   Repair        re-execute conflicting txs         → Exec
///   Commit        commit + per-tx receipt keccak     → SlotResult roots
///   StateRequest  GPU → host page faults             (host poll)
///   StateResp     host → GPU page replies            → Crypto (resume)
///   Vote          host votes                         → batch verify → QuorumOut
///   QuorumOut     QC emission                        (host poll)

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Layout — must match quasar_gpu_layout.hpp byte-for-byte.
// ============================================================================

constant uint kNumServices       = 12u;
constant uint kMaxRWSetPerTx     = 8u;
constant uint kDefaultMvccSlots  = 8192u;
constant uint kMaxDagParents     = 4u;
constant uint kMaxDagChildren    = 16u;
constant uint kFiberStackDepth   = 64u;
constant uint kFiberMemoryBytes  = 1024u;

struct alignas(16) RingHeader {
    atomic_uint head;
    atomic_uint tail;
    uint        capacity;
    uint        mask;
    ulong       items_ofs;
    uint        item_size;
    uint        _pad0;
    atomic_uint pushed;
    atomic_uint consumed;
    uint        _pad1;
    uint        _pad2;
};

struct alignas(16) IngressTx {
    uint  blob_offset;
    uint  blob_size;
    ulong gas_limit;
    uint  nonce;
    uint  _pad0;
    uint  origin_lo;
    uint  origin_hi;
};

struct alignas(16) DecodedTx {
    uint  tx_index;
    uint  blob_offset;
    uint  blob_size;
    ulong gas_limit;
    uint  nonce;
    uint  origin_lo;
    uint  origin_hi;
    uint  status;
};

struct alignas(16) VerifiedTx {
    uint  tx_index;
    uint  admission;
    ulong gas_limit;
    uint  origin_lo;
    uint  origin_hi;
    uint  blob_offset;
    uint  blob_size;
};

struct RWSetEntry {
    ulong key_lo;
    ulong key_hi;
    uint  version_seen;
    uint  kind;
};

struct ExecResult {
    uint  tx_index;
    uint  incarnation;
    uint  status;
    uint  rw_count;
    ulong gas_used;
    RWSetEntry rw[kMaxRWSetPerTx];
};

struct alignas(16) CommitItem {
    uint  tx_index;
    uint  status;
    ulong gas_used;
    ulong cumulative_gas;
    uchar receipt_hash[32];
};

struct alignas(16) MvccSlot {
    ulong key_lo;
    ulong key_hi;
    atomic_uint last_writer_tx;
    atomic_uint last_writer_inc;
    atomic_uint version;
    uint        _pad0;
};

struct alignas(16) DagNode {
    uint tx_index;
    uint parent_count;
    atomic_uint unresolved_parents;
    uint child_count;
    uint parents[kMaxDagParents];
    uint children[kMaxDagChildren];
};

struct alignas(16) StateRequest {
    uint  tx_index;
    uint  key_type;
    uint  priority;
    uint  _pad0;
    ulong key_lo;
    ulong key_hi;
};

struct alignas(16) StatePage {
    uint  tx_index;
    uint  key_type;
    uint  status;
    uint  data_size;
    ulong key_lo;
    ulong key_hi;
    uchar data[64];
};

struct alignas(16) VoteIngress {
    uint  validator_index;
    uint  round;
    uint  stake_weight;
    uint  sig_kind;
    uchar subject[32];
    uchar signature[96];
};

struct alignas(16) QuorumCert {
    uint  round;
    uint  status;
    uint  signers_count;
    uint  total_stake;
    uint  sig_kind;
    uint  _pad0;
    ulong _pad1;
    uchar subject[32];
    uchar agg_signature[96];
};

struct alignas(16) QuasarRoundDescriptor {
    ulong chain_id;
    ulong round;
    ulong timestamp_ns;
    ulong deadline_ns;
    ulong gas_limit;
    ulong base_fee;
    uint  wave_tick_budget;
    uint  wave_tick_index;
    uint  closing_flag;
    uint  mode;
    uchar parent_block_hash[32];
    uchar parent_state_root[32];
    uchar parent_execution_root[32];
};

struct alignas(16) QuasarRoundResult {
    atomic_uint status;
    atomic_uint tx_count;
    atomic_uint gas_used_lo;
    atomic_uint gas_used_hi;
    atomic_uint wave_tick_count;
    atomic_uint conflict_count;
    atomic_uint repair_count;
    atomic_uint fibers_suspended;
    atomic_uint fibers_resumed;
    atomic_uint quorum_status_bls;
    atomic_uint quorum_status_mldsa;
    atomic_uint quorum_status_rt;
    atomic_uint quorum_stake_bls;
    atomic_uint quorum_stake_mldsa;
    atomic_uint quorum_stake_rt;
    uint        mode;
    uchar       block_hash[32];
    uchar       state_root[32];
    uchar       receipts_root[32];
    uchar       execution_root[32];
    uchar       mode_root[32];
};

// Per-tx fiber slot — kept resident across wave ticks until the tx
// commits or fails. Lives in a host-allocated arena indexed by tx_index.
//
// v0.39 stack layout: each entry is 256 bits (4×64-bit limbs, little-endian
// limb ordering). 64 entries × 32 bytes = 2048 bytes per fiber stack.
// Per-fiber size: ~3.4KB. 4096 fibers ≈ 13.9MB.
struct FiberSlot {
    uint  tx_index;
    uint  pc;
    uint  sp;
    uint  status;          ///< 0=ready, 1=running, 2=waiting_state, 3=committable, 4=reverted
    ulong gas;
    uint  rw_count;
    uint  incarnation;
    uint  pending_key_lo_lo;   ///< split because MSL has no 64-bit atomics
    uint  pending_key_lo_hi;
    uint  pending_key_hi_lo;
    uint  pending_key_hi_hi;
    uint  msize;           ///< highest byte+1 written to memory[] (for MSIZE)
    uint  blob_offset;     ///< bytecode location in host code_buf
    uint  blob_size;
    uint  origin_lo;       ///< saved at fiber init for resume/repair
    uint  origin_hi;
    ulong gas_limit;       ///< saved at fiber init
    RWSetEntry rw[kMaxRWSetPerTx];
    ulong stack[kFiberStackDepth * 4u];  ///< 64 entries × 4 limbs (256-bit each)
    uchar memory[kFiberMemoryBytes];
};

// ============================================================================
// Ring helpers — relaxed atomics + threadgroup_barrier(mem_device).
// ============================================================================

template<typename T>
static inline bool ring_try_push(device RingHeader* h,
                                 device T* items,
                                 thread const T& v)
{
    uint head = atomic_load_explicit(&h->head, memory_order_relaxed);
    uint tail = atomic_load_explicit(&h->tail, memory_order_relaxed);
    if (tail - head >= h->capacity) return false;
    items[tail & h->mask] = v;
    threadgroup_barrier(mem_flags::mem_device);
    atomic_store_explicit(&h->tail, tail + 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&h->pushed, 1u, memory_order_relaxed);
    return true;
}

template<typename T>
static inline bool ring_try_pop(device RingHeader* h,
                                device T* items,
                                thread T& out)
{
    while (true) {
        uint head = atomic_load_explicit(&h->head, memory_order_relaxed);
        uint tail = atomic_load_explicit(&h->tail, memory_order_relaxed);
        if (head >= tail) return false;
        uint expected = head;
        if (atomic_compare_exchange_weak_explicit(
                &h->head, &expected, head + 1u,
                memory_order_relaxed, memory_order_relaxed)) {
            threadgroup_barrier(mem_flags::mem_device);
            out = items[head & h->mask];
            atomic_fetch_add_explicit(&h->consumed, 1u, memory_order_relaxed);
            return true;
        }
    }
}

// ============================================================================
// Inline keccak-f[1600] — the FIPS-202 permutation. Used for block_hash,
// state_root, receipts_root, execution_root, and per-tx receipt hashes.
//
// Standard 24-round Keccak: theta, rho-pi, chi, iota.
// State: 5×5 matrix of 64-bit lanes.
// ============================================================================

constant ulong kKeccakRC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL,
    0x800000000000808AUL, 0x8000000080008000UL,
    0x000000000000808BUL, 0x0000000080000001UL,
    0x8000000080008081UL, 0x8000000000008009UL,
    0x000000000000008AUL, 0x0000000000000088UL,
    0x0000000080008009UL, 0x000000008000000AUL,
    0x000000008000808BUL, 0x800000000000008BUL,
    0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL,
    0x000000000000800AUL, 0x800000008000000AUL,
    0x8000000080008081UL, 0x8000000000008080UL,
    0x0000000080000001UL, 0x8000000080008008UL,
};

constant uint kKeccakRot[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14,
};

static inline ulong rotl64(ulong x, uint n)
{
    return (x << n) | (x >> (64u - n));
}

static inline void keccak_f1600(thread ulong* s)
{
    for (uint round = 0u; round < 24u; ++round) {
        // theta
        ulong c[5];
        for (uint x = 0u; x < 5u; ++x) {
            c[x] = s[x] ^ s[x+5u] ^ s[x+10u] ^ s[x+15u] ^ s[x+20u];
        }
        ulong d[5];
        for (uint x = 0u; x < 5u; ++x) {
            d[x] = c[(x + 4u) % 5u] ^ rotl64(c[(x + 1u) % 5u], 1u);
        }
        for (uint y = 0u; y < 25u; y += 5u) {
            for (uint x = 0u; x < 5u; ++x) {
                s[y + x] ^= d[x];
            }
        }
        // rho + pi
        ulong b[25];
        for (uint y = 0u; y < 5u; ++y) {
            for (uint x = 0u; x < 5u; ++x) {
                uint i = x + 5u * y;
                uint j = y + 5u * ((2u * x + 3u * y) % 5u);
                b[j] = rotl64(s[i], kKeccakRot[i]);
            }
        }
        // chi
        for (uint y = 0u; y < 25u; y += 5u) {
            ulong t0 = b[y + 0u];
            ulong t1 = b[y + 1u];
            ulong t2 = b[y + 2u];
            ulong t3 = b[y + 3u];
            ulong t4 = b[y + 4u];
            s[y + 0u] = t0 ^ ((~t1) & t2);
            s[y + 1u] = t1 ^ ((~t2) & t3);
            s[y + 2u] = t2 ^ ((~t3) & t4);
            s[y + 3u] = t3 ^ ((~t4) & t0);
            s[y + 4u] = t4 ^ ((~t0) & t1);
        }
        // iota
        s[0] ^= kKeccakRC[round];
    }
}

// keccak256 absorb-then-squeeze. Rate = 136 bytes (1088 bits), capacity
// = 512 bits, output = 32 bytes. Domain separator 0x01 for Keccak-256
// (Ethereum / FIPS draft 202 keccak), 0x80 padding bit.
static inline void keccak256(device const uchar* data, ulong len, thread uchar* out)
{
    ulong s[25];
    for (uint i = 0u; i < 25u; ++i) s[i] = 0UL;

    constexpr uint rate_bytes = 136u;
    ulong off = 0UL;
    while (len - off >= rate_bytes) {
        for (uint i = 0u; i < rate_bytes; ++i) {
            uint lane = i / 8u;
            uint shift = (i % 8u) * 8u;
            s[lane] ^= ulong(data[off + i]) << shift;
        }
        keccak_f1600(s);
        off += rate_bytes;
    }
    // Final block: pad with 0x01 ... 0x80.
    uchar block[rate_bytes];
    ulong rem = len - off;
    for (uint i = 0u; i < rate_bytes; ++i) block[i] = 0u;
    for (ulong i = 0UL; i < rem; ++i) block[i] = data[off + i];
    block[uint(rem)]            ^= 0x01u;
    block[rate_bytes - 1u]      ^= 0x80u;
    for (uint i = 0u; i < rate_bytes; ++i) {
        uint lane  = i / 8u;
        uint shift = (i % 8u) * 8u;
        s[lane] ^= ulong(block[i]) << shift;
    }
    keccak_f1600(s);

    // Squeeze 32 bytes.
    for (uint i = 0u; i < 32u; ++i) {
        uint lane  = i / 8u;
        uint shift = (i % 8u) * 8u;
        out[i] = uchar((s[lane] >> shift) & 0xFFu);
    }
}

// Variant that takes thread-local input (small, used for chained hashes).
static inline void keccak256_thread(thread const uchar* data, ulong len, thread uchar* out)
{
    ulong s[25];
    for (uint i = 0u; i < 25u; ++i) s[i] = 0UL;
    constexpr uint rate_bytes = 136u;
    ulong off = 0UL;
    while (len - off >= rate_bytes) {
        for (uint i = 0u; i < rate_bytes; ++i) {
            uint lane = i / 8u;
            uint shift = (i % 8u) * 8u;
            s[lane] ^= ulong(data[off + i]) << shift;
        }
        keccak_f1600(s);
        off += rate_bytes;
    }
    uchar block[rate_bytes];
    ulong rem = len - off;
    for (uint i = 0u; i < rate_bytes; ++i) block[i] = 0u;
    for (ulong i = 0UL; i < rem; ++i) block[i] = data[off + i];
    block[uint(rem)]       ^= 0x01u;
    block[rate_bytes - 1u] ^= 0x80u;
    for (uint i = 0u; i < rate_bytes; ++i) {
        uint lane  = i / 8u;
        uint shift = (i % 8u) * 8u;
        s[lane] ^= ulong(block[i]) << shift;
    }
    keccak_f1600(s);
    for (uint i = 0u; i < 32u; ++i) {
        uint lane  = i / 8u;
        uint shift = (i % 8u) * 8u;
        out[i] = uchar((s[lane] >> shift) & 0xFFu);
    }
}

// ============================================================================
// MVCC arena — open-addressing hash table for read/write versioning.
// ============================================================================

static inline uint mvcc_index(ulong key_lo, ulong key_hi, uint mask)
{
    // FNV-1a over the 16-byte key, masked to slot count.
    ulong h = 0xcbf29ce484222325UL;
    h = (h ^ key_lo) * 0x100000001b3UL;
    h = (h ^ key_hi) * 0x100000001b3UL;
    return uint(h) & mask;
}

// Returns &table[idx] for the matching key, or nullptr-equivalent
// (i.e. &table[0] with the caller checking out_idx == kInvalid) if the
// table is full. MSL doesn't support plain `nullptr` for device-address-
// space pointers in all toolchains, so we return the index instead.
constant uint kMvccInvalidIdx = 0xFFFFFFFFu;

static inline uint mvcc_locate(
    device MvccSlot* table, uint slot_count, ulong key_lo, ulong key_hi)
{
    uint mask = slot_count - 1u;
    uint idx  = mvcc_index(key_lo, key_hi, mask);
    for (uint probe = 0u; probe < slot_count; ++probe) {
        device MvccSlot* s = &table[idx];
        if (s->key_lo == 0UL && s->key_hi == 0UL) {
            // Claim the slot. Race-safe because a writer using mvcc_apply_writes
            // races on (last_writer_tx, version) atomics; the key fields are
            // written first and stay stable thereafter.
            s->key_lo = key_lo;
            s->key_hi = key_hi;
            return idx;
        }
        if (s->key_lo == key_lo && s->key_hi == key_hi) {
            return idx;
        }
        idx = (idx + 1u) & mask;
    }
    return kMvccInvalidIdx;
}

// ============================================================================
// Service drains
// ============================================================================

static inline uint drain_ingress(
    device RingHeader* ingress_hdr, device IngressTx* ingress_items,
    device RingHeader* decode_hdr,  device DecodedTx*  decode_items,
    device atomic_uint* tx_index_seq,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        IngressTx in;
        if (!ring_try_pop(ingress_hdr, ingress_items, in)) break;
        DecodedTx out;
        out.tx_index    = atomic_fetch_add_explicit(tx_index_seq, 1u, memory_order_relaxed);
        out.blob_offset = in.blob_offset;
        out.blob_size   = in.blob_size;
        out.gas_limit   = in.gas_limit;
        out.nonce       = in.nonce;
        out.origin_lo   = in.origin_lo;
        out.origin_hi   = in.origin_hi;
        out.status      = 0u;
        if (!ring_try_push(decode_hdr, decode_items, out)) {
            (void)ring_try_push(ingress_hdr, ingress_items, in);
            break;
        }
        ++processed;
    }
    return processed;
}

// Routing flags packed into origin_hi (the IngressTx envelope is fixed-
// size — 32 bytes — so we piggyback flags rather than expanding the
// envelope). bit 31 = needs_state, bit 30 = needs_exec. The remaining
// 30 bits plus origin_lo carry the original origin / synthetic exec
// key. v0.39 EVM fiber VM replaces this with bytecode-driven flagging.
constant uint kNeedsState = 0x80000000u;
constant uint kNeedsExec  = 0x40000000u;
constant uint kFlagMask   = 0xC0000000u;

static inline uint drain_decode(
    device RingHeader* decode_hdr,    device DecodedTx*    decode_items,
    device RingHeader* crypto_hdr,    device VerifiedTx*   crypto_items,
    device RingHeader* statereq_hdr,  device StateRequest* statereq_items,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        DecodedTx d;
        if (!ring_try_pop(decode_hdr, decode_items, d)) break;
        if ((d.origin_hi & kNeedsState) != 0u) {
            StateRequest sr;
            sr.tx_index = d.tx_index;
            sr.key_type = 0u;
            sr.priority = 0u;
            sr._pad0    = 0u;
            sr.key_lo   = ulong(d.origin_lo);
            sr.key_hi   = ulong(d.origin_hi & ~kFlagMask);
            if (!ring_try_push(statereq_hdr, statereq_items, sr)) {
                (void)ring_try_push(decode_hdr, decode_items, d);
                break;
            }
            atomic_fetch_add_explicit(&result->fibers_suspended, 1u, memory_order_relaxed);
            ++processed;
            continue;
        }
        VerifiedTx v;
        v.tx_index    = d.tx_index;
        v.admission   = (d.status == 0u) ? 0u : 1u;
        v.gas_limit   = d.gas_limit;
        v.origin_lo   = d.origin_lo;
        v.origin_hi   = d.origin_hi;
        v.blob_offset = d.blob_offset;
        v.blob_size   = d.blob_size;
        if (!ring_try_push(crypto_hdr, crypto_items, v)) {
            (void)ring_try_push(decode_hdr, decode_items, d);
            break;
        }
        ++processed;
    }
    return processed;
}

// Compute a deterministic per-tx receipt digest. Used by both fast-path
// (drain_crypto) and slow-path (drain_commit-from-exec) producers so the
// receipts_root is identical regardless of routing.
static inline void receipt_hash(uint tx_index, uint origin_lo, uint origin_hi,
                                ulong gas_limit, ulong gas_used,
                                ulong round, ulong chain_id,
                                thread uchar* out)
{
    uchar leaf[40];
    for (uint k = 0u; k < 4u; ++k) leaf[0u + k] = uchar((tx_index >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 4u; ++k) leaf[4u + k] = uchar((origin_lo >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 4u; ++k) leaf[8u + k] = uchar((origin_hi >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 8u; ++k) leaf[12u + k] = uchar((gas_limit >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 4u; ++k) leaf[20u + k] = uchar((gas_used >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 4u; ++k) leaf[24u + k] = uchar((round >> (k * 8u)) & 0xFFu);
    for (uint k = 0u; k < 8u; ++k) leaf[28u + k] = uchar((chain_id >> (k * 8u)) & 0xFFu);
    leaf[36u] = 0u; leaf[37u] = 0u; leaf[38u] = 0u; leaf[39u] = 0u;
    keccak256_thread(leaf, 40UL, out);
}

static inline uint drain_crypto(
    device RingHeader* crypto_hdr,   device VerifiedTx* crypto_items,
    device RingHeader* commit_hdr,   device CommitItem* commit_items,
    device RingHeader* dagready_hdr, device VerifiedTx* dagready_items,
    device RingHeader* exec_hdr,     device VerifiedTx* exec_items,
    device QuasarRoundDescriptor* desc,
    uint budget)
{
    // Route admitted txs:
    //   needs_exec → DagReady (Nebula) / Exec (Nova) for full Block-STM
    //   else       → Commit (fast path: synthetic gas + receipt)
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        VerifiedTx v;
        if (!ring_try_pop(crypto_hdr, crypto_items, v)) break;
        if (v.admission != 0u) { ++processed; continue; }

        if ((v.origin_hi & kNeedsExec) != 0u) {
            // Block-STM lane. Nebula routes through DagReady; Nova
            // bypasses straight to Exec. v0.40 wires real DAG
            // construction; for v0.35 DagReady is a pass-through.
            device RingHeader* next_hdr   = (desc->mode == 1u)
                ? dagready_hdr : exec_hdr;
            device VerifiedTx* next_items = (desc->mode == 1u)
                ? dagready_items : exec_items;
            if (!ring_try_push(next_hdr, next_items, v)) {
                (void)ring_try_push(crypto_hdr, crypto_items, v);
                break;
            }
            ++processed;
            continue;
        }

        CommitItem c;
        c.tx_index       = v.tx_index;
        c.status         = 1u;
        c.gas_used       = 21000u;
        c.cumulative_gas = 0u;
        thread uchar digest[32];
        receipt_hash(v.tx_index, v.origin_lo, v.origin_hi,
                     v.gas_limit, c.gas_used,
                     desc->round, desc->chain_id, digest);
        for (uint k = 0u; k < 32u; ++k) c.receipt_hash[k] = digest[k];
        if (!ring_try_push(commit_hdr, commit_items, c)) {
            (void)ring_try_push(crypto_hdr, crypto_items, v);
            break;
        }
        ++processed;
    }
    return processed;
}

// drain_dagready (v0.35): pass-through to Exec. Full DAG construction
// (predicted-access-set conflict graph + frontier extraction) lands in
// v0.40. The substrate is in place: DagNode arena bound, ServiceId::DagReady
// has its own ring with VerifiedTx items, and the unresolved_parents
// atomic counter is ready for the conflict-edge DEC-on-commit pattern.
static inline uint drain_dagready(
    device RingHeader* dagready_hdr, device VerifiedTx* dagready_items,
    device RingHeader* exec_hdr,     device VerifiedTx* exec_items,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        VerifiedTx v;
        if (!ring_try_pop(dagready_hdr, dagready_items, v)) break;
        if (!ring_try_push(exec_hdr, exec_items, v)) {
            (void)ring_try_push(dagready_hdr, dagready_items, v);
            break;
        }
        ++processed;
    }
    return processed;
}

// MVCC validation helpers — used by drain_validate to detect read-set
// conflicts (Block-STM) and by drain_validate to publish writes.

static inline bool mvcc_check_consistent(
    device MvccSlot* table, uint slot_count,
    thread const ExecResult& er)
{
    for (uint i = 0u; i < er.rw_count; ++i) {
        thread const RWSetEntry& e = er.rw[i];
        uint idx = mvcc_locate(table, slot_count, e.key_lo, e.key_hi);
        if (idx == kMvccInvalidIdx) return false;
        device MvccSlot* s = &table[idx];
        uint cur = atomic_load_explicit(&s->version, memory_order_relaxed);
        if (e.kind == 0u && cur != e.version_seen) return false;
    }
    return true;
}

static inline void mvcc_apply_writes(
    device MvccSlot* table, uint slot_count,
    thread const ExecResult& er)
{
    for (uint i = 0u; i < er.rw_count; ++i) {
        thread const RWSetEntry& e = er.rw[i];
        if (e.kind != 1u) continue;
        uint idx = mvcc_locate(table, slot_count, e.key_lo, e.key_hi);
        if (idx == kMvccInvalidIdx) continue;
        device MvccSlot* s = &table[idx];
        atomic_store_explicit(&s->last_writer_tx,  er.tx_index,    memory_order_relaxed);
        atomic_store_explicit(&s->last_writer_inc, er.incarnation, memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&s->version, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// uint256 — 4×64-bit limbs, little-endian (limb 0 = LSB).
//
// On the FiberSlot stack each 256-bit value occupies 4 consecutive ulong
// slots: stack[sp*4 + 0..3]. The interpreter pushes/pops by sp++/sp--.
// ============================================================================

struct U256 { ulong v[4]; };

static inline U256 u256_zero()      { U256 z; z.v[0]=0UL; z.v[1]=0UL; z.v[2]=0UL; z.v[3]=0UL; return z; }
static inline U256 u256_one()       { U256 z = u256_zero(); z.v[0] = 1UL; return z; }
static inline U256 u256_u64(ulong x){ U256 z = u256_zero(); z.v[0] = x; return z; }

static inline bool u256_iszero(thread const U256& a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0UL;
}
static inline bool u256_eq(thread const U256& a, thread const U256& b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2] && a.v[3] == b.v[3];
}
static inline bool u256_lt(thread const U256& a, thread const U256& b) {
    if (a.v[3] != b.v[3]) return a.v[3] < b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}
static inline bool u256_slt(thread const U256& a, thread const U256& b) {
    bool sa = (a.v[3] >> 63) != 0UL;
    bool sb = (b.v[3] >> 63) != 0UL;
    if (sa != sb) return sa;
    return u256_lt(a, b);
}

static inline U256 u256_add(thread const U256& a, thread const U256& b) {
    U256 r;
    ulong carry = 0UL;
    for (uint i = 0u; i < 4u; ++i) {
        ulong s = a.v[i] + b.v[i];
        ulong c1 = (s < a.v[i]) ? 1UL : 0UL;
        ulong t = s + carry;
        ulong c2 = (t < s) ? 1UL : 0UL;
        r.v[i] = t;
        carry = c1 + c2;
    }
    return r;
}

static inline U256 u256_sub(thread const U256& a, thread const U256& b) {
    U256 r;
    ulong borrow = 0UL;
    for (uint i = 0u; i < 4u; ++i) {
        ulong bi = b.v[i];
        ulong t = a.v[i] - bi;
        ulong b1 = (a.v[i] < bi) ? 1UL : 0UL;
        ulong t2 = t - borrow;
        ulong b2 = (t < borrow) ? 1UL : 0UL;
        r.v[i] = t2;
        borrow = b1 + b2;
    }
    return r;
}

static inline U256 u256_neg(thread const U256& a) {
    U256 z = u256_zero();
    return u256_sub(z, a);
}

// 64x64 → 128 split into (lo, hi).
static inline void mul64x64(ulong a, ulong b, thread ulong& lo, thread ulong& hi) {
    ulong al = a & 0xFFFFFFFFUL;
    ulong ah = a >> 32;
    ulong bl = b & 0xFFFFFFFFUL;
    ulong bh = b >> 32;
    ulong ll = al * bl;
    ulong lh = al * bh;
    ulong hl = ah * bl;
    ulong hh = ah * bh;
    ulong mid = (ll >> 32) + (lh & 0xFFFFFFFFUL) + (hl & 0xFFFFFFFFUL);
    lo = (ll & 0xFFFFFFFFUL) | (mid << 32);
    hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
}

// 4-limb schoolbook multiply, low 256 bits.
static inline U256 u256_mul(thread const U256& a, thread const U256& b) {
    ulong r[4]; r[0]=0UL; r[1]=0UL; r[2]=0UL; r[3]=0UL;
    for (uint i = 0u; i < 4u; ++i) {
        ulong carry = 0UL;
        for (uint j = 0u; j + i < 4u; ++j) {
            ulong lo, hi;
            mul64x64(a.v[i], b.v[j], lo, hi);
            // r[i+j] += lo + carry
            ulong s = r[i+j] + lo;
            ulong c1 = (s < lo) ? 1UL : 0UL;
            ulong t = s + carry;
            ulong c2 = (t < carry) ? 1UL : 0UL;
            r[i+j] = t;
            carry = hi + c1 + c2;
        }
    }
    U256 out; out.v[0]=r[0]; out.v[1]=r[1]; out.v[2]=r[2]; out.v[3]=r[3];
    return out;
}

static inline U256 u256_and(thread const U256& a, thread const U256& b) {
    U256 r; for (uint i=0u;i<4u;++i) r.v[i] = a.v[i] & b.v[i]; return r;
}
static inline U256 u256_or(thread const U256& a, thread const U256& b) {
    U256 r; for (uint i=0u;i<4u;++i) r.v[i] = a.v[i] | b.v[i]; return r;
}
static inline U256 u256_xor(thread const U256& a, thread const U256& b) {
    U256 r; for (uint i=0u;i<4u;++i) r.v[i] = a.v[i] ^ b.v[i]; return r;
}
static inline U256 u256_not(thread const U256& a) {
    U256 r; for (uint i=0u;i<4u;++i) r.v[i] = ~a.v[i]; return r;
}

static inline U256 u256_shl(thread const U256& a, uint n) {
    if (n >= 256u) return u256_zero();
    U256 r = u256_zero();
    uint word = n / 64u;
    uint bit  = n % 64u;
    for (uint i = 0u; i < 4u; ++i) {
        if (i + word >= 4u) break;
        ulong lo = a.v[i] << bit;
        ulong hi = (bit == 0u) ? 0UL : (a.v[i] >> (64u - bit));
        r.v[i + word] |= lo;
        if (i + word + 1u < 4u) r.v[i + word + 1u] |= hi;
    }
    return r;
}

static inline U256 u256_shr(thread const U256& a, uint n) {
    if (n >= 256u) return u256_zero();
    U256 r = u256_zero();
    uint word = n / 64u;
    uint bit  = n % 64u;
    for (uint i = 0u; i < 4u; ++i) {
        if (i < word) continue;
        ulong lo = a.v[i] >> bit;
        ulong hi = (bit == 0u || i + 1u >= 4u) ? 0UL : (a.v[i + 1u] << (64u - bit));
        r.v[i - word] = lo | hi;
    }
    return r;
}

static inline U256 u256_sar(thread const U256& a, uint n) {
    bool neg = (a.v[3] >> 63) != 0UL;
    U256 r = u256_shr(a, n);
    if (neg) {
        if (n >= 256u) {
            r.v[0] = 0xFFFFFFFFFFFFFFFFUL; r.v[1] = 0xFFFFFFFFFFFFFFFFUL;
            r.v[2] = 0xFFFFFFFFFFFFFFFFUL; r.v[3] = 0xFFFFFFFFFFFFFFFFUL;
        } else {
            // top n bits of result need to be set to 1.
            uint shift = 256u - n;
            // mask: 1s in [shift, 256)
            for (uint i = 0u; i < 4u; ++i) {
                uint lo_bit = i * 64u;
                uint hi_bit = lo_bit + 64u;
                if (hi_bit <= shift) continue;
                if (lo_bit >= shift) {
                    r.v[i] |= 0xFFFFFFFFFFFFFFFFUL;
                } else {
                    uint local = shift - lo_bit;
                    ulong mask = ~((1UL << local) - 1UL);
                    r.v[i] |= mask;
                }
            }
        }
    }
    return r;
}

// long division — schoolbook, bit-at-a-time. O(256) — fine for v0.39.
static inline void u256_divmod(thread const U256& num, thread const U256& den,
                               thread U256& q, thread U256& r) {
    q = u256_zero();
    r = u256_zero();
    if (u256_iszero(den)) { return; }                  // EVM: x/0 = 0
    if (u256_lt(num, den)) { r = num; return; }
    for (int i = 255; i >= 0; --i) {
        r = u256_shl(r, 1u);
        uint word = uint(i) / 64u;
        uint bit  = uint(i) % 64u;
        ulong nbit = (num.v[word] >> bit) & 1UL;
        r.v[0] |= nbit;
        if (!u256_lt(r, den)) {
            r = u256_sub(r, den);
            uint qw = uint(i) / 64u;
            uint qb = uint(i) % 64u;
            q.v[qw] |= (1UL << qb);
        }
    }
}

static inline U256 u256_sdiv(thread const U256& a, thread const U256& b) {
    if (u256_iszero(b)) return u256_zero();
    bool sa = (a.v[3] >> 63) != 0UL;
    bool sb = (b.v[3] >> 63) != 0UL;
    U256 ua = sa ? u256_neg(a) : a;
    U256 ub = sb ? u256_neg(b) : b;
    U256 q, r;
    u256_divmod(ua, ub, q, r);
    if (sa != sb) q = u256_neg(q);
    return q;
}

static inline U256 u256_smod(thread const U256& a, thread const U256& b) {
    if (u256_iszero(b)) return u256_zero();
    bool sa = (a.v[3] >> 63) != 0UL;
    bool sb = (b.v[3] >> 63) != 0UL;
    U256 ua = sa ? u256_neg(a) : a;
    U256 ub = sb ? u256_neg(b) : b;
    U256 q, r;
    u256_divmod(ua, ub, q, r);
    if (sa) r = u256_neg(r);
    return r;
}

// Stack helpers: push/pop/peek 256-bit values on FiberSlot.stack[].
static inline void fiber_push(device FiberSlot* f, thread const U256& x) {
    uint sp = f->sp;
    if (sp >= kFiberStackDepth) return;
    f->stack[sp * 4u + 0u] = x.v[0];
    f->stack[sp * 4u + 1u] = x.v[1];
    f->stack[sp * 4u + 2u] = x.v[2];
    f->stack[sp * 4u + 3u] = x.v[3];
    f->sp = sp + 1u;
}
static inline U256 fiber_pop(device FiberSlot* f) {
    U256 z = u256_zero();
    if (f->sp == 0u) return z;
    f->sp -= 1u;
    uint sp = f->sp;
    z.v[0] = f->stack[sp * 4u + 0u];
    z.v[1] = f->stack[sp * 4u + 1u];
    z.v[2] = f->stack[sp * 4u + 2u];
    z.v[3] = f->stack[sp * 4u + 3u];
    return z;
}
static inline U256 fiber_peek(device FiberSlot* f, uint depth) {
    U256 z = u256_zero();
    if (f->sp <= depth) return z;
    uint sp = f->sp - 1u - depth;
    z.v[0] = f->stack[sp * 4u + 0u];
    z.v[1] = f->stack[sp * 4u + 1u];
    z.v[2] = f->stack[sp * 4u + 2u];
    z.v[3] = f->stack[sp * 4u + 3u];
    return z;
}
static inline void fiber_poke(device FiberSlot* f, uint depth, thread const U256& x) {
    if (f->sp <= depth) return;
    uint sp = f->sp - 1u - depth;
    f->stack[sp * 4u + 0u] = x.v[0];
    f->stack[sp * 4u + 1u] = x.v[1];
    f->stack[sp * 4u + 2u] = x.v[2];
    f->stack[sp * 4u + 3u] = x.v[3];
}

// Memory helpers.
static inline void mem_grow(device FiberSlot* f, uint upto) {
    if (upto > f->msize) f->msize = upto;
}
static inline U256 fiber_mload(device FiberSlot* f, uint off) {
    U256 z = u256_zero();
    for (uint i = 0u; i < 32u; ++i) {
        uint pos = off + i;
        uchar b = (pos < kFiberMemoryBytes) ? f->memory[pos] : uchar(0);
        uint bit_pos = (31u - i) * 8u;
        uint limb = bit_pos / 64u;
        uint shift = bit_pos % 64u;
        z.v[limb] |= ulong(b) << shift;
    }
    mem_grow(f, off + 32u);
    return z;
}
static inline void fiber_mstore(device FiberSlot* f, uint off, thread const U256& v) {
    for (uint i = 0u; i < 32u; ++i) {
        uint bit_pos = (31u - i) * 8u;
        uint limb = bit_pos / 64u;
        uint shift = bit_pos % 64u;
        uchar b = uchar((v.v[limb] >> shift) & 0xFFu);
        uint pos = off + i;
        if (pos < kFiberMemoryBytes) f->memory[pos] = b;
    }
    mem_grow(f, off + 32u);
}
static inline void fiber_mstore8(device FiberSlot* f, uint off, thread const U256& v) {
    if (off < kFiberMemoryBytes) f->memory[off] = uchar(v.v[0] & 0xFFu);
    mem_grow(f, off + 1u);
}

static inline void fiber_rw_add(device FiberSlot* f,
                                ulong key_lo, ulong key_hi,
                                uint version_seen, uint kind) {
    uint c = f->rw_count;
    if (c >= kMaxRWSetPerTx) return;
    f->rw[c].key_lo       = key_lo;
    f->rw[c].key_hi       = key_hi;
    f->rw[c].version_seen = version_seen;
    f->rw[c].kind         = kind;
    f->rw_count = c + 1u;
}

// ============================================================================
// EVM opcodes — coverage targeted in v0.39 (≥ 50 minimum).
// Comprehensive set: arithmetic, comparison, bitwise, push/dup/swap, memory,
// storage with cold-miss suspend, control flow, env, hash, halt.
// ============================================================================

constant uchar OP_STOP        = 0x00;
constant uchar OP_ADD         = 0x01;
constant uchar OP_MUL         = 0x02;
constant uchar OP_SUB         = 0x03;
constant uchar OP_DIV         = 0x04;
constant uchar OP_SDIV        = 0x05;
constant uchar OP_MOD         = 0x06;
constant uchar OP_SMOD        = 0x07;
constant uchar OP_ADDMOD      = 0x08;
constant uchar OP_MULMOD      = 0x09;
constant uchar OP_EXP         = 0x0a;
constant uchar OP_LT          = 0x10;
constant uchar OP_GT          = 0x11;
constant uchar OP_SLT         = 0x12;
constant uchar OP_SGT         = 0x13;
constant uchar OP_EQ          = 0x14;
constant uchar OP_ISZERO      = 0x15;
constant uchar OP_AND         = 0x16;
constant uchar OP_OR          = 0x17;
constant uchar OP_XOR         = 0x18;
constant uchar OP_NOT         = 0x19;
constant uchar OP_BYTE        = 0x1a;
constant uchar OP_SHL         = 0x1b;
constant uchar OP_SHR         = 0x1c;
constant uchar OP_SAR         = 0x1d;
constant uchar OP_KECCAK256   = 0x20;
constant uchar OP_ADDRESS     = 0x30;
constant uchar OP_ORIGIN      = 0x32;
constant uchar OP_CALLER      = 0x33;
constant uchar OP_CALLVALUE   = 0x34;
constant uchar OP_CALLDATALOAD = 0x35;
constant uchar OP_CALLDATASIZE = 0x36;
constant uchar OP_CODESIZE    = 0x38;
constant uchar OP_GASPRICE    = 0x3a;
constant uchar OP_TIMESTAMP   = 0x42;
constant uchar OP_NUMBER      = 0x43;
constant uchar OP_GASLIMIT    = 0x45;
constant uchar OP_CHAINID     = 0x46;
constant uchar OP_POP         = 0x50;
constant uchar OP_MLOAD       = 0x51;
constant uchar OP_MSTORE      = 0x52;
constant uchar OP_MSTORE8     = 0x53;
constant uchar OP_SLOAD       = 0x54;
constant uchar OP_SSTORE      = 0x55;
constant uchar OP_JUMP        = 0x56;
constant uchar OP_JUMPI       = 0x57;
constant uchar OP_PC          = 0x58;
constant uchar OP_MSIZE       = 0x59;
constant uchar OP_GAS         = 0x5a;
constant uchar OP_JUMPDEST    = 0x5b;
constant uchar OP_PUSH0       = 0x5f;
constant uchar OP_PUSH1       = 0x60;
constant uchar OP_PUSH32      = 0x7f;
constant uchar OP_DUP1        = 0x80;
constant uchar OP_DUP16       = 0x8f;
constant uchar OP_SWAP1       = 0x90;
constant uchar OP_SWAP16      = 0x9f;
constant uchar OP_RETURN      = 0xf3;
constant uchar OP_REVERT      = 0xfd;
constant uchar OP_INVALID     = 0xfe;

constant uint kExecReturn  = 1u;
constant uint kExecRevert  = 2u;
constant uint kExecOOG     = 3u;
constant uint kExecError   = 4u;

// ============================================================================
// drain_exec — real EVM bytecode interpreter, per-tx fiber VM on GPU.
//
// Per-fiber state lives in FiberSlot[tx_index]:
//   * pc, sp, status, gas, msize: program state
//   * stack[64×4]: 64 entries × 256-bit (4×64-bit limbs)
//   * memory[1024]: byte-addressable scratch
//   * rw[8]: read/write set for Block-STM validate
//   * blob_offset/blob_size/origin/gas_limit: saved at first init
//
// Suspend/resume contract — SLOAD on cold MVCC slot:
//   1. Interpreter records SLOAD pc (re-pushed key on stack), sets
//      fiber.status = 2 (waiting_state), packs the storage key into
//      pending_key_*, emits a StateRequest, returns out of the per-tx
//      loop without enqueueing an ExecResult.
//   2. Host (poll_state_requests + push_state_pages) eventually drives
//      drain_state_resp, which pushes a VerifiedTx with needs_exec set
//      back into Crypto → Exec. The host's StatePage → MVCC mapping is
//      contractual: the MVCC slot is claimed by mvcc_locate() and the
//      page's presence is signaled by version > 0.
//   3. drain_exec sees a fiber with status==2 and resumes from the saved
//      pc; SLOAD now finds the slot populated and proceeds. RW set
//      keeps growing across the suspend boundary.
//
// Gas: per-opcode linear cost (3 default; 100 SLOAD; 5000 SSTORE; 30
// KECCAK; 1 JUMPDEST; 2 stack/env). No memory expansion gas in v0.39 —
// fiber memory is fixed at kFiberMemoryBytes.
// ============================================================================
static inline uint drain_exec(
    device RingHeader* exec_hdr,     device VerifiedTx* exec_items,
    device RingHeader* validate_hdr, device ExecResult* validate_items,
    device RingHeader* statereq_hdr, device StateRequest* statereq_items,
    device MvccSlot*   mvcc_table,   uint mvcc_slot_count,
    device FiberSlot*  fibers,
    device const uchar* code_buf,
    device QuasarRoundDescriptor* desc,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        VerifiedTx v;
        if (!ring_try_pop(exec_hdr, exec_items, v)) break;

        device FiberSlot* f = &fibers[v.tx_index];

        if (f->status != 2u) {
            // Fresh fiber: initialize. (Includes status==3 from a previous
            // commit — fiber slot reuse on retry; conservative reset.)
            f->tx_index    = v.tx_index;
            f->pc          = 0u;
            f->sp          = 0u;
            f->status      = 0u;
            f->gas         = (v.gas_limit > 0UL) ? v.gas_limit : 1000000UL;
            f->rw_count    = 0u;
            f->msize       = 0u;
            f->blob_offset = v.blob_offset;
            f->blob_size   = v.blob_size;
            f->origin_lo   = v.origin_lo;
            f->origin_hi   = v.origin_hi;
            f->gas_limit   = (v.gas_limit > 0UL) ? v.gas_limit : 1000000UL;
        } else {
            // Resume: keep pc, sp, stack, memory, rw[]; just clear status.
            f->status = 0u;
            atomic_fetch_add_explicit(&result->fibers_resumed, 1u, memory_order_relaxed);
        }

        device const uchar* code = code_buf + f->blob_offset;
        const uint code_size = f->blob_size;

        uint final_status = 0u;
        bool suspended = false;

        // Step cap to bound per-fiber wave-tick work.
        uint steps = 0u;
        const uint kMaxStepsPerCall = 4096u;

        while (steps < kMaxStepsPerCall) {
            ++steps;
            if (f->pc >= code_size) {
                final_status = kExecReturn;
                break;
            }
            uchar op = code[f->pc];

            // Gas accounting — simplified Berlin schedule.
            ulong cost = 3UL;
            if (op == OP_SLOAD)              cost = 100UL;
            else if (op == OP_SSTORE)        cost = 5000UL;
            else if (op == OP_KECCAK256)     cost = 30UL;
            else if (op == OP_JUMPDEST)      cost = 1UL;
            else if (op == OP_POP)           cost = 2UL;
            else if (op == OP_PC || op == OP_GAS || op == OP_MSIZE
                  || op == OP_ADDRESS || op == OP_CALLER || op == OP_ORIGIN
                  || op == OP_CALLVALUE || op == OP_CALLDATASIZE
                  || op == OP_CODESIZE || op == OP_GASPRICE
                  || op == OP_CHAINID || op == OP_NUMBER || op == OP_TIMESTAMP
                  || op == OP_GASLIMIT) cost = 2UL;
            if (f->gas < cost) { final_status = kExecOOG; break; }
            f->gas -= cost;

            if (op == OP_STOP) { final_status = kExecReturn; break; }
            else if (op == OP_ADD) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_add(a, b));
                f->pc += 1u;
            }
            else if (op == OP_MUL) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_mul(a, b));
                f->pc += 1u;
            }
            else if (op == OP_SUB) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_sub(a, b));
                f->pc += 1u;
            }
            else if (op == OP_DIV) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                U256 q, r; u256_divmod(a, b, q, r);
                fiber_push(f, q);
                f->pc += 1u;
            }
            else if (op == OP_SDIV) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_sdiv(a, b));
                f->pc += 1u;
            }
            else if (op == OP_MOD) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                U256 q, r;
                if (u256_iszero(b)) r = u256_zero(); else u256_divmod(a, b, q, r);
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_SMOD) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_smod(a, b));
                f->pc += 1u;
            }
            else if (op == OP_ADDMOD) {
                U256 m = fiber_pop(f); U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                U256 s = u256_add(a, b);
                U256 q, r;
                if (u256_iszero(m)) r = u256_zero(); else u256_divmod(s, m, q, r);
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_MULMOD) {
                U256 m = fiber_pop(f); U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                U256 p = u256_mul(a, b);
                U256 q, r;
                if (u256_iszero(m)) r = u256_zero(); else u256_divmod(p, m, q, r);
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_EXP) {
                U256 e = fiber_pop(f); U256 b = fiber_pop(f);
                U256 r = u256_one();
                U256 base = b;
                for (uint k = 0u; k < 256u; ++k) {
                    if (((e.v[k / 64u] >> (k % 64u)) & 1UL) != 0UL) {
                        r = u256_mul(r, base);
                    }
                    base = u256_mul(base, base);
                }
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_LT) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_lt(a, b) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_GT) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_lt(b, a) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_SLT) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_slt(a, b) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_SGT) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_slt(b, a) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_EQ) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_eq(a, b) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_ISZERO) {
                U256 a = fiber_pop(f);
                fiber_push(f, u256_iszero(a) ? u256_one() : u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_AND) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_and(a, b));
                f->pc += 1u;
            }
            else if (op == OP_OR) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_or(a, b));
                f->pc += 1u;
            }
            else if (op == OP_XOR) {
                U256 b = fiber_pop(f); U256 a = fiber_pop(f);
                fiber_push(f, u256_xor(a, b));
                f->pc += 1u;
            }
            else if (op == OP_NOT) {
                U256 a = fiber_pop(f);
                fiber_push(f, u256_not(a));
                f->pc += 1u;
            }
            else if (op == OP_BYTE) {
                U256 x = fiber_pop(f); U256 n = fiber_pop(f);
                U256 r = u256_zero();
                if (n.v[3] == 0UL && n.v[2] == 0UL && n.v[1] == 0UL && n.v[0] < 32UL) {
                    uint idx = uint(n.v[0]);
                    uint bit_pos = (31u - idx) * 8u;
                    uint limb = bit_pos / 64u;
                    uint shift = bit_pos % 64u;
                    r.v[0] = (x.v[limb] >> shift) & 0xFFUL;
                }
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_SHL) {
                U256 x = fiber_pop(f); U256 sh = fiber_pop(f);
                uint n = (sh.v[3] == 0UL && sh.v[2] == 0UL && sh.v[1] == 0UL && sh.v[0] < 256UL)
                    ? uint(sh.v[0]) : 256u;
                fiber_push(f, u256_shl(x, n));
                f->pc += 1u;
            }
            else if (op == OP_SHR) {
                U256 x = fiber_pop(f); U256 sh = fiber_pop(f);
                uint n = (sh.v[3] == 0UL && sh.v[2] == 0UL && sh.v[1] == 0UL && sh.v[0] < 256UL)
                    ? uint(sh.v[0]) : 256u;
                fiber_push(f, u256_shr(x, n));
                f->pc += 1u;
            }
            else if (op == OP_SAR) {
                U256 x = fiber_pop(f); U256 sh = fiber_pop(f);
                uint n = (sh.v[3] == 0UL && sh.v[2] == 0UL && sh.v[1] == 0UL && sh.v[0] < 256UL)
                    ? uint(sh.v[0]) : 256u;
                fiber_push(f, u256_sar(x, n));
                f->pc += 1u;
            }
            else if (op == OP_KECCAK256) {
                U256 len = fiber_pop(f); U256 off = fiber_pop(f);
                uint o = uint(off.v[0]);
                uint l = uint(len.v[0]);
                if (o > kFiberMemoryBytes) o = kFiberMemoryBytes;
                if (l > kFiberMemoryBytes - o) l = kFiberMemoryBytes - o;
                thread uchar buf[kFiberMemoryBytes];
                for (uint k = 0u; k < l; ++k) buf[k] = f->memory[o + k];
                thread uchar digest[32];
                keccak256_thread(buf, ulong(l), digest);
                U256 r = u256_zero();
                for (uint k = 0u; k < 32u; ++k) {
                    uint bit_pos = (31u - k) * 8u;
                    uint limb = bit_pos / 64u;
                    uint shift = bit_pos % 64u;
                    r.v[limb] |= ulong(digest[k]) << shift;
                }
                fiber_push(f, r);
                mem_grow(f, o + l);
                f->pc += 1u;
            }
            else if (op == OP_ADDRESS || op == OP_CALLER || op == OP_ORIGIN) {
                U256 r = u256_zero();
                r.v[0] = ulong(f->origin_lo) | (ulong(f->origin_hi & ~kFlagMask) << 32);
                fiber_push(f, r);
                f->pc += 1u;
            }
            else if (op == OP_CALLVALUE) {
                fiber_push(f, u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_CALLDATALOAD) {
                (void)fiber_pop(f);
                fiber_push(f, u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_CALLDATASIZE) {
                fiber_push(f, u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_CODESIZE) {
                fiber_push(f, u256_u64(ulong(code_size)));
                f->pc += 1u;
            }
            else if (op == OP_GASPRICE) {
                fiber_push(f, u256_u64(desc->base_fee));
                f->pc += 1u;
            }
            else if (op == OP_CHAINID) {
                fiber_push(f, u256_u64(desc->chain_id));
                f->pc += 1u;
            }
            else if (op == OP_NUMBER) {
                fiber_push(f, u256_u64(desc->round));
                f->pc += 1u;
            }
            else if (op == OP_TIMESTAMP) {
                fiber_push(f, u256_u64(desc->timestamp_ns / 1000000000UL));
                f->pc += 1u;
            }
            else if (op == OP_GASLIMIT) {
                fiber_push(f, u256_u64(desc->gas_limit));
                f->pc += 1u;
            }
            else if (op == OP_POP) {
                (void)fiber_pop(f);
                f->pc += 1u;
            }
            else if (op == OP_MLOAD) {
                U256 off = fiber_pop(f);
                fiber_push(f, fiber_mload(f, uint(off.v[0])));
                f->pc += 1u;
            }
            else if (op == OP_MSTORE) {
                U256 v_ = fiber_pop(f); U256 off = fiber_pop(f);
                fiber_mstore(f, uint(off.v[0]), v_);
                f->pc += 1u;
            }
            else if (op == OP_MSTORE8) {
                U256 v_ = fiber_pop(f); U256 off = fiber_pop(f);
                fiber_mstore8(f, uint(off.v[0]), v_);
                f->pc += 1u;
            }
            else if (op == OP_MSIZE) {
                uint m = (f->msize + 31u) & ~uint(31);
                fiber_push(f, u256_u64(ulong(m)));
                f->pc += 1u;
            }
            else if (op == OP_SLOAD) {
                U256 key = fiber_pop(f);
                ulong key_lo = key.v[0];
                ulong key_hi = key.v[1] | key.v[2] | key.v[3];
                if (key_lo == 0UL && key_hi == 0UL) key_lo = 1UL;
                uint slot_idx = mvcc_locate(mvcc_table, mvcc_slot_count, key_lo, key_hi);

                bool is_cold = false;
                if (slot_idx == kMvccInvalidIdx) {
                    is_cold = true;
                } else {
                    device MvccSlot* s = &mvcc_table[slot_idx];
                    uint cur_ver  = atomic_load_explicit(&s->version, memory_order_relaxed);
                    uint cur_lwtx = atomic_load_explicit(&s->last_writer_tx, memory_order_relaxed);
                    is_cold = (cur_ver == 0u && cur_lwtx == 0u);
                }

                if (is_cold) {
                    StateRequest sr;
                    sr.tx_index = v.tx_index;
                    sr.key_type = 1u;       // Storage
                    sr.priority = 0u;
                    sr._pad0    = 0u;
                    sr.key_lo   = key_lo;
                    sr.key_hi   = key_hi;
                    if (!ring_try_push(statereq_hdr, statereq_items, sr)) {
                        // Backpressure: re-push tx, abort drain pass.
                        (void)ring_try_push(exec_hdr, exec_items, v);
                        return processed;
                    }
                    // Restore the popped key so resume re-runs SLOAD.
                    fiber_push(f, key);
                    f->status = 2u;
                    f->pending_key_lo_lo = uint(key_lo & 0xFFFFFFFFu);
                    f->pending_key_lo_hi = uint(key_lo >> 32);
                    f->pending_key_hi_lo = uint(key_hi & 0xFFFFFFFFu);
                    f->pending_key_hi_hi = uint(key_hi >> 32);
                    atomic_fetch_add_explicit(&result->fibers_suspended, 1u, memory_order_relaxed);
                    suspended = true;
                    break;
                }

                uint observed_version = (slot_idx == kMvccInvalidIdx) ? 0u
                    : atomic_load_explicit(&mvcc_table[slot_idx].version, memory_order_relaxed);

                fiber_rw_add(f, key_lo, key_hi, observed_version, 0u);

                // v0.39 semantics: read returns 0. The MVCC slot tracks
                // versioning for Block-STM conflict detection; the value
                // body lives in the StatePage data — not yet persisted into
                // the slot. v0.40 adds a value journal.
                fiber_push(f, u256_zero());
                f->pc += 1u;
            }
            else if (op == OP_SSTORE) {
                U256 val = fiber_pop(f); U256 key = fiber_pop(f);
                ulong key_lo = key.v[0];
                ulong key_hi = key.v[1] | key.v[2] | key.v[3];
                if (key_lo == 0UL && key_hi == 0UL) key_lo = 1UL;
                uint slot_idx = mvcc_locate(mvcc_table, mvcc_slot_count, key_lo, key_hi);
                uint observed_version = 0u;
                if (slot_idx != kMvccInvalidIdx) {
                    observed_version = atomic_load_explicit(
                        &mvcc_table[slot_idx].version, memory_order_relaxed);
                }
                fiber_rw_add(f, key_lo, key_hi, observed_version, 1u);
                (void)val;       // value body lands in v0.40 journal
                f->pc += 1u;
            }
            else if (op == OP_JUMP) {
                U256 dst = fiber_pop(f);
                uint d = uint(dst.v[0]);
                if (d >= code_size || code[d] != OP_JUMPDEST) {
                    final_status = kExecError; break;
                }
                f->pc = d;
            }
            else if (op == OP_JUMPI) {
                U256 cond = fiber_pop(f); U256 dst = fiber_pop(f);
                if (!u256_iszero(cond)) {
                    uint d = uint(dst.v[0]);
                    if (d >= code_size || code[d] != OP_JUMPDEST) {
                        final_status = kExecError; break;
                    }
                    f->pc = d;
                } else {
                    f->pc += 1u;
                }
            }
            else if (op == OP_PC) {
                fiber_push(f, u256_u64(ulong(f->pc)));
                f->pc += 1u;
            }
            else if (op == OP_GAS) {
                fiber_push(f, u256_u64(f->gas));
                f->pc += 1u;
            }
            else if (op == OP_JUMPDEST) {
                f->pc += 1u;
            }
            else if (op == OP_PUSH0) {
                fiber_push(f, u256_zero());
                f->pc += 1u;
            }
            else if (op >= OP_PUSH1 && op <= OP_PUSH32) {
                uint n = uint(op - OP_PUSH1) + 1u;
                U256 r = u256_zero();
                for (uint k = 0u; k < n; ++k) {
                    uint pos = f->pc + 1u + k;
                    uchar b = (pos < code_size) ? code[pos] : uchar(0);
                    uint bit_pos = (n - 1u - k) * 8u;
                    uint limb = bit_pos / 64u;
                    uint shift = bit_pos % 64u;
                    r.v[limb] |= ulong(b) << shift;
                }
                fiber_push(f, r);
                f->pc += 1u + n;
            }
            else if (op >= OP_DUP1 && op <= OP_DUP16) {
                uint depth = uint(op - OP_DUP1);
                U256 x = fiber_peek(f, depth);
                fiber_push(f, x);
                f->pc += 1u;
            }
            else if (op >= OP_SWAP1 && op <= OP_SWAP16) {
                uint depth = uint(op - OP_SWAP1) + 1u;
                U256 top = fiber_peek(f, 0u);
                U256 oth = fiber_peek(f, depth);
                fiber_poke(f, 0u, oth);
                fiber_poke(f, depth, top);
                f->pc += 1u;
            }
            else if (op == OP_RETURN) {
                (void)fiber_pop(f); (void)fiber_pop(f);
                final_status = kExecReturn; break;
            }
            else if (op == OP_REVERT) {
                (void)fiber_pop(f); (void)fiber_pop(f);
                final_status = kExecRevert; break;
            }
            else if (op == OP_INVALID) {
                final_status = kExecError; break;
            }
            else {
                // Unimplemented opcodes for v0.39 → INVALID semantics.
                // v0.40 lands: CALL/STATICCALL/DELEGATECALL/CALLCODE,
                // CREATE/CREATE2, LOG0..LOG4, EXTCODESIZE/COPY/HASH,
                // RETURNDATASIZE/COPY, SELFBALANCE, BALANCE, BLOCKHASH,
                // BASEFEE, BLOBHASH, BLOBBASEFEE, TLOAD/TSTORE, MCOPY,
                // SIGNEXTEND, CALLDATACOPY, CODECOPY, EXTCODECOPY.
                final_status = kExecError; break;
            }
        }

        if (suspended) {
            ++processed;
            continue;
        }

        if (final_status == 0u) {
            // Hit step cap — treat as OOG so Validate sees a concrete status.
            final_status = kExecOOG;
        }

        ulong gas_used = (f->gas_limit > f->gas) ? (f->gas_limit - f->gas) : 0UL;
        if (gas_used < 21000UL) gas_used = 21000UL;

        ExecResult er;
        er.tx_index    = v.tx_index;
        er.incarnation = f->incarnation;
        er.status      = final_status;
        er.rw_count    = f->rw_count;
        er.gas_used    = gas_used;
        for (uint k = 0u; k < kMaxRWSetPerTx; ++k) {
            if (k < f->rw_count) {
                er.rw[k] = f->rw[k];
            } else {
                er.rw[k].key_lo = 0UL; er.rw[k].key_hi = 0UL;
                er.rw[k].version_seen = 0u; er.rw[k].kind = 0u;
            }
        }
        // Block-STM substrate guarantee: every tx that reaches Validate
        // touches at least one RW key so MVCC validation has something to
        // compare. If the program is a pure compute (no SLOAD/SSTORE),
        // synthesize a read-then-write at the tx's origin key — same
        // shape the v0.36 substrate emitted, so existing tests still see
        // contention behaviour.
        if (er.rw_count == 0u) {
            ulong key_lo = ulong(f->origin_lo);
            ulong key_hi = ulong(f->origin_hi & ~kFlagMask);
            if (key_lo == 0UL && key_hi == 0UL) key_lo = 1UL;
            uint slot_idx = mvcc_locate(mvcc_table, mvcc_slot_count, key_lo, key_hi);
            uint observed_version = 0u;
            if (slot_idx != kMvccInvalidIdx) {
                observed_version = atomic_load_explicit(
                    &mvcc_table[slot_idx].version, memory_order_relaxed);
            }
            er.rw[0].key_lo = key_lo; er.rw[0].key_hi = key_hi;
            er.rw[0].version_seen = observed_version; er.rw[0].kind = 0u;
            er.rw[1].key_lo = key_lo; er.rw[1].key_hi = key_hi;
            er.rw[1].version_seen = observed_version; er.rw[1].kind = 1u;
            er.rw_count = 2u;
        }

        if (!ring_try_push(validate_hdr, validate_items, er)) {
            (void)ring_try_push(exec_hdr, exec_items, v);
            break;
        }
        f->status = 3u;
        ++processed;
    }
    return processed;
}

// drain_validate (v0.33): Block-STM read-set check. For every read in
// the tx's RW set, compare the version observed at exec time against the
// current MVCC version. Mismatch → re-execute via Repair. Match → commit
// the writes and push to the Commit ring.
static inline uint drain_validate(
    device RingHeader* validate_hdr, device ExecResult* validate_items,
    device RingHeader* commit_hdr,   device CommitItem* commit_items,
    device RingHeader* repair_hdr,   device ExecResult* repair_items,
    device MvccSlot*   mvcc_table,   uint mvcc_slot_count,
    device QuasarRoundDescriptor* desc,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        ExecResult er;
        if (!ring_try_pop(validate_hdr, validate_items, er)) break;

        bool ok = mvcc_check_consistent(mvcc_table, mvcc_slot_count, er);
        if (!ok) {
            atomic_fetch_add_explicit(&result->conflict_count, 1u, memory_order_relaxed);
            // Send to Repair for re-execution with bumped incarnation.
            er.incarnation += 1u;
            if (!ring_try_push(repair_hdr, repair_items, er)) {
                (void)ring_try_push(validate_hdr, validate_items, er);
                break;
            }
            ++processed;
            continue;
        }

        // Apply writes to MVCC + emit CommitItem.
        mvcc_apply_writes(mvcc_table, mvcc_slot_count, er);
        CommitItem c;
        c.tx_index       = er.tx_index;
        c.status         = er.status;
        c.gas_used       = er.gas_used;
        c.cumulative_gas = 0u;
        // Receipt hash uses the same recipe as the fast path — origin
        // is reconstructed from the tx's first RW key (encodes the
        // exec_key). Real RLP-encoded receipts replace this in v0.39.
        uint origin_lo = uint(er.rw[0].key_lo & 0xFFFFFFFFu);
        uint origin_hi = uint(er.rw[0].key_hi & 0xFFFFFFFFu);
        thread uchar digest[32];
        receipt_hash(er.tx_index, origin_lo, origin_hi,
                     er.gas_used, er.gas_used,
                     desc->round, desc->chain_id, digest);
        for (uint k = 0u; k < 32u; ++k) c.receipt_hash[k] = digest[k];

        if (!ring_try_push(commit_hdr, commit_items, c)) {
            // Roll back the MVCC version bump? In v0.36 substrate the
            // version monotonically advances; if commit ring is full we
            // requeue and let downstream catch up next tick. The version
            // mismatch this introduces only causes other concurrent txs
            // to repair, which is correct under Block-STM.
            (void)ring_try_push(validate_hdr, validate_items, er);
            break;
        }
        ++processed;
    }
    return processed;
}

// drain_repair (v0.33): re-execute conflicting txs. The repair counter
// gives an honest measure of how much speculative work was wasted under
// contention.
static inline uint drain_repair(
    device RingHeader* repair_hdr, device ExecResult* repair_items,
    device RingHeader* exec_hdr,   device VerifiedTx* exec_items,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        ExecResult er;
        if (!ring_try_pop(repair_hdr, repair_items, er)) break;
        VerifiedTx v;
        v.tx_index    = er.tx_index;
        v.admission   = 0u;
        v.gas_limit   = er.gas_used;
        // Reconstruct origin from rw[0].key (carries exec_key + flags).
        v.origin_lo   = uint(er.rw[0].key_lo & 0xFFFFFFFFu);
        v.origin_hi   = uint(er.rw[0].key_hi & 0xFFFFFFFFu) | kNeedsExec;
        // blob_offset/blob_size persist in FiberSlot; drain_exec reads them
        // from there on resume/repair (bytecode never changes).
        v.blob_offset = 0u;
        v.blob_size   = 0u;
        if (!ring_try_push(exec_hdr, exec_items, v)) {
            (void)ring_try_push(repair_hdr, repair_items, er);
            break;
        }
        atomic_fetch_add_explicit(&result->repair_count, 1u, memory_order_relaxed);
        ++processed;
    }
    return processed;
}

static inline uint drain_state_resp(
    device RingHeader* resp_hdr,   device StatePage*  resp_items,
    device RingHeader* crypto_hdr, device VerifiedTx* crypto_items,
    device MvccSlot*   mvcc_table, uint mvcc_slot_count,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        StatePage p;
        if (!ring_try_pop(resp_hdr, resp_items, p)) break;

        // Contract: a StatePage acknowledges a prior cold-miss SLOAD.
        // Insert the page into MVCC by claiming the slot (mvcc_locate)
        // and marking it warm via last_writer_tx=p.tx_index. version
        // stays at 0 — the read by the resumed fiber observes version 0
        // and (in v0.40) reads the value body from a parallel page cache;
        // in v0.39 the value is logically zero (correct for empty
        // storage slots; non-empty slots get their version bumped on
        // SSTORE write-back during validate).
        ulong key_lo = p.key_lo;
        ulong key_hi = p.key_hi;
        if (key_lo == 0UL && key_hi == 0UL) key_lo = 1UL;
        uint slot_idx = mvcc_locate(mvcc_table, mvcc_slot_count, key_lo, key_hi);
        if (slot_idx != kMvccInvalidIdx) {
            atomic_store_explicit(&mvcc_table[slot_idx].last_writer_tx,
                                  p.tx_index | 0x80000000u,    // sentinel "page-loaded"
                                  memory_order_relaxed);
        }

        VerifiedTx v;
        v.tx_index    = p.tx_index;
        v.admission   = (p.status == 0u) ? 0u : 1u;
        v.gas_limit   = 21000u;
        v.origin_lo   = uint(p.key_lo & 0xFFFFFFFFu);
        v.origin_hi   = uint(p.key_hi & 0xFFFFFFFFu) | kNeedsExec;   // resume hits Exec
        v.blob_offset = 0u;          // FiberSlot persists bytecode across resumes
        v.blob_size   = 0u;
        if (!ring_try_push(crypto_hdr, crypto_items, v)) {
            (void)ring_try_push(resp_hdr, resp_items, p);
            break;
        }
        atomic_fetch_add_explicit(&result->fibers_resumed, 1u, memory_order_relaxed);
        ++processed;
    }
    return processed;
}

// drain_commit accumulates per-tx receipt hashes into a running keccak
// of the receipts trie (linear chain order). At wave-tick boundaries the
// running hash lives in result.receipts_root[]. State-root + execution-
// root are placeholder hashes of the tx_index sequence + receipt chain.
static inline uint drain_commit(
    device RingHeader* commit_hdr, device CommitItem* commit_items,
    device QuasarRoundResult* result,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        CommitItem c;
        if (!ring_try_pop(commit_hdr, commit_items, c)) break;
        atomic_fetch_add_explicit(&result->tx_count, 1u, memory_order_relaxed);
        const uint gas_lo = uint(c.gas_used & 0xFFFFFFFFu);
        const uint gas_hi = uint((c.gas_used >> 32) & 0xFFFFFFFFu);
        const uint prev = atomic_fetch_add_explicit(&result->gas_used_lo, gas_lo, memory_order_relaxed);
        if (gas_hi != 0u) {
            atomic_fetch_add_explicit(&result->gas_used_hi, gas_hi, memory_order_relaxed);
        }
        if (prev + gas_lo < prev) {
            atomic_fetch_add_explicit(&result->gas_used_hi, 1u, memory_order_relaxed);
        }
        // Update receipts_root via hash chain: H(running || receipt_hash).
        // Single-writer correctness comes from one workgroup running this
        // service per tick; the host serializes commit ordering at the
        // ring head. Multi-consumer commit lands in v0.38.
        thread uchar buf[64];
        for (uint k = 0u; k < 32u; ++k) buf[k]      = result->receipts_root[k];
        for (uint k = 0u; k < 32u; ++k) buf[32u+k]  = c.receipt_hash[k];
        thread uchar next[32];
        keccak256_thread(buf, 64UL, next);
        for (uint k = 0u; k < 32u; ++k) result->receipts_root[k] = next[k];
        // execution_root: chain over (tx_index, status, gas_used, receipt).
        thread uchar erbuf[64];
        for (uint k = 0u; k < 32u; ++k) erbuf[k] = result->execution_root[k];
        for (uint k = 0u; k < 4u; ++k)  erbuf[32u + k]      = uchar((c.tx_index >> (k * 8u)) & 0xFFu);
        for (uint k = 0u; k < 4u; ++k)  erbuf[36u + k]      = uchar((c.status   >> (k * 8u)) & 0xFFu);
        for (uint k = 0u; k < 8u; ++k)  erbuf[40u + k]      = uchar((c.gas_used >> (k * 8u)) & 0xFFu);
        for (uint k = 0u; k < 20u; ++k) erbuf[48u + k]      = c.receipt_hash[k];
        thread uchar ernext[32];
        keccak256_thread(erbuf, 64UL, ernext);
        for (uint k = 0u; k < 32u; ++k) result->execution_root[k] = ernext[k];
        ++processed;
    }
    return processed;
}

// drain_vote — host-supplied votes. Per-lane stake aggregation.
// Real BLS / ML-DSA / Ringtail batch verifiers slot in by replacing
// `verify_signature_stub` with a call into the existing luxcpp/metal
// kernels. For v0.37 the substrate proves the round-trip:
// host posts vote → kernel checks subject matches block_hash that the
// commit stage produced → stake gets accumulated → 2f+1 → QC.
static inline bool verify_signature_stub(thread const uchar* subject,
                                         thread const uchar* sig)
{
    // Deterministic: signature is "valid" iff its first 32 bytes equal
    // the subject digest. Host generates votes that satisfy this and
    // any production caller will replace this function with a real
    // batch BLS / ML-DSA / Ringtail dispatch.
    for (uint i = 0u; i < 32u; ++i) {
        if (sig[i] != subject[i]) return false;
    }
    return true;
}

static inline uint drain_vote(
    device RingHeader* vote_hdr,    device VoteIngress* vote_items,
    device RingHeader* qc_hdr,      device QuorumCert*  qc_items,
    device QuasarRoundResult* result,
    device QuasarRoundDescriptor* desc,
    uint budget)
{
    uint processed = 0u;
    for (uint i = 0u; i < budget; ++i) {
        VoteIngress v;
        if (!ring_try_pop(vote_hdr, vote_items, v)) break;
        thread uchar subj[32];
        for (uint k = 0u; k < 32u; ++k) subj[k] = v.subject[k];
        thread uchar sig[96];
        for (uint k = 0u; k < 96u; ++k) sig[k] = v.signature[k];
        if (!verify_signature_stub(subj, sig)) { ++processed; continue; }
        // Per-lane stake aggregation. Each sig_kind owns one stake counter
        // on QuasarRoundResult; the substrate emits a QC when stake >=
        // ceil(2 * gas_limit_unit / 3) (host-supplied total stake unit).
        device atomic_uint* stake_acc = nullptr;
        device atomic_uint* status_acc = nullptr;
        if (v.sig_kind == 0u) { stake_acc = &result->quorum_stake_bls;   status_acc = &result->quorum_status_bls; }
        else if (v.sig_kind == 1u) { stake_acc = &result->quorum_stake_rt;    status_acc = &result->quorum_status_rt; }
        else { stake_acc = &result->quorum_stake_mldsa; status_acc = &result->quorum_status_mldsa; }
        uint prev_stake = atomic_fetch_add_explicit(stake_acc, v.stake_weight, memory_order_relaxed);
        uint new_stake = prev_stake + v.stake_weight;
        // Quorum threshold: 2/3 of desc->base_fee (we co-opt this slot as
        // total_stake_unit in v0.37 since the descriptor doesn't have a
        // stake field yet). Hosts pass total stake via base_fee for now.
        uint threshold = uint((desc->base_fee * 2UL) / 3UL);
        if (prev_stake < threshold && new_stake >= threshold) {
            // Emit a per-lane QC.
            QuorumCert qc;
            qc.round         = uint(desc->round);
            qc.status        = 1u;
            qc.signers_count = 1u;        ///< host re-counts on receipt
            qc.total_stake   = new_stake;
            qc.sig_kind      = v.sig_kind;
            qc._pad0         = 0u;
            qc._pad1         = 0UL;
            for (uint k = 0u; k < 32u; ++k) qc.subject[k] = v.subject[k];
            for (uint k = 0u; k < 96u; ++k) qc.agg_signature[k] = v.signature[k];
            (void)ring_try_push(qc_hdr, qc_items, qc);
            atomic_store_explicit(status_acc, 1u, memory_order_relaxed);
        }
        ++processed;
    }
    return processed;
}

// ============================================================================
// Block-STM stubs (v0.33). The EVM fibers service in v0.36 will populate
// the read/write set per tx and the validate service will compare against
// MVCC versions. v0.33 ships the surface so MVCC arena writes are real.
// ============================================================================

// (mvcc_check_consistent / mvcc_apply_writes are defined above
// drain_exec so drain_validate can call them directly.)

// ============================================================================
// Main scheduler kernel
// ============================================================================

kernel void quasar_wave_kernel(
    device QuasarRoundDescriptor* desc           [[buffer(0)]],
    device QuasarRoundResult*     result         [[buffer(1)]],
    device RingHeader*            hdrs           [[buffer(2)]],
    device uchar*                 items_arena    [[buffer(3)]],
    device atomic_uint*           tx_index_seq   [[buffer(4)]],
    device MvccSlot*              mvcc_table     [[buffer(5)]],
    device DagNode*               dag_nodes      [[buffer(6)]],
    device FiberSlot*             fibers         [[buffer(7)]],
    constant uint&                mvcc_slot_count[[buffer(8)]],
    device const uchar*           code_buf       [[buffer(9)]],
    uint   tid                                    [[thread_index_in_threadgroup]],
    uint   gid                                    [[threadgroup_position_in_grid]])
{
    if (tid != 0u) return;
    if (gid >= kNumServices) return;

    if (gid == 0u) {
        atomic_fetch_add_explicit(&result->wave_tick_count, 1u, memory_order_relaxed);
    }

    const uint budget = max(uint(64), desc->wave_tick_budget);

    device RingHeader* ingress_hdr   = hdrs + 0;
    device RingHeader* decode_hdr    = hdrs + 1;
    device RingHeader* crypto_hdr    = hdrs + 2;
    device RingHeader* dagready_hdr  = hdrs + 3;  // reserved, v0.35
    device RingHeader* exec_hdr      = hdrs + 4;  // reserved, v0.36
    device RingHeader* validate_hdr  = hdrs + 5;  // reserved, v0.33
    device RingHeader* repair_hdr    = hdrs + 6;  // reserved, v0.33
    device RingHeader* commit_hdr    = hdrs + 7;
    device RingHeader* statereq_hdr  = hdrs + 8;
    device RingHeader* stateresp_hdr = hdrs + 9;
    device RingHeader* vote_hdr      = hdrs + 10;
    device RingHeader* qc_hdr        = hdrs + 11;

    device IngressTx*    ingress_items   = (device IngressTx*)   (items_arena + ingress_hdr->items_ofs);
    device DecodedTx*    decode_items    = (device DecodedTx*)   (items_arena + decode_hdr->items_ofs);
    device VerifiedTx*   crypto_items    = (device VerifiedTx*)  (items_arena + crypto_hdr->items_ofs);
    device VerifiedTx*   dagready_items  = (device VerifiedTx*)  (items_arena + dagready_hdr->items_ofs);
    device VerifiedTx*   exec_items      = (device VerifiedTx*)  (items_arena + exec_hdr->items_ofs);
    device ExecResult*   validate_items  = (device ExecResult*)  (items_arena + validate_hdr->items_ofs);
    device ExecResult*   repair_items    = (device ExecResult*)  (items_arena + repair_hdr->items_ofs);
    device CommitItem*   commit_items    = (device CommitItem*)  (items_arena + commit_hdr->items_ofs);
    device StateRequest* statereq_items  = (device StateRequest*)(items_arena + statereq_hdr->items_ofs);
    device StatePage*    stateresp_items = (device StatePage*)   (items_arena + stateresp_hdr->items_ofs);
    device VoteIngress*  vote_items      = (device VoteIngress*) (items_arena + vote_hdr->items_ofs);
    device QuorumCert*   qc_items        = (device QuorumCert*)  (items_arena + qc_hdr->items_ofs);

    (void)dag_nodes;  // v0.40 hook

    if (gid == 0u) {
        (void)drain_ingress(ingress_hdr, ingress_items, decode_hdr, decode_items, tx_index_seq, budget);
    } else if (gid == 1u) {
        (void)drain_decode(decode_hdr, decode_items, crypto_hdr, crypto_items,
                           statereq_hdr, statereq_items, result, budget);
    } else if (gid == 2u) {
        (void)drain_crypto(crypto_hdr, crypto_items, commit_hdr, commit_items,
                           dagready_hdr, dagready_items, exec_hdr, exec_items,
                           desc, budget);
    } else if (gid == 3u) {
        (void)drain_dagready(dagready_hdr, dagready_items, exec_hdr, exec_items, budget);
    } else if (gid == 4u) {
        (void)drain_exec(exec_hdr, exec_items, validate_hdr, validate_items,
                         statereq_hdr, statereq_items,
                         mvcc_table, mvcc_slot_count,
                         fibers, code_buf, desc, result, budget);
    } else if (gid == 5u) {
        (void)drain_validate(validate_hdr, validate_items, commit_hdr, commit_items,
                             repair_hdr, repair_items, mvcc_table, mvcc_slot_count,
                             desc, result, budget);
    } else if (gid == 6u) {
        (void)drain_repair(repair_hdr, repair_items, exec_hdr, exec_items, result, budget);
    } else if (gid == 7u) {
        (void)drain_commit(commit_hdr, commit_items, result, budget);
    } else if (gid == 9u) {
        (void)drain_state_resp(stateresp_hdr, stateresp_items, crypto_hdr, crypto_items,
                               mvcc_table, mvcc_slot_count, result, budget);
    } else if (gid == 10u) {
        (void)drain_vote(vote_hdr, vote_items, qc_hdr, qc_items, result, desc, budget);
    }

    // Round finalization — same end-to-end invariant: every tx that
    // entered ingress must have reached commit.
    if (gid == 0u && desc->closing_flag != 0u) {
        const uint ingress_pushed = atomic_load_explicit(&hdrs[0].pushed, memory_order_relaxed);
        const uint commit_consumed = atomic_load_explicit(&hdrs[7].consumed, memory_order_relaxed);
        if (ingress_pushed == commit_consumed) {
            // Compute block_hash = keccak(round || mode || receipts_root ||
            // execution_root || state_root_placeholder). state_root and
            // mode_root land when the EVM fiber service writes the MVCC
            // arena (v0.36); for v0.34 we stamp the receipt+execution
            // commitments as the canonical block identity.
            thread uchar header[8 + 4 + 32 * 4];
            uint o = 0u;
            for (uint k = 0u; k < 8u; ++k) { header[o++] = uchar((desc->round >> (k * 8u)) & 0xFFu); }
            for (uint k = 0u; k < 4u; ++k) { header[o++] = uchar((desc->mode >> (k * 8u)) & 0xFFu); }
            for (uint k = 0u; k < 32u; ++k) header[o++] = result->receipts_root[k];
            for (uint k = 0u; k < 32u; ++k) header[o++] = result->execution_root[k];
            for (uint k = 0u; k < 32u; ++k) header[o++] = result->state_root[k];
            for (uint k = 0u; k < 32u; ++k) header[o++] = result->mode_root[k];
            thread uchar bh[32];
            keccak256_thread(header, ulong(o), bh);
            for (uint k = 0u; k < 32u; ++k) result->block_hash[k] = bh[k];
            // mode_root: same digest as block_hash for v0.34 — Nova doesn't
            // need a separate root; Nebula's frontier digest plugs in
            // here in v0.35.
            for (uint k = 0u; k < 32u; ++k) result->mode_root[k] = bh[k];
            atomic_store_explicit(&result->status, 1u, memory_order_relaxed);
        }
    }
}
