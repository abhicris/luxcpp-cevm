// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native WGSL dispatch smoke for block_stm.wgsl — single-threadgroup
// Block-STM optimistic concurrency loop over a small batch of
// non-conflicting transfers.
//
// What this proves:
//   1. wgpu_engine::block_stm_execute can pack a 9-binding bind group
//      against block_stm.wgsl and successfully dispatch the kernel via
//      wgpu-native.
//   2. The host-level 2-phase scheduler workaround (phase 1 executes,
//      sched_state reset, phase 2 validates) produces validated=1 and
//      executed=1 on every tx for a non-conflicting batch.
//   3. The per-tx GpuTxState + GpuBlockStmResult layouts match the
//      WGSL kernel byte-for-byte (so consensus stays in lockstep with
//      the metal/cuda hosts).
//
// SKIPs when no wgpu adapter is present (CPU-only build) — the runtime
// branch returns false from runtime_available() and the test exits 0.

#include "wgpu_engine.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Byte-identical to GpuTransaction in lib/evm/gpu/metal/block_stm_host.hpp.
// 80 bytes (20 u32 words) — matches WGSL TX_STRIDE_U32 = 20.
struct GpuTransaction
{
    uint8_t  from[20];
    uint8_t  to[20];
    uint64_t gas_limit;
    uint64_t value;
    uint64_t nonce;
    uint64_t gas_price;
    uint32_t calldata_offset;
    uint32_t calldata_size;
};
static_assert(sizeof(GpuTransaction) == 80, "GpuTransaction must be 80 B");

// Byte-identical to GpuTxState. 32 bytes (8 u32) — matches WGSL TX_STATE_STRIDE.
struct GpuTxState
{
    uint32_t incarnation;
    uint32_t validated;
    uint32_t executed;
    uint32_t status;
    uint64_t gas_used;
    uint32_t read_count;
    uint32_t write_count;
};
static_assert(sizeof(GpuTxState) == 32, "GpuTxState must be 32 B");

// Byte-identical to GpuBlockStmResult. 16 bytes (4 u32) — matches RESULT_STRIDE.
struct GpuBlockStmResult
{
    uint64_t gas_used;
    uint32_t status;
    uint32_t incarnation;
};
static_assert(sizeof(GpuBlockStmResult) == 16, "GpuBlockStmResult must be 16 B");

void make_addr(uint8_t out[20], uint8_t seed)
{
    for (int i = 0; i < 20; ++i) out[i] = static_cast<uint8_t>(seed + i);
}

}  // namespace

int main()
{
    using namespace evm::gpu::wgpu_backend;

    if (!runtime_available())
    {
        std::printf("SKIP: wgpu runtime not available on this build\n");
        return 0;
    }

    // ── Build 4 non-conflicting txs ────────────────────────────────────
    // Each tx transfers from a distinct sender to a distinct receiver,
    // so neither the (sender, slot=0) write set nor the (receiver, slot=0)
    // write set overlaps across txs. Block-STM validation must accept all.
    constexpr std::size_t kN = 4;
    std::vector<GpuTransaction> txs(kN);
    for (std::size_t i = 0; i < kN; ++i)
    {
        std::memset(&txs[i], 0, sizeof(GpuTransaction));
        make_addr(txs[i].from, static_cast<uint8_t>(0x10 + i * 2));
        make_addr(txs[i].to,   static_cast<uint8_t>(0x20 + i * 2));
        txs[i].gas_limit       = 50000;
        txs[i].value           = 1000ULL + i;
        txs[i].nonce           = i;
        txs[i].gas_price       = 1;
        txs[i].calldata_offset = 0;
        txs[i].calldata_size   = 0;
    }

    std::vector<GpuTxState>        states(kN);
    std::vector<GpuBlockStmResult> results(kN);
    std::memset(states.data(),  0, kN * sizeof(GpuTxState));
    std::memset(results.data(), 0, kN * sizeof(GpuBlockStmResult));

    const bool ok = block_stm_execute(
        txs.data(), kN,
        /*max_iterations=*/65536u,
        reinterpret_cast<uint8_t*>(states.data()),
        reinterpret_cast<uint8_t*>(results.data()));
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: block_stm_execute returned false\n");
        return 1;
    }

    // ── Verify per-tx state ────────────────────────────────────────────
    int failed = 0;
    for (std::size_t i = 0; i < kN; ++i)
    {
        const bool exec_ok = states[i].executed  == 1;
        const bool val_ok  = states[i].validated == 1;
        const bool stat_ok = states[i].status    == 0;       // OK status
        const bool gas_ok  = results[i].gas_used == 21000;   // intrinsic only

        std::printf("  tx[%zu] inc=%u val=%u exec=%u status=%u gas=%llu rcount=%u wcount=%u %s\n",
            i,
            states[i].incarnation,
            states[i].validated,
            states[i].executed,
            states[i].status,
            (unsigned long long)states[i].gas_used,
            states[i].read_count,
            states[i].write_count,
            (exec_ok && val_ok && stat_ok && gas_ok) ? "OK" : "FAIL");

        if (!exec_ok || !val_ok || !stat_ok || !gas_ok) ++failed;
    }

    std::printf("\nWGSL block_stm smoke: %s (%d/%zu failed)\n",
        failed == 0 ? "PASS" : "FAIL", failed, kN);
    return failed == 0 ? 0 : 1;
}
