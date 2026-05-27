// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native WGSL dispatch smoke for tx_validate.wgsl.
//
// Builds a small batch of transactions + an open-addressing account table,
// dispatches validate_transactions + validate_nonce_ordering on the wgpu
// backend, and asserts the per-tx (valid_flag, error_code) bytes match
// the deterministic ground truth.
//
// Native — no CPU fallback in this test path. If wgpu_backend::tx_validate_batch
// returns false (no GPU adapter, runtime missing), the test SKIPs rather than
// hiding behind a CPU shim. When run on M4 Max / DGX Spark / EVO-v2, the
// kernel runs on Metal / CUDA / Vulkan via wgpu-native respectively.

#include "wgpu_engine.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Byte-identical to TxValidateInput in lib/evm/gpu/metal/tx_validate_host.hpp.
struct TxValidateInput
{
    uint8_t  from[20];
    uint8_t  to[20];
    uint64_t gas_limit;
    uint64_t value;
    uint64_t nonce;
    uint64_t gas_price;
    uint32_t calldata_size;
    uint32_t is_create;
};
static_assert(sizeof(TxValidateInput) == 80, "TxValidateInput size locked");

// Byte-identical to AccountLookup in the same header.
struct AccountLookup
{
    uint8_t  address[20];
    uint32_t occupied;
    uint64_t nonce;
    uint64_t balance;
};
static_assert(sizeof(AccountLookup) == 40, "AccountLookup size locked");

// FNV-1a over a 20-byte address — must match the WGSL hash function so
// our hand-placed account entries land in the right slot.
constexpr uint32_t kTableCap = 16384;
constexpr uint32_t kTableMask = kTableCap - 1;

uint32_t fnv1a_addr(const uint8_t addr[20])
{
    uint32_t h = 2166136261u;
    for (int i = 0; i < 20; ++i)
    {
        h ^= addr[i];
        h *= 16777619u;
    }
    return h & kTableMask;
}

void place_account(std::vector<AccountLookup>& table, const AccountLookup& a)
{
    uint32_t slot = fnv1a_addr(a.address);
    for (uint32_t probe = 0; probe < kTableCap; ++probe)
    {
        auto& e = table[(slot + probe) & kTableMask];
        if (!e.occupied)
        {
            e = a;
            return;
        }
    }
    std::fprintf(stderr, "FATAL: table full\n");
    std::exit(1);
}

void zero_addr(uint8_t a[20]) { std::memset(a, 0, 20); }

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

    // ── Build the account table ────────────────────────────────────────
    std::vector<AccountLookup> table(kTableCap);
    AccountLookup acc{};
    make_addr(acc.address, 0x10);
    acc.occupied = 1;
    acc.nonce    = 5;
    acc.balance  = 1'000'000'000ULL;
    place_account(table, acc);

    AccountLookup acc2{};
    make_addr(acc2.address, 0x20);
    acc2.occupied = 1;
    acc2.nonce    = 0;
    acc2.balance  = 100'000ULL;
    place_account(table, acc2);

    // ── Build a tx batch with 5 inputs covering ──────────────────────────
    //   tx[0]: valid — from acc1 with correct nonce + sufficient balance
    //   tx[1]: ERR_NONCE_LOW — from acc1 with nonce=4 (<5)
    //   tx[2]: ERR_SENDER_ZERO — from = 00..00
    //   tx[3]: ERR_BALANCE_LOW — from acc2 paying more than balance
    //   tx[4]: nonce_ordering violation — same sender as tx[0], nonce=5
    //          (same as tx[0]'s nonce, violates strictly-increasing order)
    //
    // Pass 1 (validate_transactions) handles tx[0..3] verdicts.
    // Pass 2 (validate_nonce_ordering) handles tx[4] — proves it's wired.
    //
    // Notes:
    //   * 21000 base gas; we use gas_limit = 50000 so intrinsic check passes.
    //   * value < balance for tx[0] and tx[3]-mod-check accordingly.

    std::vector<TxValidateInput> txs(5);

    // tx[0] — happy path
    make_addr(txs[0].from, 0x10);
    make_addr(txs[0].to,   0xA0);
    txs[0].gas_limit     = 50000;
    txs[0].value         = 1000;
    txs[0].nonce         = 5;
    txs[0].gas_price     = 1;
    txs[0].calldata_size = 0;
    txs[0].is_create     = 0;

    // tx[1] — nonce too low (acc nonce is 5, tx says 4)
    make_addr(txs[1].from, 0x10);
    make_addr(txs[1].to,   0xA0);
    txs[1].gas_limit     = 50000;
    txs[1].value         = 100;
    txs[1].nonce         = 4;
    txs[1].gas_price     = 1;
    txs[1].calldata_size = 0;
    txs[1].is_create     = 0;

    // tx[2] — sender zero
    zero_addr(txs[2].from);
    make_addr(txs[2].to, 0xA0);
    txs[2].gas_limit     = 50000;
    txs[2].value         = 1;
    txs[2].nonce         = 0;
    txs[2].gas_price     = 1;
    txs[2].calldata_size = 0;
    txs[2].is_create     = 0;

    // tx[3] — balance too low (balance 100k, gas_limit*gas_price+value > 100k).
    make_addr(txs[3].from, 0x20);
    make_addr(txs[3].to,   0xA0);
    txs[3].gas_limit     = 50000;
    txs[3].value         = 200'000;  // exceeds balance regardless of gas
    txs[3].nonce         = 0;
    txs[3].gas_price     = 1;
    txs[3].calldata_size = 0;
    txs[3].is_create     = 0;

    // tx[4] — same sender as tx[0], nonce=5 (duplicate). Pass 1 accepts it
    // (tx field check passes), but pass 2 rejects: an earlier tx[0] with
    // same sender has nonce >= my nonce, so I'm out of order.
    make_addr(txs[4].from, 0x10);
    make_addr(txs[4].to,   0xA0);
    txs[4].gas_limit     = 50000;
    txs[4].value         = 100;
    txs[4].nonce         = 5;
    txs[4].gas_price     = 1;
    txs[4].calldata_size = 0;
    txs[4].is_create     = 0;

    // ── Dispatch ───────────────────────────────────────────────────────
    std::vector<uint32_t> flags(txs.size(), 0);
    std::vector<uint32_t> errs(txs.size(), 0);
    const bool ok = tx_validate_batch(
        txs.data(), txs.size(),
        table.data(), table.size(),
        flags.data(), errs.data());
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: tx_validate_batch dispatch returned false\n");
        return 1;
    }

    // ── Assert ─────────────────────────────────────────────────────────
    constexpr uint32_t ERR_NONCE_LOW    = 1;
    constexpr uint32_t ERR_BALANCE_LOW  = 4;
    constexpr uint32_t ERR_SENDER_ZERO  = 16;

    int failed = 0;
    auto check = [&](size_t i, uint32_t exp_flag, uint32_t exp_err_mask, const char* label) {
        const bool flag_ok = flags[i] == exp_flag;
        const bool err_ok  = (errs[i] & exp_err_mask) == exp_err_mask;
        std::printf("  tx[%zu] %-20s flag=%u(exp=%u) err=0x%x(mask=0x%x) %s\n",
            i, label, flags[i], exp_flag, errs[i], exp_err_mask,
            (flag_ok && err_ok) ? "OK" : "FAIL");
        if (!flag_ok || !err_ok) ++failed;
    };

    check(0, 1, 0,                "happy");
    check(1, 0, ERR_NONCE_LOW,    "nonce-low");
    check(2, 0, ERR_SENDER_ZERO,  "sender-zero");
    check(3, 0, ERR_BALANCE_LOW,  "balance-low");

    // tx[4] — pass 1 marks it valid (field check passes since nonce=5 equals
    // acct nonce=5 and gas/balance fit), then pass 2 rejects it because
    // tx[0] (same sender, nonce=5) is earlier in the batch with nonce >= 5.
    // err code mask is 0 because validate_nonce_ordering only clears the
    // valid_flag, doesn't OR a new error bit.
    {
        const bool flag_ok = flags[4] == 0;  // rejected by pass 2
        std::printf("  tx[%d] %-20s flag=%u(exp=0) err=0x%x %s\n",
            4, "nonce-order-dup", flags[4], errs[4],
            flag_ok ? "OK" : "FAIL");
        if (!flag_ok) ++failed;
    }

    std::printf("\nWGSL tx_validate smoke: %s (%d/5 failed)\n",
        failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
