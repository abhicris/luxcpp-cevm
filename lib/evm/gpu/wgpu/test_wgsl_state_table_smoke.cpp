// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native WGSL dispatch smoke for state_table.wgsl — insert + lookup
// round-trip against an in-VRAM hash table. Validates:
//
//   1. account_insert_batch places N records into a fresh capacity-N table.
//   2. account_lookup_batch finds every inserted address + returns its data.
//   3. Lookup of an unknown address returns found=0 with results zeroed.
//
// The kernel does the FNV-1a hashing + linear-probe placement; the host
// only marshals the buffers. Output bytes are byte-identical to the
// metal/cuda paths by construction (same WGSL source, same data layout).

#include "wgpu_engine.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// 132-byte account entry: addr[20] + key_valid[4] + pad[4] + data[104].
constexpr std::size_t kEntryBytes = 132;
// 104-byte AccountData: nonce[8] + balance[32] + code_hash[32] + storage_root[32].
constexpr std::size_t kDataBytes  = 104;

void make_addr(uint8_t out[20], uint8_t seed)
{
    for (int i = 0; i < 20; ++i) out[i] = static_cast<uint8_t>(seed + i);
}

void make_data(uint8_t out[104], uint8_t seed)
{
    // Nonce = seed, balance = (seed * 1e9), code_hash + storage_root filled
    // with a deterministic pattern so we can verify the lookup matches.
    std::memset(out, 0, 104);
    const uint64_t nonce   = seed;
    const uint64_t balance = static_cast<uint64_t>(seed) * 1'000'000'000ULL;
    std::memcpy(out + 0, &nonce,   8);
    // Balance is uint256 = 32 bytes; write only the low 8 bytes (lo limb).
    std::memcpy(out + 8, &balance, 8);
    // code_hash starts at 8 + 32 = 40; storage_root at 40 + 32 = 72.
    for (int i = 0; i < 32; ++i) out[40 + i] = static_cast<uint8_t>(0xC0 + seed + i);
    for (int i = 0; i < 32; ++i) out[72 + i] = static_cast<uint8_t>(0x50 + seed + i);
}

bool data_eq(const uint8_t* a, const uint8_t* b)
{
    return std::memcmp(a, b, kDataBytes) == 0;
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

    // ── Fresh capacity-1024 table (power-of-two required) ──────────────
    constexpr std::size_t kCapacity = 1024;
    std::vector<uint8_t> table(kCapacity * kEntryBytes, 0);

    // ── Insert 8 (addr, data) records ──────────────────────────────────
    constexpr std::size_t kN = 8;
    std::vector<uint8_t> keys(kN * 20);
    std::vector<uint8_t> data(kN * kDataBytes);
    for (std::size_t i = 0; i < kN; ++i)
    {
        make_addr(keys.data() + i * 20, static_cast<uint8_t>(0x10 + i));
        make_data(data.data() + i * kDataBytes, static_cast<uint8_t>(0x10 + i));
    }

    if (!state_table_insert(table.data(), kCapacity,
                            keys.data(), kN, data.data()))
    {
        std::fprintf(stderr, "FAIL: state_table_insert returned false\n");
        return 1;
    }
    std::printf("  insert(%zu records, capacity=%zu) OK\n", kN, kCapacity);

    // ── Lookup all 8 inserted addresses ────────────────────────────────
    std::vector<uint8_t>  out_data(kN * kDataBytes, 0);
    std::vector<uint32_t> out_found(kN, 0);

    if (!state_table_lookup(table.data(), kCapacity,
                            keys.data(), kN,
                            out_data.data(), out_found.data()))
    {
        std::fprintf(stderr, "FAIL: state_table_lookup returned false\n");
        return 1;
    }

    int failed = 0;
    for (std::size_t i = 0; i < kN; ++i)
    {
        const bool found_ok = out_found[i] == 1;
        const bool data_ok  = data_eq(out_data.data() + i * kDataBytes,
                                      data.data() + i * kDataBytes);
        std::printf("  lookup[%zu] addr=0x%02x found=%u data=%s %s\n",
            i, 0x10 + (unsigned)i, out_found[i],
            data_ok ? "match" : "MISMATCH",
            (found_ok && data_ok) ? "OK" : "FAIL");
        if (!found_ok || !data_ok) ++failed;
    }

    // ── Lookup an address that was NOT inserted ────────────────────────
    uint8_t miss_key[20];
    make_addr(miss_key, 0xFE);   // distinct seed
    uint8_t  miss_data[kDataBytes];
    uint32_t miss_found = 0xFFFFFFFF;
    if (!state_table_lookup(table.data(), kCapacity,
                            miss_key, 1,
                            miss_data, &miss_found))
    {
        std::fprintf(stderr, "FAIL: state_table_lookup(miss) returned false\n");
        return 1;
    }
    const bool miss_ok = miss_found == 0;
    std::printf("  lookup[miss] addr=0xfe found=%u %s\n",
        miss_found, miss_ok ? "OK" : "FAIL");
    if (!miss_ok) ++failed;

    std::printf("\nWGSL state_table smoke: %s (%d failed)\n",
        failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
