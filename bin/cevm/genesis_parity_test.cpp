// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone parity check: given the canonical mainnet C-chain alloc,
// verify that our self-contained eth::state_root() produces
//   0x2d1cedac263020c5c56ef962f6abe0da1f5217bdc6468f8c9258a0ea23699e80
// and that the 16-field header with that state root produces the canonical
// genesis hash 0x3f4fa2a0b0ce089f52bf0ae9199c75ffdd76ecafc987794050cb0d286f1ec61e.
//
// Build: see lib/evm/CMakeLists.txt (add_executable cevm-genesis-parity).
// Run:   ./build/bin/cevm-genesis-parity

#include "eth_mpt.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{

cevm::eth::address parse_addr_hex(std::string s)
{
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s = s.substr(2);
    if (s.size() != 40) std::abort();
    cevm::eth::address a{};
    for (size_t i = 0; i < 20; ++i)
    {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        a.bytes[i] = static_cast<uint8_t>((hex(s[i * 2]) << 4) | hex(s[i * 2 + 1]));
    }
    return a;
}

cevm::eth::bytes32 parse_b32_hex(std::string s)
{
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s = s.substr(2);
    while (s.size() < 64) s = std::string("0") + s;
    if (s.size() != 64) std::abort();
    cevm::eth::bytes32 v{};
    for (size_t i = 0; i < 32; ++i)
    {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        v.bytes[i] = static_cast<uint8_t>((hex(s[i * 2]) << 4) | hex(s[i * 2 + 1]));
    }
    return v;
}

intx::uint256 parse_u256_hex(std::string s)
{
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s = s.substr(2);
    intx::uint256 v = 0;
    for (char c : s)
    {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int d = hex(c);
        if (d < 0) break;
        v = v * 16 + intx::uint256{d};
    }
    return v;
}

std::string hex(const uint8_t* p, size_t n)
{
    static const char hx[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i)
    {
        out.push_back(hx[p[i] >> 4]);
        out.push_back(hx[p[i] & 0x0f]);
    }
    return out;
}

bool eq32(const cevm::eth::bytes32& a, const cevm::eth::bytes32& b)
{
    return std::memcmp(a.bytes, b.bytes, 32) == 0;
}

}  // namespace

int main()
{
    using namespace cevm::eth;

    // Canonical mainnet alloc per ~/work/lux/genesis/configs/mainnet/cchain.json:
    //   "0200000000000000000000000000000000000005": {balance:0, nonce:1, code:0x01}
    //   "0x9011E888251AB053B7bD1cdB598Db4f9DEd94714": {balance:0x193e5939…480000000}
    std::vector<AllocEntry> allocs;
    {
        AllocEntry warp;
        warp.addr = parse_addr_hex("0200000000000000000000000000000000000005");
        warp.nonce = 1;
        warp.balance = 0;
        warp.code = bytes{0x01};
        allocs.push_back(warp);
    }
    {
        AllocEntry treasury;
        treasury.addr = parse_addr_hex("9011E888251AB053B7bD1cdB598Db4f9DEd94714");
        treasury.nonce = 0;
        treasury.balance = parse_u256_hex("0x193e5939a08ce9dbd480000000");
        // No code, no storage.
        allocs.push_back(treasury);
    }

    const bytes32 sroot = state_root(allocs);
    const auto sroot_str = "0x" + hex(sroot.bytes, 32);
    std::fprintf(stdout, "computed state_root  = %s\n", sroot_str.c_str());
    std::fprintf(stdout, "expected state_root  = 0x2d1cedac263020c5c56ef962f6abe0da1f5217bdc6468f8c9258a0ea23699e80\n");

    const bytes32 expected_sroot = parse_b32_hex(
        "2d1cedac263020c5c56ef962f6abe0da1f5217bdc6468f8c9258a0ea23699e80");
    if (!eq32(sroot, expected_sroot))
    {
        std::fprintf(stderr, "FAIL: state_root mismatch\n");
        return 1;
    }
    std::fprintf(stdout, "PASS state_root\n");

    // Build the 16-field genesis header.
    BlockHeader16 h{};
    // parent_hash: 0x000…0
    // sha3_uncles: 0x1dcc4d…d49347
    h.sha3_uncles = to_bytes32(EMPTY_UNCLE_HASH_RAW);
    // coinbase: 0x000…0
    h.state_root = sroot;
    h.transactions_root = to_bytes32(EMPTY_MPT_ROOT_RAW);
    h.receipts_root = to_bytes32(EMPTY_MPT_ROOT_RAW);
    // logs_bloom: all zeros (already)
    h.difficulty = 0;
    h.number = 0;
    // gasLimit: canonical mainnet block 0 has 12000000 (0xb71b00), not the
    // 0x3b9aca00 that cchain.json's top-level "gasLimit" field shows. The
    // cchain.json field was mutated after the chain was created; the actual
    // RLP-on-disk genesis was 12M (matches genesis/CLAUDE.md table "Gas Limit
    // 12M Mainnet"). This is the value that produces the canonical hash.
    h.gas_limit = 0xb71b00ull;       // 12,000,000
    h.gas_used = 0;
    h.timestamp = 0x672485c2ull;    // from cchain.json
    // extra_data: empty (cchain.json says "0x")
    // mix_hash: 0x000…0
    // nonce: 0x0000000000000000 (already)
    h.base_fee_per_gas = parse_u256_hex("0x5d21dba00");  // from cchain.json

    const bytes32 hh = header_hash(h);
    const auto hh_str = "0x" + hex(hh.bytes, 32);
    std::fprintf(stdout, "computed genesis hash = %s\n", hh_str.c_str());
    std::fprintf(stdout, "expected genesis hash = 0x3f4fa2a0b0ce089f52bf0ae9199c75ffdd76ecafc987794050cb0d286f1ec61e\n");

    const bytes32 expected_hh = parse_b32_hex(
        "3f4fa2a0b0ce089f52bf0ae9199c75ffdd76ecafc987794050cb0d286f1ec61e");
    if (!eq32(hh, expected_hh))
    {
        std::fprintf(stderr, "FAIL: genesis hash mismatch\n");
        return 1;
    }
    std::fprintf(stdout, "PASS genesis_hash\n");
    std::fprintf(stdout, "ALL OK\n");
    return 0;
}
