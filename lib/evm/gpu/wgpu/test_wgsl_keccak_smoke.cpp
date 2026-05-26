// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// WGSL keccak smoke test. Dispatches keccak256_batch_variable through the
// wgpu-native runtime and checks the digest against known-answer test
// vectors from luxcpp/webgpu/kernels/wgsl/cevm/keccak256.wgsl:
//
//   keccak256("")     = c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470
//   keccak256("abc")  = 4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45
//
// When the wgpu-native runtime isn't usable at runtime (no adapter, headless
// CI without a GPU, etc.) the test prints a SKIP message and exits 0 — the
// runtime presence is an environment property, not a regression.

#include "gpu/wgpu/wgpu_engine.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr std::array<uint8_t, 32> kKeccakEmpty = {
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c,
    0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b,
    0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
};

constexpr std::array<uint8_t, 32> kKeccakAbc = {
    0x4e, 0x03, 0x65, 0x7a, 0xea, 0x45, 0xa9, 0x4f,
    0xc7, 0xd4, 0x7b, 0xa8, 0x26, 0xc8, 0xd6, 0x67,
    0xc0, 0xd1, 0xe6, 0xe3, 0x3a, 0x64, 0xa0, 0x36,
    0xec, 0x44, 0xf5, 0x8f, 0xa1, 0x2d, 0x6c, 0x45,
};

std::string hex(const uint8_t* p, std::size_t n)
{
    static const char* d = "0123456789abcdef";
    std::string s; s.reserve(n * 2);
    for (std::size_t i = 0; i < n; ++i) { s.push_back(d[p[i] >> 4]); s.push_back(d[p[i] & 0xf]); }
    return s;
}

int expect_eq(const char* label, const uint8_t* got, const uint8_t* want)
{
    if (std::memcmp(got, want, 32) == 0)
    {
        std::fprintf(stderr, "[ OK   ] %s = %s\n", label, hex(got, 32).c_str());
        return 0;
    }
    std::fprintf(stderr, "[ FAIL ] %s\n  got:  %s\n  want: %s\n",
                 label, hex(got, 32).c_str(), hex(want, 32).c_str());
    return 1;
}

}  // namespace

int main()
{
    using namespace evm::gpu::wgpu_backend;

    if (!runtime_available())
    {
        std::fprintf(stderr,
            "[ SKIP ] cevm-wgsl-keccak-smoke: wgpu-native runtime "
            "unavailable (no GPU adapter or headless CI). The build "
            "wired the WGSL backend correctly, but the runtime needs "
            "a device to dispatch — skipping.\n");
        return 0;
    }

    int failures = 0;

    // ---- single-input keccak256("") ----------------------------------------
    {
        uint8_t out[32]{};
        if (!keccak256_single(nullptr, 0, out))
        {
            std::fprintf(stderr, "[ FAIL ] keccak256_single(\"\"): dispatch error\n");
            return 1;
        }
        failures += expect_eq("keccak256(\"\")", out, kKeccakEmpty.data());
    }

    // ---- single-input keccak256("abc") -------------------------------------
    {
        const uint8_t msg[3] = { 'a', 'b', 'c' };
        uint8_t out[32]{};
        if (!keccak256_single(msg, 3, out))
        {
            std::fprintf(stderr, "[ FAIL ] keccak256_single(\"abc\"): dispatch error\n");
            return 1;
        }
        failures += expect_eq("keccak256(\"abc\")", out, kKeccakAbc.data());
    }

    // ---- batch (both vectors in one dispatch) -----------------------------
    {
        std::vector<uint8_t> packed;
        packed.insert(packed.end(), { 'a', 'b', 'c' });  // "abc" at offset 0
        // empty at offset 3 (length 0)
        uint32_t offsets[2] = { 0u, 3u };
        uint32_t lengths[2] = { 3u, 0u };
        uint8_t out[64]{};

        if (!keccak256_batch(packed.data(), packed.size(),
                             offsets, lengths, 2, out))
        {
            std::fprintf(stderr, "[ FAIL ] keccak256_batch: dispatch error\n");
            return 1;
        }
        failures += expect_eq("batch[0] keccak256(\"abc\")",
                              out + 0, kKeccakAbc.data());
        failures += expect_eq("batch[1] keccak256(\"\")",
                              out + 32, kKeccakEmpty.data());
    }

    if (failures != 0)
        std::fprintf(stderr, "FAILED: %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
