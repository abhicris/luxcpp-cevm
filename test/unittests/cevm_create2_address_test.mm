// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file cevm_create2_address_test.mm
/// KAT for the GPU CREATE2 address-derivation kernel.
///
/// Compares the on-GPU `cevm_create2_address_batch` kernel output against
/// the CPU oracle `compute_create2_address_cpu` for 100 random tuples plus
/// the canonical EIP-1014 test vectors. Both must be byte-equal — any drift
/// is a CREATE2 consensus bug.
///
/// Self-contained (no GoogleTest dep) so the binary follows the same build
/// idiom as `metal-host-test`. If a Metal device is unavailable (CI without
/// a GPU) the test PASSES with a skip note — the same convention used by
/// the other Metal-host tests in this directory.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "gpu/kernel/evm_kernel_host.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <vector>

using evm::gpu::kernel::EvmKernelHost;
using evm::gpu::kernel::compute_create2_address_cpu;

namespace {

int g_passed = 0;
int g_failed = 0;

#define EXPECT(name, cond)                                                   \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("  FAIL[%s]: %s\n", (name), #cond);                  \
            ++g_failed;                                                      \
            return;                                                          \
        }                                                                    \
    } while (0)

#define PASS(name) do { std::printf("  ok  : %s\n", (name)); ++g_passed; } while (0)

void hex_dump(const uint8_t* p, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
        std::printf("%02x", p[i]);
}

// EIP-1014 §"Examples" canonical test vector (case 0):
//   sender         = 0x0000000000000000000000000000000000000000
//   salt           = 0x0000000000000000000000000000000000000000000000000000000000000000
//   initcode       = 0x00
//   keccak(0x00)   = 0xbc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a
//   address        = 0x4D1A2e2bB4F88F0250f26Ffff098B0b30B26BF38
void test_eip1014_vector_zero(EvmKernelHost& host)
{
    std::array<uint8_t, 20> sender{};
    std::array<uint8_t, 32> salt{};
    // keccak256(0x00)
    std::array<uint8_t, 32> initcode_hash = {{
        0xbc, 0x36, 0x78, 0x9e, 0x7a, 0x1e, 0x28, 0x14,
        0x36, 0x46, 0x42, 0x29, 0x82, 0x8f, 0x81, 0x7d,
        0x66, 0x12, 0xf7, 0xb4, 0x77, 0xd6, 0x65, 0x91,
        0xff, 0x96, 0xa9, 0xe0, 0x64, 0xbc, 0xc9, 0x8a
    }};
    std::array<uint8_t, 20> expected = {{
        0x4d, 0x1a, 0x2e, 0x2b, 0xb4, 0xf8, 0x8f, 0x02, 0x50, 0xf2,
        0x6f, 0xff, 0xf0, 0x98, 0xb0, 0xb3, 0x0b, 0x26, 0xbf, 0x38
    }};

    auto cpu = compute_create2_address_cpu(
        std::span<const uint8_t, 20>(sender.data(), 20),
        std::span<const uint8_t, 32>(salt.data(),   32),
        std::span<const uint8_t, 32>(initcode_hash.data(), 32));
    EXPECT("eip1014/cpu", std::memcmp(cpu.data(), expected.data(), 20) == 0);

    std::array<uint8_t, 20> gpu{};
    host.compute_create2_address_batch(
        std::span<const uint8_t>(sender.data(),        20),
        std::span<const uint8_t>(salt.data(),          32),
        std::span<const uint8_t>(initcode_hash.data(), 32),
        std::span<uint8_t>(gpu.data(),                 20),
        1);
    EXPECT("eip1014/gpu", std::memcmp(gpu.data(), expected.data(), 20) == 0);

    PASS("eip1014 canonical vector (sender=0,salt=0,initcode=0x00)");
}

// 100 random tuples; CPU oracle vs. GPU kernel must match byte-for-byte.
void test_random_100(EvmKernelHost& host)
{
    constexpr std::size_t N = 100;
    std::vector<uint8_t> senders(N * 20);
    std::vector<uint8_t> salts(N * 32);
    std::vector<uint8_t> hashes(N * 32);
    std::vector<uint8_t> gpu_out(N * 20, 0);
    std::vector<uint8_t> cpu_out(N * 20, 0);

    // Deterministic seed so the failure log is reproducible if it ever fires.
    std::mt19937_64 rng(0xC0FFEEDEADBEEFull);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t b = 0; b < 20; ++b)
            senders[i * 20 + b] = static_cast<uint8_t>(byte_dist(rng));
        for (std::size_t b = 0; b < 32; ++b)
            salts[i * 32 + b]   = static_cast<uint8_t>(byte_dist(rng));
        for (std::size_t b = 0; b < 32; ++b)
            hashes[i * 32 + b]  = static_cast<uint8_t>(byte_dist(rng));
    }

    // CPU oracle, one tuple at a time.
    for (std::size_t i = 0; i < N; ++i)
    {
        auto a = compute_create2_address_cpu(
            std::span<const uint8_t, 20>(senders.data() + i * 20, 20),
            std::span<const uint8_t, 32>(salts.data()   + i * 32, 32),
            std::span<const uint8_t, 32>(hashes.data()  + i * 32, 32));
        std::memcpy(cpu_out.data() + i * 20, a.data(), 20);
    }

    // GPU batch.
    host.compute_create2_address_batch(
        std::span<const uint8_t>(senders.data(), senders.size()),
        std::span<const uint8_t>(salts.data(),   salts.size()),
        std::span<const uint8_t>(hashes.data(),  hashes.size()),
        std::span<uint8_t>(gpu_out.data(),       gpu_out.size()),
        N);

    for (std::size_t i = 0; i < N; ++i)
    {
        if (std::memcmp(cpu_out.data() + i * 20,
                        gpu_out.data() + i * 20, 20) != 0)
        {
            std::printf("  FAIL[random_100]: tuple %zu drift\n", i);
            std::printf("    cpu="); hex_dump(cpu_out.data() + i * 20, 20); std::printf("\n");
            std::printf("    gpu="); hex_dump(gpu_out.data() + i * 20, 20); std::printf("\n");
            ++g_failed;
            return;
        }
    }
    PASS("100 random tuples GPU == CPU oracle");
}

}  // namespace

int main()
{
    std::printf("=== cevm CREATE2 address kernel KAT ===\n");

    auto host = EvmKernelHost::create();
    if (!host)
    {
        std::printf("Metal device unavailable - skipping (PASS)\n");
        return 0;
    }
    std::printf("Device: %s\n", host->device_name());

    test_eip1014_vector_zero(*host);
    test_random_100(*host);

    std::printf("\n========================================\n");
    std::printf(" passed: %d   failed: %d\n", g_passed, g_failed);
    std::printf("========================================\n");

    return g_failed == 0 ? 0 : 1;
}
