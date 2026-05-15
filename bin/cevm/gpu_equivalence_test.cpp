// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// gpu_equivalence_test: synthetic-corpus equivalence harness for the
// state-backend abstraction. For a deterministic corpus of N accounts (with
// random addresses, nonces, balances, code blobs, and storage entries),
// compute the state root via:
//   - the CPU backend, then
//   - the active GPU backend (Metal on macOS, CUDA on Linux+NVIDIA), if any.
// Every backend's output MUST be byte-equal. This is the load-bearing
// correctness invariant for GPU acceleration — equality means we can
// flip CEVM_BACKEND without changing observable behaviour.
//
// When no GPU is available, the test computes CPU-vs-CPU as a sanity
// check (deterministic seed → same output), exits PASS, and notes
// that no GPU was probed.

#include "eth_mpt.hpp"
#include "state_backend.hpp"
#include "state_root_backend.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{

struct Xorshift64
{
    uint64_t s;
    explicit Xorshift64(uint64_t seed) noexcept : s{seed ? seed : 0xdeadbeefcafebabeULL} {}
    uint64_t next() noexcept
    {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    void fill(uint8_t* p, std::size_t n) noexcept
    {
        while (n > 0)
        {
            uint64_t v = next();
            std::size_t take = (n < 8) ? n : 8;
            std::memcpy(p, &v, take);
            p += take;
            n -= take;
        }
    }
};

std::string hex32(const cevm::eth::bytes32& v)
{
    static const char hx[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : v.bytes)
    {
        out.push_back(hx[b >> 4]);
        out.push_back(hx[b & 0x0f]);
    }
    return out;
}

std::vector<cevm::eth::AllocEntry> build_corpus(uint64_t seed,
                                                std::size_t n_accounts,
                                                std::size_t storage_per_account = 4,
                                                std::size_t code_size = 32)
{
    Xorshift64 rng{seed};
    std::vector<cevm::eth::AllocEntry> out;
    out.reserve(n_accounts);
    for (std::size_t i = 0; i < n_accounts; ++i)
    {
        cevm::eth::AllocEntry a;
        rng.fill(a.addr.bytes, 20);
        a.nonce = rng.next() & 0xffffff;
        uint8_t balance_bytes[32]{};
        rng.fill(balance_bytes + 16, 16);
        a.balance = intx::be::load<intx::uint256>(balance_bytes);
        if ((rng.next() & 1) != 0)
        {
            a.code.resize(code_size);
            rng.fill(a.code.data(), code_size);
        }
        if ((rng.next() & 3) == 0)
        {
            for (std::size_t k = 0; k < storage_per_account; ++k)
            {
                cevm::eth::bytes32 key{};
                cevm::eth::bytes32 val{};
                rng.fill(key.bytes, 32);
                rng.fill(val.bytes, 32);
                if (val.bytes[31] == 0) val.bytes[31] = 1;
                a.storage.emplace(key, val);
            }
        }
        out.push_back(std::move(a));
    }
    return out;
}

}  // namespace

int main(int argc, char* argv[])
{
    std::size_t n_accounts = 256;
    if (argc > 1)
        n_accounts = static_cast<std::size_t>(std::atoll(argv[1]));

    std::fprintf(stdout, "[gpu-equivalence] corpus = %zu accounts\n", n_accounts);
    std::fprintf(stdout, "[gpu-equivalence] compiled backends:");
    for (auto b : cevm::state::BackendFactory::compiled_backends())
        std::fprintf(stdout, " %s", cevm::state::backend_name(b));
    std::fprintf(stdout, "\n");

    auto corpus_a = build_corpus(/*seed=*/0xa1b2c3d4e5f60789ULL, n_accounts);
    auto corpus_b = build_corpus(/*seed=*/0xa1b2c3d4e5f60789ULL, n_accounts);
    auto corpus_c = build_corpus(/*seed=*/0x123456789abcdef0ULL, n_accounts);

    auto cpu = cevm::state::make_cpu_backend();
    if (cpu == nullptr)
    {
        std::fprintf(stderr, "FAIL: CPU backend should always be available\n");
        return 1;
    }
    const auto root_cpu_a = cevm::state::state_root_backend(corpus_a, *cpu);
    const auto root_cpu_b = cevm::state::state_root_backend(corpus_b, *cpu);
    const auto root_cpu_c = cevm::state::state_root_backend(corpus_c, *cpu);
    std::fprintf(stdout, "[gpu-equivalence] CPU root_a = 0x%s\n", hex32(root_cpu_a).c_str());

    if (std::memcmp(root_cpu_a.bytes, root_cpu_b.bytes, 32) != 0)
    {
        std::fprintf(stderr, "FAIL: CPU not deterministic across runs of the same corpus\n");
        return 1;
    }
    if (std::memcmp(root_cpu_a.bytes, root_cpu_c.bytes, 32) == 0)
    {
        std::fprintf(stderr,
            "FAIL: CPU produced the same root for two different corpora "
            "(seed-sensitivity broken)\n");
        return 1;
    }
    std::fprintf(stdout, "[gpu-equivalence] PASS CPU determinism + sensitivity\n");

    int gpu_paths_tested = 0;

    if (auto metal = cevm::state::make_metal_backend())
    {
        const auto root_metal = cevm::state::state_root_backend(corpus_a, *metal);
        std::fprintf(stdout, "[gpu-equivalence] Metal root_a = 0x%s\n",
                     hex32(root_metal).c_str());
        if (std::memcmp(root_cpu_a.bytes, root_metal.bytes, 32) != 0)
        {
            std::fprintf(stderr,
                "FAIL: Metal backend produced a different state root than "
                "the CPU backend for the same corpus\n");
            return 1;
        }
        std::fprintf(stdout, "[gpu-equivalence] PASS CPU == Metal\n");
        ++gpu_paths_tested;
    }
    else
    {
        std::fprintf(stdout, "[gpu-equivalence] Metal: unavailable (skipped)\n");
    }

    if (auto cuda = cevm::state::make_cuda_backend())
    {
        const auto root_cuda = cevm::state::state_root_backend(corpus_a, *cuda);
        std::fprintf(stdout, "[gpu-equivalence] CUDA root_a = 0x%s\n",
                     hex32(root_cuda).c_str());
        if (std::memcmp(root_cpu_a.bytes, root_cuda.bytes, 32) != 0)
        {
            std::fprintf(stderr,
                "FAIL: CUDA backend produced a different state root than "
                "the CPU backend for the same corpus\n");
            return 1;
        }
        std::fprintf(stdout, "[gpu-equivalence] PASS CPU == CUDA\n");
        ++gpu_paths_tested;
    }
    else
    {
        std::fprintf(stdout, "[gpu-equivalence] CUDA: unavailable (skipped)\n");
    }

    if (gpu_paths_tested == 0)
        std::fprintf(stdout,
            "[gpu-equivalence] NOTE: no GPU backend was probed; CPU sanity "
            "checks ran. To exercise a GPU path, run on a Metal-capable "
            "Mac or a CUDA-capable Linux box.\n");
    else
        std::fprintf(stdout, "[gpu-equivalence] %d GPU path(s) verified\n",
                     gpu_paths_tested);

    std::fprintf(stdout, "ALL OK\n");
    return 0;
}
