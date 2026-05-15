// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// state_hash_bench: measure batched-keccak throughput across backends.
//
// Workload: N synthetic accounts, each contributing one address-hash leaf.
// Default N = 10000 per the spec. Reports milliseconds per backend and
// hashes/ms; the GPU-vs-CPU ratio is the relevant figure.
//
// Run via:
//   ./cevm-state-hash-bench               # default N=10000
//   ./cevm-state-hash-bench 100000        # 100k accounts
//   CEVM_BACKEND=cpu ./cevm-state-hash-bench   # force CPU
//   CEVM_BACKEND=metal ./cevm-state-hash-bench # force Metal

#include "eth_mpt.hpp"
#include "state_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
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
};

double bench_one(cevm::state::StateBackend& backend,
                 const std::vector<std::pair<const uint8_t*, std::size_t>>& inputs,
                 int iters)
{
    using Clock = std::chrono::high_resolution_clock;
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
    {
        auto out = backend.keccak256_batch(
            std::span<const std::pair<const uint8_t*, std::size_t>>{
                inputs.data(), inputs.size()});
        if (out.empty() || out.front().bytes[0] == 0xff)
            std::fprintf(stderr, "[bench] (sentinel)\n");
    }
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void run(const char* label, std::unique_ptr<cevm::state::StateBackend> backend,
         const std::vector<std::pair<const uint8_t*, std::size_t>>& inputs,
         int iters)
{
    if (backend == nullptr)
    {
        std::fprintf(stdout, "%-8s : (unavailable on this host)\n", label);
        return;
    }
    (void)bench_one(*backend, inputs, 1);

    const double ms = bench_one(*backend, inputs, iters);
    const double total_hashes = static_cast<double>(inputs.size()) * iters;
    const double hashes_per_ms = total_hashes / ms;
    std::fprintf(stdout,
        "%-8s : %d iters x %zu hashes = %.0f hashes in %.2f ms "
        "(%.1f hashes/ms)\n",
        label, iters, inputs.size(), total_hashes, ms, hashes_per_ms);
}

}  // namespace

int main(int argc, char* argv[])
{
    std::size_t n = 10000;
    int iters = 10;
    if (argc > 1) n = static_cast<std::size_t>(std::atoll(argv[1]));
    if (argc > 2) iters = std::atoi(argv[2]);

    std::vector<uint8_t> addr_storage(n * 20);
    Xorshift64 rng{0xfedcba9876543210ULL};
    for (std::size_t i = 0; i < n * 20; i += 8)
    {
        uint64_t v = rng.next();
        std::size_t take = std::min<std::size_t>(8, n * 20 - i);
        std::memcpy(addr_storage.data() + i, &v, take);
    }

    std::vector<std::pair<const uint8_t*, std::size_t>> inputs;
    inputs.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        inputs.push_back({addr_storage.data() + i * 20, 20});

    std::fprintf(stdout, "[state-hash-bench] N=%zu addresses, iters=%d\n", n, iters);
    std::fprintf(stdout, "[state-hash-bench] compiled backends:");
    for (auto b : cevm::state::BackendFactory::compiled_backends())
        std::fprintf(stdout, " %s", cevm::state::backend_name(b));
    std::fprintf(stdout, "\n");

    run("cpu",   cevm::state::make_cpu_backend(),   inputs, iters);
    run("metal", cevm::state::make_metal_backend(), inputs, iters);
    run("cuda",  cevm::state::make_cuda_backend(),  inputs, iters);

    std::fprintf(stdout, "[state-hash-bench] done\n");
    return 0;
}
