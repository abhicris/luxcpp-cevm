// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware BN256 precompile wrapper — one file, three platforms.
//
// Binds 0x08 BN256_PAIRING through lux_bn254_pairing in <lux/gpu.h>
// (ABI v6). The lux-gpu vtbl routes to op_bn254_pairing on the bound
// backend if specialised, else falls back to the canonical CPU pairing.
//
// Replaces bn256_cuda.cpp.
//
// 0x06 BN256_ADD (150 gas) and 0x07 BN256_MUL (6000 gas) stay CPU —
// per-call work doesn't amortise the ~50–200 µs kernel-launch overhead
// on any GPU backend. Only 0x08 PAIRING (45000 + 34000*k gas) clears
// the threshold.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"
#include <lux/gpu.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

Result bn256_pairing_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_handle()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}

Result bn256_pairing_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr size_t kPairSize = 192;
    if (input.size() % kPairSize != 0) return make_oog();

    const uint64_t k = input.size() / kPairSize;
    const uint64_t gas = 45000 + 34000 * k;
    if (gas_limit < gas) return make_oog();

    LuxGPU* gpu = gpu_handle();
    if (!gpu) return bn256_pairing_cpu(input, gas_limit);

    std::vector<uint8_t> out(32, 0);
    const LuxError err = lux_bn254_pairing(
        gpu,
        input.empty() ? nullptr : input.data(),
        out.data(),
        static_cast<size_t>(k));
    if (err != LUX_OK) return bn256_pairing_cpu(input, gas_limit);
    return make_ok(gas, std::move(out));
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_bn256_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    evm_precompile_set_impl(dispatcher, 0x08, &bn256_pairing_gpu, static_cast<int>(tag));
}
