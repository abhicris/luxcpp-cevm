// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware BN256 precompile wrapper. Binds 0x08 BN256_PAIRING only:
//
//   0x06 BN256_ADD     — 150 gas. CPU stays bound — kernel-launch
//                        overhead dominates. Same Red review lesson
//                        as SHA256.
//   0x07 BN256_MUL     — 6000 gas. CPU stays bound for the same
//                        reason — a single 256-bit scalar mul is
//                        ~few µs CPU; kernel launch is 50–200 µs.
//   0x08 BN256_PAIRING — 45000 + 34000*k gas. Multi-pair (k>1) crosses
//                        the threshold cleanly; even single-pair beats
//                        CPU when the Miller loop is fused.
//
// Dispatches through lux_bn254_pairing() in <lux/gpu.h>, which routes
// to op_bn254_pairing vtbl if specialized — otherwise falls back to
// the canonical CPU c-abi (luxcpp/crypto/bn254). Either way the result
// is byte-equal to bn256_pairing_cpu().

#include "precompile_dispatch.hpp"
#include "internal.hpp"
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

// CPU baseline (defined in bn256_cpu.cpp). Final fallback if GPU init
// or dispatch fails after gas was already charged.
Result bn256_pairing_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_cuda()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_CUDA);
    }();
    return g;
}

Result bn256_pairing_cuda(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr size_t kPairSize = 192;
    if (input.size() % kPairSize != 0) return make_oog();

    const uint64_t k = input.size() / kPairSize;
    const uint64_t gas = 45000 + 34000 * k;
    if (gas_limit < gas) return make_oog();

    LuxGPU* gpu = gpu_cuda();
    if (!gpu) return bn256_pairing_cpu(input, gas_limit);

    std::vector<uint8_t> out(32, 0);
    const LuxError err = lux_bn254_pairing(
        gpu,
        input.empty() ? nullptr : input.data(),
        out.data(),
        static_cast<size_t>(k));
    if (err != LUX_OK)
        return bn256_pairing_cpu(input, gas_limit);
    return make_ok(gas, std::move(out));
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_bn256_cuda(void* dispatcher)
{
    using namespace evm::gpu::precompile;

    // Probe CUDA backend. Don't rebind on failure (CPU stays bound).
    LuxGPU* g = lux_gpu_create_with_backend(LUX_BACKEND_CUDA);
    if (!g) return;
    lux_gpu_destroy(g);

    // Backend::Cuda == 3. Only 0x08 PAIRING is wrapped — see file
    // header for why 0x06 ADD and 0x07 MUL stay CPU.
    evm_precompile_set_impl(dispatcher, 0x08, &bn256_pairing_cuda, 3);
}
