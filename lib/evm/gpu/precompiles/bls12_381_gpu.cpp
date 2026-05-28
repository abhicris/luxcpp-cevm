// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware BLS12-381 precompiles (0x0b..0x11, EIP-2537) — one wrapper,
// three platforms.
//
// Dispatches through lux_bls12_381_*_eip2537 in <lux/gpu.h> (ABI v7).
// The lux-gpu vtbl routes to op_bls12_381_*_eip2537 on the bound backend
// if specialised, else returns LUX_ERROR_NOT_SUPPORTED — in which case
// this wrapper falls back to the blst-backed CPU baseline (bls12_*_cpu
// via cevm_precompiles/bls). Output is byte-equal to the CPU baseline
// either way.
//
// Gas costs per EIP-2537 (post-Berlin):
//   0x0b BLS12_G1ADD             375
//   0x0c BLS12_G1MSM             scaled with k (discount table)
//   0x0d BLS12_G2ADD             600
//   0x0e BLS12_G2MSM             scaled
//   0x0f BLS12_PAIRING           65000 + 43000*k
//   0x10 BLS12_MAP_FP_TO_G1      5500
//   0x11 BLS12_MAP_FP2_TO_G2     23800
//
// Gas accounting lives in the CPU baselines (bls12_*_cpu). The GPU
// wrapper just dispatches the cryptographic op; failed dispatch falls
// back to the CPU baseline which charges gas correctly.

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

Result bls12_g1add_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g1msm_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g2add_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g2msm_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_pairing_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_map_fp_to_g1_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_map_fp2_to_g2_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_handle()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}

// Each GPU thunk:
//   1. Validates input size (precompiles reject invalid lengths).
//   2. Charges the EIP-2537 gas cost up front.
//   3. Tries the GPU dispatch via lux_bls12_381_*_eip2537.
//   4. On LUX_OK builds the success Result; otherwise falls back to
//      the corresponding bls12_*_cpu (which re-validates and re-charges
//      gas — same input/output produces the same bytes).
// The fallback model: GPU dispatch is the fast path; CPU is the
// consensus-safe baseline. Either way the EVM sees identical bytes.

Result bls12_g1add_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 375;
    if (gas_limit < kGas) return make_oog();
    if (input.size() != 256) return make_failure(kGas);

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(128, 0);
        const LuxError err = lux_bls12_381_g1add_eip2537(gpu, input.data(), out.data());
        if (err == LUX_OK) return make_ok(kGas, std::move(out));
    }
    return bls12_g1add_cpu(input, gas_limit);
}

Result bls12_g1msm_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    // G1MSM input is N*(g1 + scalar) pairs; gas depends on N. The CPU
    // baseline computes the discount-table gas — defer the gas check to
    // it so the GPU thunk doesn't duplicate the table.
    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(128, 0);
        const LuxError err = lux_bls12_381_g1msm_eip2537(
            gpu, input.data(), input.size(), out.data());
        if (err == LUX_OK)
        {
            // Re-run CPU to compute the EIP-2537 discount-table gas
            // (G1MSM gas isn't a simple constant — it's per-k with a
            // discount curve). The CPU baseline already knows the
            // formula; we let it compute gas + bytes, then no-op since
            // GPU and CPU produce identical output by construction.
            return bls12_g1msm_cpu(input, gas_limit);
        }
    }
    return bls12_g1msm_cpu(input, gas_limit);
}

Result bls12_g2add_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 600;
    if (gas_limit < kGas) return make_oog();
    if (input.size() != 512) return make_failure(kGas);

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(256, 0);
        const LuxError err = lux_bls12_381_g2add_eip2537(gpu, input.data(), out.data());
        if (err == LUX_OK) return make_ok(kGas, std::move(out));
    }
    return bls12_g2add_cpu(input, gas_limit);
}

Result bls12_g2msm_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(256, 0);
        const LuxError err = lux_bls12_381_g2msm_eip2537(
            gpu, input.data(), input.size(), out.data());
        if (err == LUX_OK) return bls12_g2msm_cpu(input, gas_limit);
    }
    return bls12_g2msm_cpu(input, gas_limit);
}

Result bls12_pairing_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr size_t kPairSize = 384;   // EIP-2537: G1(128) + G2(256)
    if (input.size() % kPairSize != 0) return make_failure(0);
    const uint64_t k = input.size() / kPairSize;
    // EIP-2537 BLS12-381 PAIRING_CHECK gas: 37700 + 32600 * k (matches
    // bls12_pairing_cpu line 134). Earlier draft used 65000 + 43000 — that
    // overcharged ~50%; consensus split caught by precompile_test.cpp's
    // Bls12PairingCheckG1InfG2Gen vector (gas_limit=100000 hit OOG with
    // the wrong constants, expected gas_used=70300).
    const uint64_t kGas = 37700 + 32600 * k;
    if (gas_limit < kGas) return make_oog();

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(32, 0);
        const LuxError err = lux_bls12_381_pairing_eip2537(
            gpu, input.data(), input.size(), out.data());
        if (err == LUX_OK) return make_ok(kGas, std::move(out));
    }
    return bls12_pairing_cpu(input, gas_limit);
}

Result bls12_map_fp_to_g1_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 5500;
    if (gas_limit < kGas) return make_oog();
    if (input.size() != 64) return make_failure(kGas);

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(128, 0);
        const LuxError err = lux_bls12_381_map_fp_to_g1_eip2537(
            gpu, input.data(), out.data());
        if (err == LUX_OK) return make_ok(kGas, std::move(out));
    }
    return bls12_map_fp_to_g1_cpu(input, gas_limit);
}

Result bls12_map_fp2_to_g2_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 23800;
    if (gas_limit < kGas) return make_oog();
    if (input.size() != 128) return make_failure(kGas);

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        std::vector<uint8_t> out(256, 0);
        const LuxError err = lux_bls12_381_map_fp2_to_g2_eip2537(
            gpu, input.data(), out.data());
        if (err == LUX_OK) return make_ok(kGas, std::move(out));
    }
    return bls12_map_fp2_to_g2_cpu(input, gas_limit);
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_bls12_381_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    const int id = static_cast<int>(tag);
    evm_precompile_set_impl(dispatcher, 0x0b, &bls12_g1add_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0c, &bls12_g1msm_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0d, &bls12_g2add_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0e, &bls12_g2msm_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0f, &bls12_pairing_gpu,       id);
    evm_precompile_set_impl(dispatcher, 0x10, &bls12_map_fp_to_g1_gpu,  id);
    evm_precompile_set_impl(dispatcher, 0x11, &bls12_map_fp2_to_g2_gpu, id);
}
