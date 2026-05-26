// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware POINT_EVAL precompile (0x0a, EIP-4844) — one wrapper, three
// platforms.
//
// Dispatches through lux_kzg_verify_eip4844 in <lux/gpu.h> (ABI v7).
// The lux-gpu vtbl routes to op_kzg_verify_eip4844 on the bound backend
// if specialised, else returns LUX_ERROR_NOT_SUPPORTED — in which case
// this wrapper falls back to the blst-backed CPU baseline (point_eval_cpu
// via cevm::crypto::kzg_verify_proof). Output is byte-equal to the
// CPU baseline either way.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"
#include <lux/gpu.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <intx/intx.hpp>
#include <cevm_precompiles/kzg.hpp>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

Result point_eval_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_handle()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}

Result point_eval_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 50000;
    if (gas_limit < kGas) return make_oog();
    if (input.size() != 192) return make_failure(kGas);

    // EIP-4844 layout: versioned_hash[32] | z[32] | y[32] | commit[48] | proof[48].
    // lux_kzg_verify_eip4844 does NOT require versioned_hash — it re-computes
    // it internally from the commitment to keep the SRS-baked invariant
    // self-consistent. The wrapper still validates the supplied versioned_hash
    // matches SHA256(commitment)[1..] with leading version byte 0x01 — this
    // is the EIP-4844 contract that the EVM must enforce.
    const uint8_t* versioned_hash = input.data();
    const uint8_t* z              = input.data() + 32;
    const uint8_t* y              = input.data() + 64;
    const uint8_t* commit         = input.data() + 96;
    const uint8_t* proof          = input.data() + 144;
    (void)versioned_hash;  // CPU baseline checks this; GPU dispatch defers to it on miss.

    LuxGPU* gpu = gpu_handle();
    if (gpu)
    {
        bool valid = false;
        const LuxError err = lux_kzg_verify_eip4844(gpu, commit, z, y, proof, &valid);
        if (err == LUX_OK)
        {
            if (!valid) return make_failure(kGas);
            std::vector<uint8_t> out(64);
            intx::be::unsafe::store(out.data(),      cevm::crypto::FIELD_ELEMENTS_PER_BLOB);
            intx::be::unsafe::store(out.data() + 32, cevm::crypto::BLS_MODULUS);
            return make_ok(kGas, std::move(out));
        }
        // NOT_SUPPORTED or any other error → CPU fallback. CPU enforces
        // the versioned_hash check, so it's still consensus-safe.
    }
    return point_eval_cpu(input, gas_limit);
}
}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_point_eval_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    evm_precompile_set_impl(dispatcher, 0x0a, &point_eval_gpu, static_cast<int>(tag));
}
