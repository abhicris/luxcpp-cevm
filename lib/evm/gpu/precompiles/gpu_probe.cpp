// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Backend probe implementation. See gpu_probe.hpp for the contract.

#include "gpu_probe.hpp"

#include <lux/gpu.h>

#include <cstdlib>
#include <cstring>

namespace evm::gpu::precompile
{

Backend probe_gpu_backend() noexcept
{
    // Honour explicit override (test rigs / forced backend).
    LuxBackend forced = LUX_BACKEND_AUTO;
    if (const char* env = std::getenv("LUX_BACKEND"))
    {
        if      (std::strcmp(env, "metal") == 0) forced = LUX_BACKEND_METAL;
        else if (std::strcmp(env, "cuda")  == 0) forced = LUX_BACKEND_CUDA;
        else if (std::strcmp(env, "wgpu")  == 0) forced = LUX_BACKEND_DAWN;
        else if (std::strcmp(env, "dawn")  == 0) forced = LUX_BACKEND_DAWN;
        else if (std::strcmp(env, "cpu")   == 0) return Backend::Cpu;
    }

    LuxGPU* g = lux_gpu_create_with_backend(forced);
    if (!g) return Backend::None;

    const LuxBackend bound = lux_gpu_backend(g);
    Backend tag = Backend::Cpu;
    switch (bound)
    {
    case LUX_BACKEND_METAL: tag = Backend::Metal;  break;
    case LUX_BACKEND_CUDA:  tag = Backend::Cuda;   break;
    case LUX_BACKEND_DAWN:  tag = Backend::WebGpu; break;
    case LUX_BACKEND_CPU:
    case LUX_BACKEND_AUTO:
    default:                tag = Backend::Cpu;    break;
    }
    lux_gpu_destroy(g);

    // Caller treats Backend::Cpu the same as "no GPU bound" — the CPU
    // baseline already runs in the dispatcher's default slot, so
    // there's no reason to re-bind it through the GPU wrapper.
    return (tag == Backend::Cpu) ? Backend::None : tag;
}

namespace
{
LuxGPU* shared_gpu_handle()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}
}  // namespace

bool try_gpu_dex_match_clob(const uint8_t* in, size_t in_len,
                            uint8_t* out, size_t out_cap, size_t* out_len) noexcept
{
    LuxGPU* gpu = shared_gpu_handle();
    if (!gpu || !out_len) return false;
    const LuxError err = lux_dex_match_clob(gpu, in, in_len, out, out_cap, out_len);
    return err == LUX_OK;
}

}  // namespace evm::gpu::precompile
