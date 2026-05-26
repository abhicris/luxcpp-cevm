// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU-backend probe used by every precompile wrapper.
//
// Per the architectural principle "one and only one way": each precompile
// has exactly one wrapper (`<name>_gpu.cpp`) that delegates through
// <lux/gpu.h>. The lux-gpu library picks the actual backend (CUDA on
// DGX Spark, Metal on M4 Max, WebGPU/Vulkan on Ryzen+AMD) and routes
// through its vtbl. The wrapper does not need to know which one bound;
// only the Backend tag for the dispatcher's telemetry.
//
// Probe order at install time (caller-controllable via env):
//   1. LUX_BACKEND env var, if set ("metal" / "cuda" / "wgpu" / "cpu" / "auto")
//   2. LUX_BACKEND_AUTO — lux-gpu picks the best available.
//
// The probe is a one-shot: it creates a backend handle, records what
// bound, destroys the handle, and returns the tag. The wrapper's per-
// call function then creates its own backend handle (still a singleton
// inside lux-gpu's cache) and routes lux_* calls through it.

#pragma once

#include "precompile_dispatch.hpp"

#include <lux/gpu.h>

#include <cstdlib>
#include <cstring>

namespace evm::gpu::precompile
{

/// One-shot probe: returns the GPU backend that lux-gpu would bind
/// here. Backend::None if no GPU backend is available — caller should
/// keep CPU bound for that precompile.
inline Backend probe_gpu_backend() noexcept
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

    // lux_gpu_create_with_backend(AUTO) may return CPU if no GPU was
    // detected. Use the typed accessor — name strings drift between
    // backend versions, the enum is stable.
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

    // Caller treats Backend::Cpu the same as "no GPU bound" — the
    // CPU baseline already runs in the dispatcher's default slot, so
    // there's no reason to re-bind it through the GPU wrapper. Same
    // for None.
    return (tag == Backend::Cpu) ? Backend::None : tag;
}

/// Per-precompile cached GPU handle. The lux-gpu library caches its
/// own backend singleton, but exposing a per-wrapper cache here keeps
/// the wrapper's per-call function noexcept-clean and lets the wrapper
/// avoid one indirect call per dispatch.
struct CachedGpu
{
    LuxBackend backend = LUX_BACKEND_AUTO;
    LuxGPU*    handle  = nullptr;
};

}  // namespace evm::gpu::precompile
