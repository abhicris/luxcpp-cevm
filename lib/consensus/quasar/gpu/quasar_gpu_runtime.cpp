// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file quasar_gpu_runtime.cpp
/// QuasarGPUEngine factory dispatcher. Picks the Metal backend on Apple,
/// the CUDA backend when EVM_CUDA is defined, and returns nullptr
/// otherwise. Both backends implement the same QuasarGPUEngine interface
/// (quasar_gpu_engine.hpp); this file is the single public entry point.
///
/// Platform coverage (see lib/evm/gpu/ON_CHAIN_GPU_AUDIT.md for full
/// pipeline residency):
///   * APPLE     → Metal QuasarGPUEngine (quasar_gpu_engine.mm)
///   * EVM_CUDA  → CUDA QuasarGPUEngine (quasar_gpu_engine_cuda.cpp)
///   * EVM_WGPU  → **not yet implemented** (G2 in the audit).
///                 The WGSL wave kernel exists at
///                 luxcpp/webgpu/kernels/wgsl/cevm/quasar/quasar_wave.wgsl;
///                 the host shim (~1500 LOC mirroring the CUDA engine)
///                 is the gap. Until it lands, EVO-v2 / AMD Ryzen
///                 validators fall back to quasar_cpu_reference for
///                 consensus — which is consensus-safe but doesn't get
///                 GPU acceleration on the wave scheduler.

#include "quasar_gpu_engine.hpp"

namespace quasar::gpu {

#if defined(__APPLE__)
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_metal();
#endif

#if defined(EVM_CUDA)
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_cuda();
#endif

// EVM_WGPU branch reserved — see audit G2 above.
// #if defined(EVM_WGPU)
// std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_wgpu();
// #endif

std::unique_ptr<QuasarGPUEngine> QuasarGPUEngine::create()
{
#if defined(__APPLE__)
    return create_quasar_gpu_engine_metal();
#elif defined(EVM_CUDA)
    return create_quasar_gpu_engine_cuda();
#else
    // Non-Apple, non-CUDA build (e.g. EVO-v2 AMD Ryzen) → no GPU engine
    // yet. Consensus callers detect this and fall back to the CPU
    // reference. When create_quasar_gpu_engine_wgpu() lands, route here.
    return nullptr;
#endif
}

}  // namespace quasar::gpu
