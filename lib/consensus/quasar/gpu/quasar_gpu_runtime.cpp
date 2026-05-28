// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file quasar_gpu_runtime.cpp
/// QuasarGPUEngine factory dispatcher. Picks the Metal backend on Apple,
/// the CUDA backend when EVM_CUDA is defined, and returns nullptr
/// otherwise. Each backend implements the same QuasarGPUEngine interface
/// (quasar_gpu_engine.hpp); this file is the single public entry point.

#include "quasar_gpu_engine.hpp"

namespace quasar::gpu {

#if defined(__APPLE__)
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_metal();
#endif

#if defined(EVM_CUDA)
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_cuda();
#endif

#if defined(EVM_WGPU)
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_wgpu();
#endif

std::unique_ptr<QuasarGPUEngine> QuasarGPUEngine::create()
{
#if defined(__APPLE__)
    // Apple silicon — Metal is the canonical macOS backend.
    return create_quasar_gpu_engine_metal();
#elif defined(EVM_CUDA)
    // NVIDIA — direct CUDA path (DGX Spark, etc.).
    return create_quasar_gpu_engine_cuda();
#elif defined(EVM_WGPU)
    // AMD Ryzen / Vulkan, generic WebGPU adapters — wgpu-native dispatch
    // of the WGSL wave kernel. EVO-v2 falls through to here when CUDA is
    // absent.
    return create_quasar_gpu_engine_wgpu();
#else
    return nullptr;
#endif
}

}  // namespace quasar::gpu
