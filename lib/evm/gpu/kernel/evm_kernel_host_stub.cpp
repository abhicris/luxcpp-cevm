// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Non-Apple fallback for EvmKernelHost::create(). On Apple, the real
// definition lives in evm_kernel_host.mm and is bundled into the
// evm-kernel-metal static library (which the bench links to PRIVATE).
// On Linux/CUDA hosts we ship this nullptr stub so the bench links and
// reports "Metal GPU not available" at runtime, matching the bench's
// existing fallback path (bench_kernel.cpp:~50).

#include "evm_kernel_host.hpp"

namespace evm::gpu::kernel {

std::unique_ptr<EvmKernelHost> EvmKernelHost::create() {
    return nullptr;
}

}  // namespace evm::gpu::kernel
