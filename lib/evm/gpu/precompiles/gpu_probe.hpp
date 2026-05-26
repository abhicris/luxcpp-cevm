// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU-backend probe used by every precompile wrapper. The
// implementation lives in gpu_probe.cpp; the header intentionally does
// NOT pull in <lux/gpu.h> because some wrappers (dex_match_gpu) also
// include <lux/accel/c_api.h> which exports overlapping lux_tensor_*
// names. Keeping the lux-gpu API contained in the .cpp avoids the
// type-redeclaration conflict.
//
// The probe is a one-shot at install time. The wrapper's per-call
// function creates its own LuxGPU* via lux_gpu_create_with_backend
// (which returns the same backend singleton on repeated calls) — the
// probe just answers "is a real GPU bound, and which one?" so the
// dispatcher can record the Backend tag.

#pragma once

#include "precompile_dispatch.hpp"

#include <cstddef>
#include <cstdint>

namespace evm::gpu::precompile
{

/// One-shot probe at install time. Returns Backend::None when no GPU
/// is available (the dispatcher keeps CPU bound for that slot).
/// Honours the LUX_BACKEND env override (metal/cuda/wgpu/dawn/cpu/auto).
Backend probe_gpu_backend() noexcept;

/// CLOB matcher dispatch helper. Calls lux_dex_match_clob (ABI v7)
/// through the cached LuxGPU handle. Returns:
///   true  — backend specialised the op, *out_len updated. Caller uses
///           the output buffer.
///   false — backend returned NOT_SUPPORTED or any other error. Caller
///           falls back to its own CPU path.
///
/// Why a helper rather than letting dex_match_gpu include <lux/gpu.h>:
/// the gpu header and <lux/accel/c_api.h> both export lux_tensor_*
/// symbols with conflicting signatures. Funneling the dispatch through
/// gpu_probe.cpp keeps the lux/gpu.h include in exactly one TU.
bool try_gpu_dex_match_clob(const uint8_t* in, size_t in_len,
                            uint8_t* out, size_t out_cap, size_t* out_len) noexcept;

}  // namespace evm::gpu::precompile
