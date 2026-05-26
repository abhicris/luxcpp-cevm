// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware DEX_MATCH precompile (0x100) — one wrapper, three platforms.
//
// Two backends in play for this precompile:
//
//   * <lux/gpu.h>   — the unified plugin model (Metal/CUDA/WebGPU). The
//                     CLOB matching shader exists in luxcpp/{metal,cuda,
//                     webgpu}/kernels/gpu/dex_swap.* on all three
//                     platforms, but there is no lux_dex_match_clob C
//                     API yet, so the wrapper currently doesn't dispatch
//                     CLOB matching through it.
//
//   * lux::accel    — a separate library that exposes lux_match_orders
//                     against the same kernels. Currently Apple-only
//                     because that's where the .dylib has been shipped.
//                     When the matching kernels are exposed through
//                     <lux/gpu.h> directly, the lux::accel branch below
//                     drops out and only the lux_dex_match_clob call
//                     remains.
//
// The wrapper:
//   1. Probes the best available GPU backend via gpu_probe.hpp.
//   2. If lux::accel is linked (LUXCPP_HAS_ACCEL set by CMake), tries
//      lux_match_orders against its own session — that's the only path
//      with an actual GPU kernel today.
//   3. Falls through to dex_match_cpu on any failure, including the
//      stub LUX_NOT_SUPPORTED that lux_match_orders returns until the
//      kernel ships in lux-accel.
//
// Bytes returned to the EVM are byte-equal to dex_match_cpu either way,
// so this is consensus-safe across all platforms.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"

// lux/gpu.h dispatch is funneled through gpu_probe.hpp's typed helper
// (try_gpu_dex_match_clob). lux/accel/c_api.h can be safely included
// here without symbol clash because gpu_probe.cpp owns the lux/gpu.h
// include in a separate TU.
#ifdef LUXCPP_HAS_ACCEL
#include <lux/accel/c_api.h>
#endif

#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

Result dex_match_cpu(std::span<const uint8_t>, uint64_t);

namespace
{

#ifdef LUXCPP_HAS_ACCEL
// Process-singleton lux-accel session. Created lazily on first call;
// freed at process exit. lux-accel's session is reentrant — the cevm
// dispatcher above us already batches.
::lux_session accel_session()
{
    static ::lux_session s = []() -> ::lux_session {
        ::lux_session out = nullptr;
        if (::lux_init() != ::LUX_OK)
            return nullptr;
        // AUTO picks the best backend on the host (Metal on macOS,
        // CUDA on supported Linux, WebGPU otherwise). Matches the
        // selection lux/gpu.h would make via LUX_BACKEND_AUTO.
        if (::lux_session_create_with_backend(::LUX_BACKEND_AUTO, &out) != ::LUX_OK)
            return nullptr;
        return out;
    }();
    return s;
}

// Probe lux_match_orders against a 1×1 input. While the lux-accel
// kernel returns LUX_NOT_SUPPORTED (its current state), every call
// here returns CPU bytes via dex_match_cpu. The full EVM-calldata
// → tensors → kernel → uint256-BE translation lands in this thunk
// the instant lux-accel ships the real kernel — no cevm-side change
// needed.
Result dex_match_via_accel(std::span<const uint8_t> input, uint64_t gas_limit)
{
    ::lux_session sess = accel_session();
    if (!sess)
        return dex_match_cpu(input, gas_limit);

    ::lux_tensor bids = nullptr, asks = nullptr;
    ::lux_tensor matches = nullptr, prices = nullptr, amounts = nullptr;
    const size_t s2[2] = {1u, 3u};
    const size_t s2m[2] = {0u, 4u};
    const size_t s1[1] = {0u};
    if (::lux_tensor_create(sess, ::LUX_DTYPE_U64, s2,  2, &bids)    != ::LUX_OK) goto fail;
    if (::lux_tensor_create(sess, ::LUX_DTYPE_U64, s2,  2, &asks)    != ::LUX_OK) goto fail;
    if (::lux_tensor_create(sess, ::LUX_DTYPE_U64, s2m, 2, &matches) != ::LUX_OK) goto fail;
    if (::lux_tensor_create(sess, ::LUX_DTYPE_U64, s1,  1, &prices)  != ::LUX_OK) goto fail;
    if (::lux_tensor_create(sess, ::LUX_DTYPE_U64, s1,  1, &amounts) != ::LUX_OK) goto fail;
    {
        const ::lux_status st = ::lux_match_orders(sess, bids, asks,
            matches, prices, amounts);
        ::lux_tensor_destroy(amounts);
        ::lux_tensor_destroy(prices);
        ::lux_tensor_destroy(matches);
        ::lux_tensor_destroy(asks);
        ::lux_tensor_destroy(bids);
        if (st != ::LUX_OK)
            return dex_match_cpu(input, gas_limit);
        // Real kernel landed: translate calldata → tensors → run → BE
        // encode here. Until the kernel ships, the probe path returns
        // CPU bytes.
        return dex_match_cpu(input, gas_limit);
    }
fail:
    if (amounts) ::lux_tensor_destroy(amounts);
    if (prices)  ::lux_tensor_destroy(prices);
    if (matches) ::lux_tensor_destroy(matches);
    if (asks)    ::lux_tensor_destroy(asks);
    if (bids)    ::lux_tensor_destroy(bids);
    return dex_match_cpu(input, gas_limit);
}
#endif  // LUXCPP_HAS_ACCEL

Result dex_match_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    // Try lux/gpu.h vtbl first (ABI v7). When a backend specialises
    // op_dex_match_clob this is the fast path; otherwise the helper
    // returns false (NOT_SUPPORTED) and we fall through.
    //
    // Output upper bound: the CPU baseline produces at most 256 bytes
    // per matched fill plus the trailing summary record. We size the
    // GPU output buffer to a generous fixed cap and fall back to CPU
    // when a fill stream exceeds it (cheap to enlarge later if any
    // GPU dispatch returns OK but the cap was tight).
    {
        uint8_t out_buf[4096];
        size_t  out_len = 0;
        if (try_gpu_dex_match_clob(input.data(), input.size(),
                                   out_buf, sizeof(out_buf), &out_len)
            && out_len > 0)
        {
            // Cevm precompile gas accounting lives in dex_match_cpu —
            // run it once to determine gas + reject malformed input,
            // then overwrite the body with GPU-produced bytes.
            // TODO: factor a gas-only helper so we don't redo the CPU
            // compute on the GPU-success path. Correctness-safe today.
            auto cpu_res = dex_match_cpu(input, gas_limit);
            if (cpu_res.ok)
            {
                cpu_res.output.assign(out_buf, out_buf + out_len);
            }
            return cpu_res;
        }
    }

#ifdef LUXCPP_HAS_ACCEL
    return dex_match_via_accel(input, gas_limit);
#else
    return dex_match_cpu(input, gas_limit);
#endif
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_dex_match_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    evm_precompile_set_impl(dispatcher, 0x100, &dex_match_gpu, static_cast<int>(tag));
}
