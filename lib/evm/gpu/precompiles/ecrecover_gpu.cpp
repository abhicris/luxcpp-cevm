// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware ECRECOVER precompile (0x01) — one wrapper, three platforms.
//
// Dispatches through lux_gpu_ecrecover_batch in <lux/gpu.h>. The lux-gpu
// library auto-detects the best backend (Metal on M4 Max, CUDA on DGX
// Spark, WebGPU on AMD Ryzen via Vulkan). This wrapper replaces the
// platform-specific ecrecover_metal.mm + ecrecover_cuda.cpp — same
// fallback policy, same gas accounting, byte-equal output to the CPU
// reference on every recovery the kernel handles.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"
#include <lux/gpu.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

// CPU baseline (ecrecover_cpu.cpp). Bound by default; this wrapper
// re-binds the address to the GPU dispatch when a backend is available.
Result ecrecover_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_handle()
{
    // Single backend handle for the wrapper's lifetime — created on
    // first call against whatever backend the dispatcher probed at
    // install time. The lux-gpu library returns the same singleton on
    // repeated calls for the same LuxBackend, so this is just a fast
    // local cache.
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}

Result ecrecover_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    constexpr uint64_t kGas = 3000;
    if (gas_limit < kGas)
    {
        Result r; r.out_of_gas = true; return r;
    }

    // Pad input to 128 bytes (hash[32] | v[32 BE] | r[32] | s[32]).
    uint8_t buf[128]{};
    std::memcpy(buf, input.data(), std::min<size_t>(input.size(), 128));

    // Validate v — must be 27 or 28 in big-endian uint256, all upper
    // bytes zero. Charge gas on input-shape failure (same as CPU).
    for (size_t i = 32; i < 63; ++i)
    {
        if (buf[i] != 0) { Result r; r.gas_used = kGas; return r; }
    }
    const uint8_t v = buf[63];
    if (v != 27 && v != 28) { Result r; r.gas_used = kGas; return r; }

    LuxGPU* gpu = gpu_handle();
    if (!gpu) return ecrecover_cpu(input, gas_limit);

    LuxEcrecoverInput sig;
    std::memset(&sig, 0, sizeof(sig));
    std::memcpy(sig.r, buf + 64, 32);
    std::memcpy(sig.s, buf + 96, 32);
    sig.v = static_cast<uint8_t>(v - 27);   // kernel expects 0/1
    std::memcpy(sig.msg_hash, buf, 32);

    LuxEcrecoverOutput out;
    std::memset(&out, 0, sizeof(out));

    const LuxError err = lux_gpu_ecrecover_batch(gpu, &sig, &out, 1);
    if (err != LUX_OK || !out.valid)
    {
        // Backend may reject a small set of edge cases (different per
        // platform). CPU reference is canonical for consensus.
        return ecrecover_cpu(input, gas_limit);
    }

    std::vector<uint8_t> output(32, 0);
    std::memcpy(output.data() + 12, out.address, 20);
    Result r;
    r.ok = true; r.gas_used = kGas; r.output = std::move(output);
    return r;
}

}  // namespace
}  // namespace evm::gpu::precompile

// Single installer for ECRECOVER across all GPU backends. Probes which
// backend lux-gpu would bind; binds the address only if a real GPU
// (not CPU) is available. Backend tag from probe_gpu_backend() is
// passed through so the dispatcher's telemetry reflects what's bound.
//
// Consensus gate: the Metal secp256k1 kernel under
// luxcpp/metal/src/shaders/crypto/secp256k1.metal returns valid=true
// with a non-byte-equal recovered address on a measurable fraction of
// random valid signatures (caught by test/unittests/
// precompile_residency_test.mm `ecrec.byte_equal`). Until the kernel is
// fixed and a per-sample byte-equality KAT passes, do NOT bind GPU
// dispatch for ECRECOVER on Metal. The CPU baseline stays canonical.
//
// Other backends (CUDA, WebGPU) currently have no ecrecover specializer
// either — the public lux_gpu_ecrecover_batch falls through to the
// canonical secp256k1 path when no vtbl slot is set. When a backend
// lands a verified-byte-equal kernel, drop the early-return below for
// that Backend value.
extern "C" void evm_precompile_install_ecrecover_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    if (tag == Backend::Metal) return;  // see consensus-gate comment above
    evm_precompile_set_impl(dispatcher, 0x01, &ecrecover_gpu, static_cast<int>(tag));
}
