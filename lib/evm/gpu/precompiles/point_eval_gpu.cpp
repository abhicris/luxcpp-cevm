// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware POINT_EVAL precompile (0x0a, EIP-4844) — one wrapper, three
// platforms.
//
// Today this wrapper installs only the install-time probe (so the
// dispatcher's per-precompile Backend tag reflects the GPU when one is
// present), then forwards every call to the CPU baseline. Reason: the
// EIP-4844 KZG verifier needs the canonical trusted-setup G2 element
// baked in. lux_kzg_verify() in <lux/gpu.h> takes the SRS as a runtime
// argument but the cevm c-kzg layer (point_eval_cpu.cpp via
// cevm::crypto::kzg_verify_proof) owns the canonical SRS — moving that
// SRS into lux-gpu is the unlock for GPU-side EIP-4844 verification.
//
// The pattern stays uniform with ecrecover_gpu / modexp_gpu / bn256_gpu
// so when the SRS lands in lux-gpu we replace the CPU forward below with
// a lux_kzg_verify call and the wrapper is GPU-resident on all three
// platforms in one commit.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"
#include <lux/gpu.h>

#include <cstdint>
#include <span>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

Result point_eval_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
Result point_eval_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    // CPU path is canonical until the EIP-4844 SRS is exposed through
    // <lux/gpu.h>. See file header for the unblocker.
    return point_eval_cpu(input, gas_limit);
}
}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_point_eval_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    // Reinstall as Backend::tag so dispatcher telemetry reflects which
    // GPU substrate is present — even though the call path itself still
    // bottoms out in cevm::crypto::kzg_verify_proof until the EIP-4844
    // SRS path lands.
    evm_precompile_set_impl(dispatcher, 0x0a, &point_eval_gpu, static_cast<int>(tag));
}
