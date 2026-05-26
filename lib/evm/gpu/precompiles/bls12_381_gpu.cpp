// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware BLS12-381 precompiles (0x0b..0x11, EIP-2537) — one wrapper,
// three platforms.
//
// Each EIP-2537 address has its own input format with leading 16-byte
// zero padding per 48-byte field element, plus R-subgroup checks that
// every consensus client must perform. The blst-backed CPU path in
// cevm_precompiles already does this correctly; it is also faster than
// any GPU path that would have to round-trip the input format through
// pinned host memory for a single per-call op.
//
// Pairing-heavy or batched MSM workloads do amortise GPU dispatch, but
// the EVM precompile is called one-at-a-time from the kernel so even a
// pairing call is dispatch-overhead bound at typical inputs (k ≤ 8).
//
// This wrapper keeps the install-time probe so a CUDA/Metal/WebGPU
// build reports the backend correctly, then forwards each call to the
// CPU baselines. The forward is the structural seam — when a future
// EIP-2537-compatible GPU pairing/MSM lands in <lux/gpu.h> (subgroup-
// check + zero-pad-aware), the forwards become lux_bls12_381_* calls in
// one place and every backend lights up.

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

Result bls12_g1add_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g1msm_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g2add_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_g2msm_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_pairing_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_map_fp_to_g1_cpu(std::span<const uint8_t>, uint64_t);
Result bls12_map_fp2_to_g2_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
// Until a GPU EIP-2537 verifier exists in <lux/gpu.h>, every entry
// forwards to the CPU baseline. Keeping one thunk per address (rather
// than a single shared "fallback to CPU" thunk) preserves the per-
// precompile dispatch in the table — the dispatcher gets a single
// indirect call per precompile, not a switch over addresses.
Result bls12_g1add_gpu  (std::span<const uint8_t> in, uint64_t g) { return bls12_g1add_cpu(in, g); }
Result bls12_g1msm_gpu  (std::span<const uint8_t> in, uint64_t g) { return bls12_g1msm_cpu(in, g); }
Result bls12_g2add_gpu  (std::span<const uint8_t> in, uint64_t g) { return bls12_g2add_cpu(in, g); }
Result bls12_g2msm_gpu  (std::span<const uint8_t> in, uint64_t g) { return bls12_g2msm_cpu(in, g); }
Result bls12_pairing_gpu(std::span<const uint8_t> in, uint64_t g) { return bls12_pairing_cpu(in, g); }
Result bls12_map_fp_to_g1_gpu (std::span<const uint8_t> in, uint64_t g) { return bls12_map_fp_to_g1_cpu(in, g); }
Result bls12_map_fp2_to_g2_gpu(std::span<const uint8_t> in, uint64_t g) { return bls12_map_fp2_to_g2_cpu(in, g); }
}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_bls12_381_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    const int id = static_cast<int>(tag);
    evm_precompile_set_impl(dispatcher, 0x0b, &bls12_g1add_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0c, &bls12_g1msm_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0d, &bls12_g2add_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0e, &bls12_g2msm_gpu,         id);
    evm_precompile_set_impl(dispatcher, 0x0f, &bls12_pairing_gpu,       id);
    evm_precompile_set_impl(dispatcher, 0x10, &bls12_map_fp_to_g1_gpu,  id);
    evm_precompile_set_impl(dispatcher, 0x11, &bls12_map_fp2_to_g2_gpu, id);
}
