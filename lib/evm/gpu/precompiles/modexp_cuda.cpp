// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware MODEXP precompile (0x05) wrapper.
//
// Dispatches through lux_modexp() in <lux/gpu.h>, which routes to the
// backend's op_modexp vtbl slot if specialized — otherwise falls back
// to the canonical CPU c-abi (luxcpp/crypto/modexp). Either way the
// result is byte-equal to modexp_cpu(), so this wrapper is consensus-
// safe even when no GPU specialization exists.
//
// Why MODEXP wins on GPU (when specialized): large mod_len (≥ 1024
// bits) makes the Karatsuba × Montgomery inner loop the dominant cost.
// At that scale the per-call ~50–200 µs kernel-launch overhead is
// amortized many times over. Small mod_len calls (RSA-256 / RSA-512
// territory) stay CPU even when the vtbl is specialized — the GPU
// plugin's threshold check inside op_modexp handles that.

#include "precompile_dispatch.hpp"
#include "internal.hpp"
#include <lux/gpu.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace evm::gpu::precompile
{
extern "C" void evm_precompile_set_impl(
    void* dispatcher, uint16_t address, Result (*fn)(std::span<const uint8_t>, uint64_t),
    int backend_id) noexcept;

// CPU baseline (defined in modexp_cpu.cpp). Used as the final fallback
// when GPU init fails.
Result modexp_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_cuda()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_CUDA);
    }();
    return g;
}

// EIP-198 / EIP-2565 gas helpers — identical to modexp_cpu.cpp so the
// wrapper charges the same gas regardless of which backend executed.
struct Header { uint64_t base_len; uint64_t exp_len; uint64_t mod_len; };

std::optional<Header> parse_header(std::span<const uint8_t> input)
{
    uint8_t buf[96]{};
    std::memcpy(buf, input.data(), std::min<size_t>(input.size(), sizeof(buf)));
    const uint64_t b = static_cast<uint64_t>(buf[24]) << 56 | static_cast<uint64_t>(buf[25]) << 48 |
                       static_cast<uint64_t>(buf[26]) << 40 | static_cast<uint64_t>(buf[27]) << 32 |
                       static_cast<uint64_t>(buf[28]) << 24 | static_cast<uint64_t>(buf[29]) << 16 |
                       static_cast<uint64_t>(buf[30]) <<  8 | static_cast<uint64_t>(buf[31]);
    const uint64_t e = static_cast<uint64_t>(buf[56]) << 56 | static_cast<uint64_t>(buf[57]) << 48 |
                       static_cast<uint64_t>(buf[58]) << 40 | static_cast<uint64_t>(buf[59]) << 32 |
                       static_cast<uint64_t>(buf[60]) << 24 | static_cast<uint64_t>(buf[61]) << 16 |
                       static_cast<uint64_t>(buf[62]) <<  8 | static_cast<uint64_t>(buf[63]);
    const uint64_t m = static_cast<uint64_t>(buf[88]) << 56 | static_cast<uint64_t>(buf[89]) << 48 |
                       static_cast<uint64_t>(buf[90]) << 40 | static_cast<uint64_t>(buf[91]) << 32 |
                       static_cast<uint64_t>(buf[92]) << 24 | static_cast<uint64_t>(buf[93]) << 16 |
                       static_cast<uint64_t>(buf[94]) <<  8 | static_cast<uint64_t>(buf[95]);
    // Reject if any of the first 24 bytes of any length is non-zero
    // (length > 2^64 — gas would overflow).
    for (size_t i = 0; i < 24; ++i)
        if (buf[i] || buf[i+32] || buf[i+64]) return std::nullopt;
    return Header{b, e, m};
}

uint64_t adjusted_exp_len(
    std::span<const uint8_t> input, uint64_t base_len, uint64_t exp_len) noexcept
{
    const uint64_t head_len = std::min<uint64_t>(exp_len, 32);
    const size_t head_off = 96 + base_len;
    uint8_t head[32]{};
    if (head_off < input.size())
    {
        const size_t avail = input.size() - head_off;
        std::memcpy(head, input.data() + head_off, std::min<size_t>(avail, head_len));
    }
    size_t top = head_len;
    for (size_t i = 0; i < head_len; ++i)
        if (head[i] != 0) { top = i; break; }
    uint64_t bit_width = 0;
    if (top < head_len)
        bit_width = 8 * (head_len - top - 1) +
                    static_cast<uint64_t>(std::bit_width(head[top]));
    const uint64_t tail_len = exp_len - head_len;
    const uint64_t head_bits = (bit_width > 0) ? bit_width - 1 : 0;
    return std::max<uint64_t>(8 * tail_len + head_bits, 1);
}

Result modexp_cuda(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    const auto h = parse_header(input);
    if (!h) return make_oog();

    const uint64_t max_len = std::max(h->base_len, h->mod_len);
    const uint64_t words = (max_len + 7) / 8;
    const uint64_t complexity = words * words;
    const uint64_t adj = adjusted_exp_len(input, h->base_len, h->exp_len);
    uint64_t gas = (complexity * adj) / 3;
    if (gas < 200) gas = 200;

    if (gas_limit < gas) return make_oog();

    std::vector<uint8_t> out(static_cast<size_t>(h->mod_len), 0);
    if (h->mod_len == 0) return make_ok(gas, std::move(out));

    // Extract base/exp/mod segments from input — same offsets as
    // modexp_cpu.cpp.
    const size_t header = 96;
    std::vector<uint8_t> base(static_cast<size_t>(h->base_len), 0);
    std::vector<uint8_t> exp(static_cast<size_t>(h->exp_len), 0);
    std::vector<uint8_t> mod(static_cast<size_t>(h->mod_len), 0);
    auto copy_seg = [&](size_t off, std::vector<uint8_t>& dst) {
        if (off >= input.size() || dst.empty()) return;
        const size_t avail = input.size() - off;
        std::memcpy(dst.data(), input.data() + off, std::min(avail, dst.size()));
    };
    copy_seg(header, base);
    copy_seg(header + h->base_len, exp);
    copy_seg(header + h->base_len + h->exp_len, mod);

    // EIP-198: zero modulus → zero output.
    if (std::all_of(mod.begin(), mod.end(), [](uint8_t b) { return b == 0; }))
        return make_ok(gas, std::move(out));

    LuxGPU* gpu = gpu_cuda();
    if (!gpu) return modexp_cpu(input, gas_limit);   // CUDA init failed.

    const LuxError err = lux_modexp(
        gpu,
        base.empty() ? nullptr : base.data(), base.size(),
        exp.empty()  ? nullptr : exp.data(),  exp.size(),
        mod.data(), mod.size(),
        out.data());
    if (err != LUX_OK)
        return modexp_cpu(input, gas_limit);          // GPU op failed → CPU.
    return make_ok(gas, std::move(out));
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_modexp_cuda(void* dispatcher)
{
    using namespace evm::gpu::precompile;

    // Probe: only override CPU if CUDA backend init succeeds. The
    // backend may or may not specialize op_modexp — the dispatcher
    // through lux_modexp will fall back to CPU c-abi in either case,
    // but binding only when CUDA exists keeps Backend::Cuda telemetry
    // honest.
    LuxGPU* g = lux_gpu_create_with_backend(LUX_BACKEND_CUDA);
    if (!g) return;
    lux_gpu_destroy(g);

    // Backend::Cuda == 3.
    evm_precompile_set_impl(dispatcher, 0x05, &modexp_cuda, 3);
}
