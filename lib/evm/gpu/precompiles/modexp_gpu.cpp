// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU-aware MODEXP precompile (0x05) — one wrapper, three platforms.
//
// Dispatches through lux_modexp in <lux/gpu.h> (ABI v6). The lux-gpu
// vtbl routes to op_modexp on the bound backend if specialised, else
// falls back to the canonical CPU c-abi (luxcpp/crypto/modexp). Output
// is byte-equal to modexp_cpu either way, so this wrapper is consensus-
// safe across Metal / CUDA / WebGPU / CPU.
//
// Replaces modexp_cuda.cpp — same gas accounting, same EIP-198 / 2565
// formula, single source of truth.

#include "gpu_probe.hpp"
#include "internal.hpp"
#include "precompile_dispatch.hpp"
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

Result modexp_cpu(std::span<const uint8_t>, uint64_t);

namespace
{
LuxGPU* gpu_handle()
{
    static LuxGPU* g = []() -> LuxGPU* {
        return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
    }();
    return g;
}

struct Header { uint64_t base_len; uint64_t exp_len; uint64_t mod_len; };

std::optional<Header> parse_header(std::span<const uint8_t> input)
{
    // EIP-198: first 96 bytes are base_len | exp_len | mod_len, each
    // a big-endian uint256. Reject if any upper 24 bytes are non-zero
    // (length > 2^64 would overflow gas calc).
    uint8_t buf[96]{};
    std::memcpy(buf, input.data(), std::min<size_t>(input.size(), sizeof(buf)));
    for (size_t i = 0; i < 24; ++i)
        if (buf[i] || buf[i+32] || buf[i+64]) return std::nullopt;
    auto read_be64 = [&](size_t off) {
        uint64_t v = 0;
        for (size_t i = 0; i < 8; ++i)
            v = (v << 8) | buf[off + i];
        return v;
    };
    return Header{read_be64(24), read_be64(56), read_be64(88)};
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

Result modexp_gpu(std::span<const uint8_t> input, uint64_t gas_limit)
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

    if (std::all_of(mod.begin(), mod.end(), [](uint8_t b) { return b == 0; }))
        return make_ok(gas, std::move(out));

    LuxGPU* gpu = gpu_handle();
    if (!gpu) return modexp_cpu(input, gas_limit);

    const LuxError err = lux_modexp(
        gpu,
        base.empty() ? nullptr : base.data(), base.size(),
        exp.empty()  ? nullptr : exp.data(),  exp.size(),
        mod.data(), mod.size(),
        out.data());
    if (err != LUX_OK) return modexp_cpu(input, gas_limit);
    return make_ok(gas, std::move(out));
}

}  // namespace
}  // namespace evm::gpu::precompile

extern "C" void evm_precompile_install_modexp_gpu(void* dispatcher)
{
    using namespace evm::gpu::precompile;
    const Backend tag = probe_gpu_backend();
    if (tag == Backend::None || tag == Backend::Cpu) return;
    evm_precompile_set_impl(dispatcher, 0x05, &modexp_gpu, static_cast<int>(tag));
}
