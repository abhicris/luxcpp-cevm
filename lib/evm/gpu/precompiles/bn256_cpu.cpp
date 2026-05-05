// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// 0x06 BN256_ADD     — gas 150
// 0x07 BN256_MUL     — gas 6000
// 0x08 BN256_PAIRING — gas 45000 + 34000*k
//
// (Istanbul+ pricing.) All implemented via the canonical first-party
// luxcpp/crypto/bn254 surface (`evmmax::bn254::*` for the public API and
// `lux::crypto::bn254::*` for the lower-level G1 add we need internally —
// the public shim does not expose addition).
// CPU is the only consensus-safe path here: the pairing kernel in
// luxcpp/gpu does not currently implement BN254 pairings (only BLS12-381).

#include "internal.hpp"

#include <cevm_precompiles/bn254.hpp>

#include <bn254/cpp/bn254_fp.hpp>
#include <bn254/cpp/bn254_g1.hpp>

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace evm::gpu::precompile
{
namespace
{
namespace lc = lux::crypto::bn254;

using evmmax::bn254::AffinePoint;
using evmmax::bn254::ExtPoint;
using evmmax::bn254::G1Point;
using evmmax::bn254::validate;
using evmmax::bn254::mul;
using evmmax::bn254::pairing_check;

// Read a big-endian 32-byte field element into a U256.
inline lc::U256 read_u256(const uint8_t* p) noexcept
{
    return lc::U256::from_be32(p);
}

// Write a U256 to 32 big-endian bytes.
inline void write_u256(uint8_t* p, const lc::U256& v) noexcept
{
    v.to_be32(p);
}

// Decode a 64-byte affine point (two big-endian 32-byte limbs).
inline AffinePoint decode_affine(const uint8_t* p) noexcept
{
    return AffinePoint{read_u256(p), read_u256(p + 32)};
}

// Encode an affine point to 64 bytes.
inline void encode_affine(uint8_t* p, const AffinePoint& a) noexcept
{
    write_u256(p, a.x);
    write_u256(p + 32, a.y);
}

// Add two valid affine points using the canonical G1 Jacobian addition.
inline AffinePoint add_affine(const AffinePoint& p, const AffinePoint& q) noexcept
{
    // Convert API → canonical G1Affine in Montgomery form.
    auto to_g1 = [](const AffinePoint& pt) noexcept {
        lc::G1Affine a;
        if (pt.x.is_zero() && pt.y.is_zero())
        {
            a.x = lc::U256{}; a.y = lc::U256{}; a.infinity = true;
        }
        else
        {
            a.x = lc::to_mont_fp(pt.x);
            a.y = lc::to_mont_fp(pt.y);
            a.infinity = false;
        }
        return a;
    };

    const lc::G1Affine pa = to_g1(p);
    const lc::G1Affine qa = to_g1(q);
    const lc::G1Jac sum = lc::g1_add(lc::g1_to_jac(pa), lc::g1_to_jac(qa));
    const lc::G1Affine ar = lc::g1_to_affine(sum);

    AffinePoint r{};
    if (ar.infinity)
    {
        r.x = lc::U256{}; r.y = lc::U256{};
    }
    else
    {
        r.x = lc::from_mont_fp(ar.x);
        r.y = lc::from_mont_fp(ar.y);
    }
    return r;
}
}  // namespace

Result bn256_add_cpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 150;
    if (gas_limit < kGas)
        return make_oog();

    uint8_t buf[128]{};
    std::memcpy(buf, input.data(), std::min<size_t>(input.size(), sizeof(buf)));

    const auto p = decode_affine(buf);
    const auto q = decode_affine(buf + 64);
    if (!validate(p) || !validate(q))
        return make_failure(kGas);

    const auto r = add_affine(p, q);
    std::vector<uint8_t> out(64);
    encode_affine(out.data(), r);
    return make_ok(kGas, std::move(out));
}

Result bn256_mul_cpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr uint64_t kGas = 6000;
    if (gas_limit < kGas)
        return make_oog();

    uint8_t buf[96]{};
    std::memcpy(buf, input.data(), std::min<size_t>(input.size(), sizeof(buf)));

    const auto p = decode_affine(buf);
    if (!validate(p))
        return make_failure(kGas);

    const auto c = read_u256(buf + 64);
    const auto r = mul(p, c);
    std::vector<uint8_t> out(64);
    encode_affine(out.data(), r);
    return make_ok(kGas, std::move(out));
}

Result bn256_pairing_cpu(std::span<const uint8_t> input, uint64_t gas_limit)
{
    using namespace detail;
    constexpr size_t kPairSize = 192;
    if (input.size() % kPairSize != 0)
        return make_oog();

    const uint64_t k = input.size() / kPairSize;
    const uint64_t gas = 45000 + 34000 * k;
    if (gas_limit < gas)
        return make_oog();

    std::vector<std::pair<G1Point, ExtPoint>> pairs;
    pairs.reserve(k);
    for (size_t i = 0; i < k; ++i)
    {
        const uint8_t* p = input.data() + i * kPairSize;
        // G1 point: (x, y) — two 32-byte big-endian field elements.
        const G1Point pt{read_u256(p), read_u256(p + 32)};
        // G2 point: encoded as (x.imag, x.real, y.imag, y.real) per EIP-197.
        // ExtPoint stores (real, imag) per the c-abi convention used by
        // the canonical pairing — first = real (a0), second = imag (a1).
        const ExtPoint q{
            {read_u256(p + 96), read_u256(p + 64)},
            {read_u256(p + 160), read_u256(p + 128)},
        };
        pairs.emplace_back(pt, q);
    }

    const auto res = pairing_check(pairs);
    if (!res)
        return make_failure(gas);

    std::vector<uint8_t> out(32, 0);
    out[31] = *res ? 1 : 0;
    return make_ok(gas, std::move(out));
}
}  // namespace evm::gpu::precompile
