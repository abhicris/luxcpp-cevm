// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file tx.hpp
/// Raw transaction decoding (legacy / EIP-2930 / EIP-1559) plus signing-hash
/// reconstruction and sender recovery via secp256k1. Sized for cevm's plugin
/// process: header-only, no third-party deps beyond what cevm already links.

#pragma once

#include <cevm_precompiles/keccak.hpp>
#include <cevm_precompiles/secp256k1.hpp>
#include <evmc/evmc.hpp>
#include <intx/intx.hpp>
#include <state/processor.hpp>

#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cevm
{

using intx::uint256;

/// RLP item kind.
enum class RlpKind : uint8_t
{
    bytes,
    list,
};

/// RLP decoder over a contiguous byte slice. Maintains an offset cursor and
/// throws std::runtime_error on malformed input. All decode primitives
/// advance the cursor by exactly the bytes they consume.
class RlpDecoder
{
public:
    explicit RlpDecoder(const uint8_t* data, size_t size) noexcept : d_{data}, n_{size}, off_{0} {}
    explicit RlpDecoder(std::span<const uint8_t> s) noexcept : d_{s.data()}, n_{s.size()}, off_{0} {}

    [[nodiscard]] bool eof() const noexcept { return off_ >= n_; }
    [[nodiscard]] size_t remaining() const noexcept { return n_ - off_; }
    [[nodiscard]] size_t offset() const noexcept { return off_; }

    /// Peek the kind of the next item without consuming.
    [[nodiscard]] RlpKind peek_kind() const
    {
        require(off_ < n_, "rlp: EOF");
        return d_[off_] >= 0xc0 ? RlpKind::list : RlpKind::bytes;
    }

    /// Peek the byte length of the next item's payload (not including header).
    [[nodiscard]] size_t peek_payload_len() const
    {
        require(off_ < n_, "rlp: EOF");
        const auto b0 = d_[off_];
        if (b0 < 0x80) return 1;
        if (b0 < 0xb8) return static_cast<size_t>(b0 - 0x80);
        if (b0 < 0xc0) return read_be(d_ + off_ + 1, b0 - 0xb7);
        if (b0 < 0xf8) return static_cast<size_t>(b0 - 0xc0);
        return read_be(d_ + off_ + 1, b0 - 0xf7);
    }

    /// Total bytes (header + payload) of the next item.
    [[nodiscard]] size_t peek_total_len() const
    {
        require(off_ < n_, "rlp: EOF");
        const auto b0 = d_[off_];
        if (b0 < 0x80) return 1;
        if (b0 < 0xb8) return 1 + static_cast<size_t>(b0 - 0x80);
        if (b0 < 0xc0) {
            const auto ll = b0 - 0xb7;
            return 1 + ll + read_be(d_ + off_ + 1, ll);
        }
        if (b0 < 0xf8) return 1 + static_cast<size_t>(b0 - 0xc0);
        const auto ll = b0 - 0xf7;
        return 1 + ll + read_be(d_ + off_ + 1, ll);
    }

    /// Decode a byte string. Returns a span aliasing the input buffer.
    std::span<const uint8_t> read_bytes()
    {
        require(off_ < n_, "rlp: EOF");
        const auto b0 = d_[off_];
        require(b0 < 0xc0, "rlp: expected bytes, got list");

        if (b0 < 0x80) {
            std::span<const uint8_t> s(d_ + off_, 1);
            ++off_;
            return s;
        }
        if (b0 < 0xb8) {
            const size_t len = static_cast<size_t>(b0 - 0x80);
            require(off_ + 1 + len <= n_, "rlp: truncated short bytes");
            std::span<const uint8_t> s(d_ + off_ + 1, len);
            off_ += 1 + len;
            return s;
        }
        const size_t ll = b0 - 0xb7;
        require(off_ + 1 + ll <= n_, "rlp: truncated long-bytes header");
        const size_t len = read_be(d_ + off_ + 1, ll);
        require(off_ + 1 + ll + len <= n_, "rlp: truncated long bytes");
        std::span<const uint8_t> s(d_ + off_ + 1 + ll, len);
        off_ += 1 + ll + len;
        return s;
    }

    /// Decode a uint256 from byte string (big-endian, leading-zeros stripped).
    uint256 read_uint256()
    {
        const auto s = read_bytes();
        require(s.size() <= 32, "rlp: integer > 32 bytes");
        uint8_t buf[32] = {};
        std::memcpy(buf + (32 - s.size()), s.data(), s.size());
        return intx::be::load<uint256>(buf);
    }

    /// Decode a uint64.
    uint64_t read_uint64()
    {
        const auto s = read_bytes();
        require(s.size() <= 8, "rlp: integer > 8 bytes");
        uint64_t v = 0;
        for (auto b : s) v = (v << 8) | b;
        return v;
    }

    /// Open a list. Returns a sub-decoder positioned at the first element.
    /// The caller is responsible for tracking when the inner cursor reaches
    /// the end. After consuming the inner items, advances the outer cursor
    /// past the entire list.
    RlpDecoder open_list()
    {
        require(off_ < n_, "rlp: EOF");
        const auto b0 = d_[off_];
        require(b0 >= 0xc0, "rlp: expected list");

        if (b0 < 0xf8) {
            const size_t len = static_cast<size_t>(b0 - 0xc0);
            require(off_ + 1 + len <= n_, "rlp: truncated short list");
            RlpDecoder inner(d_ + off_ + 1, len);
            off_ += 1 + len;
            return inner;
        }
        const size_t ll = b0 - 0xf7;
        require(off_ + 1 + ll <= n_, "rlp: truncated long-list header");
        const size_t len = read_be(d_ + off_ + 1, ll);
        require(off_ + 1 + ll + len <= n_, "rlp: truncated long list");
        RlpDecoder inner(d_ + off_ + 1 + ll, len);
        off_ += 1 + ll + len;
        return inner;
    }

    /// Skip the next item without reading it.
    void skip()
    {
        const auto total = peek_total_len();
        off_ += total;
    }

    /// Return a span over the bytes from start to current offset.
    std::span<const uint8_t> slice_from(size_t start) const noexcept
    {
        return {d_ + start, off_ - start};
    }

private:
    const uint8_t* d_;
    size_t n_;
    size_t off_;

    static void require(bool cond, const char* msg)
    {
        if (!cond) throw std::runtime_error(msg);
    }

    static size_t read_be(const uint8_t* p, size_t n)
    {
        size_t v = 0;
        for (size_t i = 0; i < n; ++i) v = (v << 8) | p[i];
        return v;
    }
};

/// Minimal RLP encoder used for re-serialization (signing-hash preimage).
struct RlpEncoder
{
    std::vector<uint8_t> out;

    void put_bytes(const uint8_t* d, size_t n)
    {
        if (n == 1 && d[0] < 0x80) {
            out.push_back(d[0]);
        } else if (n < 56) {
            out.push_back(static_cast<uint8_t>(0x80 + n));
            out.insert(out.end(), d, d + n);
        } else {
            uint8_t lb[8]; int ll = 0; auto t = n;
            while (t) { lb[7 - ll++] = static_cast<uint8_t>(t & 0xff); t >>= 8; }
            out.push_back(static_cast<uint8_t>(0xb7 + ll));
            out.insert(out.end(), lb + (8 - ll), lb + 8);
            out.insert(out.end(), d, d + n);
        }
    }

    void put_uint64(uint64_t v)
    {
        if (v == 0) { out.push_back(0x80); return; }
        uint8_t b[8]; int n = 0;
        while (v) { b[7 - n++] = static_cast<uint8_t>(v & 0xff); v >>= 8; }
        put_bytes(b + (8 - n), static_cast<size_t>(n));
    }

    void put_uint256(const uint256& v)
    {
        if (v == 0) { out.push_back(0x80); return; }
        const auto be = intx::be::store<evmc::bytes32>(v);
        size_t i = 0; while (i < 32 && be.bytes[i] == 0) ++i;
        put_bytes(be.bytes + i, 32 - i);
    }

    void put_address(const evmc::address& a)
    {
        put_bytes(a.bytes, 20);
    }

    void put_bytes32(const evmc::bytes32& h)
    {
        put_bytes(h.bytes, 32);
    }

    void put_empty_address() { out.push_back(0x80); }

    /// Wrap accumulated payload into an outer list. Returns the wrapped bytes.
    std::vector<uint8_t> finalize_as_list() &&
    {
        std::vector<uint8_t> wrapped;
        const auto n = out.size();
        if (n < 56) {
            wrapped.push_back(static_cast<uint8_t>(0xc0 + n));
        } else {
            uint8_t lb[8]; int ll = 0; auto t = n;
            while (t) { lb[7 - ll++] = static_cast<uint8_t>(t & 0xff); t >>= 8; }
            wrapped.push_back(static_cast<uint8_t>(0xf7 + ll));
            wrapped.insert(wrapped.end(), lb + (8 - ll), lb + 8);
        }
        wrapped.insert(wrapped.end(), out.begin(), out.end());
        return wrapped;
    }
};

/// Decoded raw transaction. Maps onto evm::state::Transaction with extra
/// metadata (hash, type) preserved for receipt indexing.
struct RawTx
{
    enum class Type : uint8_t { legacy = 0, access_list = 1, eip1559 = 2 };

    Type type = Type::legacy;
    uint64_t chain_id = 0;
    uint64_t nonce = 0;
    uint256 gas_price = 0;          // For 1559: max_fee_per_gas
    uint256 max_priority_fee = 0;   // 1559 only
    uint64_t gas_limit = 0;
    std::optional<evmc::address> to;
    uint256 value = 0;
    std::vector<uint8_t> data;

    // Signature
    uint8_t r[32] = {};
    uint8_t s[32] = {};
    uint8_t y_parity = 0;           // 0 or 1
    bool legacy_eip155 = false;     // Legacy with chain_id-encoded v
    uint64_t legacy_v = 0;          // raw v from legacy RLP

    // Recovered
    evmc::address sender{};
    evmc::bytes32 hash{};           // tx hash (keccak of the wire bytes)
    evmc::bytes32 sig_hash{};       // signing-hash preimage (for ecrecover)

    /// Convert to evm::state::Transaction for the processor.
    evm::state::Transaction to_state_tx() const noexcept
    {
        evm::state::Transaction tx;
        tx.sender = sender;
        tx.recipient = to.value_or(evmc::address{});
        tx.value = value;
        tx.gas_price = gas_price;  // For 1559 we treat as effective for now.
        tx.gas_limit = gas_limit;
        tx.nonce = nonce;
        tx.data = data;
        tx.is_create = !to.has_value();
        std::memcpy(tx.sig_r, r, 32);
        std::memcpy(tx.sig_s, s, 32);
        tx.sig_v = y_parity;
        std::memcpy(tx.msg_hash, sig_hash.bytes, 32);
        tx.has_signature = true;
        return tx;
    }
};

/// Compute keccak256 of raw bytes into a bytes32.
inline evmc::bytes32 keccak_b32(const uint8_t* data, size_t n) noexcept
{
    const auto k = ethash::keccak256(data, n);
    evmc::bytes32 r{};
    std::memcpy(r.bytes, k.bytes, 32);
    return r;
}

inline evmc::bytes32 keccak_b32(std::span<const uint8_t> s) noexcept
{
    return keccak_b32(s.data(), s.size());
}

/// Decode a legacy transaction (no EIP-2718 envelope).
/// Wire shape: rlp([nonce, gasPrice, gas, to, value, data, v, r, s])
inline RawTx decode_legacy_tx(std::span<const uint8_t> raw)
{
    RawTx tx;
    tx.type = RawTx::Type::legacy;

    RlpDecoder outer(raw);
    auto items = outer.open_list();

    tx.nonce = items.read_uint64();
    tx.gas_price = items.read_uint256();
    tx.gas_limit = items.read_uint64();

    auto to_bytes = items.read_bytes();
    if (to_bytes.size() == 20) {
        evmc::address a{};
        std::memcpy(a.bytes, to_bytes.data(), 20);
        tx.to = a;
    } else if (to_bytes.empty()) {
        tx.to = std::nullopt;
    } else {
        throw std::runtime_error("rlp tx: invalid to length");
    }

    tx.value = items.read_uint256();
    auto data_bytes = items.read_bytes();
    tx.data.assign(data_bytes.begin(), data_bytes.end());

    const uint64_t v_raw = items.read_uint64();
    auto r_bytes = items.read_bytes();
    auto s_bytes = items.read_bytes();

    if (r_bytes.size() > 32 || s_bytes.size() > 32)
        throw std::runtime_error("rlp tx: r/s overflow");
    std::memcpy(tx.r + (32 - r_bytes.size()), r_bytes.data(), r_bytes.size());
    std::memcpy(tx.s + (32 - s_bytes.size()), s_bytes.data(), s_bytes.size());

    tx.legacy_v = v_raw;

    // EIP-155: v = chainId * 2 + 35 (or 36) → recovery_id = (v - chainId*2 - 35)
    if (v_raw == 27 || v_raw == 28) {
        tx.y_parity = static_cast<uint8_t>(v_raw - 27);
        tx.chain_id = 0;
        tx.legacy_eip155 = false;
    } else if (v_raw >= 35) {
        tx.legacy_eip155 = true;
        tx.chain_id = (v_raw - 35) / 2;
        tx.y_parity = static_cast<uint8_t>((v_raw - 35) % 2);
    } else {
        throw std::runtime_error("rlp tx: invalid v");
    }

    // Hash: keccak of the original wire bytes.
    tx.hash = keccak_b32(raw);

    // Signing-hash preimage:
    //   EIP-155: rlp([nonce, gasPrice, gas, to, value, data, chainId, 0, 0])
    //   pre-155: rlp([nonce, gasPrice, gas, to, value, data])
    RlpEncoder enc;
    enc.put_uint64(tx.nonce);
    enc.put_uint256(tx.gas_price);
    enc.put_uint64(tx.gas_limit);
    if (tx.to.has_value()) enc.put_address(*tx.to); else enc.put_empty_address();
    enc.put_uint256(tx.value);
    enc.put_bytes(tx.data.data(), tx.data.size());
    if (tx.legacy_eip155) {
        enc.put_uint64(tx.chain_id);
        enc.put_uint64(0);
        enc.put_uint64(0);
    }
    auto preimage = std::move(enc).finalize_as_list();
    tx.sig_hash = keccak_b32(preimage.data(), preimage.size());

    return tx;
}

/// Decode an EIP-2930 transaction (type-1 envelope).
inline RawTx decode_eip2930_tx(std::span<const uint8_t> raw)
{
    RawTx tx;
    tx.type = RawTx::Type::access_list;

    // Drop type byte; payload is the rlp-list.
    std::span<const uint8_t> payload(raw.data() + 1, raw.size() - 1);
    RlpDecoder outer(payload);
    auto items = outer.open_list();

    tx.chain_id = items.read_uint64();
    tx.nonce = items.read_uint64();
    tx.gas_price = items.read_uint256();
    tx.gas_limit = items.read_uint64();

    auto to_bytes = items.read_bytes();
    if (to_bytes.size() == 20) {
        evmc::address a{}; std::memcpy(a.bytes, to_bytes.data(), 20); tx.to = a;
    } else if (to_bytes.empty()) {
        tx.to = std::nullopt;
    } else {
        throw std::runtime_error("rlp tx: invalid to length");
    }

    tx.value = items.read_uint256();
    auto data_bytes = items.read_bytes();
    tx.data.assign(data_bytes.begin(), data_bytes.end());
    items.skip();  // accessList — recorded but not used in C.1 execution

    const uint64_t y = items.read_uint64();
    if (y > 1) throw std::runtime_error("rlp tx: bad y_parity");
    tx.y_parity = static_cast<uint8_t>(y);
    auto r_bytes = items.read_bytes();
    auto s_bytes = items.read_bytes();
    std::memcpy(tx.r + (32 - r_bytes.size()), r_bytes.data(), r_bytes.size());
    std::memcpy(tx.s + (32 - s_bytes.size()), s_bytes.data(), s_bytes.size());

    tx.hash = keccak_b32(raw);

    // Signing-hash preimage: 0x01 || rlp([chain_id, nonce, gasPrice, gas, to, value, data, accessList])
    RlpEncoder enc;
    enc.put_uint64(tx.chain_id);
    enc.put_uint64(tx.nonce);
    enc.put_uint256(tx.gas_price);
    enc.put_uint64(tx.gas_limit);
    if (tx.to.has_value()) enc.put_address(*tx.to); else enc.put_empty_address();
    enc.put_uint256(tx.value);
    enc.put_bytes(tx.data.data(), tx.data.size());
    enc.out.push_back(0xc0);  // empty accessList
    auto inner = std::move(enc).finalize_as_list();
    std::vector<uint8_t> preimage;
    preimage.reserve(inner.size() + 1);
    preimage.push_back(0x01);
    preimage.insert(preimage.end(), inner.begin(), inner.end());
    tx.sig_hash = keccak_b32(preimage.data(), preimage.size());

    return tx;
}

/// Decode an EIP-1559 transaction (type-2 envelope).
inline RawTx decode_eip1559_tx(std::span<const uint8_t> raw)
{
    RawTx tx;
    tx.type = RawTx::Type::eip1559;

    std::span<const uint8_t> payload(raw.data() + 1, raw.size() - 1);
    RlpDecoder outer(payload);
    auto items = outer.open_list();

    tx.chain_id = items.read_uint64();
    tx.nonce = items.read_uint64();
    tx.max_priority_fee = items.read_uint256();
    tx.gas_price = items.read_uint256();   // max_fee_per_gas
    tx.gas_limit = items.read_uint64();

    auto to_bytes = items.read_bytes();
    if (to_bytes.size() == 20) {
        evmc::address a{}; std::memcpy(a.bytes, to_bytes.data(), 20); tx.to = a;
    } else if (to_bytes.empty()) {
        tx.to = std::nullopt;
    } else {
        throw std::runtime_error("rlp tx: invalid to length");
    }

    tx.value = items.read_uint256();
    auto data_bytes = items.read_bytes();
    tx.data.assign(data_bytes.begin(), data_bytes.end());
    items.skip();  // accessList

    const uint64_t y = items.read_uint64();
    if (y > 1) throw std::runtime_error("rlp tx: bad y_parity");
    tx.y_parity = static_cast<uint8_t>(y);
    auto r_bytes = items.read_bytes();
    auto s_bytes = items.read_bytes();
    std::memcpy(tx.r + (32 - r_bytes.size()), r_bytes.data(), r_bytes.size());
    std::memcpy(tx.s + (32 - s_bytes.size()), s_bytes.data(), s_bytes.size());

    tx.hash = keccak_b32(raw);

    // Signing-hash preimage: 0x02 || rlp([chain_id, nonce, maxPriority, maxFee, gas, to, value, data, accessList])
    RlpEncoder enc;
    enc.put_uint64(tx.chain_id);
    enc.put_uint64(tx.nonce);
    enc.put_uint256(tx.max_priority_fee);
    enc.put_uint256(tx.gas_price);
    enc.put_uint64(tx.gas_limit);
    if (tx.to.has_value()) enc.put_address(*tx.to); else enc.put_empty_address();
    enc.put_uint256(tx.value);
    enc.put_bytes(tx.data.data(), tx.data.size());
    enc.out.push_back(0xc0);
    auto inner = std::move(enc).finalize_as_list();
    std::vector<uint8_t> preimage;
    preimage.reserve(inner.size() + 1);
    preimage.push_back(0x02);
    preimage.insert(preimage.end(), inner.begin(), inner.end());
    tx.sig_hash = keccak_b32(preimage.data(), preimage.size());

    return tx;
}

/// Decode any supported raw transaction.
inline RawTx decode_raw_tx(std::span<const uint8_t> raw)
{
    if (raw.empty()) throw std::runtime_error("empty raw tx");
    const auto b0 = raw[0];
    if (b0 >= 0xc0) return decode_legacy_tx(raw);    // RLP list = legacy
    if (b0 == 0x01) return decode_eip2930_tx(raw);
    if (b0 == 0x02) return decode_eip1559_tx(raw);
    throw std::runtime_error("unsupported tx type");
}

/// Recover sender for a decoded tx. Throws on signature failure.
inline void recover_sender(RawTx& tx)
{
    auto h = std::span<const uint8_t, 32>{tx.sig_hash.bytes, 32};
    auto rsp = std::span<const uint8_t, 32>{tx.r, 32};
    auto ssp = std::span<const uint8_t, 32>{tx.s, 32};
    const auto addr = evmmax::secp256k1::ecrecover(h, rsp, ssp, tx.y_parity != 0);
    if (!addr) throw std::runtime_error("ecrecover failed");
    tx.sender = *addr;
}

}  // namespace cevm
