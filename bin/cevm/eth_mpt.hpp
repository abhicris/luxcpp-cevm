// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Self-contained Ethereum MPT (Merkle Patricia Trie) + RLP encoder for
// computing canonical block hashes and state roots.
//
// Pulled out as a separate header so that the cevm binary does not need to
// link against the test/state or test/utils trees (which would drag in
// cevm::state::TestState + the rest of the test harness).
//
// Algorithmic correspondence: this is an insert-only MPT identical in
// behavior to ~/work/luxcpp/cevm/test/utils/mpt.cpp (which is used by the
// reference `cevm::state::mpt_hash(test::TestState)` to compute go-ethereum-
// equivalent state roots in the existing test suite). We re-implement here
// to keep the cevm bin's link graph minimal — same logic, no shared TUs.

#pragma once

#include <cevm_precompiles/keccak.hpp>
#include <evmc/bytes.hpp>
#include <evmc/evmc.hpp>
#include <intx/intx.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace cevm::eth
{

using bytes = evmc::bytes;
using bytes_view = evmc::bytes_view;
using bytes32 = evmc::bytes32;
using address = evmc::address;

// keccak256(RLP("")) = keccak256({0x80}) — the empty-trie root hash.
inline constexpr std::array<uint8_t, 32> EMPTY_MPT_ROOT_RAW = {
    0x56,0xe8,0x1f,0x17,0x1b,0xcc,0x55,0xa6, 0xff,0x83,0x45,0xe6,0x92,0xc0,0xf8,0x6e,
    0x5b,0x48,0xe0,0x1b,0x99,0x6c,0xad,0xc0, 0x01,0x62,0x2f,0xb5,0xe3,0x63,0xb4,0x21,
};
// keccak256("") = the codehash for accounts with no code.
inline constexpr std::array<uint8_t, 32> EMPTY_CODE_HASH_RAW = {
    0xc5,0xd2,0x46,0x01,0x86,0xf7,0x23,0x3c, 0x92,0x7e,0x7d,0xb2,0xdc,0xc7,0x03,0xc0,
    0xe5,0x00,0xb6,0x53,0xca,0x82,0x27,0x3b, 0x7b,0xfa,0xd8,0x04,0x5d,0x85,0xa4,0x70,
};
// keccak256(RLP([])) = keccak256({0xc0}) — the empty-uncle-list hash
// (sha3Uncles for any block with no uncles).
inline constexpr std::array<uint8_t, 32> EMPTY_UNCLE_HASH_RAW = {
    0x1d,0xcc,0x4d,0xe8,0xde,0xc7,0x5d,0x7a, 0xab,0x85,0xb5,0x67,0xb6,0xcc,0xd4,0x1a,
    0xd3,0x12,0x45,0x1b,0x94,0x8a,0x74,0x13, 0xf0,0xa1,0x42,0xfd,0x40,0xd4,0x93,0x47,
};

inline bytes32 to_bytes32(const std::array<uint8_t, 32>& a) noexcept
{
    bytes32 b{};
    std::memcpy(b.bytes, a.data(), 32);
    return b;
}

inline bytes32 keccak256_bytes(const uint8_t* data, size_t len) noexcept
{
    const auto h = ethash::keccak256(data, len);
    bytes32 out{};
    std::memcpy(out.bytes, h.bytes, 32);
    return out;
}

inline bytes32 keccak256_bytes(bytes_view data) noexcept
{
    return keccak256_bytes(data.data(), data.size());
}

// =================== RLP encode ===================
namespace rlp
{

inline bytes_view trim(bytes_view b) noexcept
{
    while (!b.empty() && b.front() == 0x00)
        b.remove_prefix(1);
    return b;
}

template <uint8_t ShortBase, uint8_t LongBase>
inline bytes encode_length(size_t l)
{
    static constexpr uint8_t short_cutoff = 55;
    assert(l <= 0xffffffu);
    if (l <= short_cutoff)
        return {static_cast<uint8_t>(ShortBase + l)};
    if (l <= 0xff)
        return {LongBase + 1, static_cast<uint8_t>(l)};
    if (l <= 0xffff)
        return {LongBase + 2, static_cast<uint8_t>(l >> 8), static_cast<uint8_t>(l)};
    return {LongBase + 3, static_cast<uint8_t>(l >> 16), static_cast<uint8_t>(l >> 8),
            static_cast<uint8_t>(l)};
}

inline bytes wrap_list(const bytes& content)
{
    auto out = encode_length<192, 247>(content.size());
    out.insert(out.end(), content.begin(), content.end());
    return out;
}

inline bytes encode(bytes_view data)
{
    static constexpr uint8_t short_base = 128;
    if (data.size() == 1 && data[0] < short_base)
        return bytes{data[0]};
    auto out = encode_length<short_base, 183>(data.size());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

inline bytes encode_uint64(uint64_t x)
{
    uint8_t b[8];
    for (int i = 0; i < 8; ++i)
        b[i] = static_cast<uint8_t>(x >> ((7 - i) * 8));
    return encode(trim({b, 8}));
}

inline bytes encode_uint256(const intx::uint256& x)
{
    uint8_t b[32];
    intx::be::store(b, x);
    return encode(trim({b, 32}));
}

inline bytes encode_bytes32(const bytes32& v)
{
    return encode({v.bytes, 32});
}

inline bytes encode_address(const address& a)
{
    return encode({a.bytes, 20});
}

template <typename... Pieces>
inline bytes encode_tuple(const Pieces&... pieces)
{
    bytes content;
    (content.insert(content.end(), pieces.begin(), pieces.end()), ...);
    return wrap_list(content);
}

}  // namespace rlp

// =================== MPT (insert-only) ===================
//
// Algorithmic mirror of test/utils/mpt.cpp. Constraints:
//   1. A key must be <= 32 bytes (we use keccak hashes so always == 32).
//   2. A key must not be a prefix of another key (true for keccak'd keys).
//   3. A key must be unique (true for set-of-hashed-addresses).

class MPT
{
public:
    MPT() = default;

    void insert(bytes_view key, bytes&& value)
    {
        Path path{key};
        if (!root_)
            root_ = std::make_unique<Node>(path, std::move(value));
        else
            root_->insert(path, std::move(value));
    }

    bytes32 hash() const
    {
        if (!root_)
            return to_bytes32(EMPTY_MPT_ROOT_RAW);
        return keccak256_bytes(root_->encode());
    }

private:
    enum class Kind : bool { leaf, branch };

    class Path
    {
    public:
        Path() = default;
        Path(const uint8_t* first, const uint8_t* last) noexcept
          : size_{static_cast<size_t>(last - first)}
        {
            assert(size_ <= 64);
            std::memcpy(nibbles_, first, size_);
        }
        explicit Path(bytes_view key) noexcept : size_{2 * key.size()}
        {
            assert(size_ <= 64);
            size_t i = 0;
            for (auto b : key)
            {
                nibbles_[i++] = b >> 4;
                nibbles_[i++] = b & 0x0f;
            }
        }

        bool empty() const noexcept { return size_ == 0; }
        size_t size() const noexcept { return size_; }
        const uint8_t* begin() const noexcept { return nibbles_; }
        const uint8_t* end() const noexcept { return nibbles_ + size_; }

        bytes encode(Kind kind) const
        {
            if (kind == Kind::branch && size_ == 0)
                return {};
            const uint8_t kind_prefix = (kind == Kind::leaf) ? 0x20 : 0x00;
            const bool odd = (size_ % 2) != 0;
            const uint8_t nibble_prefix = odd ? static_cast<uint8_t>(0x10 | nibbles_[0]) : 0;
            bytes encoded{static_cast<uint8_t>(kind_prefix | nibble_prefix)};
            for (size_t i = (odd ? 1 : 0); i < size_; i += 2)
                encoded.push_back(static_cast<uint8_t>((nibbles_[i] << 4) | nibbles_[i + 1]));
            return rlp::encode(bytes_view{encoded.data(), encoded.size()});
        }

    private:
        size_t size_ = 0;
        uint8_t nibbles_[64]{};
    };

    class Node
    {
    public:
        Node(const Path& p, bytes&& v) noexcept : path_{p}, value_{std::move(v)} {}

        void insert(const Path& path, bytes&& value)
        {
            // Compute longest common prefix between path_ and path.
            const auto [this_it, ins_it] = mismatch_pair(path);
            assert(ins_it != path.end() && "key must not be a prefix of another");

            const Path insert_tail{ins_it + 1, path.end()};

            if (kind_ == Kind::branch && this_it == path_.end())
            {
                auto idx = *ins_it;
                if (children_[idx])
                    children_[idx]->insert(insert_tail, std::move(value));
                else
                    children_[idx] = std::make_unique<Node>(insert_tail, std::move(value));
            }
            else
            {
                const auto this_idx = *this_it;
                const Path extended{path_.begin(), this_it};
                const Path this_tail{this_it + 1, path_.end()};
                Node tmp = std::move(*this);
                tmp.path_ = this_tail;
                kind_ = Kind::branch;
                path_ = extended;
                value_.clear();
                for (auto& c : children_) c.reset();
                children_[this_idx] = std::make_unique<Node>(std::move(tmp));
                children_[*ins_it] = std::make_unique<Node>(insert_tail, std::move(value));
            }
        }

        bytes encode() const
        {
            static constexpr uint8_t EMPTY_BRANCH_CHILD = 0x80;
            static constexpr auto shorten = [](bytes&& b) {
                if (b.size() < 32) return std::move(b);
                bytes out = rlp::encode_bytes32(keccak256_bytes(b));
                return out;
            };

            bytes encoded;
            switch (kind_)
            {
            case Kind::leaf:
                encoded = rlp::encode(bytes_view{value_.data(), value_.size()});
                break;
            case Kind::branch:
                for (const auto& c : children_)
                {
                    if (c)
                    {
                        bytes child_enc = c->encode();
                        bytes shortened = shorten(std::move(child_enc));
                        encoded.insert(encoded.end(), shortened.begin(), shortened.end());
                    }
                    else
                    {
                        encoded.push_back(EMPTY_BRANCH_CHILD);
                    }
                }
                encoded.push_back(EMPTY_BRANCH_CHILD);  // value slot (always empty for our keys)
                if (!path_.empty())
                {
                    bytes wrapped = rlp::wrap_list(encoded);
                    encoded = shorten(std::move(wrapped));
                }
                break;
            }
            bytes path_enc = path_.encode(kind_);
            path_enc.insert(path_enc.end(), encoded.begin(), encoded.end());
            return rlp::wrap_list(path_enc);
        }

    private:
        std::pair<const uint8_t*, const uint8_t*> mismatch_pair(const Path& other) const noexcept
        {
            const uint8_t* a = path_.begin();
            const uint8_t* b = other.begin();
            const uint8_t* a_end = path_.end();
            const uint8_t* b_end = other.end();
            while (a != a_end && b != b_end && *a == *b)
            {
                ++a;
                ++b;
            }
            return {a, b};
        }

        Kind kind_ = Kind::leaf;
        Path path_;
        bytes value_;
        std::unique_ptr<Node> children_[16];
    };

    std::unique_ptr<Node> root_;
};

// =================== Account encoding ===================

// Account RLP layout: [nonce, balance, storageRoot, codeHash]
inline bytes encode_account(uint64_t nonce, const intx::uint256& balance,
                            const bytes32& storage_root, const bytes32& code_hash)
{
    return rlp::encode_tuple(rlp::encode_uint64(nonce), rlp::encode_uint256(balance),
                             rlp::encode_bytes32(storage_root), rlp::encode_bytes32(code_hash));
}

// =================== State root over a set of allocs ===================

struct AllocEntry
{
    address addr{};
    uint64_t nonce = 0;
    intx::uint256 balance = 0;
    bytes code{};
    std::map<bytes32, bytes32> storage{};  // sorted by key for deterministic storage MPT.

    static int cmp_bytes32(const bytes32& a, const bytes32& b) noexcept
    {
        return std::memcmp(a.bytes, b.bytes, 32);
    }
};

inline bytes32 storage_root(const std::map<bytes32, bytes32>& storage)
{
    if (storage.empty())
        return to_bytes32(EMPTY_MPT_ROOT_RAW);
    MPT trie;
    for (const auto& [key, val] : storage)
    {
        // Skip zero values (Ethereum convention; pre-merge clients drop zero
        // storage from the trie). For genesis inputs, callers should not put
        // zero values in the map.
        if (std::all_of(std::begin(val.bytes), std::end(val.bytes),
                        [](uint8_t b) { return b == 0; }))
            continue;
        const auto khash = keccak256_bytes(key.bytes, 32);
        // value = rlp(trim(value))
        bytes value_bytes = rlp::encode(rlp::trim({val.bytes, 32}));
        trie.insert({khash.bytes, 32}, std::move(value_bytes));
    }
    return trie.hash();
}

inline bytes32 state_root(const std::vector<AllocEntry>& allocs)
{
    MPT trie;
    for (const auto& a : allocs)
    {
        const auto code_hash = a.code.empty() ? to_bytes32(EMPTY_CODE_HASH_RAW)
                                              : keccak256_bytes(a.code.data(), a.code.size());
        const auto sroot = storage_root(a.storage);
        bytes account_rlp = encode_account(a.nonce, a.balance, sroot, code_hash);
        const auto key_hash = keccak256_bytes(a.addr.bytes, 20);
        trie.insert({key_hash.bytes, 32}, std::move(account_rlp));
    }
    return trie.hash();
}

// =================== Block header RLP + hash ===================

// 16-field post-London header (matches go-ethereum / coreth genesis layout
// when ExtDataHash, ExtDataGasUsed, BlockGasCost are absent — i.e.
// `skipPostMergeFields: true` in cchain.json).
struct BlockHeader16
{
    bytes32 parent_hash{};
    bytes32 sha3_uncles{};   // 0x1dcc4d…d49347 for empty uncle list.
    address coinbase{};
    bytes32 state_root{};
    bytes32 transactions_root{};  // 0x56e81f…b421 if no txs.
    bytes32 receipts_root{};      // 0x56e81f…b421 if no receipts.
    std::array<uint8_t, 256> logs_bloom{};
    intx::uint256 difficulty = 0;  // 0 post-merge.
    uint64_t number = 0;
    uint64_t gas_limit = 0;
    uint64_t gas_used = 0;
    uint64_t timestamp = 0;
    bytes extra_data{};
    bytes32 mix_hash{};
    std::array<uint8_t, 8> nonce{};  // PoW nonce, all zeros post-merge.
    intx::uint256 base_fee_per_gas = 0;
};

inline bytes encode_header16(const BlockHeader16& h)
{
    return rlp::encode_tuple(
        rlp::encode_bytes32(h.parent_hash),
        rlp::encode_bytes32(h.sha3_uncles),
        rlp::encode_address(h.coinbase),
        rlp::encode_bytes32(h.state_root),
        rlp::encode_bytes32(h.transactions_root),
        rlp::encode_bytes32(h.receipts_root),
        rlp::encode(bytes_view{h.logs_bloom.data(), h.logs_bloom.size()}),
        rlp::encode_uint256(h.difficulty),
        rlp::encode_uint64(h.number),
        rlp::encode_uint64(h.gas_limit),
        rlp::encode_uint64(h.gas_used),
        rlp::encode_uint64(h.timestamp),
        rlp::encode(bytes_view{h.extra_data.data(), h.extra_data.size()}),
        rlp::encode_bytes32(h.mix_hash),
        rlp::encode(bytes_view{h.nonce.data(), h.nonce.size()}),
        rlp::encode_uint256(h.base_fee_per_gas));
}

inline bytes32 header_hash(const BlockHeader16& h)
{
    bytes encoded = encode_header16(h);
    return keccak256_bytes(encoded.data(), encoded.size());
}

}  // namespace cevm::eth
