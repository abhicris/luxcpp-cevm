// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// state_root_backend: compose a StateBackend with the eth_mpt MPT walk.
// Walks the same MPT as eth_mpt.hpp but routes the leaf hashes through
// the backend's batched keccak. Output is byte-equal to cevm::eth::state_root().

#pragma once

#include "eth_mpt.hpp"
#include "state_backend.hpp"

#include <algorithm>

namespace cevm::state
{

inline evmc::bytes32 state_root_backend(
    const std::vector<cevm::eth::AllocEntry>& allocs,
    const StateBackend& backend)
{
    using Pair = std::pair<const uint8_t*, std::size_t>;

    std::vector<Pair> addr_inputs;
    addr_inputs.reserve(allocs.size());
    for (const auto& a : allocs)
        addr_inputs.push_back({a.addr.bytes, 20});

    std::vector<Pair> code_inputs;
    std::vector<std::size_t> code_idx;
    code_idx.reserve(allocs.size());
    for (std::size_t i = 0; i < allocs.size(); ++i)
    {
        if (!allocs[i].code.empty())
        {
            code_idx.push_back(i);
            code_inputs.push_back({allocs[i].code.data(), allocs[i].code.size()});
        }
    }

    std::vector<std::vector<evmc::bytes32>> storage_key_hashes(allocs.size());

    auto addr_hashes = backend.keccak256_batch(
        std::span<const Pair>{addr_inputs.data(), addr_inputs.size()});

    std::vector<evmc::bytes32> code_hashes;
    if (!code_inputs.empty())
        code_hashes = backend.keccak256_batch(
            std::span<const Pair>{code_inputs.data(), code_inputs.size()});

    for (std::size_t i = 0; i < allocs.size(); ++i)
    {
        const auto& storage = allocs[i].storage;
        if (storage.empty())
            continue;
        std::vector<Pair> key_inputs;
        key_inputs.reserve(storage.size());
        for (const auto& [key, val] : storage)
            key_inputs.push_back({key.bytes, 32});
        storage_key_hashes[i] = backend.keccak256_batch(
            std::span<const Pair>{key_inputs.data(), key_inputs.size()});
    }

    cevm::eth::MPT trie;
    for (std::size_t i = 0; i < allocs.size(); ++i)
    {
        const auto& a = allocs[i];

        evmc::bytes32 code_hash;
        if (a.code.empty())
        {
            code_hash = cevm::eth::to_bytes32(cevm::eth::EMPTY_CODE_HASH_RAW);
        }
        else
        {
            for (std::size_t k = 0; k < code_idx.size(); ++k)
            {
                if (code_idx[k] == i)
                {
                    code_hash = code_hashes[k];
                    break;
                }
            }
        }

        evmc::bytes32 sroot;
        if (a.storage.empty())
        {
            sroot = cevm::eth::to_bytes32(cevm::eth::EMPTY_MPT_ROOT_RAW);
        }
        else
        {
            cevm::eth::MPT storage_trie;
            std::size_t k = 0;
            for (const auto& [key, val] : a.storage)
            {
                if (std::all_of(std::begin(val.bytes), std::end(val.bytes),
                                [](uint8_t b) { return b == 0; }))
                {
                    ++k;
                    continue;
                }
                evmc::bytes32 khash = storage_key_hashes[i][k];
                ++k;
                cevm::eth::bytes value_bytes = cevm::eth::rlp::encode(
                    cevm::eth::rlp::trim({val.bytes, 32}));
                storage_trie.insert({khash.bytes, 32}, std::move(value_bytes));
            }
            sroot = storage_trie.hash();
        }

        cevm::eth::bytes account_rlp =
            cevm::eth::encode_account(a.nonce, a.balance, sroot, code_hash);
        const auto& key_hash = addr_hashes[i];
        trie.insert({key_hash.bytes, 32}, std::move(account_rlp));
    }
    return trie.hash();
}

}  // namespace cevm::state
