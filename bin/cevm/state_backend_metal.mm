// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Metal implementation of cevm::state::StateBackend.

#ifdef __APPLE__

#include "state_backend.hpp"

#include "../../lib/evm/gpu/metal/keccak_host.hpp"

#import <Metal/Metal.h>

namespace cevm::state
{

namespace
{

class MetalStateBackend final : public StateBackend
{
public:
    explicit MetalStateBackend(std::unique_ptr<evm::gpu::metal::KeccakHasher> h)
        : hasher_{std::move(h)}
    {
    }

    [[nodiscard]] Backend kind() const noexcept override { return Backend::Metal; }

    [[nodiscard]] evmc::bytes32 keccak256(
        const uint8_t* data, std::size_t len) const override
    {
        evm::gpu::metal::HashInput input{data, static_cast<uint32_t>(len)};
        auto out_bytes = hasher_->batch_hash(&input, 1);
        evmc::bytes32 out{};
        if (out_bytes.size() >= 32)
            std::memcpy(out.bytes, out_bytes.data(), 32);
        return out;
    }

    [[nodiscard]] std::vector<evmc::bytes32> keccak256_batch(
        std::span<const std::pair<const uint8_t*, std::size_t>> inputs)
        const override
    {
        std::vector<evm::gpu::metal::HashInput> mt_inputs;
        mt_inputs.reserve(inputs.size());
        for (auto [p, n] : inputs)
            mt_inputs.push_back({p, static_cast<uint32_t>(n)});

        auto packed = hasher_->batch_hash(mt_inputs.data(), mt_inputs.size());

        std::vector<evmc::bytes32> out(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            if (packed.size() >= (i + 1) * 32)
                std::memcpy(out[i].bytes, packed.data() + i * 32, 32);
        }
        return out;
    }

private:
    std::unique_ptr<evm::gpu::metal::KeccakHasher> hasher_;
};

}  // namespace

std::unique_ptr<StateBackend> make_metal_backend()
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil)
            return nullptr;
    }

    auto hasher = evm::gpu::metal::KeccakHasher::create();
    if (hasher == nullptr)
        return nullptr;

    return std::make_unique<MetalStateBackend>(std::move(hasher));
}

}  // namespace cevm::state

#endif  // __APPLE__
