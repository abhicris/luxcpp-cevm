// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// CUDA implementation of cevm::state::StateBackend.

#ifdef EVM_CUDA

#include "state_backend.hpp"

#include "../../lib/evm/gpu/cuda/keccak_host.hpp"

#include <cuda.h>

namespace cevm::state
{

namespace
{

class CudaStateBackend final : public StateBackend
{
public:
    explicit CudaStateBackend(std::unique_ptr<evm::gpu::cuda::KeccakHasher> h)
        : hasher_{std::move(h)}
    {
    }

    [[nodiscard]] Backend kind() const noexcept override { return Backend::Cuda; }

    [[nodiscard]] evmc::bytes32 keccak256(
        const uint8_t* data, std::size_t len) const override
    {
        evm::gpu::cuda::HashInput input{data, static_cast<uint32_t>(len)};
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
        std::vector<evm::gpu::cuda::HashInput> cu_inputs;
        cu_inputs.reserve(inputs.size());
        for (auto [p, n] : inputs)
            cu_inputs.push_back({p, static_cast<uint32_t>(n)});

        auto packed = hasher_->batch_hash(cu_inputs.data(), cu_inputs.size());

        std::vector<evmc::bytes32> out(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            if (packed.size() >= (i + 1) * 32)
                std::memcpy(out[i].bytes, packed.data() + i * 32, 32);
        }
        return out;
    }

private:
    std::unique_ptr<evm::gpu::cuda::KeccakHasher> hasher_;
};

}  // namespace

std::unique_ptr<StateBackend> make_cuda_backend()
{
    if (cuInit(0) != CUDA_SUCCESS)
        return nullptr;

    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0)
        return nullptr;

    auto hasher = evm::gpu::cuda::KeccakHasher::create();
    if (hasher == nullptr)
        return nullptr;

    return std::make_unique<CudaStateBackend>(std::move(hasher));
}

}  // namespace cevm::state

#endif  // EVM_CUDA
