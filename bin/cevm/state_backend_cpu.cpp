// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// CPU implementation of cevm::state::StateBackend.

#include "state_backend.hpp"

#include <cevm_precompiles/keccak.hpp>

namespace cevm::state
{

namespace
{

class CpuStateBackend final : public StateBackend
{
public:
    [[nodiscard]] Backend kind() const noexcept override { return Backend::Cpu; }

    [[nodiscard]] evmc::bytes32 keccak256(
        const uint8_t* data, std::size_t len) const override
    {
        const auto h = ethash::keccak256(data, len);
        evmc::bytes32 out{};
        std::memcpy(out.bytes, h.bytes, 32);
        return out;
    }
};

}  // namespace

std::unique_ptr<StateBackend> make_cpu_backend()
{
    return std::make_unique<CpuStateBackend>();
}

#ifndef __APPLE__
std::unique_ptr<StateBackend> make_metal_backend()
{
    return nullptr;
}
#endif

#ifndef EVM_CUDA
std::unique_ptr<StateBackend> make_cuda_backend()
{
    return nullptr;
}
#endif

}  // namespace cevm::state
