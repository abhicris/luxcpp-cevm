// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// State backend abstraction for cevm.
//
// One interface, three implementations:
//   - CpuStateBackend  always available
//   - MetalStateBackend  macOS, requires MTLCreateSystemDefaultDevice() != nil
//   - CudaStateBackend   Linux+NVIDIA, requires cuInit(0) == CUDA_SUCCESS
//
// Selection is runtime: BackendFactory::create() returns the highest-
// preference backend that is both compiled in and probes successfully.
// Override via CEVM_BACKEND={cpu,metal,cuda}.

#pragma once

#include <evmc/bytes.hpp>
#include <evmc/evmc.hpp>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cevm::state
{

enum class Backend : uint8_t
{
    Cpu   = 0,
    Metal = 1,
    Cuda  = 2,
};

inline const char* backend_name(Backend b) noexcept
{
    switch (b)
    {
    case Backend::Cpu:   return "cpu";
    case Backend::Metal: return "metal";
    case Backend::Cuda:  return "cuda";
    }
    return "unknown";
}

class StateBackend
{
public:
    virtual ~StateBackend() = default;

    [[nodiscard]] virtual Backend kind() const noexcept = 0;

    [[nodiscard]] virtual evmc::bytes32 keccak256(
        const uint8_t* data, std::size_t len) const = 0;

    [[nodiscard]] virtual std::vector<evmc::bytes32> keccak256_batch(
        std::span<const std::pair<const uint8_t*, std::size_t>> inputs) const
    {
        std::vector<evmc::bytes32> out;
        out.reserve(inputs.size());
        for (auto [p, n] : inputs)
            out.push_back(keccak256(p, n));
        return out;
    }
};

std::unique_ptr<StateBackend> make_cpu_backend();
std::unique_ptr<StateBackend> make_metal_backend();
std::unique_ptr<StateBackend> make_cuda_backend();

class BackendFactory
{
public:
    static std::unique_ptr<StateBackend> create(
        Backend preferred = Backend::Cpu)
    {
        const char* env = std::getenv("CEVM_BACKEND");
        if (env != nullptr && *env != '\0')
        {
            std::string s(env);
            for (auto& c : s) c = static_cast<char>(std::tolower(c));
            if (s == "cpu")
            {
                std::fprintf(stderr,
                    "[cevm] state backend: cpu (CEVM_BACKEND override)\n");
                return make_cpu_backend();
            }
            if (s == "metal")
            {
                auto b = make_metal_backend();
                if (b == nullptr)
                {
                    std::fprintf(stderr,
                        "[cevm] FATAL: CEVM_BACKEND=metal requested but "
                        "Metal backend is not available on this system\n");
                    std::abort();
                }
                std::fprintf(stderr,
                    "[cevm] state backend: metal (CEVM_BACKEND override)\n");
                return b;
            }
            if (s == "cuda")
            {
                auto b = make_cuda_backend();
                if (b == nullptr)
                {
                    std::fprintf(stderr,
                        "[cevm] FATAL: CEVM_BACKEND=cuda requested but "
                        "CUDA backend is not available on this system\n");
                    std::abort();
                }
                std::fprintf(stderr,
                    "[cevm] state backend: cuda (CEVM_BACKEND override)\n");
                return b;
            }
            std::fprintf(stderr,
                "[cevm] WARNING: ignoring unknown CEVM_BACKEND=%s "
                "(valid: cpu, metal, cuda)\n", env);
        }

        if (preferred == Backend::Metal)
        {
            if (auto b = make_metal_backend())
            {
                std::fprintf(stderr, "[cevm] state backend: metal\n");
                return b;
            }
        }
        else if (preferred == Backend::Cuda)
        {
            if (auto b = make_cuda_backend())
            {
                std::fprintf(stderr, "[cevm] state backend: cuda\n");
                return b;
            }
        }

        if (auto b = make_metal_backend())
        {
            std::fprintf(stderr, "[cevm] state backend: metal (auto)\n");
            return b;
        }
        if (auto b = make_cuda_backend())
        {
            std::fprintf(stderr, "[cevm] state backend: cuda (auto)\n");
            return b;
        }
        std::fprintf(stderr, "[cevm] state backend: cpu (auto fallback)\n");
        return make_cpu_backend();
    }

    static std::vector<Backend> compiled_backends()
    {
        std::vector<Backend> out;
        out.push_back(Backend::Cpu);
#ifdef __APPLE__
        out.push_back(Backend::Metal);
#endif
#ifdef EVM_CUDA
        out.push_back(Backend::Cuda);
#endif
        return out;
    }
};

}  // namespace cevm::state
