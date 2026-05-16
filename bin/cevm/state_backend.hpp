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

// Commercial GPU gate. When cevm is built with the GPU state backend (Metal
// or CUDA) we link the luxfi/license C archive and call
// lux_license_require_feature_or_die("gpu") at the BackendFactory entry
// point. CPU-only builds do not link the license library and reject any
// non-CPU CEVM_BACKEND request at compile time.
//
// Define CEVM_HAS_LICENSE_CHECK from CMake when liblux_license is linked.
#ifdef CEVM_HAS_LICENSE_CHECK
#include "lux_license.h"
#endif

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
    // GPU license gate. Two entry points:
    //
    //   enforce_gpu_license_or_die — fail-closed. Used when the operator
    //   *explicitly* asked for a GPU backend (CEVM_BACKEND={metal,cuda}
    //   or preferred=Metal/Cuda). Aborts the process on missing/invalid
    //   license. CPU-only builds reject the call at compile time.
    //
    //   gpu_license_available — non-throwing probe. Used by the auto-
    //   probe path so unlicensed installs silently fall back to CPU
    //   without a noisy error. CPU-only builds always return false.
    //
    // The "gpu" scope name matches license docs + `lux-license issue
    // --scope gpu` convention.
    static void enforce_gpu_license_or_die(Backend b)
    {
        if (b != Backend::Metal && b != Backend::Cuda) return;
#ifdef CEVM_HAS_LICENSE_CHECK
        lux_license_require_feature_or_die("gpu");
#else
        std::fprintf(stderr,
            "[cevm] FATAL: GPU backend (%s) requested but this build of "
            "cevm has no license check compiled in.\n"
            "       cevm GPU paths are commercial-only. Rebuild against "
            "luxfi/license (sibling at ~/work/lux/license), or run with "
            "CEVM_BACKEND=cpu.\n", backend_name(b));
        std::exit(1);
#endif
    }

    static bool gpu_license_available() noexcept
    {
#ifdef CEVM_HAS_LICENSE_CHECK
        auto* c = lux_license_load_from_env();
        if (c == nullptr) return false;
        const bool ok = lux_license_has_feature(c, "gpu") != 0;
        lux_license_free(c);
        return ok;
#else
        return false;
#endif
    }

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
                enforce_gpu_license_or_die(Backend::Metal);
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
                enforce_gpu_license_or_die(Backend::Cuda);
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
            enforce_gpu_license_or_die(Backend::Metal);
            if (auto b = make_metal_backend())
            {
                std::fprintf(stderr, "[cevm] state backend: metal\n");
                return b;
            }
        }
        else if (preferred == Backend::Cuda)
        {
            enforce_gpu_license_or_die(Backend::Cuda);
            if (auto b = make_cuda_backend())
            {
                std::fprintf(stderr, "[cevm] state backend: cuda\n");
                return b;
            }
        }

        // Auto-probe path: only attempt GPU when the license actually
        // entitles it. Unlicensed installs silently fall through to CPU.
        if (gpu_license_available())
        {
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
