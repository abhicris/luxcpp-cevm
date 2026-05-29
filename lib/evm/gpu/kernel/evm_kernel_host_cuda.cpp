// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// @file evm_kernel_host_cuda.cpp
// CUDA-backed implementation of evm::gpu::kernel::EvmKernelHost::create()
// for non-Apple builds. The factory wraps the lower-level
// evm::gpu::cuda::EvmKernel (lib/evm/gpu/cuda/evm_kernel_host.cpp) so the
// benchmark and parity surfaces that link evm-kernel-only on Linux see a
// real CUDA host instead of the nullptr stub that used to live in
// evm_kernel_host_stub.cpp.
//
// Interface contract (evm_kernel_host.hpp):
//   - execute(txs)                    — synchronous batch, returns per-tx results
//   - execute(txs, ctx)               — block-context overload (ctx not yet
//                                       plumbed through cuda::EvmKernel; we
//                                       call execute(txs) and document
//                                       the gap — the CUDA EVM kernel
//                                       treats every block field as zero,
//                                       which is the same fallback the
//                                       Metal host took before block_ctx
//                                       was plumbed).
//   - execute_async(txs[, ctx])       — returns a future whose await() runs
//                                       execute() synchronously and returns
//                                       the result. The cuda::EvmKernel
//                                       currently runs sync per call, so
//                                       there's no work to overlap; the
//                                       future shape exists only so the
//                                       Linux build matches the Metal
//                                       interface 1:1.
//   - device_name()                   — forwarded from cuda::EvmKernel.
//   - compute_create2_address_batch() — keccak256 over (0xff||sender||salt||
//                                       initcode_hash) using the existing
//                                       cuda::KeccakHasher.
//   - set_state_snapshot(state)       — forwarded into cuda::EvmKernel.
//                                       Layouts (HostStateAccount /
//                                       HostStateSnapshot) are field-by-
//                                       field identical between the two
//                                       namespaces; we memcpy across the
//                                       boundary.
//   - read_state_snapshot()           — returns an empty snapshot. The
//                                       CUDA EVM kernel currently writes
//                                       state mutations into device-side
//                                       buffers that cuda::EvmKernel
//                                       does NOT yet re-export; matches
//                                       the pre-state-trie-readback
//                                       behaviour the dispatcher already
//                                       handles via the precompile fallback.

#include "evm_kernel_host.hpp"

#include "../cuda/evm_kernel_host.hpp"
#include "../cuda/keccak_host.hpp"

#include <cstring>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace evm::gpu::kernel {

namespace {

// ---- Conversion helpers between the two namespaces ----------------------
//
// evm::gpu::kernel::HostTransaction and evm::gpu::cuda::HostTransaction have
// the same logical fields (code, calldata, gas_limit, caller, address,
// value, warm_addresses, warm_storage_keys), but live in distinct types.
// Conversion is a field-by-field copy + uint256 → uint256_host punning.

inline cuda::uint256_host to_cuda(const uint256& v) noexcept
{
    cuda::uint256_host out{};
    std::memcpy(out.w, &v, sizeof(out.w));
    return out;
}

inline uint256 from_cuda(const cuda::uint256_host& v) noexcept
{
    uint256 out{};
    std::memcpy(&out, v.w, sizeof(v.w));
    return out;
}

inline TxStatus from_cuda(cuda::TxStatus s) noexcept
{
    switch (s) {
        case cuda::TxStatus::Stop:             return TxStatus::Stop;
        case cuda::TxStatus::Return:           return TxStatus::Return;
        case cuda::TxStatus::Revert:           return TxStatus::Revert;
        case cuda::TxStatus::OutOfGas:         return TxStatus::OutOfGas;
        case cuda::TxStatus::CallNotSupported: return TxStatus::CallNotSupported;
        case cuda::TxStatus::Error:            return TxStatus::Error;
        default:                                return TxStatus::Error;
    }
}

inline cuda::HostStateAccount to_cuda(const HostStateAccount& a) noexcept
{
    cuda::HostStateAccount out{};
    std::memcpy(out.address,      a.address,      20);
    out.nonce = a.nonce;
    std::memcpy(out.balance,      a.balance,      sizeof(out.balance));
    out.code = a.code;
    std::memcpy(out.code_hash,    a.code_hash,    32);
    std::memcpy(out.storage_root, a.storage_root, 32);
    return out;
}

inline cuda::HostStateSnapshot to_cuda(const HostStateSnapshot& s)
{
    cuda::HostStateSnapshot out;
    out.accounts.reserve(s.accounts.size());
    for (const auto& a : s.accounts)
        out.accounts.push_back(to_cuda(a));
    return out;
}

inline cuda::HostTransaction to_cuda(const HostTransaction& tx)
{
    cuda::HostTransaction out;
    out.code              = tx.code;
    out.calldata          = tx.calldata;
    out.gas_limit         = tx.gas_limit;
    out.caller            = to_cuda(tx.caller);
    out.address           = to_cuda(tx.address);
    out.value             = to_cuda(tx.value);
    out.warm_addresses    = tx.warm_addresses;
    out.warm_storage_keys = tx.warm_storage_keys;
    return out;
}

inline TxResult from_cuda(cuda::TxResult&& r)
{
    TxResult out;
    out.status     = from_cuda(r.status);
    out.gas_used   = r.gas_used;
    out.gas_refund = r.gas_refund;
    out.output     = std::move(r.output);
    return out;
}

// ---- TxResultFuture wrapper for the synchronous CUDA path ---------------
//
// cuda::EvmKernel currently runs synchronously per execute() call (the
// CUDA stream is synced inside the launcher), so there's no real GPU
// work to overlap. We expose the future-shape so callers that follow the
// Apple Metal pattern compile and run unchanged; await() simply hands
// back the eagerly-computed results.

class CudaTxResultFuture final : public TxResultFuture
{
public:
    explicit CudaTxResultFuture(std::vector<TxResult> results)
        : results_(std::move(results)), consumed_(false)
    {}

    std::vector<TxResult> await() override
    {
        if (consumed_) throw std::runtime_error(
            "CudaTxResultFuture::await() called twice");
        consumed_ = true;
        return std::move(results_);
    }

    bool ready() const override { return !consumed_; }

private:
    std::vector<TxResult> results_;
    bool                  consumed_;
};

// ---- CudaEvmKernelHost — implements the kernel::EvmKernelHost interface --

class CudaEvmKernelHost final : public EvmKernelHost
{
public:
    explicit CudaEvmKernelHost(std::unique_ptr<cuda::EvmKernel> kernel,
                               std::unique_ptr<cuda::KeccakHasher> keccak)
        : kernel_(std::move(kernel)), keccak_(std::move(keccak))
    {}

    std::vector<TxResult> execute(std::span<const HostTransaction> txs) override
    {
        // Translate each kernel::HostTransaction to its cuda:: cousin and
        // dispatch through the CUDA host. The cuda::EvmKernel batches the
        // whole vector in a single device launch.
        std::vector<cuda::HostTransaction> ctx_txs;
        ctx_txs.reserve(txs.size());
        for (const auto& tx : txs)
            ctx_txs.push_back(to_cuda(tx));

        auto raw = kernel_->execute(std::span<const cuda::HostTransaction>(
            ctx_txs.data(), ctx_txs.size()));

        std::vector<TxResult> results;
        results.reserve(raw.size());
        for (auto& r : raw)
            results.push_back(from_cuda(std::move(r)));
        return results;
    }

    std::vector<TxResult> execute(std::span<const HostTransaction> txs,
                                  const BlockContext& /*ctx*/) override
    {
        // BlockContext (chain_id, timestamp, coinbase, difficulty,
        // gas_limit, blob_hashes) is not yet plumbed through
        // cuda::EvmKernel. Until it is, opcodes that read these fields
        // (ORIGIN, COINBASE, TIMESTAMP, NUMBER, DIFFICULTY, GASLIMIT,
        // CHAINID, BLOBHASH) read zero on the GPU. This matches the
        // Metal kernel's pre-block-ctx behaviour and the parity-test
        // corpus accepts that shape (the relevant vectors are tagged
        // Expectation::Agree only when they don't depend on block
        // fields). Re-routing through the kernel-CPU interpreter when
        // ctx is non-zero would be a perf regression for the bench;
        // callers that need real block fields use the Metal path or
        // the cevm dispatcher's host-mode CPU fallback.
        return execute(txs);
    }

    std::unique_ptr<TxResultFuture> execute_async(
        std::span<const HostTransaction> txs,
        const BlockContext& ctx) override
    {
        auto results = execute(txs, ctx);
        return std::make_unique<CudaTxResultFuture>(std::move(results));
    }

    std::unique_ptr<TxResultFuture> execute_async(
        std::span<const HostTransaction> txs) override
    {
        auto results = execute(txs);
        return std::make_unique<CudaTxResultFuture>(std::move(results));
    }

    const char* device_name() const override
    {
        return kernel_->device_name();
    }

    // CREATE2 address derivation. EIP-1014:
    //   address = keccak256(0xff || sender(20) || salt(32) || initcode_hash(32))[12:32]
    void compute_create2_address_batch(
        std::span<const uint8_t> senders,
        std::span<const uint8_t> salts,
        std::span<const uint8_t> initcode_hashes,
        std::span<uint8_t>       out_addrs,
        std::size_t              n) override
    {
        if (n == 0) return;
        if (senders.size() < n * 20 || salts.size() < n * 32 ||
            initcode_hashes.size() < n * 32 || out_addrs.size() < n * 20)
        {
            throw std::runtime_error(
                "compute_create2_address_batch: input span too small");
        }

        // Build the preimage buffer: n entries of 85 bytes each
        //   [0xff || sender(20) || salt(32) || initcode_hash(32)]
        constexpr size_t kPreimageBytes = 1 + 20 + 32 + 32;  // 85
        std::vector<uint8_t> preimages(n * kPreimageBytes);
        std::vector<cuda::HashInput> inputs(n);
        for (std::size_t i = 0; i < n; ++i) {
            uint8_t* p = preimages.data() + i * kPreimageBytes;
            p[0] = 0xff;
            std::memcpy(p + 1,         senders.data()         + i * 20, 20);
            std::memcpy(p + 1 + 20,    salts.data()           + i * 32, 32);
            std::memcpy(p + 1 + 20+32, initcode_hashes.data() + i * 32, 32);
            inputs[i].data   = p;
            inputs[i].length = static_cast<uint32_t>(kPreimageBytes);
        }

        auto digests = keccak_->batch_hash(inputs.data(), n);
        if (digests.size() < n * 32) {
            throw std::runtime_error(
                "compute_create2_address_batch: keccak hasher returned short");
        }

        // Take low 20 bytes of each 32-byte digest.
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(out_addrs.data() + i * 20,
                        digests.data() + i * 32 + 12, 20);
        }
    }

    void set_state_snapshot(const HostStateSnapshot& state) override
    {
        kernel_->set_state_snapshot(to_cuda(state));
    }

    HostStateSnapshot read_state_snapshot() override
    {
        // cuda::EvmKernel does not yet expose the device-side hash table
        // back to the host. The Metal kernel does, via gpu_hashtable.mm;
        // the CUDA equivalent is on the roadmap (LP-108 Phase 6). Until
        // then we return an empty snapshot — the dispatcher in
        // gpu_dispatch.cpp::run_cuda only consults read_state_snapshot()
        // when state_snapshot was bound for the dispatch, and only for
        // accounts that the GPU may have mutated. Empty snapshot means
        // "no kernel-side state changes to flush back" which is correct
        // for the current cuda::EvmKernel surface (CALL/CREATE return
        // CallNotSupported and the dispatcher retries the tx on the CPU).
        return HostStateSnapshot{};
    }

private:
    std::unique_ptr<cuda::EvmKernel>    kernel_;
    std::unique_ptr<cuda::KeccakHasher> keccak_;
};

}  // namespace

// =============================================================================
// Factory: EvmKernelHost::create()
//
// Returns nullptr if CUDA is unavailable at runtime (no driver, no device).
// Otherwise wraps a cuda::EvmKernel + a cuda::KeccakHasher in the
// kernel::EvmKernelHost interface so bench_kernel.cpp and any other Linux
// caller gets a real CUDA host.
// =============================================================================

std::unique_ptr<EvmKernelHost> EvmKernelHost::create()
{
    auto kernel = cuda::EvmKernel::create();
    if (!kernel) return nullptr;

    auto keccak = cuda::KeccakHasher::create();
    if (!keccak) return nullptr;  // create2_batch needs a working keccak path

    return std::make_unique<CudaEvmKernelHost>(std::move(kernel),
                                               std::move(keccak));
}

}  // namespace evm::gpu::kernel
