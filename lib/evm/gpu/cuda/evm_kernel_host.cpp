// Copyright (C) 2026, The cevm Authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file evm_kernel_host.cpp
/// CUDA Runtime API host launcher for the GPU EVM interpreter.
///
/// Companion to evm_kernel.cu. Compiled by the host C++ compiler (NOT nvcc):
/// the kernel itself lives in evm_kernel.cu and is launched through
/// evm_cuda_evm_execute_launch() which has C linkage so it can be called
/// from a non-nvcc translation unit.

#include "evm_kernel_host.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace evm::gpu::cuda
{

// -- Implemented in evm_kernel.cu --------------------------------------------

extern "C" cudaError_t evm_cuda_evm_execute_launch(
    const void*  d_inputs,
    const void*  d_blob,
    void*        d_outputs,
    void*        d_out_data,
    void*        d_mem_pool,
    void*        d_storage_pool,
    void*        d_storage_counts,
    void*        d_transient_pool,
    void*        d_transient_counts,
    void*        d_log_pool,
    void*        d_log_counts,
    const void*  d_block_ctx,
    const void*  d_params,
    // LP-108 Phase 5 state-aware bindings (may be null for legacy dispatch).
    const void*  d_account_table,
    const void*  d_storage_state,
    const void*  d_code_dict,
    const void*  d_state_params,
    unsigned int num_txs,
    cudaStream_t stream);

namespace
{

inline void cuda_check(cudaError_t err, const char* what)
{
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("CUDA error in ") + what +
                                 ": " + cudaGetErrorString(err));
    }
}

}  // namespace

// -- Layout sanity --------------------------------------------------------
//
// Anything misaligned here will silently miscompute uint256s on the GPU.
// uint256_host is 32 bytes (4 uint64s); TxInput is 4*4 + 8 + 3*32 = 120 bytes.

static_assert(sizeof(uint256_host)    == 32,  "uint256_host wire layout");
static_assert(sizeof(TxInput)         == 136, "TxInput wire layout");
static_assert(sizeof(TxOutput)        == 32,  "TxOutput wire layout");  // 4 + 8 + 8 + 4 + padding
static_assert(sizeof(StorageEntry)    == 64,  "StorageEntry wire layout");

// -- Implementation ----------------------------------------------------------

class EvmKernelCuda final : public EvmKernel
{
public:
    EvmKernelCuda(int device, cudaStream_t stream, std::string name)
        : device_(device), stream_(stream), name_(std::move(name))
    {}

    ~EvmKernelCuda() override
    {
        if (d_inputs_)         cudaFree(d_inputs_);
        if (d_blob_)           cudaFree(d_blob_);
        if (d_outputs_)        cudaFree(d_outputs_);
        if (d_out_data_)       cudaFree(d_out_data_);
        if (d_mem_pool_)       cudaFree(d_mem_pool_);
        if (d_storage_pool_)   cudaFree(d_storage_pool_);
        if (d_storage_counts_) cudaFree(d_storage_counts_);
        if (d_params_)         cudaFree(d_params_);
        if (d_state_acct_)     cudaFree(d_state_acct_);
        if (d_state_stor_)     cudaFree(d_state_stor_);
        if (d_code_dict_)      cudaFree(d_code_dict_);
        if (d_state_params_)   cudaFree(d_state_params_);
        if (d_block_ctx_zero_)   cudaFree(d_block_ctx_zero_);
        if (d_transient_pool_)   cudaFree(d_transient_pool_);
        if (d_transient_counts_) cudaFree(d_transient_counts_);
        if (stream_)           cudaStreamDestroy(stream_);
    }

    const char* device_name() const override { return name_.c_str(); }

    std::vector<TxResult> execute(std::span<const HostTransaction> txs) override
    {
        const size_t num_txs = txs.size();
        if (num_txs == 0) return {};

        cuda_check(cudaSetDevice(device_), "cudaSetDevice");

        // -- Build the contiguous code+calldata blob --------------------------
        size_t total_blob = 0;
        for (const auto& tx : txs)
        {
            total_blob += tx.code.size() + tx.calldata.size();
            // EIP-2929 warm sets share the blob: 20 bytes/addr,
            // 52 bytes/(addr,slot) pair.
            total_blob += tx.warm_addresses.size();
            total_blob += tx.warm_storage_keys.size();
        }
        if (total_blob == 0) total_blob = 1;  // CUDA can't malloc 0 bytes

        // -- Build TxInput descriptors ---------------------------------------
        std::vector<TxInput> inputs(num_txs);
        std::vector<uint8_t> blob(total_blob, 0);
        uint32_t offset = 0;

        for (size_t i = 0; i < num_txs; ++i)
        {
            const auto& tx = txs[i];

            inputs[i].code_offset = offset;
            inputs[i].code_size   = static_cast<uint32_t>(tx.code.size());
            if (!tx.code.empty())
                std::memcpy(blob.data() + offset, tx.code.data(), tx.code.size());
            offset += static_cast<uint32_t>(tx.code.size());

            inputs[i].calldata_offset = offset;
            inputs[i].calldata_size   = static_cast<uint32_t>(tx.calldata.size());
            if (!tx.calldata.empty())
                std::memcpy(blob.data() + offset, tx.calldata.data(),
                            tx.calldata.size());
            offset += static_cast<uint32_t>(tx.calldata.size());

            // EIP-2929 caller-supplied warm sets — packed into the same
            // blob, 20 bytes/addr and 52 bytes/(addr,slot) pair.
            inputs[i].warm_addr_offset = offset;
            inputs[i].warm_addr_count = static_cast<uint32_t>(tx.warm_addresses.size() / 20);
            if (!tx.warm_addresses.empty())
                std::memcpy(blob.data() + offset, tx.warm_addresses.data(), tx.warm_addresses.size());
            offset += static_cast<uint32_t>(tx.warm_addresses.size());

            inputs[i].warm_slot_offset = offset;
            inputs[i].warm_slot_count = static_cast<uint32_t>(tx.warm_storage_keys.size() / 52);
            if (!tx.warm_storage_keys.empty())
                std::memcpy(blob.data() + offset, tx.warm_storage_keys.data(), tx.warm_storage_keys.size());
            offset += static_cast<uint32_t>(tx.warm_storage_keys.size());

            inputs[i].gas_limit = tx.gas_limit;
            inputs[i].caller    = tx.caller;
            inputs[i].address   = tx.address;
            inputs[i].value     = tx.value;
        }

        // -- Allocate device buffers (reused across calls when possible) -----
        const size_t input_size    = num_txs * sizeof(TxInput);
        const size_t output_size   = num_txs * sizeof(TxOutput);
        const size_t outdata_size  = num_txs * HOST_MAX_OUTPUT_PER_TX;
        const size_t mem_size      = num_txs * HOST_MAX_MEMORY_PER_TX;
        const size_t storage_size  = num_txs * HOST_MAX_STORAGE_PER_TX
                                     * sizeof(StorageEntry);
        const size_t storage_count_size = num_txs * sizeof(uint32_t);
        const size_t params_size   = sizeof(uint32_t);
        // LP-108 Phase 5 state-aware bindings (mirror Metal evm_kernel_host.mm:
        // 722-832). When set_state_snapshot() has populated `pending_state_`,
        // pack the accounts into a power-of-two FNV-1a + linear-probe hash
        // table and bundle contract code into the code dictionary. Otherwise
        // bind 1-byte / 4-byte zero stubs so the kernel sees account_capacity
        // == 0 and falls back to CallNotSupported on code-bearing targets.
        const size_t state_params_size = sizeof(uint32_t) * 4;  // StateTableParams

        ensure_capacity(d_inputs_,         cap_inputs_,         input_size);
        ensure_capacity(d_blob_,           cap_blob_,           total_blob);
        ensure_capacity(d_outputs_,        cap_outputs_,        output_size);
        ensure_capacity(d_out_data_,       cap_out_data_,       outdata_size);
        ensure_capacity(d_mem_pool_,       cap_mem_pool_,       mem_size);
        ensure_capacity(d_storage_pool_,   cap_storage_pool_,   storage_size);
        ensure_capacity(d_storage_counts_, cap_storage_counts_, storage_count_size);
        ensure_capacity(d_params_,         cap_params_,         params_size);
        ensure_capacity(d_state_params_,   cap_state_params_,   state_params_size);

        // -- Pack state snapshot (or bind zero stubs) -------------------------
        // Layout matches Metal `MetalAccountEntry` (gpu_hashtable.mm:36) byte-
        // for-byte: 136 bytes per entry.
        //   offset  0  key[20]
        //   offset 20  key_valid u32
        //   offset 24  _pad u32
        //   offset 32  nonce u64       (8-byte alignment forces +4 gap at 28)
        //   offset 40  balance[4] u64
        //   offset 72  code_hash[32]
        //   offset 104 storage_root[32]
        // Capacity = next_pow2(2 * n) clamped to >= 8 so load factor ≤ 50%.
        constexpr size_t kEntrySize = 136;

        // StateTableParams wire layout (mirrors evm_kernel.cu's struct).
        struct StateParamsHost { uint32_t acct_cap, stor_cap, code_dict_present, _pad; };
        StateParamsHost sp_host{0u, 0u, 0u, 0u};

        std::vector<uint8_t> acct_table_host;
        std::vector<uint8_t> code_dict_host;
        size_t state_acct_bytes = 1;  // zero stub
        size_t state_stor_bytes = 1;  // zero stub (storage table not packed yet)
        size_t code_dict_bytes  = 4;  // zero stub: u32 count = 0

        if (state_pending_ && !pending_state_.accounts.empty())
        {
            const auto& accts = pending_state_.accounts;
            uint32_t cap = 1;
            while (cap < accts.size() * 2 || cap < 8) cap <<= 1;
            const size_t acct_bytes = size_t(cap) * kEntrySize;
            acct_table_host.assign(acct_bytes, 0);
            uint8_t* table = acct_table_host.data();

            auto fnv_addr = [&](const uint8_t* a) -> uint32_t {
                uint32_t h = 0x811c9dc5u;
                for (int i = 0; i < 20; ++i) { h ^= a[i]; h *= 0x01000193u; }
                return h & (cap - 1);
            };

            for (const auto& a : accts) {
                uint32_t slot = fnv_addr(a.address);
                for (uint32_t probe = 0; probe < cap; ++probe) {
                    uint32_t idx = (slot + probe) & (cap - 1);
                    uint8_t* e = table + size_t(idx) * kEntrySize;
                    uint32_t key_valid = 0;
                    std::memcpy(&key_valid, e + 20, 4);
                    if (key_valid == 0u) {
                        std::memcpy(e,        a.address,        20);
                        const uint32_t one = 1u;
                        std::memcpy(e + 20,  &one,              4);
                        // _pad u32 at offset 24, padding gap 28..31 (already 0).
                        std::memcpy(e + 32,  &a.nonce,           8);
                        std::memcpy(e + 40,   a.balance,        32);
                        std::memcpy(e + 72,   a.code_hash,      32);
                        std::memcpy(e + 104,  a.storage_root,   32);
                        break;
                    }
                }
            }

            // Code dictionary: u32 count + count × {addr[20], code_offset u32,
            // code_size u32} + raw code bytes contiguous. count == 0 means no
            // contract code packed; the kernel treats every CALL target as EOA.
            uint32_t code_count = 0;
            size_t code_total = 0;
            for (const auto& a : accts) {
                if (!a.code.empty()) { ++code_count; code_total += a.code.size(); }
            }
            const size_t hdr_bytes = 4 + size_t(code_count) * 28;
            const size_t dict_bytes = std::max<size_t>(4, hdr_bytes + code_total);
            code_dict_host.assign(dict_bytes, 0);
            uint8_t* d = code_dict_host.data();
            std::memcpy(d, &code_count, 4);
            uint32_t code_off = static_cast<uint32_t>(hdr_bytes);
            uint32_t entry_idx = 0;
            for (const auto& a : accts) {
                if (a.code.empty()) continue;
                uint8_t* e = d + 4 + size_t(entry_idx) * 28;
                std::memcpy(e, a.address, 20);
                std::memcpy(e + 20, &code_off, 4);
                uint32_t sz = static_cast<uint32_t>(a.code.size());
                std::memcpy(e + 24, &sz, 4);
                std::memcpy(d + code_off, a.code.data(), a.code.size());
                code_off += sz;
                ++entry_idx;
            }

            sp_host.acct_cap          = cap;
            sp_host.stor_cap          = 0u;  // storage table not packed yet
            sp_host.code_dict_present = (code_count > 0) ? 1u : 0u;

            state_acct_bytes = acct_bytes;
            code_dict_bytes  = dict_bytes;
            // state_stor_bytes stays 1 (zero stub).

            // Snapshot consumed; future dispatches without a fresh setter
            // call must explicitly re-arm via set_state_snapshot().
            state_pending_ = false;
        }

        ensure_capacity(d_state_acct_, cap_state_acct_, state_acct_bytes);
        ensure_capacity(d_state_stor_, cap_state_stor_, state_stor_bytes);
        ensure_capacity(d_code_dict_,  cap_code_dict_,  code_dict_bytes);

        // -- H2D copies -------------------------------------------------------
        cuda_check(cudaMemcpyAsync(d_inputs_, inputs.data(), input_size,
                                   cudaMemcpyHostToDevice, stream_),
                   "H2D inputs");
        cuda_check(cudaMemcpyAsync(d_blob_, blob.data(), total_blob,
                                   cudaMemcpyHostToDevice, stream_),
                   "H2D blob");
        cuda_check(cudaMemsetAsync(d_storage_counts_, 0, storage_count_size, stream_),
                   "memset storage_counts");
        // Kernel writes everything in d_outputs_, but zero-init for safety.
        cuda_check(cudaMemsetAsync(d_outputs_, 0, output_size, stream_),
                   "memset outputs");

        if (!acct_table_host.empty()) {
            cuda_check(cudaMemcpyAsync(d_state_acct_, acct_table_host.data(),
                                       acct_table_host.size(),
                                       cudaMemcpyHostToDevice, stream_),
                       "H2D state_acct");
        } else {
            cuda_check(cudaMemsetAsync(d_state_acct_, 0, state_acct_bytes, stream_),
                       "memset state_acct");
        }
        // Storage state table not yet populated — zero-fill the stub byte.
        cuda_check(cudaMemsetAsync(d_state_stor_, 0, state_stor_bytes, stream_),
                   "memset state_stor");
        if (!code_dict_host.empty()) {
            cuda_check(cudaMemcpyAsync(d_code_dict_, code_dict_host.data(),
                                       code_dict_host.size(),
                                       cudaMemcpyHostToDevice, stream_),
                       "H2D code_dict");
        } else {
            cuda_check(cudaMemsetAsync(d_code_dict_, 0, code_dict_bytes, stream_),
                       "memset code_dict");
        }
        cuda_check(cudaMemcpyAsync(d_state_params_, &sp_host, state_params_size,
                                   cudaMemcpyHostToDevice, stream_),
                   "H2D state_params");

        const uint32_t num_txs_u32 = static_cast<uint32_t>(num_txs);
        cuda_check(cudaMemcpyAsync(d_params_, &num_txs_u32, params_size,
                                   cudaMemcpyHostToDevice, stream_),
                   "H2D params");

        // -- Launch -----------------------------------------------------------
        // log_pool / log_counts: null-guarded by kernel; the LOG0..4 opcodes
        // are no-ops when log_pool is nullptr. Safe to leave null for now.
        //
        // transient_pool / transient_counts: TSTORE / TLOAD use these for
        // EIP-1153 transient storage. Kernel null-guards the assignment
        // (line 1310-1313) but the OP_TSTORE / OP_TLOAD handlers expect a
        // real backing slot — without it they fall through to return 0,
        // diverging from CPU on stor_tstore_tload. Bind real per-tx slots
        // sized like d_storage_pool_.
        //
        // block_ctx: NOT null-guarded — kernel dereferences ctx-> in
        // ORIGIN / COINBASE / TIMESTAMP / NUMBER / CHAINID / BLOBHASH
        // handlers, plus the unified dispatcher reads ctx-> speculatively
        // even for opcodes that don't logically use it. Bind a 412-byte
        // zero-init device buffer so every read returns zero (documented
        // "block context not yet plumbed" semantics).
        const size_t transient_size       = num_txs * HOST_MAX_STORAGE_PER_TX
                                            * sizeof(StorageEntry);
        const size_t transient_count_size = num_txs * sizeof(uint32_t);
        ensure_capacity(d_transient_pool_,  cap_transient_pool_,  transient_size);
        ensure_capacity(d_transient_counts_, cap_transient_counts_, transient_count_size);
        ensure_capacity(d_block_ctx_zero_,  cap_block_ctx_zero_,  kBlockCtxBytes);
        cuda_check(cudaMemsetAsync(d_transient_counts_, 0, transient_count_size, stream_),
                   "memset transient_counts");
        cuda_check(cudaMemsetAsync(d_block_ctx_zero_, 0, kBlockCtxBytes, stream_),
                   "memset block_ctx_zero");

        cuda_check(evm_cuda_evm_execute_launch(
                       d_inputs_, d_blob_, d_outputs_, d_out_data_,
                       d_mem_pool_, d_storage_pool_, d_storage_counts_,
                       d_transient_pool_,
                       d_transient_counts_,
                       /*log_pool*/         nullptr,
                       /*log_counts*/       nullptr,
                       d_block_ctx_zero_,
                       d_params_,
                       d_state_acct_, d_state_stor_, d_code_dict_, d_state_params_,
                       num_txs_u32, stream_),
                   "evm_execute launch");

        // -- D2H copies + sync ------------------------------------------------
        std::vector<TxOutput> gpu_outputs(num_txs);
        std::vector<uint8_t>  gpu_outdata(outdata_size);

        cuda_check(cudaMemcpyAsync(gpu_outputs.data(), d_outputs_, output_size,
                                   cudaMemcpyDeviceToHost, stream_),
                   "D2H outputs");
        cuda_check(cudaMemcpyAsync(gpu_outdata.data(), d_out_data_, outdata_size,
                                   cudaMemcpyDeviceToHost, stream_),
                   "D2H outdata");
        cuda_check(cudaStreamSynchronize(stream_), "stream sync");

        // -- Build TxResult vector -------------------------------------------
        std::vector<TxResult> results(num_txs);
        for (size_t i = 0; i < num_txs; ++i)
        {
            const auto& go = gpu_outputs[i];
            auto& r = results[i];

            switch (go.status)
            {
            case 0:  r.status = TxStatus::Stop; break;
            case 1:  r.status = TxStatus::Return; break;
            case 2:  r.status = TxStatus::Revert; break;
            case 3:  r.status = TxStatus::OutOfGas; break;
            case 5:  r.status = TxStatus::CallNotSupported; break;
            default: r.status = TxStatus::Error; break;
            }
            r.gas_used   = go.gas_used;
            r.gas_refund = go.gas_refund;

            if (go.output_size > 0)
            {
                const uint8_t* p = gpu_outdata.data() + i * HOST_MAX_OUTPUT_PER_TX;
                const uint32_t n = (go.output_size > HOST_MAX_OUTPUT_PER_TX)
                                       ? HOST_MAX_OUTPUT_PER_TX
                                       : go.output_size;
                r.output.assign(p, p + n);
            }
        }
        return results;
    }

    void set_state_snapshot(const HostStateSnapshot& state) override
    {
        pending_state_ = state;
        state_pending_ = true;
    }

private:
    void ensure_capacity(void*& ptr, size_t& cap, size_t needed)
    {
        if (cap >= needed) return;
        if (ptr) cudaFree(ptr);
        cuda_check(cudaMalloc(&ptr, needed), "cudaMalloc");
        cap = needed;
    }

    int          device_ = 0;
    cudaStream_t stream_ = nullptr;
    std::string  name_;

    // Device buffers (reused across calls).
    void* d_inputs_         = nullptr; size_t cap_inputs_         = 0;
    void* d_blob_           = nullptr; size_t cap_blob_           = 0;
    void* d_outputs_        = nullptr; size_t cap_outputs_        = 0;
    void* d_out_data_       = nullptr; size_t cap_out_data_       = 0;
    void* d_mem_pool_       = nullptr; size_t cap_mem_pool_       = 0;
    void* d_storage_pool_   = nullptr; size_t cap_storage_pool_   = 0;
    void* d_storage_counts_ = nullptr; size_t cap_storage_counts_ = 0;
    void* d_params_         = nullptr; size_t cap_params_         = 0;
    // LP-108 Phase 5 state-aware bindings. cached_state_acct_ / _stor_ point
    // at the GPU-resident hash table when the dispatch is state-aware;
    // d_code_dict_ holds the packed (addr→code) blob. For dispatches without
    // a bound snapshot, all four buffers are zero stubs (1-byte / 4-byte) and
    // d_state_params_ has account_capacity == 0 so the kernel skips lookups.
    void* d_state_acct_     = nullptr; size_t cap_state_acct_     = 0;
    void* d_state_stor_     = nullptr; size_t cap_state_stor_     = 0;
    void* d_code_dict_      = nullptr; size_t cap_code_dict_      = 0;
    void* d_state_params_   = nullptr; size_t cap_state_params_   = 0;

    // Device-resident zero-init BlockContext. Kernel reads ctx-> in the
    // ORIGIN/COINBASE/TIMESTAMP/NUMBER/CHAINID/etc. handlers without a
    // nullptr guard, so we bind a zeroed struct here whenever the host
    // doesn't have block context to plumb. kBlockCtxBytes must match the
    // device-side BlockContext layout in evm_kernel.cu (static_assert at
    // line 735): 32+8+8+8+32+8+8+8+8+32+8*32+4+4 = 412 bytes.
    static constexpr size_t kBlockCtxBytes = 412;
    void* d_block_ctx_zero_  = nullptr; size_t cap_block_ctx_zero_  = 0;
    void* d_transient_pool_  = nullptr; size_t cap_transient_pool_  = 0;
    void* d_transient_counts_= nullptr; size_t cap_transient_counts_= 0;

    // State snapshot bound for the next dispatch. set_state_snapshot()
    // populates this; the next execute() call consumes it (packing it
    // into d_state_acct_ + d_code_dict_) and clears the pending flag.
    // Subsequent dispatches without a fresh set_state_snapshot() bind
    // zero-capacity stubs and the kernel falls back to CallNotSupported.
    HostStateSnapshot pending_state_{};
    bool              state_pending_ = false;
};

// -- Factory + availability ---------------------------------------------------

bool evm_kernel_cuda_available()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

std::unique_ptr<EvmKernel> EvmKernel::create()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        return nullptr;

    int device = 0;
    if (cudaSetDevice(device) != cudaSuccess)
        return nullptr;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return nullptr;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess)
        return nullptr;

    return std::make_unique<EvmKernelCuda>(
        device, stream, std::string(prop.name));
}

}  // namespace evm::gpu::cuda
