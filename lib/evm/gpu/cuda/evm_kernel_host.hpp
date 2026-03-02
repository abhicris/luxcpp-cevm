// Copyright (C) 2026, The evmone Authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file evm_kernel_host.hpp
/// CUDA host interface for the GPU EVM interpreter.
///
/// Mirrors the API of kernel/evm_kernel_host.hpp (Metal). The CUDA backend
/// dispatches one thread per transaction. Transactions that hit a
/// CALL/CREATE-family opcode complete with status == CallNotSupported so
/// the caller can re-execute them on the CPU evmone interpreter.
///
/// Wire layout note: TxInput, TxOutput, and StorageEntry below are kept
/// byte-for-byte identical to evm_kernel.cu's device structs. The host
/// just memcpys the buffer to the device. static_assert at the bottom of
/// evm_kernel_host.cpp validates the sizes against the device side.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace evm::gpu::cuda
{

// -- Constants matching evm_kernel.cu ----------------------------------------

static constexpr uint32_t HOST_MAX_MEMORY_PER_TX  = 65536;
static constexpr uint32_t HOST_MAX_OUTPUT_PER_TX  = 1024;
static constexpr uint32_t HOST_MAX_STORAGE_PER_TX = 64;
static constexpr uint32_t HOST_MAX_LOGS_PER_TX    = 16;

// -- uint256 host mirror (matches device-side evm_kernel.cu uint256) ----------

struct alignas(8) uint256_host
{
    uint64_t w[4];  // little-endian: w[0] = low 64 bits

    constexpr uint256_host() : w{0, 0, 0, 0} {}
    constexpr explicit uint256_host(uint64_t lo) : w{lo, 0, 0, 0} {}
    constexpr uint256_host(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3)
        : w{w0, w1, w2, w3} {}
};
static_assert(sizeof(uint256_host) == 32, "uint256_host size mismatch");

// -- GPU buffer descriptors (must match device structs in evm_kernel.cu) ------

struct TxInput
{
    uint32_t      code_offset;
    uint32_t      code_size;
    uint32_t      calldata_offset;
    uint32_t      calldata_size;
    uint64_t      gas_limit;
    uint256_host  caller;
    uint256_host  address;
    uint256_host  value;
};

struct TxOutput
{
    uint32_t  status;       // 0=stop, 1=return, 2=revert, 3=oog, 4=error, 5=call_not_supported
    uint64_t  gas_used;
    uint64_t  gas_refund;   // EIP-2200/3529 refund counter
    uint32_t  output_size;
};

struct StorageEntry
{
    uint256_host key;
    uint256_host value;
};

// Block-level context — same for every tx in a block. Layout MUST match
// the device-side BlockContext in evm_kernel.cu byte-for-byte.
struct BlockContext
{
    uint256_host  origin;            // 0x32 ORIGIN
    uint64_t      gas_price;         // 0x3a GASPRICE
    uint64_t      timestamp;         // 0x42 TIMESTAMP
    uint64_t      number;            // 0x43 NUMBER
    uint256_host  prevrandao;        // 0x44 PREVRANDAO
    uint64_t      gas_limit;         // 0x45 GASLIMIT
    uint64_t      chain_id;          // 0x46 CHAINID
    uint64_t      base_fee;          // 0x48 BASEFEE
    uint64_t      blob_base_fee;     // 0x4a BLOBBASEFEE
    uint256_host  coinbase;          // 0x41 COINBASE (20 bytes right-aligned)
    uint8_t       blob_hashes[8][32];// 0x49 BLOBHASH (max 8, BE bytes)
    uint32_t      num_blob_hashes;
    uint32_t      _pad0;             // align to 8
};

// Per-tx log entry recorded by LOG0..LOG4. Layout MUST match the
// device-side LogEntry in evm_kernel.cu byte-for-byte.
struct GpuLogEntry
{
    uint256_host topics[4];
    uint32_t     num_topics;
    uint32_t     data_offset;   // offset into tx's memory pool
    uint32_t     data_size;
    uint32_t     _pad0;
};

// -- Status enum --------------------------------------------------------------

enum class TxStatus : uint32_t
{
    Stop             = 0,
    Return           = 1,
    Revert           = 2,
    OutOfGas         = 3,
    Error            = 4,
    CallNotSupported = 5,  // CALL/CREATE/etc — needs CPU fallback
};

// -- Host-side input + result -------------------------------------------------

struct HostTransaction
{
    std::vector<uint8_t> code;
    std::vector<uint8_t> calldata;
    uint64_t     gas_limit = 0;
    uint256_host caller;
    uint256_host address;
    uint256_host value;
};

/// One entry produced by LOG0..LOG4 during execution.
struct HostLog
{
    std::vector<uint256_host> topics;
    std::vector<uint8_t>      data;
};

struct TxResult
{
    TxStatus              status = TxStatus::Error;
    uint64_t              gas_used = 0;
    uint64_t              gas_refund = 0;
    std::vector<uint8_t>  output;
    std::vector<HostLog>  logs;
};

// -- Availability check -------------------------------------------------------

/// Returns true once nvcc has compiled the .cu kernel and CUDA reports a
/// usable device. The host create() will return nullptr if this is false.
bool evm_kernel_cuda_available();

// -- Public interface ---------------------------------------------------------

/// CUDA-accelerated EVM interpreter (V1: 1 thread per tx).
class EvmKernel
{
public:
    virtual ~EvmKernel() = default;

    /// Returns a CUDA-backed kernel host. Returns nullptr if no CUDA device
    /// is present or the build did not include CUDA support.
    static std::unique_ptr<EvmKernel> create();

    /// Execute a batch of transactions on the GPU. Uses a default-zero
    /// BlockContext (matches the Metal kernel's default behaviour: opcodes
    /// like ORIGIN/COINBASE/PREVRANDAO/CHAINID return 0).
    ///
    /// CALL/CREATE-family opcodes set status == CallNotSupported; the caller
    /// is responsible for re-running those transactions on the CPU.
    virtual std::vector<TxResult> execute(std::span<const HostTransaction> txs) = 0;

    /// Execute with explicit block context — mirrors Metal kernel's
    /// EvmKernelHost::execute(txs, ctx).
    virtual std::vector<TxResult> execute(std::span<const HostTransaction> txs,
                                          const BlockContext& ctx) = 0;

    /// Get the CUDA device name (e.g. "NVIDIA H100 PCIe").
    virtual const char* device_name() const = 0;

protected:
    EvmKernel() = default;
    EvmKernel(const EvmKernel&) = delete;
    EvmKernel& operator=(const EvmKernel&) = delete;
};

}  // namespace evm::gpu::cuda
