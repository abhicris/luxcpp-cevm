// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// WGPU host engine implementation — wraps wgpu-native's C ABI to dispatch
// WGSL kernels from luxcpp/webgpu/kernels/wgsl/cevm/. Mirrors the shape of
// aivm/src/aivm_gpu_engine_wgpu.cpp (modern wgpu-native API: WGPUStringView
// for shader source, WGPUCallbackMode_AllowProcessEvents for async
// drainage, wgpuDevicePoll for the wgpu-native extension synchroniser).
//
// Phase 1 scope per wgpu_engine.hpp: dispatch keccak256_batch only. Other
// kernels stay on the CPU fallback inside run_wgpu().

#include "wgpu_engine.hpp"

#if defined(LUX_CEVM_HAS_WGPU_RUNTIME)

#include <webgpu.h>
#if defined(LUX_CEVM_HAS_WGPU_NATIVE)
#  include <wgpu.h>
#endif

// WGSL source for keccak256 — embedded as a raw-string literal by CMake to
// keep the runtime free of filesystem-path lookups (canonical source lives
// at luxcpp/webgpu/kernels/wgsl/cevm/keccak256.wgsl; the symlink at
// gpu/wgpu/keccak256.wgsl → ../crypto/keccak256.wgsl is the same file).
#include "wgsl_sources_cevm.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace evm::gpu::wgpu_backend
{
namespace
{

// ----------------------------------------------------------------------------
// String helpers
// ----------------------------------------------------------------------------

inline WGPUStringView sv(const char* s)
{
    WGPUStringView v{};
    v.data = s;
    v.length = (s == nullptr) ? 0 : std::strlen(s);
    return v;
}

inline WGPUStringView sv(const std::string& s)
{
    WGPUStringView v{};
    v.data = s.data();
    v.length = s.size();
    return v;
}

// Drain all in-flight async work — both the modern WebGPU event loop and the
// wgpu-native extension poll. Both are safe to call.
void drain(WGPUInstance instance, WGPUDevice device)
{
    if (instance) wgpuInstanceProcessEvents(instance);
#if defined(LUX_CEVM_HAS_WGPU_NATIVE)
    if (device) wgpuDevicePoll(device, /*wait=*/WGPU_TRUE, nullptr);
#else
    (void)device;
#endif
}

// Block until `buffer` is mapped or an error occurs. Spins on event drain.
bool wait_map(WGPUInstance instance, WGPUDevice device,
              WGPUBuffer buffer, WGPUMapMode mode,
              std::size_t offset, std::size_t size)
{
    struct State
    {
        std::atomic<bool> done{false};
        WGPUMapAsyncStatus status{WGPUMapAsyncStatus_Error};
    } state;

    WGPUBufferMapCallbackInfo cb{};
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus s, WGPUStringView /*msg*/,
                     void* u1, void* /*u2*/) {
        auto* st = static_cast<State*>(u1);
        st->status = s;
        st->done.store(true, std::memory_order_release);
    };
    cb.userdata1 = &state;

    WGPUFuture fut = wgpuBufferMapAsync(buffer, mode, offset, size, cb);
    (void)fut;

    for (int spin = 0; spin < 4096; ++spin)
    {
        if (state.done.load(std::memory_order_acquire)) break;
        drain(instance, device);
    }
    return state.done.load() && state.status == WGPUMapAsyncStatus_Success;
}

// ----------------------------------------------------------------------------
// Engine — one (Instance, Adapter, Device, Queue) + cached pipelines.
// Lazily constructed on first call; lives for the process lifetime.
// ----------------------------------------------------------------------------

class Engine
{
public:
    static Engine& get()
    {
        static Engine eng;
        return eng;
    }

    bool ok() const { return ok_; }
    WGPUInstance instance() const { return instance_; }
    WGPUDevice   device()   const { return device_; }
    WGPUQueue    queue()    const { return queue_; }
    WGPUComputePipeline keccak_pipeline() const { return keccak_pipe_; }
    WGPUBindGroupLayout keccak_bgl() const { return keccak_bgl_; }
    WGPUComputePipeline tx_validate_pipeline() const { return tx_validate_pipe_; }
    WGPUComputePipeline tx_validate_nonce_pipeline() const { return tx_validate_nonce_pipe_; }
    WGPUBindGroupLayout tx_validate_bgl() const { return tx_validate_bgl_; }
    WGPUComputePipeline state_table_lookup_pipeline() const { return state_lookup_pipe_; }
    WGPUComputePipeline state_table_insert_pipeline() const { return state_insert_pipe_; }
    WGPUBindGroupLayout state_lookup_bgl() const { return state_lookup_bgl_; }
    WGPUBindGroupLayout state_insert_bgl() const { return state_insert_bgl_; }
    WGPUBindGroupLayout state_empty_bgl()  const { return state_empty_bgl_; }
    WGPUComputePipeline block_stm_pipeline() const { return block_stm_pipe_; }
    WGPUBindGroupLayout block_stm_bgl()      const { return block_stm_bgl_; }
    WGPUComputePipeline evm_kernel_pipeline() const { return evm_kernel_pipe_; }
    WGPUBindGroupLayout evm_kernel_bgl()      const { return evm_kernel_bgl_; }

    ~Engine()
    {
        if (evm_kernel_bgl_)         wgpuBindGroupLayoutRelease(evm_kernel_bgl_);
        if (evm_kernel_pipe_)        wgpuComputePipelineRelease(evm_kernel_pipe_);
        if (evm_kernel_mod_)         wgpuShaderModuleRelease(evm_kernel_mod_);
        if (block_stm_bgl_)          wgpuBindGroupLayoutRelease(block_stm_bgl_);
        if (block_stm_pipe_)         wgpuComputePipelineRelease(block_stm_pipe_);
        if (block_stm_mod_)          wgpuShaderModuleRelease(block_stm_mod_);
        if (state_empty_bgl_)        wgpuBindGroupLayoutRelease(state_empty_bgl_);
        if (state_insert_bgl_)       wgpuBindGroupLayoutRelease(state_insert_bgl_);
        if (state_lookup_bgl_)       wgpuBindGroupLayoutRelease(state_lookup_bgl_);
        if (state_insert_pipe_)      wgpuComputePipelineRelease(state_insert_pipe_);
        if (state_lookup_pipe_)      wgpuComputePipelineRelease(state_lookup_pipe_);
        if (state_table_mod_)        wgpuShaderModuleRelease(state_table_mod_);
        if (tx_validate_bgl_)        wgpuBindGroupLayoutRelease(tx_validate_bgl_);
        if (tx_validate_nonce_pipe_) wgpuComputePipelineRelease(tx_validate_nonce_pipe_);
        if (tx_validate_pipe_)       wgpuComputePipelineRelease(tx_validate_pipe_);
        if (tx_validate_mod_)        wgpuShaderModuleRelease(tx_validate_mod_);
        if (keccak_bgl_)  wgpuBindGroupLayoutRelease(keccak_bgl_);
        if (keccak_pipe_) wgpuComputePipelineRelease(keccak_pipe_);
        if (keccak_mod_)  wgpuShaderModuleRelease(keccak_mod_);
        if (queue_)       wgpuQueueRelease(queue_);
        if (device_)      wgpuDeviceRelease(device_);
        if (adapter_)     wgpuAdapterRelease(adapter_);
        if (instance_)    wgpuInstanceRelease(instance_);
    }

private:
    Engine()
    {
        WGPUInstanceDescriptor id{};
        instance_ = wgpuCreateInstance(&id);
        if (!instance_) return;

        adapter_ = request_adapter_sync(instance_);
        if (!adapter_) return;

        device_ = request_device_sync(instance_, adapter_);
        if (!device_) return;

        queue_ = wgpuDeviceGetQueue(device_);
        if (!queue_) return;

        if (!build_keccak_pipeline()) return;
        if (!build_tx_validate_pipelines()) return;
        if (!build_state_table_pipelines()) return;
        if (!build_block_stm_pipeline()) return;
        if (!build_evm_kernel_pipeline()) return;
        ok_ = true;
    }

    static WGPUAdapter request_adapter_sync(WGPUInstance inst)
    {
        struct State
        {
            std::atomic<bool> done{false};
            WGPUAdapter adapter{nullptr};
        } state;
        WGPURequestAdapterOptions opts{};
        opts.powerPreference = WGPUPowerPreference_HighPerformance;

        WGPURequestAdapterCallbackInfo cb{};
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a,
                         WGPUStringView /*msg*/, void* u1, void* /*u2*/) {
            auto* s = static_cast<State*>(u1);
            if (status == WGPURequestAdapterStatus_Success) s->adapter = a;
            s->done.store(true, std::memory_order_release);
        };
        cb.userdata1 = &state;
        WGPUFuture fut = wgpuInstanceRequestAdapter(inst, &opts, cb);
        (void)fut;
        for (int spin = 0; spin < 4096 && !state.done.load(); ++spin)
        {
            wgpuInstanceProcessEvents(inst);
        }
        return state.adapter;
    }

    static WGPUDevice request_device_sync(WGPUInstance inst, WGPUAdapter adapter)
    {
        struct State
        {
            std::atomic<bool> done{false};
            WGPUDevice device{nullptr};
        } state;
        WGPUDeviceDescriptor desc{};

        WGPURequestDeviceCallbackInfo cb{};
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPURequestDeviceStatus status, WGPUDevice d,
                         WGPUStringView /*msg*/, void* u1, void* /*u2*/) {
            auto* s = static_cast<State*>(u1);
            if (status == WGPURequestDeviceStatus_Success) s->device = d;
            s->done.store(true, std::memory_order_release);
        };
        cb.userdata1 = &state;
        WGPUFuture fut = wgpuAdapterRequestDevice(adapter, &desc, cb);
        (void)fut;
        for (int spin = 0; spin < 4096 && !state.done.load(); ++spin)
        {
            wgpuInstanceProcessEvents(inst);
        }
        return state.device;
    }

    bool build_keccak_pipeline()
    {
        // The kernel file declares its own bindings; auto-derived layout via
        // wgpuComputePipelineGetBindGroupLayout(0). Workgroup_size is (64)
        // per the WGSL declaration — caller dispatches ceil(n / 64) groups.
        const std::string src(kCevmWGSL_Keccak256);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        keccak_mod_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!keccak_mod_) return false;

        WGPUComputePipelineDescriptor pd{};
        pd.compute.module = keccak_mod_;
        pd.compute.entryPoint = sv("keccak256_batch_variable");
        pd.layout = nullptr;  // auto layout
        keccak_pipe_ = wgpuDeviceCreateComputePipeline(device_, &pd);
        if (!keccak_pipe_) return false;

        keccak_bgl_ = wgpuComputePipelineGetBindGroupLayout(keccak_pipe_, 0);
        return keccak_bgl_ != nullptr;
    }

    // tx_validate.wgsl has two compute entries (validate_transactions and
    // validate_nonce_ordering) sharing the same @group(0) bindings. To let
    // ONE bind group serve BOTH pipelines (wgpu-native is strict about
    // layout identity, not structural equivalence), build an explicit
    // shared layout + pipeline layout and pass to both pipelines.
    bool build_tx_validate_pipelines()
    {
        const std::string src(kCevmWGSL_TxValidate);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        tx_validate_mod_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!tx_validate_mod_) return false;

        // Explicit bind group layout mirroring the @group(0) bindings.
        WGPUBindGroupLayoutEntry bgle[5]{};
        // 0: txs — read-only storage
        bgle[0].binding = 0;
        bgle[0].visibility = WGPUShaderStage_Compute;
        bgle[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        // 1: state — read-only storage
        bgle[1].binding = 1;
        bgle[1].visibility = WGPUShaderStage_Compute;
        bgle[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        // 2: valid_flags — read-write storage
        bgle[2].binding = 2;
        bgle[2].visibility = WGPUShaderStage_Compute;
        bgle[2].buffer.type = WGPUBufferBindingType_Storage;
        // 3: error_codes — read-write storage
        bgle[3].binding = 3;
        bgle[3].visibility = WGPUShaderStage_Compute;
        bgle[3].buffer.type = WGPUBufferBindingType_Storage;
        // 4: num_txs — uniform
        bgle[4].binding = 4;
        bgle[4].visibility = WGPUShaderStage_Compute;
        bgle[4].buffer.type = WGPUBufferBindingType_Uniform;

        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 5;
        bgld.entries = bgle;
        tx_validate_bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &bgld);
        if (!tx_validate_bgl_) return false;

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &tx_validate_bgl_;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
        if (!pl) return false;

        WGPUComputePipelineDescriptor vd{};
        vd.compute.module = tx_validate_mod_;
        vd.compute.entryPoint = sv("validate_transactions");
        vd.layout = pl;
        tx_validate_pipe_ = wgpuDeviceCreateComputePipeline(device_, &vd);

        WGPUComputePipelineDescriptor nd{};
        nd.compute.module = tx_validate_mod_;
        nd.compute.entryPoint = sv("validate_nonce_ordering");
        nd.layout = pl;
        tx_validate_nonce_pipe_ = wgpuDeviceCreateComputePipeline(device_, &nd);

        wgpuPipelineLayoutRelease(pl);
        return tx_validate_pipe_ != nullptr && tx_validate_nonce_pipe_ != nullptr;
    }

    // state_table.wgsl has two compute entries with DIFFERENT bind groups
    // (account_lookup_batch uses @group(0); account_insert_batch uses
    // @group(1)). Build both pipelines off one shader module with two
    // separate explicit bind-group layouts.
    bool build_state_table_pipelines()
    {
        const std::string src(kCevmWGSL_StateTable);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        state_table_mod_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!state_table_mod_) return false;

        // ── Lookup bind group layout (@group(0), 5 entries) ──────────────
        // 0: acct_keys     — <storage, read>       → ReadOnlyStorage
        // 1: acct_table    — <storage, read>       → ReadOnlyStorage
        //                    (atomic<u32> array — atomicLoad is permitted
        //                    on read-only storage per WGSL spec).
        // 2: acct_results  — <storage, read_write> → Storage
        // 3: acct_found    — <storage, read_write> → Storage
        // 4: acct_params   — <uniform>             → Uniform
        WGPUBindGroupLayoutEntry look[5]{};
        look[0].binding = 0; look[0].visibility = WGPUShaderStage_Compute;
        look[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        look[1].binding = 1; look[1].visibility = WGPUShaderStage_Compute;
        look[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        look[2].binding = 2; look[2].visibility = WGPUShaderStage_Compute;
        look[2].buffer.type = WGPUBufferBindingType_Storage;
        look[3].binding = 3; look[3].visibility = WGPUShaderStage_Compute;
        look[3].buffer.type = WGPUBufferBindingType_Storage;
        look[4].binding = 4; look[4].visibility = WGPUShaderStage_Compute;
        look[4].buffer.type = WGPUBufferBindingType_Uniform;
        WGPUBindGroupLayoutDescriptor look_bgld{};
        look_bgld.entryCount = 5;
        look_bgld.entries = look;
        state_lookup_bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &look_bgld);
        if (!state_lookup_bgl_) return false;

        // ── Insert bind group layout (@group(1), 4 entries) ──────────────
        // 0: ins_keys      — read-only storage (count * 5 u32)
        // 1: ins_data      — read-only storage (count * 26 u32)
        // 2: ins_table     — read-write storage (atomic<u32> array)
        // 3: ins_params    — uniform (BatchParams)
        WGPUBindGroupLayoutEntry ins[4]{};
        ins[0].binding = 0; ins[0].visibility = WGPUShaderStage_Compute;
        ins[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        ins[1].binding = 1; ins[1].visibility = WGPUShaderStage_Compute;
        ins[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        ins[2].binding = 2; ins[2].visibility = WGPUShaderStage_Compute;
        ins[2].buffer.type = WGPUBufferBindingType_Storage;
        ins[3].binding = 3; ins[3].visibility = WGPUShaderStage_Compute;
        ins[3].buffer.type = WGPUBufferBindingType_Uniform;
        WGPUBindGroupLayoutDescriptor ins_bgld{};
        ins_bgld.entryCount = 4;
        ins_bgld.entries = ins;
        state_insert_bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &ins_bgld);
        if (!state_insert_bgl_) return false;

        // ── Pipeline layouts ─────────────────────────────────────────────
        // Lookup pipeline only uses @group(0).
        WGPUPipelineLayoutDescriptor look_pld{};
        WGPUBindGroupLayout look_bgls[1] = { state_lookup_bgl_ };
        look_pld.bindGroupLayoutCount = 1;
        look_pld.bindGroupLayouts = look_bgls;
        WGPUPipelineLayout look_pl = wgpuDeviceCreatePipelineLayout(device_, &look_pld);
        if (!look_pl) return false;

        // Insert pipeline uses @group(1). Pipeline layout must cover
        // groups [0..1]; @group(0) is empty. Build a zero-entry BGL for
        // slot 0 so the layout is well-formed without forcing us to
        // bind anything at dispatch time.
        WGPUBindGroupLayoutDescriptor empty_bgld{};
        empty_bgld.entryCount = 0;
        empty_bgld.entries = nullptr;
        WGPUBindGroupLayout empty_bgl = wgpuDeviceCreateBindGroupLayout(device_, &empty_bgld);
        if (!empty_bgl) { wgpuPipelineLayoutRelease(look_pl); return false; }
        state_empty_bgl_ = empty_bgl;  // owned by Engine

        WGPUPipelineLayoutDescriptor ins_pld{};
        WGPUBindGroupLayout ins_bgls[2] = { empty_bgl, state_insert_bgl_ };
        ins_pld.bindGroupLayoutCount = 2;
        ins_pld.bindGroupLayouts = ins_bgls;
        WGPUPipelineLayout ins_pl = wgpuDeviceCreatePipelineLayout(device_, &ins_pld);
        if (!ins_pl) { wgpuPipelineLayoutRelease(look_pl); return false; }

        WGPUComputePipelineDescriptor lpd{};
        lpd.compute.module = state_table_mod_;
        lpd.compute.entryPoint = sv("account_lookup_batch");
        lpd.layout = look_pl;
        state_lookup_pipe_ = wgpuDeviceCreateComputePipeline(device_, &lpd);

        WGPUComputePipelineDescriptor ipd{};
        ipd.compute.module = state_table_mod_;
        ipd.compute.entryPoint = sv("account_insert_batch");
        ipd.layout = ins_pl;
        state_insert_pipe_ = wgpuDeviceCreateComputePipeline(device_, &ipd);

        wgpuPipelineLayoutRelease(look_pl);
        wgpuPipelineLayoutRelease(ins_pl);
        return state_lookup_pipe_ != nullptr && state_insert_pipe_ != nullptr;
    }

    // block_stm.wgsl — Block-STM optimistic concurrency scheduler.
    // 9 bindings on @group(0). Single compute entry block_stm_execute_kernel
    // @workgroup_size(64). The host dispatches in 2 phases (see
    // block_stm_execute body) to break a CAS race in the val_idx path that
    // would otherwise drop validation tasks on wgpu-native.
    bool build_block_stm_pipeline()
    {
        const std::string src(kCevmWGSL_BlockStm);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        block_stm_mod_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!block_stm_mod_) return false;

        // 9 bindings — see block_stm.wgsl @group(0) decls:
        //   0 txs         — read-only storage  (num_txs * 20 u32)
        //   1 mv_body     — read-write storage (MV_TABLE_SIZE * 24 u32)
        //   2 mv_atomic   — read-write storage (atomic<u32> array)
        //   3 sched_state — read-write storage (atomic<u32> array, 4 entries)
        //   4 tx_states   — read-write storage (num_txs * 8 u32)
        //   5 read_sets   — read-write storage (num_txs * 64 * 16 u32)
        //   6 write_sets  — read-write storage (num_txs * 64 * 24 u32)
        //   7 results     — read-write storage (num_txs * 4 u32)
        //   8 params      — uniform (Params{num_txs, max_iterations, pad, pad})
        WGPUBindGroupLayoutEntry bgle[9]{};
        for (int i = 0; i < 9; ++i) {
            bgle[i].binding = static_cast<uint32_t>(i);
            bgle[i].visibility = WGPUShaderStage_Compute;
        }
        bgle[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        for (int i = 1; i <= 7; ++i) bgle[i].buffer.type = WGPUBufferBindingType_Storage;
        bgle[8].buffer.type = WGPUBufferBindingType_Uniform;

        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 9;
        bgld.entries = bgle;
        block_stm_bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &bgld);
        if (!block_stm_bgl_) return false;

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &block_stm_bgl_;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
        if (!pl) return false;

        WGPUComputePipelineDescriptor pd{};
        pd.compute.module = block_stm_mod_;
        pd.compute.entryPoint = sv("block_stm_execute_kernel");
        pd.layout = pl;
        block_stm_pipe_ = wgpuDeviceCreateComputePipeline(device_, &pd);
        wgpuPipelineLayoutRelease(pl);
        return block_stm_pipe_ != nullptr;
    }

    // evm_kernel.wgsl declares 6 explicit bindings at @group(0). Build the
    // shader module, an explicit BGL matching the @binding decls byte-for-
    // byte (so we never accidentally diverge from the WGSL source), and the
    // single compute pipeline for entry point evm_execute_kernel.
    //
    // The kernel runs one thread per tx with @workgroup_size(64). The host
    // dispatches ceil(num_txs / 64) workgroups in the one-shot pattern used
    // by tx_validate / state_table — no in-kernel scheduler races to dodge
    // (each thread owns its own slice of inputs/outputs/out_data/mem_pool).
    bool build_evm_kernel_pipeline()
    {
        const std::string src(kCevmWGSL_EvmKernel);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        evm_kernel_mod_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!evm_kernel_mod_) return false;

        // 6 bindings — see evm_kernel.wgsl @group(0) decls:
        //   0 inputs    — read-only storage (num_txs * 34 u32 = num_txs * 136 B)
        //   1 blob      — read-only storage (packed bytecode, 4 bytes/u32)
        //   2 outputs   — read-write storage (num_txs * 8 u32 = num_txs * 32 B)
        //   3 out_data  — read-write storage (num_txs * 256 u32 = num_txs * 1024 B)
        //   4 mem_pool  — read-write storage (num_txs * 16384 u32 = num_txs * 64 KiB)
        //   5 params    — uniform (16 B — Params{num_txs, _pad×3})
        WGPUBindGroupLayoutEntry bgle[6]{};
        bgle[0].binding = 0; bgle[0].visibility = WGPUShaderStage_Compute;
        bgle[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        bgle[1].binding = 1; bgle[1].visibility = WGPUShaderStage_Compute;
        bgle[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        bgle[2].binding = 2; bgle[2].visibility = WGPUShaderStage_Compute;
        bgle[2].buffer.type = WGPUBufferBindingType_Storage;
        bgle[3].binding = 3; bgle[3].visibility = WGPUShaderStage_Compute;
        bgle[3].buffer.type = WGPUBufferBindingType_Storage;
        bgle[4].binding = 4; bgle[4].visibility = WGPUShaderStage_Compute;
        bgle[4].buffer.type = WGPUBufferBindingType_Storage;
        bgle[5].binding = 5; bgle[5].visibility = WGPUShaderStage_Compute;
        bgle[5].buffer.type = WGPUBufferBindingType_Uniform;

        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 6;
        bgld.entries = bgle;
        evm_kernel_bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &bgld);
        if (!evm_kernel_bgl_) return false;

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &evm_kernel_bgl_;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
        if (!pl) return false;

        WGPUComputePipelineDescriptor pd{};
        pd.compute.module = evm_kernel_mod_;
        pd.compute.entryPoint = sv("evm_execute_kernel");
        pd.layout = pl;
        evm_kernel_pipe_ = wgpuDeviceCreateComputePipeline(device_, &pd);
        wgpuPipelineLayoutRelease(pl);
        return evm_kernel_pipe_ != nullptr;
    }

private:
    WGPUInstance instance_ = nullptr;
    WGPUAdapter  adapter_  = nullptr;
    WGPUDevice   device_   = nullptr;
    WGPUQueue    queue_    = nullptr;
    WGPUShaderModule    keccak_mod_  = nullptr;
    WGPUComputePipeline keccak_pipe_ = nullptr;
    WGPUBindGroupLayout keccak_bgl_  = nullptr;
    WGPUShaderModule    tx_validate_mod_         = nullptr;
    WGPUComputePipeline tx_validate_pipe_        = nullptr;
    WGPUComputePipeline tx_validate_nonce_pipe_  = nullptr;
    WGPUBindGroupLayout tx_validate_bgl_         = nullptr;
    WGPUShaderModule    state_table_mod_   = nullptr;
    WGPUComputePipeline state_lookup_pipe_ = nullptr;
    WGPUComputePipeline state_insert_pipe_ = nullptr;
    WGPUBindGroupLayout state_lookup_bgl_  = nullptr;
    WGPUBindGroupLayout state_insert_bgl_  = nullptr;
    WGPUBindGroupLayout state_empty_bgl_   = nullptr;  // placeholder @group(0) for insert
    WGPUShaderModule    evm_kernel_mod_    = nullptr;
    WGPUComputePipeline evm_kernel_pipe_   = nullptr;
    WGPUBindGroupLayout evm_kernel_bgl_    = nullptr;
    WGPUShaderModule    block_stm_mod_     = nullptr;
    WGPUComputePipeline block_stm_pipe_    = nullptr;
    WGPUBindGroupLayout block_stm_bgl_     = nullptr;
    bool ok_ = false;
};

// ----------------------------------------------------------------------------
// Buffer helpers
// ----------------------------------------------------------------------------

WGPUBuffer make_storage_buf(WGPUDevice dev, std::uint64_t size,
                            bool need_copy_src)
{
    WGPUBufferDescriptor d{};
    d.size = size == 0 ? 4 : size;  // size=0 buffers are invalid
    WGPUBufferUsage usage = static_cast<WGPUBufferUsage>(
        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
        (need_copy_src ? WGPUBufferUsage_CopySrc : 0));
    d.usage = usage;
    d.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(dev, &d);
}

WGPUBuffer make_uniform_buf(WGPUDevice dev, std::uint64_t size)
{
    WGPUBufferDescriptor d{};
    d.size = size;
    d.usage = static_cast<WGPUBufferUsage>(
        WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    d.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(dev, &d);
}

WGPUBuffer make_staging_buf(WGPUDevice dev, std::uint64_t size)
{
    WGPUBufferDescriptor d{};
    d.size = size == 0 ? 4 : size;
    d.usage = static_cast<WGPUBufferUsage>(
        WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    d.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(dev, &d);
}

}  // namespace

// ----------------------------------------------------------------------------
// Public API
// ----------------------------------------------------------------------------

bool runtime_available()
{
    return Engine::get().ok();
}

bool keccak256_batch(const uint8_t* inputs,
                     std::size_t inputs_len,
                     const uint32_t* offsets,
                     const uint32_t* lengths,
                     std::size_t num_inputs,
                     uint8_t* outputs)
{
    if (num_inputs == 0) return true;
    if (!offsets || !lengths || !outputs) return false;
    if (inputs_len > 0 && !inputs) return false;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    // ---- Pad input bytes to u32 boundary (WGSL packs 4 bytes per u32). ----
    const std::size_t inputs_words = (inputs_len + 3) / 4;
    const std::size_t inputs_padded_bytes = inputs_words * 4;
    std::vector<uint8_t> input_pad;
    const uint8_t* input_ptr = inputs;
    if (inputs_padded_bytes != inputs_len)
    {
        input_pad.assign(inputs_padded_bytes, 0);
        if (inputs_len > 0)
            std::memcpy(input_pad.data(), inputs, inputs_len);
        input_ptr = input_pad.data();
    }
    // Always allocate at least 4 bytes — empty-input batches still need
    // a valid buffer for the binding.
    const std::size_t input_buf_bytes =
        inputs_padded_bytes == 0 ? 4 : inputs_padded_bytes;
    std::vector<uint8_t> zero_input;
    if (inputs_padded_bytes == 0)
    {
        zero_input.assign(4, 0);
        input_ptr = zero_input.data();
    }

    // Outputs: 32 bytes per hash → 8 u32 per hash.
    const std::size_t outputs_bytes = num_inputs * 32;
    const std::size_t offsets_bytes = num_inputs * sizeof(uint32_t);
    const std::size_t lengths_bytes = num_inputs * sizeof(uint32_t);

    WGPUBuffer in_buf      = make_storage_buf(dev, input_buf_bytes,    false);
    WGPUBuffer out_buf     = make_storage_buf(dev, outputs_bytes,      true);
    WGPUBuffer offsets_buf = make_storage_buf(dev, offsets_bytes,      false);
    WGPUBuffer lengths_buf = make_storage_buf(dev, lengths_bytes,      false);
    // num_inputs uniform must be 16-byte aligned per WebGPU spec.
    WGPUBuffer count_buf   = make_uniform_buf(dev, 16);
    WGPUBuffer read_buf    = make_staging_buf(dev, outputs_bytes);
    if (!in_buf || !out_buf || !offsets_buf || !lengths_buf ||
        !count_buf || !read_buf)
    {
        if (in_buf)      wgpuBufferRelease(in_buf);
        if (out_buf)     wgpuBufferRelease(out_buf);
        if (offsets_buf) wgpuBufferRelease(offsets_buf);
        if (lengths_buf) wgpuBufferRelease(lengths_buf);
        if (count_buf)   wgpuBufferRelease(count_buf);
        if (read_buf)    wgpuBufferRelease(read_buf);
        return false;
    }

    // ---- Upload host data --------------------------------------------------
    wgpuQueueWriteBuffer(queue, in_buf,      0, input_ptr,         input_buf_bytes);
    wgpuQueueWriteBuffer(queue, offsets_buf, 0, offsets,           offsets_bytes);
    wgpuQueueWriteBuffer(queue, lengths_buf, 0, lengths,           lengths_bytes);
    uint32_t count_vec[4] = { static_cast<uint32_t>(num_inputs), 0u, 0u, 0u };
    wgpuQueueWriteBuffer(queue, count_buf, 0, count_vec, sizeof(count_vec));

    // ---- Bind group --------------------------------------------------------
    WGPUBindGroupEntry entries[5]{};
    entries[0].binding = 0; entries[0].buffer = in_buf;      entries[0].size = input_buf_bytes;
    entries[1].binding = 1; entries[1].buffer = out_buf;     entries[1].size = outputs_bytes;
    entries[2].binding = 2; entries[2].buffer = offsets_buf; entries[2].size = offsets_bytes;
    entries[3].binding = 3; entries[3].buffer = lengths_buf; entries[3].size = lengths_bytes;
    entries[4].binding = 4; entries[4].buffer = count_buf;   entries[4].size = 16;

    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.keccak_bgl();
    bgd.entryCount = 5;
    bgd.entries = entries;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(in_buf); wgpuBufferRelease(out_buf);
        wgpuBufferRelease(offsets_buf); wgpuBufferRelease(lengths_buf);
        wgpuBufferRelease(count_buf); wgpuBufferRelease(read_buf);
        return false;
    }

    // ---- Encode + dispatch -------------------------------------------------
    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.keccak_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        // WGSL declares @workgroup_size(64). Dispatch ceil(num_inputs / 64).
        const uint32_t groups = static_cast<uint32_t>((num_inputs + 63) / 64);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    wgpuCommandEncoderCopyBufferToBuffer(enc, out_buf, 0, read_buf, 0,
                                         outputs_bytes);

    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    drain(eng.instance(), dev);

    // ---- Read back ---------------------------------------------------------
    bool ok = wait_map(eng.instance(), dev, read_buf, WGPUMapMode_Read,
                       0, outputs_bytes);
    if (ok)
    {
        const void* mapped = wgpuBufferGetConstMappedRange(read_buf, 0,
                                                           outputs_bytes);
        if (mapped)
            std::memcpy(outputs, mapped, outputs_bytes);
        else
            ok = false;
        wgpuBufferUnmap(read_buf);
    }

    wgpuBufferRelease(in_buf);
    wgpuBufferRelease(out_buf);
    wgpuBufferRelease(offsets_buf);
    wgpuBufferRelease(lengths_buf);
    wgpuBufferRelease(count_buf);
    wgpuBufferRelease(read_buf);
    return ok;
}

bool keccak256_single(const uint8_t* data, std::size_t len, uint8_t* digest32)
{
    if (!digest32) return false;
    if (len > 0 && !data) return false;

    const uint32_t off = 0;
    const uint32_t length = static_cast<uint32_t>(len);
    return keccak256_batch(data, len, &off, &length, 1, digest32);
}

// ============================================================================
// tx_validate_batch — dispatches tx_validate.wgsl over a batch of txs.
// ============================================================================
//
// Buffer layout is byte-identical to metal/cuda host shims:
//   tx_records[80*num_txs]   — see TxValidateInput in
//                              lib/evm/gpu/metal/tx_validate_host.hpp.
//   acct_records[40*table]   — see AccountLookup.
//   valid_flags[num_txs]     — output (0/1 per tx).
//   error_codes[num_txs]     — output bitfield (ERR_* constants in WGSL).
//
// Dispatches in order:
//   1. validate_transactions      — per-tx field + balance + gas + nonce check
//   2. validate_nonce_ordering    — per-tx scan to reject out-of-order same-sender
//
// Both share the same bind group; the second pipeline re-reads valid_flags
// written by the first. Empty batch is a successful no-op.
bool tx_validate_batch(
    const void* tx_records, std::size_t num_txs,
    const void* acct_records, std::size_t table_size,
    uint32_t* valid_flags,
    uint32_t* error_codes)
{
    if (num_txs == 0) return true;
    if (!tx_records || !valid_flags || !error_codes) return false;
    if (table_size > 0 && !acct_records) return false;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    constexpr std::size_t kTxRecBytes   = 80;  // sizeof(TxValidateInput)
    constexpr std::size_t kAcctRecBytes = 40;  // sizeof(AccountLookup)

    const std::size_t txs_bytes    = num_txs * kTxRecBytes;
    const std::size_t state_bytes  = table_size == 0 ? 4 : table_size * kAcctRecBytes;
    const std::size_t flags_bytes  = num_txs * sizeof(uint32_t);
    const std::size_t errors_bytes = num_txs * sizeof(uint32_t);

    // Empty state must still allocate a valid 4-byte buffer for the binding.
    std::vector<uint8_t> zero_state;
    const void* state_ptr = acct_records;
    if (table_size == 0) {
        zero_state.assign(4, 0);
        state_ptr = zero_state.data();
    }

    WGPUBuffer txs_buf    = make_storage_buf(dev, txs_bytes,    false);
    WGPUBuffer state_buf  = make_storage_buf(dev, state_bytes,  false);
    WGPUBuffer flags_buf  = make_storage_buf(dev, flags_bytes,  true);
    WGPUBuffer errors_buf = make_storage_buf(dev, errors_bytes, true);
    WGPUBuffer count_buf  = make_uniform_buf(dev, 16);  // num_txs uniform; 16-byte aligned
    WGPUBuffer read_flags = make_staging_buf(dev, flags_bytes);
    WGPUBuffer read_errs  = make_staging_buf(dev, errors_bytes);
    if (!txs_buf || !state_buf || !flags_buf || !errors_buf ||
        !count_buf || !read_flags || !read_errs)
    {
        if (txs_buf)    wgpuBufferRelease(txs_buf);
        if (state_buf)  wgpuBufferRelease(state_buf);
        if (flags_buf)  wgpuBufferRelease(flags_buf);
        if (errors_buf) wgpuBufferRelease(errors_buf);
        if (count_buf)  wgpuBufferRelease(count_buf);
        if (read_flags) wgpuBufferRelease(read_flags);
        if (read_errs)  wgpuBufferRelease(read_errs);
        return false;
    }

    // Initialise valid_flags + error_codes to zero. validate_transactions
    // overwrites them; the zero-init guards against partial writes if the
    // kernel skips early (e.g. tid >= num_txs).
    std::vector<uint32_t> zero_u32(num_txs, 0);
    wgpuQueueWriteBuffer(queue, txs_buf,    0, tx_records, txs_bytes);
    wgpuQueueWriteBuffer(queue, state_buf,  0, state_ptr,  state_bytes);
    wgpuQueueWriteBuffer(queue, flags_buf,  0, zero_u32.data(), flags_bytes);
    wgpuQueueWriteBuffer(queue, errors_buf, 0, zero_u32.data(), errors_bytes);
    uint32_t count_vec[4] = { static_cast<uint32_t>(num_txs), 0u, 0u, 0u };
    wgpuQueueWriteBuffer(queue, count_buf,  0, count_vec, sizeof(count_vec));

    WGPUBindGroupEntry entries[5]{};
    entries[0].binding = 0; entries[0].buffer = txs_buf;    entries[0].size = txs_bytes;
    entries[1].binding = 1; entries[1].buffer = state_buf;  entries[1].size = state_bytes;
    entries[2].binding = 2; entries[2].buffer = flags_buf;  entries[2].size = flags_bytes;
    entries[3].binding = 3; entries[3].buffer = errors_buf; entries[3].size = errors_bytes;
    entries[4].binding = 4; entries[4].buffer = count_buf;  entries[4].size = 16;

    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.tx_validate_bgl();
    bgd.entryCount = 5;
    bgd.entries = entries;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(txs_buf); wgpuBufferRelease(state_buf);
        wgpuBufferRelease(flags_buf); wgpuBufferRelease(errors_buf);
        wgpuBufferRelease(count_buf);
        wgpuBufferRelease(read_flags); wgpuBufferRelease(read_errs);
        return false;
    }

    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);

    const uint32_t groups = static_cast<uint32_t>((num_txs + 63) / 64);

    // Pass 1: validate_transactions — full field check + balance + gas + nonce.
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.tx_validate_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    // Pass 2: validate_nonce_ordering — re-reads valid_flags from pass 1
    // to reject same-sender out-of-order txs. Shares the bind group via
    // the explicit shared pipeline layout built in build_tx_validate_pipelines.
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.tx_validate_nonce_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }

    wgpuCommandEncoderCopyBufferToBuffer(enc, flags_buf,  0, read_flags, 0, flags_bytes);
    wgpuCommandEncoderCopyBufferToBuffer(enc, errors_buf, 0, read_errs,  0, errors_bytes);

    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    drain(eng.instance(), dev);

    bool ok = wait_map(eng.instance(), dev, read_flags, WGPUMapMode_Read, 0, flags_bytes);
    if (ok)
    {
        const void* m = wgpuBufferGetConstMappedRange(read_flags, 0, flags_bytes);
        if (m) std::memcpy(valid_flags, m, flags_bytes);
        else   ok = false;
        wgpuBufferUnmap(read_flags);
    }
    if (ok)
    {
        ok = wait_map(eng.instance(), dev, read_errs, WGPUMapMode_Read, 0, errors_bytes);
        if (ok)
        {
            const void* m = wgpuBufferGetConstMappedRange(read_errs, 0, errors_bytes);
            if (m) std::memcpy(error_codes, m, errors_bytes);
            else   ok = false;
            wgpuBufferUnmap(read_errs);
        }
    }

    wgpuBufferRelease(txs_buf);
    wgpuBufferRelease(state_buf);
    wgpuBufferRelease(flags_buf);
    wgpuBufferRelease(errors_buf);
    wgpuBufferRelease(count_buf);
    wgpuBufferRelease(read_flags);
    wgpuBufferRelease(read_errs);
    return ok;
}

// ============================================================================
// state_table_insert — dispatches account_insert_batch from state_table.wgsl.
// ============================================================================
//
// Table buffer layout per entry (132 B = 33 u32):
//   [0..4]   addr key   (5 u32)
//   [5]      key_valid  (1 u32 — 0 = empty, 1 = occupied)
//   [6]      pad
//   [7..32]  AccountData (26 u32 = nonce + balance + code_hash + storage_root)
//
// capacity must be a power of two. The table buffer is read/written
// atomically by the kernel; caller passes a pre-allocated table (zeroed
// for fresh insert, or the prior block's table for incremental update).
// On success the table buffer is read back into `table`.
bool state_table_insert(
    void* table, std::size_t capacity,
    const uint8_t* keys, std::size_t num_inserts,
    const uint8_t* data)
{
    if (!table || capacity == 0) return false;
    if ((capacity & (capacity - 1)) != 0) return false;  // power-of-two
    if (num_inserts > 0 && (!keys || !data)) return false;
    if (num_inserts == 0) return true;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    constexpr std::size_t kEntryBytes = 132;   // 33 u32
    constexpr std::size_t kKeyBytes   = 20;    // 5 u32 (per-key in packed buffer)
    constexpr std::size_t kKeyU32     = 5;
    constexpr std::size_t kDataU32    = 26;
    constexpr std::size_t kDataBytes  = kDataU32 * 4;  // 104

    // Pack keys into 5*u32 records (caller supplies raw 20-byte addresses).
    std::vector<uint32_t> packed_keys(num_inserts * kKeyU32);
    for (std::size_t i = 0; i < num_inserts; ++i)
    {
        uint32_t* dst = packed_keys.data() + i * kKeyU32;
        const uint8_t* src = keys + i * kKeyBytes;
        std::memcpy(dst, src, kKeyBytes);
    }

    const std::size_t keys_bytes  = packed_keys.size() * sizeof(uint32_t);
    const std::size_t data_bytes  = num_inserts * kDataBytes;
    const std::size_t table_bytes = capacity * kEntryBytes;

    WGPUBuffer keys_buf   = make_storage_buf(dev, keys_bytes,  false);
    WGPUBuffer data_buf   = make_storage_buf(dev, data_bytes,  false);
    WGPUBuffer table_buf  = make_storage_buf(dev, table_bytes, true);
    WGPUBuffer params_buf = make_uniform_buf(dev, 16);  // BatchParams + pad
    WGPUBuffer read_buf   = make_staging_buf(dev, table_bytes);
    if (!keys_buf || !data_buf || !table_buf || !params_buf || !read_buf)
    {
        if (keys_buf)   wgpuBufferRelease(keys_buf);
        if (data_buf)   wgpuBufferRelease(data_buf);
        if (table_buf)  wgpuBufferRelease(table_buf);
        if (params_buf) wgpuBufferRelease(params_buf);
        if (read_buf)   wgpuBufferRelease(read_buf);
        return false;
    }

    wgpuQueueWriteBuffer(queue, keys_buf,  0, packed_keys.data(), keys_bytes);
    wgpuQueueWriteBuffer(queue, data_buf,  0, data, data_bytes);
    wgpuQueueWriteBuffer(queue, table_buf, 0, table, table_bytes);
    uint32_t params[4] = {
        static_cast<uint32_t>(num_inserts),
        static_cast<uint32_t>(capacity),
        0u, 0u };
    wgpuQueueWriteBuffer(queue, params_buf, 0, params, sizeof(params));

    WGPUBindGroupEntry ins[4]{};
    ins[0].binding = 0; ins[0].buffer = keys_buf;   ins[0].size = keys_bytes;
    ins[1].binding = 1; ins[1].buffer = data_buf;   ins[1].size = data_bytes;
    ins[2].binding = 2; ins[2].buffer = table_buf;  ins[2].size = table_bytes;
    ins[3].binding = 3; ins[3].buffer = params_buf; ins[3].size = 16;
    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.state_insert_bgl();
    bgd.entryCount = 4;
    bgd.entries = ins;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(keys_buf); wgpuBufferRelease(data_buf);
        wgpuBufferRelease(table_buf); wgpuBufferRelease(params_buf);
        wgpuBufferRelease(read_buf);
        return false;
    }

    // Insert pipeline layout has @group(0) = empty BGL + @group(1) = ins BGL.
    // Build a zero-entry bind group for slot 0 so the dispatch is valid.
    WGPUBindGroupDescriptor empty_bgd{};
    empty_bgd.layout = eng.state_empty_bgl();
    empty_bgd.entryCount = 0;
    empty_bgd.entries = nullptr;
    WGPUBindGroup empty_bg = wgpuDeviceCreateBindGroup(dev, &empty_bgd);
    if (!empty_bg)
    {
        wgpuBindGroupRelease(bg);
        wgpuBufferRelease(keys_buf); wgpuBufferRelease(data_buf);
        wgpuBufferRelease(table_buf); wgpuBufferRelease(params_buf);
        wgpuBufferRelease(read_buf);
        return false;
    }

    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.state_table_insert_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, empty_bg, 0, nullptr);
        wgpuComputePassEncoderSetBindGroup(pass, 1, bg, 0, nullptr);
        const uint32_t groups = static_cast<uint32_t>((num_inserts + 63) / 64);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    wgpuCommandEncoderCopyBufferToBuffer(enc, table_buf, 0, read_buf, 0, table_bytes);

    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);
    wgpuBindGroupRelease(empty_bg);

    drain(eng.instance(), dev);

    bool ok = wait_map(eng.instance(), dev, read_buf, WGPUMapMode_Read, 0, table_bytes);
    if (ok)
    {
        const void* m = wgpuBufferGetConstMappedRange(read_buf, 0, table_bytes);
        if (m) std::memcpy(table, m, table_bytes);
        else   ok = false;
        wgpuBufferUnmap(read_buf);
    }

    wgpuBufferRelease(keys_buf);
    wgpuBufferRelease(data_buf);
    wgpuBufferRelease(table_buf);
    wgpuBufferRelease(params_buf);
    wgpuBufferRelease(read_buf);
    return ok;
}

// ============================================================================
// state_table_lookup — dispatches account_lookup_batch from state_table.wgsl.
// ============================================================================
//
// Resolves a batch of 20-byte addresses against the in-VRAM hash table,
// writing the 104-byte AccountData for found entries and a found-flag
// per address. Hash table layout matches state_table_insert.
bool state_table_lookup(
    const void* table, std::size_t capacity,
    const uint8_t* keys, std::size_t num_lookups,
    uint8_t* data_out,
    uint32_t* found_out)
{
    if (!table || capacity == 0) return false;
    if ((capacity & (capacity - 1)) != 0) return false;
    if (num_lookups == 0) return true;
    if (!keys || !data_out || !found_out) return false;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    constexpr std::size_t kEntryBytes = 132;
    constexpr std::size_t kKeyBytes   = 20;
    constexpr std::size_t kKeyU32     = 5;
    constexpr std::size_t kDataBytes  = 26 * 4;

    std::vector<uint32_t> packed_keys(num_lookups * kKeyU32);
    for (std::size_t i = 0; i < num_lookups; ++i)
        std::memcpy(packed_keys.data() + i * kKeyU32,
                    keys + i * kKeyBytes, kKeyBytes);

    const std::size_t keys_bytes    = packed_keys.size() * sizeof(uint32_t);
    const std::size_t table_bytes   = capacity * kEntryBytes;
    const std::size_t results_bytes = num_lookups * kDataBytes;
    const std::size_t found_bytes   = num_lookups * sizeof(uint32_t);

    WGPUBuffer keys_buf    = make_storage_buf(dev, keys_bytes,    false);
    WGPUBuffer table_buf   = make_storage_buf(dev, table_bytes,   false);
    WGPUBuffer results_buf = make_storage_buf(dev, results_bytes, true);
    WGPUBuffer found_buf   = make_storage_buf(dev, found_bytes,   true);
    WGPUBuffer params_buf  = make_uniform_buf(dev, 16);
    WGPUBuffer read_res    = make_staging_buf(dev, results_bytes);
    WGPUBuffer read_found  = make_staging_buf(dev, found_bytes);
    if (!keys_buf || !table_buf || !results_buf || !found_buf || !params_buf ||
        !read_res || !read_found)
    {
        if (keys_buf)    wgpuBufferRelease(keys_buf);
        if (table_buf)   wgpuBufferRelease(table_buf);
        if (results_buf) wgpuBufferRelease(results_buf);
        if (found_buf)   wgpuBufferRelease(found_buf);
        if (params_buf)  wgpuBufferRelease(params_buf);
        if (read_res)    wgpuBufferRelease(read_res);
        if (read_found)  wgpuBufferRelease(read_found);
        return false;
    }

    std::vector<uint32_t> zero(num_lookups * 26 + num_lookups, 0);
    wgpuQueueWriteBuffer(queue, keys_buf,    0, packed_keys.data(), keys_bytes);
    wgpuQueueWriteBuffer(queue, table_buf,   0, table, table_bytes);
    wgpuQueueWriteBuffer(queue, results_buf, 0, zero.data(), results_bytes);
    wgpuQueueWriteBuffer(queue, found_buf,   0, zero.data(), found_bytes);
    uint32_t params[4] = {
        static_cast<uint32_t>(num_lookups),
        static_cast<uint32_t>(capacity),
        0u, 0u };
    wgpuQueueWriteBuffer(queue, params_buf, 0, params, sizeof(params));

    WGPUBindGroupEntry look[5]{};
    look[0].binding = 0; look[0].buffer = keys_buf;    look[0].size = keys_bytes;
    look[1].binding = 1; look[1].buffer = table_buf;   look[1].size = table_bytes;
    look[2].binding = 2; look[2].buffer = results_buf; look[2].size = results_bytes;
    look[3].binding = 3; look[3].buffer = found_buf;   look[3].size = found_bytes;
    look[4].binding = 4; look[4].buffer = params_buf;  look[4].size = 16;
    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.state_lookup_bgl();
    bgd.entryCount = 5;
    bgd.entries = look;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(keys_buf); wgpuBufferRelease(table_buf);
        wgpuBufferRelease(results_buf); wgpuBufferRelease(found_buf);
        wgpuBufferRelease(params_buf);
        wgpuBufferRelease(read_res); wgpuBufferRelease(read_found);
        return false;
    }

    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.state_table_lookup_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        const uint32_t groups = static_cast<uint32_t>((num_lookups + 63) / 64);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    wgpuCommandEncoderCopyBufferToBuffer(enc, results_buf, 0, read_res,   0, results_bytes);
    wgpuCommandEncoderCopyBufferToBuffer(enc, found_buf,   0, read_found, 0, found_bytes);

    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    drain(eng.instance(), dev);

    bool ok = wait_map(eng.instance(), dev, read_res, WGPUMapMode_Read, 0, results_bytes);
    if (ok)
    {
        const void* m = wgpuBufferGetConstMappedRange(read_res, 0, results_bytes);
        if (m) std::memcpy(data_out, m, results_bytes);
        else   ok = false;
        wgpuBufferUnmap(read_res);
    }
    if (ok)
    {
        ok = wait_map(eng.instance(), dev, read_found, WGPUMapMode_Read, 0, found_bytes);
        if (ok)
        {
            const void* m = wgpuBufferGetConstMappedRange(read_found, 0, found_bytes);
            if (m) std::memcpy(found_out, m, found_bytes);
            else   ok = false;
            wgpuBufferUnmap(read_found);
        }
    }

    wgpuBufferRelease(keys_buf);
    wgpuBufferRelease(table_buf);
    wgpuBufferRelease(results_buf);
    wgpuBufferRelease(found_buf);
    wgpuBufferRelease(params_buf);
    wgpuBufferRelease(read_res);
    wgpuBufferRelease(read_found);
    return ok;
}

// ============================================================================
// block_stm_execute — 2-phase dispatch.
//
// Phase 1: dispatch with sched_state = (0,0,0,0). Workers atomicAdd(exec_idx)
//          claim execute tasks for all txs. Validation attempts race and
//          lose tasks but every tx ends with tx_states[i].executed = 1.
// Reset:   wgpuQueueWriteBuffer sched_state to (num_txs+1, 0, 0, 0). This
//          drains the exec_idx (no more execute tasks) and resets val_idx
//          and done_count to 0 for a fresh validation pass.
// Phase 2: dispatch with same buffers. Workers fall through to validation
//          (exec_idx >= num_txs). For each val_idx the kernel sees
//          executed==1 (no CAS rollback path), validates cleanly,
//          increments done_count. done_count reaches num_txs, all_valid
//          check passes, kernel breaks.
// ============================================================================
bool block_stm_execute(
    const void* tx_records, std::size_t num_txs,
    uint32_t max_iterations,
    uint8_t* tx_states_out,
    uint8_t* results_out)
{
    if (num_txs == 0) return true;
    if (!tx_records || !tx_states_out || !results_out) return false;
    if (max_iterations == 0) return false;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    // WGSL constants — match block_stm.wgsl line-for-line.
    constexpr uint32_t TX_STRIDE_U32     = 20;
    constexpr uint32_t MV_ENTRY_STRIDE   = 24;
    constexpr uint32_t MV_TABLE_SIZE     = 65536;
    constexpr uint32_t TX_STATE_STRIDE   = 8;
    constexpr uint32_t READ_SET_STRIDE   = 16;
    constexpr uint32_t WRITE_SET_STRIDE  = 24;
    constexpr uint32_t RESULT_STRIDE     = 4;
    constexpr uint32_t MAX_READS_PER_TX  = 64;
    constexpr uint32_t MAX_WRITES_PER_TX = 64;
    constexpr uint32_t MV_EMPTY          = 0xFFFFFFFFu;

    const std::size_t txs_bytes        = num_txs * TX_STRIDE_U32 * 4;
    const std::size_t mv_body_bytes    = static_cast<std::size_t>(MV_TABLE_SIZE) * MV_ENTRY_STRIDE * 4;
    const std::size_t mv_atomic_bytes  = static_cast<std::size_t>(MV_TABLE_SIZE) * 2 * 4;
    const std::size_t sched_bytes      = 4 * 4;
    const std::size_t tx_states_bytes  = num_txs * TX_STATE_STRIDE * 4;
    const std::size_t read_sets_bytes  = num_txs * MAX_READS_PER_TX  * READ_SET_STRIDE  * 4;
    const std::size_t write_sets_bytes = num_txs * MAX_WRITES_PER_TX * WRITE_SET_STRIDE * 4;
    const std::size_t results_bytes    = num_txs * RESULT_STRIDE * 4;

    WGPUBuffer txs_buf        = make_storage_buf(dev, txs_bytes,        false);
    WGPUBuffer mv_body_buf    = make_storage_buf(dev, mv_body_bytes,    false);
    WGPUBuffer mv_atomic_buf  = make_storage_buf(dev, mv_atomic_bytes,  false);
    WGPUBuffer sched_buf      = make_storage_buf(dev, sched_bytes,      false);
    WGPUBuffer tx_states_buf  = make_storage_buf(dev, tx_states_bytes,  true);
    WGPUBuffer read_sets_buf  = make_storage_buf(dev, read_sets_bytes,  false);
    WGPUBuffer write_sets_buf = make_storage_buf(dev, write_sets_bytes, false);
    WGPUBuffer results_buf    = make_storage_buf(dev, results_bytes,    true);
    WGPUBuffer params_buf     = make_uniform_buf(dev, 16);
    WGPUBuffer read_states    = make_staging_buf(dev, tx_states_bytes);
    WGPUBuffer read_results   = make_staging_buf(dev, results_bytes);
    if (!txs_buf || !mv_body_buf || !mv_atomic_buf || !sched_buf ||
        !tx_states_buf || !read_sets_buf || !write_sets_buf ||
        !results_buf || !params_buf || !read_states || !read_results)
    {
        if (txs_buf)        wgpuBufferRelease(txs_buf);
        if (mv_body_buf)    wgpuBufferRelease(mv_body_buf);
        if (mv_atomic_buf)  wgpuBufferRelease(mv_atomic_buf);
        if (sched_buf)      wgpuBufferRelease(sched_buf);
        if (tx_states_buf)  wgpuBufferRelease(tx_states_buf);
        if (read_sets_buf)  wgpuBufferRelease(read_sets_buf);
        if (write_sets_buf) wgpuBufferRelease(write_sets_buf);
        if (results_buf)    wgpuBufferRelease(results_buf);
        if (params_buf)     wgpuBufferRelease(params_buf);
        if (read_states)    wgpuBufferRelease(read_states);
        if (read_results)   wgpuBufferRelease(read_results);
        return false;
    }

    // Upload tx records.
    wgpuQueueWriteBuffer(queue, txs_buf, 0, tx_records, txs_bytes);

    // mv_atomic table → MV_EMPTY (0xFFFFFFFF). Kernel uses this as the
    // empty-slot sentinel; a zero-init would be misread as "tx 0 wrote".
    {
        std::vector<uint32_t> mv_init(mv_atomic_bytes / 4, MV_EMPTY);
        wgpuQueueWriteBuffer(queue, mv_atomic_buf, 0, mv_init.data(), mv_atomic_bytes);
    }
    // Zero the body, tx_states, read/write sets, results, sched_state.
    {
        std::vector<uint8_t> zero(std::max<std::size_t>(read_sets_bytes,
            std::max<std::size_t>(write_sets_bytes, mv_body_bytes)), 0);
        wgpuQueueWriteBuffer(queue, mv_body_buf,    0, zero.data(), mv_body_bytes);
        wgpuQueueWriteBuffer(queue, tx_states_buf,  0, zero.data(), tx_states_bytes);
        wgpuQueueWriteBuffer(queue, read_sets_buf,  0, zero.data(), read_sets_bytes);
        wgpuQueueWriteBuffer(queue, write_sets_buf, 0, zero.data(), write_sets_bytes);
        wgpuQueueWriteBuffer(queue, results_buf,    0, zero.data(), results_bytes);
    }
    // sched_state init for PHASE 1: (exec_idx=0, val_idx=0, done=0, abort=0).
    {
        uint32_t sched_init[4] = { 0, 0, 0, 0 };
        wgpuQueueWriteBuffer(queue, sched_buf, 0, sched_init, sizeof(sched_init));
    }
    // params: (num_txs, max_iterations, pad, pad).
    {
        uint32_t params[4] = {
            static_cast<uint32_t>(num_txs),
            max_iterations,
            0u, 0u };
        wgpuQueueWriteBuffer(queue, params_buf, 0, params, sizeof(params));
    }

    WGPUBindGroupEntry bge[9]{};
    bge[0].binding = 0; bge[0].buffer = txs_buf;        bge[0].size = txs_bytes;
    bge[1].binding = 1; bge[1].buffer = mv_body_buf;    bge[1].size = mv_body_bytes;
    bge[2].binding = 2; bge[2].buffer = mv_atomic_buf;  bge[2].size = mv_atomic_bytes;
    bge[3].binding = 3; bge[3].buffer = sched_buf;      bge[3].size = sched_bytes;
    bge[4].binding = 4; bge[4].buffer = tx_states_buf;  bge[4].size = tx_states_bytes;
    bge[5].binding = 5; bge[5].buffer = read_sets_buf;  bge[5].size = read_sets_bytes;
    bge[6].binding = 6; bge[6].buffer = write_sets_buf; bge[6].size = write_sets_bytes;
    bge[7].binding = 7; bge[7].buffer = results_buf;    bge[7].size = results_bytes;
    bge[8].binding = 8; bge[8].buffer = params_buf;     bge[8].size = 16;
    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.block_stm_bgl();
    bgd.entryCount = 9;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(txs_buf); wgpuBufferRelease(mv_body_buf);
        wgpuBufferRelease(mv_atomic_buf); wgpuBufferRelease(sched_buf);
        wgpuBufferRelease(tx_states_buf); wgpuBufferRelease(read_sets_buf);
        wgpuBufferRelease(write_sets_buf); wgpuBufferRelease(results_buf);
        wgpuBufferRelease(params_buf);
        wgpuBufferRelease(read_states); wgpuBufferRelease(read_results);
        return false;
    }

    auto dispatch_kernel = [&]() {
        WGPUCommandEncoderDescriptor ed{};
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.block_stm_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
        WGPUCommandBufferDescriptor cbd{};
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
    };

    // ── PHASE 1 ── execute all txs.
    dispatch_kernel();
    drain(eng.instance(), dev);

    // ── RESET sched_state for PHASE 2 ──
    // exec_idx = num_txs + 1 (no more execute tasks),
    // val_idx = 0 (fresh validation pass),
    // done_count = 0 (re-validate every tx — idempotent),
    // abort = 0.
    {
        uint32_t reset[4] = {
            static_cast<uint32_t>(num_txs) + 1u, 0u, 0u, 0u };
        wgpuQueueWriteBuffer(queue, sched_buf, 0, reset, sizeof(reset));
    }

    // ── PHASE 2 ── validate all txs (no exec, no CAS rollback).
    dispatch_kernel();

    // Copy outputs to staging for readback.
    {
        WGPUCommandEncoderDescriptor ed{};
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
        wgpuCommandEncoderCopyBufferToBuffer(enc, tx_states_buf, 0, read_states,  0, tx_states_bytes);
        wgpuCommandEncoderCopyBufferToBuffer(enc, results_buf,   0, read_results, 0, results_bytes);
        WGPUCommandBufferDescriptor cbd{};
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
    }
    wgpuBindGroupRelease(bg);

    drain(eng.instance(), dev);

    bool ok = wait_map(eng.instance(), dev, read_states, WGPUMapMode_Read, 0, tx_states_bytes);
    if (ok)
    {
        const void* m = wgpuBufferGetConstMappedRange(read_states, 0, tx_states_bytes);
        if (m) std::memcpy(tx_states_out, m, tx_states_bytes);
        else   ok = false;
        wgpuBufferUnmap(read_states);
    }
    if (ok)
    {
        ok = wait_map(eng.instance(), dev, read_results, WGPUMapMode_Read, 0, results_bytes);
        if (ok)
        {
            const void* m = wgpuBufferGetConstMappedRange(read_results, 0, results_bytes);
            if (m) std::memcpy(results_out, m, results_bytes);
            else   ok = false;
            wgpuBufferUnmap(read_results);
        }
    }

    wgpuBufferRelease(txs_buf);
    wgpuBufferRelease(mv_body_buf);
    wgpuBufferRelease(mv_atomic_buf);
    wgpuBufferRelease(sched_buf);
    wgpuBufferRelease(tx_states_buf);
    wgpuBufferRelease(read_sets_buf);
    wgpuBufferRelease(write_sets_buf);
    wgpuBufferRelease(results_buf);
    wgpuBufferRelease(params_buf);
    wgpuBufferRelease(read_states);
    wgpuBufferRelease(read_results);
    return ok;
}

// ============================================================================
// evm_kernel_execute — dispatches evm_execute_kernel from evm_kernel.wgsl.
//
// One thread per tx (@workgroup_size(64) → ceil(num_txs/64) workgroups).
// Inputs: TxInput records (136 B each) + flat bytecode blob.
// Outputs: per-tx record_size buffer slice; first 32 B is the WGSL
// TxOutput (status/gas_used/output_size); next bytes are RETURN/REVERT data.
// ============================================================================
bool evm_kernel_execute(
    const void* host_txs, std::size_t num_txs,
    const uint8_t* bytecode, std::size_t bytecode_len,
    uint8_t* results_out,
    std::size_t result_record_size)
{
    if (num_txs == 0) return true;
    if (!host_txs || !results_out) return false;
    if (result_record_size < 32) return false;
    if (bytecode_len > 0 && !bytecode) return false;

    auto& eng = Engine::get();
    if (!eng.ok()) return false;

    WGPUDevice dev   = eng.device();
    WGPUQueue  queue = eng.queue();

    constexpr std::size_t kTxInputBytes  = 136;          // sizeof(kernel::TxInput)
    constexpr std::size_t kTxOutputBytes = 32;           // WGSL TxOutput
    constexpr std::size_t kOutDataPerTx  = 1024;         // MAX_OUTPUT_PER_TX
    constexpr std::size_t kMemPoolPerTx  = 16384 * 4;    // 64 KiB

    const std::size_t inputs_bytes  = num_txs * kTxInputBytes;
    // Bytecode blob padded to u32 boundary.
    const std::size_t blob_words    = (bytecode_len + 3) / 4;
    const std::size_t blob_bytes    = (blob_words == 0 ? 1 : blob_words) * 4;
    const std::size_t outputs_bytes = num_txs * kTxOutputBytes;
    const std::size_t outdata_bytes = num_txs * kOutDataPerTx;
    const std::size_t mempool_bytes = num_txs * kMemPoolPerTx;

    std::vector<uint8_t> blob_pad;
    const uint8_t* blob_ptr = bytecode;
    if (bytecode_len < blob_bytes)
    {
        blob_pad.assign(blob_bytes, 0);
        if (bytecode_len > 0) std::memcpy(blob_pad.data(), bytecode, bytecode_len);
        blob_ptr = blob_pad.data();
    }

    WGPUBuffer inputs_buf  = make_storage_buf(dev, inputs_bytes,  false);
    WGPUBuffer blob_buf    = make_storage_buf(dev, blob_bytes,    false);
    WGPUBuffer outputs_buf = make_storage_buf(dev, outputs_bytes, true);
    WGPUBuffer outdata_buf = make_storage_buf(dev, outdata_bytes, true);
    WGPUBuffer mempool_buf = make_storage_buf(dev, mempool_bytes, false);
    WGPUBuffer params_buf  = make_uniform_buf(dev, 16);
    WGPUBuffer read_out    = make_staging_buf(dev, outputs_bytes);
    WGPUBuffer read_data   = make_staging_buf(dev, outdata_bytes);
    if (!inputs_buf || !blob_buf || !outputs_buf || !outdata_buf ||
        !mempool_buf || !params_buf || !read_out || !read_data)
    {
        if (inputs_buf)  wgpuBufferRelease(inputs_buf);
        if (blob_buf)    wgpuBufferRelease(blob_buf);
        if (outputs_buf) wgpuBufferRelease(outputs_buf);
        if (outdata_buf) wgpuBufferRelease(outdata_buf);
        if (mempool_buf) wgpuBufferRelease(mempool_buf);
        if (params_buf)  wgpuBufferRelease(params_buf);
        if (read_out)    wgpuBufferRelease(read_out);
        if (read_data)   wgpuBufferRelease(read_data);
        return false;
    }

    wgpuQueueWriteBuffer(queue, inputs_buf, 0, host_txs, inputs_bytes);
    wgpuQueueWriteBuffer(queue, blob_buf,   0, blob_ptr, blob_bytes);
    // Zero outputs + outdata + mempool.
    {
        std::vector<uint8_t> zero(std::max<std::size_t>(outdata_bytes,
            std::max<std::size_t>(mempool_bytes, outputs_bytes)), 0);
        wgpuQueueWriteBuffer(queue, outputs_buf, 0, zero.data(), outputs_bytes);
        wgpuQueueWriteBuffer(queue, outdata_buf, 0, zero.data(), outdata_bytes);
        wgpuQueueWriteBuffer(queue, mempool_buf, 0, zero.data(), mempool_bytes);
    }
    {
        uint32_t params[4] = { static_cast<uint32_t>(num_txs), 0u, 0u, 0u };
        wgpuQueueWriteBuffer(queue, params_buf, 0, params, sizeof(params));
    }

    WGPUBindGroupEntry bge[6]{};
    bge[0].binding = 0; bge[0].buffer = inputs_buf;  bge[0].size = inputs_bytes;
    bge[1].binding = 1; bge[1].buffer = blob_buf;    bge[1].size = blob_bytes;
    bge[2].binding = 2; bge[2].buffer = outputs_buf; bge[2].size = outputs_bytes;
    bge[3].binding = 3; bge[3].buffer = outdata_buf; bge[3].size = outdata_bytes;
    bge[4].binding = 4; bge[4].buffer = mempool_buf; bge[4].size = mempool_bytes;
    bge[5].binding = 5; bge[5].buffer = params_buf;  bge[5].size = 16;
    WGPUBindGroupDescriptor bgd{};
    bgd.layout = eng.evm_kernel_bgl();
    bgd.entryCount = 6;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(dev, &bgd);
    if (!bg)
    {
        wgpuBufferRelease(inputs_buf); wgpuBufferRelease(blob_buf);
        wgpuBufferRelease(outputs_buf); wgpuBufferRelease(outdata_buf);
        wgpuBufferRelease(mempool_buf); wgpuBufferRelease(params_buf);
        wgpuBufferRelease(read_out); wgpuBufferRelease(read_data);
        return false;
    }

    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
    {
        WGPUComputePassDescriptor pd{};
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
        wgpuComputePassEncoderSetPipeline(pass, eng.evm_kernel_pipeline());
        wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        const uint32_t groups = static_cast<uint32_t>((num_txs + 63) / 64);
        wgpuComputePassEncoderDispatchWorkgroups(pass, groups, 1, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    wgpuCommandEncoderCopyBufferToBuffer(enc, outputs_buf, 0, read_out,  0, outputs_bytes);
    wgpuCommandEncoderCopyBufferToBuffer(enc, outdata_buf, 0, read_data, 0, outdata_bytes);

    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    drain(eng.instance(), dev);

    bool ok = wait_map(eng.instance(), dev, read_out, WGPUMapMode_Read, 0, outputs_bytes);
    std::vector<uint8_t> outputs_host(outputs_bytes, 0);
    std::vector<uint8_t> outdata_host(outdata_bytes, 0);
    if (ok)
    {
        const void* m = wgpuBufferGetConstMappedRange(read_out, 0, outputs_bytes);
        if (m) std::memcpy(outputs_host.data(), m, outputs_bytes);
        else   ok = false;
        wgpuBufferUnmap(read_out);
    }
    if (ok)
    {
        ok = wait_map(eng.instance(), dev, read_data, WGPUMapMode_Read, 0, outdata_bytes);
        if (ok)
        {
            const void* m = wgpuBufferGetConstMappedRange(read_data, 0, outdata_bytes);
            if (m) std::memcpy(outdata_host.data(), m, outdata_bytes);
            else   ok = false;
            wgpuBufferUnmap(read_data);
        }
    }
    // Pack per-tx results: first 32 B = WGSL TxOutput, next
    // min(result_record_size-32, 1024) B = output bytes from outdata.
    if (ok)
    {
        const std::size_t copy_outdata = std::min<std::size_t>(
            result_record_size - kTxOutputBytes, kOutDataPerTx);
        for (std::size_t i = 0; i < num_txs; ++i)
        {
            uint8_t* dst = results_out + i * result_record_size;
            std::memcpy(dst, outputs_host.data() + i * kTxOutputBytes,
                        kTxOutputBytes);
            if (copy_outdata > 0)
            {
                std::memcpy(dst + kTxOutputBytes,
                            outdata_host.data() + i * kOutDataPerTx,
                            copy_outdata);
            }
        }
    }

    wgpuBufferRelease(inputs_buf);
    wgpuBufferRelease(blob_buf);
    wgpuBufferRelease(outputs_buf);
    wgpuBufferRelease(outdata_buf);
    wgpuBufferRelease(mempool_buf);
    wgpuBufferRelease(params_buf);
    wgpuBufferRelease(read_out);
    wgpuBufferRelease(read_data);
    return ok;
}

}  // namespace evm::gpu::wgpu_backend

#else  // !LUX_CEVM_HAS_WGPU_RUNTIME

// Stub implementation — compiled when the wgpu-native runtime isn't found.
// Returns false so callers fall back to the CPU path automatically.

namespace evm::gpu::wgpu_backend
{

bool runtime_available() { return false; }

bool keccak256_batch(const uint8_t* /*inputs*/,
                     std::size_t /*inputs_len*/,
                     const uint32_t* /*offsets*/,
                     const uint32_t* /*lengths*/,
                     std::size_t /*num_inputs*/,
                     uint8_t* /*outputs*/)
{
    return false;
}

bool keccak256_single(const uint8_t* /*data*/, std::size_t /*len*/,
                      uint8_t* /*digest32*/)
{
    return false;
}

bool tx_validate_batch(const void* /*tx_records*/, std::size_t /*num_txs*/,
                       const void* /*acct_records*/, std::size_t /*table_size*/,
                       uint32_t* /*valid_flags*/, uint32_t* /*error_codes*/)
{
    return false;
}

bool state_table_insert(void* /*table*/, std::size_t /*capacity*/,
                        const uint8_t* /*keys*/, std::size_t /*num_inserts*/,
                        const uint8_t* /*data*/)
{
    return false;
}

bool state_table_lookup(const void* /*table*/, std::size_t /*capacity*/,
                        const uint8_t* /*keys*/, std::size_t /*num_lookups*/,
                        uint8_t* /*data_out*/, uint32_t* /*found_out*/)
{
    return false;
}

bool block_stm_execute(const void* /*tx_records*/, std::size_t /*num_txs*/,
                       uint32_t /*max_iterations*/,
                       uint8_t* /*tx_states_out*/, uint8_t* /*results_out*/)
{
    return false;
}

bool evm_kernel_execute(const void* /*host_txs*/, std::size_t /*num_txs*/,
                        const uint8_t* /*bytecode*/, std::size_t /*bytecode_len*/,
                        uint8_t* /*results_out*/, std::size_t /*result_record_size*/)
{
    return false;
}

}  // namespace evm::gpu::wgpu_backend

#endif  // LUX_CEVM_HAS_WGPU_RUNTIME
