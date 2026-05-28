// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file quasar_gpu_engine_wgpu.cpp
/// wgpu-native-backed driver for QuasarGPUEngine. Sister to
/// quasar_gpu_engine_cuda.cpp / quasar_gpu_engine.mm — same handle/round
/// model, same ring layout API, same QuasarRoundResult byte equivalence
/// contract against quasar::gpu::ref::run_reference.
///
/// Kernel: webgpu/kernels/wgsl/cevm/quasar/quasar_wave.wgsl. Dispatched via
/// the wgpu-native C ABI (webgpu.h + wgpu.h on AMD Ryzen / Vulkan), one
/// workgroup per ServiceId, 32 threads each (only invocation 0 drains; the
/// other 31 are reserved by the kernel for v0.42+ SIMT EVM ops).
///
/// Cross-backend contract held by this driver:
///
///   * Ingress / Decode / Crypto / DagReady / Commit run on the WGSL kernel
///     (the four "no cross-service shared mutable state" services). For the
///     reference-fuzz workload (needs_state=false, needs_exec=false) the
///     full Ingress → Decode → Crypto → Commit pipeline runs in one kernel
///     dispatch, and the resulting execution_root / receipts_root /
///     block_hash byte-match quasar_cpu_reference.run_reference exactly.
///
///   * Exec / Validate / Repair / StateReq / StateResp / Vote / QC are
///     surfaced as no-ops on the WGSL path; the CUDA / Metal drivers carry
///     the canonical implementation when those services participate in a
///     round. Calling push_votes / push_state_pages / poll_state_requests /
///     poll_quorum_certs returns empty / does nothing here — matching the
///     v0.46.1 Metal "CPU branch" semantics for small N where Metal hadn't
///     specialized the service yet. The smoke test exercises only the lanes
///     the kernel implements.
///
/// Layout contract with the WGSL kernel (quasar_wave.wgsl):
///
///   * sched_state[] (binding 0)   = atomic u32 array.
///       Words [0 .. kNumServices*RING_HDR_WORDS) hold ring headers
///       (12 u32 each — RingHeader fields in canonical order). Word
///       kNumServices*RING_HDR_WORDS holds the scratch_arena offset
///       (u32 index into sched_data where the per-service scratch regions
///       begin). The next word is the tx_index sequence counter.
///   * sched_data[] (binding 1)    = non-atomic u32 array.
///       [0 .. rings_words_total)   = ring item payload arenas, u32-packed
///                                    structs (IngressTx = 8 u32, DecodedTx
///                                    = 8 u32, VerifiedTx = 8 u32, CommitItem
///                                    = 20 u32, etc.).
///       [rings_words_total ..)     = per-service scratch (kNumServices ×
///                                    SCRATCH_WORDS_PER_SERVICE u32).
///   * desc[] (binding 2)          = raw QuasarRoundDescriptor (528 bytes).
///   * result[] (binding 3)        = atomic u32 array — counters at start
///                                   of QuasarRoundResult.
///   * result_hash[] (binding 4)   = non-atomic u32 array — kernel writes
///                                   5 × 32-byte hash roots at u32-word
///                                   offsets {16, 24, 32, 40, 48}. Those
///                                   offsets predate v0.42+ growth of the
///                                   QuasarRoundResult atomic counter block
///                                   (22 u32 vs the kernel's 16), so this
///                                   driver allocates a dedicated 224-byte
///                                   buffer for binding 4 and memcpy's
///                                   each 32-byte slice into the proper
///                                   QuasarRoundResult struct field on pull.
///                                   No kernel change required; the host
///                                   compensates for the offset drift.

#include "quasar_cpu_reference.hpp"
#include "quasar_gpu_engine.hpp"

#if defined(LUX_CEVM_HAS_WGPU_RUNTIME)

#include <webgpu.h>
#if defined(LUX_CEVM_HAS_WGPU_NATIVE)
#  include <wgpu.h>
#endif

#include "wgsl_sources_quasar.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace quasar::gpu {

namespace {

// =============================================================================
// Layout constants — MUST match quasar_wave.wgsl byte-for-byte.
// =============================================================================

constexpr uint32_t kDefaultRingCapacity = 4096u;

// RingHeader layout in u32 words (matches RH_* constants in WGSL).
constexpr uint32_t kRingHdrWords = 12u;
constexpr uint32_t kRH_Head        = 0u;
constexpr uint32_t kRH_Tail        = 1u;
constexpr uint32_t kRH_Capacity    = 2u;
constexpr uint32_t kRH_Mask        = 3u;
constexpr uint32_t kRH_ItemsOfsLo  = 4u;
constexpr uint32_t kRH_ItemsOfsHi  = 5u;
constexpr uint32_t kRH_ItemSize    = 6u;   // u32-word stride, NOT byte size
constexpr uint32_t kRH__Pad0       = 7u;
constexpr uint32_t kRH_Pushed      = 8u;
constexpr uint32_t kRH_Consumed    = 9u;

// Per-service u32-word stride for the WGSL kernel. These MUST match the
// `*_WORDS` constants in quasar_wave.wgsl (INGRESS_TX_WORDS, etc.).
// Five services are wired through the kernel. The remaining services
// (Exec/Validate/Repair/StateReq/StateResp/Vote/QC and the v0.44 chain
// transition services) carry no kernel work on the WGSL backend yet — they
// get a 1-word stride placeholder so the arena sizing math stays simple
// and the host poll APIs return empty.
constexpr uint32_t kServiceItemWords[kNumServices] = {
    8u,   // 0 Ingress       — IngressTx
    8u,   // 1 Decode        — DecodedTx
    8u,   // 2 Crypto        — VerifiedTx
    8u,   // 3 DagReady      — VerifiedTx
    1u,   // 4 Exec          — host no-op
    1u,   // 5 Validate      — host no-op
    1u,   // 6 Repair        — host no-op
    20u,  // 7 Commit        — CommitItem (20 u32)
    8u,   // 8 StateRequest  — host no-op
    8u,   // 9 StateResp     — host no-op
    1u,   // 10 Vote         — host no-op
    1u,   // 11 QuorumOut    — host no-op
    1u, 1u, 1u, 1u, 1u, // 12..16 chain transitions — host no-op
};
static_assert(sizeof(kServiceItemWords) / sizeof(kServiceItemWords[0]) ==
              kNumServices,
              "kServiceItemWords must cover every ServiceId");

constexpr uint32_t kScratchWordsPerService = 64u;

// QuasarRoundResult layout — atomic counter offsets (u32 words) in the
// kernel's `result` binding. The kernel reads/writes these. Mapping the
// raw u32 array back into the C++ struct is mechanical (the struct's
// first 22 u32 fields ARE these counters in canonical order).
//
// IMPORTANT: this is NOT the same as the QuasarRoundResult struct's hash
// root offsets. The kernel uses its OWN result_hash binding with the
// pre-v0.42 hash root layout (block_hash @ w16, state_root @ w24,
// receipts_root @ w32, execution_root @ w40, mode_root @ w48). The host
// re-maps each 32-byte hash into the correct C++ struct field on pull.
constexpr uint32_t kResultAtomicsCount = 22u;          // u32 words
constexpr uint32_t kResultAtomicsBytes = kResultAtomicsCount * 4u;

// result_hash layout (matches RES_*_W0 constants in the kernel).
constexpr uint32_t kResultHashWords     = 56u;         // hash region spans
                                                       // w0 .. w55 (mode_root
                                                       // ends at w48+8=56)
constexpr uint32_t kResultHashBytes     = kResultHashWords * 4u;
constexpr uint32_t kResHash_BlockHashW0     = 16u;
constexpr uint32_t kResHash_StateRootW0     = 24u;
constexpr uint32_t kResHash_ReceiptsRootW0  = 32u;
constexpr uint32_t kResHash_ExecutionRootW0 = 40u;
constexpr uint32_t kResHash_ModeRootW0      = 48u;

// =============================================================================
// String helpers (wgpu-native C ABI uses WGPUStringView for everything).
// =============================================================================

inline WGPUStringView sv(const char* s)
{
    WGPUStringView v{};
    v.data   = s;
    v.length = (s == nullptr) ? 0u : std::strlen(s);
    return v;
}

inline WGPUStringView sv(const std::string& s)
{
    WGPUStringView v{};
    v.data   = s.data();
    v.length = s.size();
    return v;
}

void drain(WGPUInstance instance, WGPUDevice device)
{
    if (instance) wgpuInstanceProcessEvents(instance);
#if defined(LUX_CEVM_HAS_WGPU_NATIVE)
    if (device) wgpuDevicePoll(device, /*wait=*/WGPU_TRUE, nullptr);
#else
    (void)device;
#endif
}

bool wait_map(WGPUInstance instance, WGPUDevice device,
              WGPUBuffer buffer, WGPUMapMode mode,
              std::size_t offset, std::size_t size)
{
    struct State {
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

    for (int spin = 0; spin < 8192; ++spin) {
        if (state.done.load(std::memory_order_acquire)) break;
        drain(instance, device);
    }
    return state.done.load() && state.status == WGPUMapAsyncStatus_Success;
}

WGPUBuffer make_storage_buf(WGPUDevice dev, std::uint64_t size,
                            bool need_copy_src)
{
    WGPUBufferDescriptor d{};
    d.size  = size == 0 ? 4 : size;
    d.usage = static_cast<WGPUBufferUsage>(
        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
        (need_copy_src ? WGPUBufferUsage_CopySrc : 0));
    d.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(dev, &d);
}

WGPUBuffer make_staging_buf(WGPUDevice dev, std::uint64_t size)
{
    WGPUBufferDescriptor d{};
    d.size  = size == 0 ? 4 : size;
    d.usage = static_cast<WGPUBufferUsage>(
        WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    d.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(dev, &d);
}

// =============================================================================
// Engine — one (Instance, Adapter, Device, Queue) + cached pipeline. Lazily
// constructed on first call; lives for the engine's lifetime.
// =============================================================================

class Engine
{
public:
    Engine() = default;

    ~Engine()
    {
        if (bgl_)     wgpuBindGroupLayoutRelease(bgl_);
        if (pipe_)    wgpuComputePipelineRelease(pipe_);
        if (module_)  wgpuShaderModuleRelease(module_);
        if (queue_)   wgpuQueueRelease(queue_);
        if (device_)  wgpuDeviceRelease(device_);
        if (adapter_) wgpuAdapterRelease(adapter_);
        if (instance_) wgpuInstanceRelease(instance_);
    }

    bool initialize()
    {
        WGPUInstanceDescriptor id{};
        instance_ = wgpuCreateInstance(&id);
        if (!instance_) return false;

        adapter_ = request_adapter_sync(instance_);
        if (!adapter_) return false;

        // Capture adapter info for device_name(). wgpu-native reports the
        // backend (Vulkan/Metal/D3D12) and the GPU description; we expose the
        // description back to callers.
        WGPUAdapterInfo info{};
        if (wgpuAdapterGetInfo(adapter_, &info) == WGPUStatus_Success) {
            std::string name;
            if (info.device.data && info.device.length) {
                name.assign(info.device.data, info.device.length);
            }
            if (info.backendType == WGPUBackendType_Vulkan) name += " (Vulkan)";
            else if (info.backendType == WGPUBackendType_Metal)  name += " (Metal)";
            else if (info.backendType == WGPUBackendType_D3D12)  name += " (D3D12)";
            else if (info.backendType == WGPUBackendType_OpenGL) name += " (OpenGL)";
            else if (info.backendType == WGPUBackendType_WebGPU) name += " (WebGPU)";
            if (!name.empty()) device_name_ = std::move(name);
            wgpuAdapterInfoFreeMembers(info);
        }
        if (device_name_.empty()) device_name_ = "wgpu";

        device_ = request_device_sync(instance_, adapter_);
        if (!device_) return false;

        queue_ = wgpuDeviceGetQueue(device_);
        if (!queue_) return false;

        if (!build_pipeline()) return false;
        return true;
    }

    WGPUInstance instance() const { return instance_; }
    WGPUDevice   device()   const { return device_; }
    WGPUQueue    queue()    const { return queue_; }
    WGPUComputePipeline pipeline() const { return pipe_; }
    WGPUBindGroupLayout bind_group_layout() const { return bgl_; }
    const std::string&  name() const { return device_name_; }

private:
    static WGPUAdapter request_adapter_sync(WGPUInstance inst)
    {
        struct State {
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
        for (int spin = 0; spin < 4096 && !state.done.load(); ++spin) {
            wgpuInstanceProcessEvents(inst);
        }
        return state.adapter;
    }

    static WGPUDevice request_device_sync(WGPUInstance inst, WGPUAdapter adapter)
    {
        struct State {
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
        for (int spin = 0; spin < 4096 && !state.done.load(); ++spin) {
            wgpuInstanceProcessEvents(inst);
        }
        return state.device;
    }

    bool build_pipeline()
    {
        const std::string src(kCevmWGSL_QuasarWave);

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.next  = nullptr;
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = sv(src);
        WGPUShaderModuleDescriptor sd{};
        sd.nextInChain = &wgsl.chain;
        module_ = wgpuDeviceCreateShaderModule(device_, &sd);
        if (!module_) return false;

        // Explicit bind group layout (binding 0..4 — all storage buffers).
        WGPUBindGroupLayoutEntry bgle[5]{};
        for (int i = 0; i < 5; ++i) {
            bgle[i].binding    = static_cast<uint32_t>(i);
            bgle[i].visibility = WGPUShaderStage_Compute;
            bgle[i].buffer.type = WGPUBufferBindingType_Storage;
        }
        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 5;
        bgld.entries    = bgle;
        bgl_ = wgpuDeviceCreateBindGroupLayout(device_, &bgld);
        if (!bgl_) return false;

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts     = &bgl_;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
        if (!pl) return false;

        WGPUComputePipelineDescriptor pd{};
        pd.compute.module     = module_;
        pd.compute.entryPoint = sv("quasar_wave_kernel");
        pd.layout             = pl;
        pipe_ = wgpuDeviceCreateComputePipeline(device_, &pd);
        wgpuPipelineLayoutRelease(pl);
        return pipe_ != nullptr;
    }

    WGPUInstance instance_ = nullptr;
    WGPUAdapter  adapter_  = nullptr;
    WGPUDevice   device_   = nullptr;
    WGPUQueue    queue_    = nullptr;
    WGPUShaderModule    module_ = nullptr;
    WGPUComputePipeline pipe_   = nullptr;
    WGPUBindGroupLayout bgl_    = nullptr;
    std::string         device_name_;
};

// =============================================================================
// Round — per-active-round host shadow + device buffers.
// =============================================================================

struct Round {
    QuasarRoundHandle     handle{};
    QuasarRoundDescriptor desc{};

    // Device buffers.
    WGPUBuffer sched_state_buf  = nullptr;   // binding 0
    WGPUBuffer sched_data_buf   = nullptr;   // binding 1
    WGPUBuffer desc_buf         = nullptr;   // binding 2
    WGPUBuffer result_atom_buf  = nullptr;   // binding 3 (22 u32 atomics)
    WGPUBuffer result_hash_buf  = nullptr;   // binding 4 (224 B hash arena)
    WGPUBindGroup bind_group    = nullptr;

    // Staging buffers (MapRead, CopyDst) for pull-back.
    WGPUBuffer staging_state  = nullptr;
    WGPUBuffer staging_data   = nullptr;
    WGPUBuffer staging_atom   = nullptr;
    WGPUBuffer staging_hash   = nullptr;

    // Host shadows — pushed into device on submission, pulled back on poll.
    std::vector<uint32_t> shadow_state;    // entire sched_state contents
    std::vector<uint32_t> shadow_data;     // entire sched_data contents
    std::vector<uint32_t> shadow_atomics;  // result atomic counters (22 u32)
    std::vector<uint32_t> shadow_hash;     // result hash arena (56 u32)
    QuasarRoundResult     shadow_result{}; // assembled struct (host-side truth)

    // Per-service ring metadata.
    uint32_t hdr_base_word[kNumServices]   = {};   // word offset within shadow_state
    uint32_t items_ofs_word[kNumServices]  = {};   // word offset within shadow_data
    uint32_t item_size_words[kNumServices] = {};
    uint32_t ring_capacity[kNumServices]   = {};

    uint32_t scratch_arena_word_slot = 0;          // word offset in shadow_state
                                                   // where scratch_arena base lives
    uint32_t tx_seq_word_slot        = 0;          // word offset in shadow_state
                                                   // where the tx_index counter lives

    uint32_t sched_state_words = 0;
    uint32_t sched_data_words  = 0;

    bool device_ready = false;
};

// =============================================================================
// Engine driver.
// =============================================================================

class QuasarGPUEngineWgpu final : public QuasarGPUEngine {
public:
    explicit QuasarGPUEngineWgpu(std::unique_ptr<Engine> eng)
        : eng_(std::move(eng)) {}

    ~QuasarGPUEngineWgpu() override
    {
        if (round_active()) end_round(round_.handle);
    }

    const char* device_name() const override
    {
        return eng_->name().c_str();
    }
    bool round_active() const override { return round_.handle.valid(); }

    // -------------------------------------------------------------------------
    // begin_round
    // -------------------------------------------------------------------------
    QuasarRoundHandle begin_round(const QuasarRoundDescriptor& desc) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (round_.handle.valid()) return QuasarRoundHandle{0};

        round_ = Round{};
        round_.desc = desc;
        round_.desc.wave_tick_index = 0;
        round_.desc.closing_flag    = 0;

        // ---- 1. Lay out sched_state words. -----------------------------------
        //
        //   [0 .. kNumServices*kRingHdrWords)            = ring headers
        //   [kNumServices*kRingHdrWords]                 = scratch_arena base
        //   [kNumServices*kRingHdrWords + 1]             = tx_index sequence
        //
        // Round up to next multiple of 4 for descriptor alignment safety.
        round_.scratch_arena_word_slot = kNumServices * kRingHdrWords;
        round_.tx_seq_word_slot        = round_.scratch_arena_word_slot + 1u;
        round_.sched_state_words       = round_.tx_seq_word_slot + 1u;

        round_.shadow_state.assign(round_.sched_state_words, 0u);

        // ---- 2. Lay out sched_data words. ------------------------------------
        //
        //   [0 .. rings_words_total)             = u32-packed ring item arenas
        //   [rings_words_total ..)               = per-service scratch
        //
        // Each scratch region needs room for the largest pop+push working set
        // (kScratchWordsPerService = 64 u32 covers any service's pop/push.)
        uint32_t arena_words = 0;
        for (uint32_t s = 0; s < kNumServices; ++s) {
            round_.hdr_base_word[s]   = s * kRingHdrWords;
            round_.items_ofs_word[s]  = arena_words;
            round_.item_size_words[s] = kServiceItemWords[s];
            round_.ring_capacity[s]   = kDefaultRingCapacity;
            arena_words += kServiceItemWords[s] * kDefaultRingCapacity;
        }
        const uint32_t scratch_arena_base = arena_words;
        round_.sched_data_words = arena_words +
                                  kScratchWordsPerService * kNumServices;
        round_.shadow_data.assign(round_.sched_data_words, 0u);

        // ---- 3. Initialise ring headers in shadow_state. ---------------------
        for (uint32_t s = 0; s < kNumServices; ++s) {
            const uint32_t hb = round_.hdr_base_word[s];
            round_.shadow_state[hb + kRH_Head]        = 0u;
            round_.shadow_state[hb + kRH_Tail]        = 0u;
            round_.shadow_state[hb + kRH_Capacity]    = round_.ring_capacity[s];
            round_.shadow_state[hb + kRH_Mask]        = round_.ring_capacity[s] - 1u;
            round_.shadow_state[hb + kRH_ItemsOfsLo]  = round_.items_ofs_word[s];
            round_.shadow_state[hb + kRH_ItemsOfsHi]  = 0u;
            round_.shadow_state[hb + kRH_ItemSize]    = round_.item_size_words[s];
            round_.shadow_state[hb + kRH__Pad0]       = 0u;
            round_.shadow_state[hb + kRH_Pushed]      = 0u;
            round_.shadow_state[hb + kRH_Consumed]    = 0u;
            // RingHeader has 12 words (10 meaningful + 2 trailing pads); the
            // remaining padding stays zero from assign().
        }
        // scratch_arena base + tx_index counter init.
        round_.shadow_state[round_.scratch_arena_word_slot] = scratch_arena_base;
        round_.shadow_state[round_.tx_seq_word_slot]        = 0u;

        // ---- 4. Initialise result shadows. -----------------------------------
        round_.shadow_atomics.assign(kResultAtomicsCount, 0u);
        round_.shadow_hash.assign(kResultHashWords, 0u);
        round_.shadow_result = QuasarRoundResult{};
        round_.shadow_result.mode = desc.mode;
        // Echo descriptor 9-chain roots into the result mirror so callers get
        // back a fully-populated record even though the kernel only writes
        // execution_root / receipts_root / block_hash / mode_root.
        std::memcpy(round_.shadow_result.pchain_root_echo,
                    desc.pchain_validator_root, 32);
        std::memcpy(round_.shadow_result.cchain_root_echo,
                    desc.parent_block_hash, 32);
        std::memcpy(round_.shadow_result.xchain_root_echo,
                    desc.xchain_execution_root, 32);
        std::memcpy(round_.shadow_result.qchain_root_echo,
                    desc.qchain_ceremony_root, 32);
        std::memcpy(round_.shadow_result.zchain_root_echo,
                    desc.zchain_vk_root, 32);
        std::memcpy(round_.shadow_result.achain_root_echo,
                    desc.achain_state_root, 32);
        std::memcpy(round_.shadow_result.bchain_root_echo,
                    desc.bchain_state_root, 32);
        std::memcpy(round_.shadow_result.mchain_root_echo,
                    desc.mchain_state_root, 32);
        std::memcpy(round_.shadow_result.fchain_root_echo,
                    desc.fchain_state_root, 32);
        std::memcpy(round_.shadow_result.certificate_subject_echo,
                    desc.certificate_subject, 32);

        // ---- 5. Allocate device buffers. -------------------------------------
        WGPUDevice dev = eng_->device();
        const std::size_t state_bytes = round_.sched_state_words * 4u;
        const std::size_t data_bytes  = round_.sched_data_words  * 4u;

        round_.sched_state_buf  = make_storage_buf(dev, state_bytes,           true);
        round_.sched_data_buf   = make_storage_buf(dev, data_bytes,            true);
        round_.desc_buf         = make_storage_buf(dev, sizeof(QuasarRoundDescriptor), false);
        round_.result_atom_buf  = make_storage_buf(dev, kResultAtomicsBytes,   true);
        round_.result_hash_buf  = make_storage_buf(dev, kResultHashBytes,      true);

        round_.staging_state    = make_staging_buf(dev, state_bytes);
        round_.staging_data     = make_staging_buf(dev, data_bytes);
        round_.staging_atom     = make_staging_buf(dev, kResultAtomicsBytes);
        round_.staging_hash     = make_staging_buf(dev, kResultHashBytes);

        if (!round_.sched_state_buf || !round_.sched_data_buf ||
            !round_.desc_buf || !round_.result_atom_buf || !round_.result_hash_buf ||
            !round_.staging_state || !round_.staging_data ||
            !round_.staging_atom || !round_.staging_hash) {
            std::fprintf(stderr, "quasar(wgpu) begin_round: buffer allocation failed\n");
            free_round_locked();
            return QuasarRoundHandle{0};
        }

        // Build bind group once — the buffers are stable for the round's life.
        WGPUBindGroupEntry entries[5]{};
        entries[0].binding = 0; entries[0].buffer = round_.sched_state_buf;
        entries[0].size    = state_bytes;
        entries[1].binding = 1; entries[1].buffer = round_.sched_data_buf;
        entries[1].size    = data_bytes;
        entries[2].binding = 2; entries[2].buffer = round_.desc_buf;
        entries[2].size    = sizeof(QuasarRoundDescriptor);
        entries[3].binding = 3; entries[3].buffer = round_.result_atom_buf;
        entries[3].size    = kResultAtomicsBytes;
        entries[4].binding = 4; entries[4].buffer = round_.result_hash_buf;
        entries[4].size    = kResultHashBytes;
        WGPUBindGroupDescriptor bgd{};
        bgd.layout     = eng_->bind_group_layout();
        bgd.entryCount = 5;
        bgd.entries    = entries;
        round_.bind_group = wgpuDeviceCreateBindGroup(dev, &bgd);
        if (!round_.bind_group) {
            std::fprintf(stderr, "quasar(wgpu) begin_round: bind group failed\n");
            free_round_locked();
            return QuasarRoundHandle{0};
        }

        // ---- 6. Upload initial shadows to device. ----------------------------
        WGPUQueue queue = eng_->queue();
        wgpuQueueWriteBuffer(queue, round_.sched_state_buf, 0,
                             round_.shadow_state.data(), state_bytes);
        wgpuQueueWriteBuffer(queue, round_.sched_data_buf, 0,
                             round_.shadow_data.data(), data_bytes);
        wgpuQueueWriteBuffer(queue, round_.desc_buf, 0,
                             &round_.desc, sizeof(QuasarRoundDescriptor));
        wgpuQueueWriteBuffer(queue, round_.result_atom_buf, 0,
                             round_.shadow_atomics.data(), kResultAtomicsBytes);
        wgpuQueueWriteBuffer(queue, round_.result_hash_buf, 0,
                             round_.shadow_hash.data(), kResultHashBytes);

        drain(eng_->instance(), dev);
        round_.device_ready = true;
        round_.handle = QuasarRoundHandle{++next_handle_};
        return round_.handle;
    }

    // -------------------------------------------------------------------------
    // push_txs — accept HostTxBlob batch into the Ingress ring (host shadow).
    // -------------------------------------------------------------------------
    void push_txs(QuasarRoundHandle h, std::span<const HostTxBlob> txs) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h) || txs.empty()) return;

        const uint32_t hb = round_.hdr_base_word[
            static_cast<uint32_t>(ServiceId::Ingress)];
        const uint32_t arena_w = round_.items_ofs_word[
            static_cast<uint32_t>(ServiceId::Ingress)];
        const uint32_t stride = round_.item_size_words[
            static_cast<uint32_t>(ServiceId::Ingress)];
        const uint32_t cap  = round_.ring_capacity[
            static_cast<uint32_t>(ServiceId::Ingress)];
        const uint32_t mask = cap - 1u;

        uint32_t& tail = round_.shadow_state[hb + kRH_Tail];
        uint32_t& head = round_.shadow_state[hb + kRH_Head];
        uint32_t& pushed_ctr = round_.shadow_state[hb + kRH_Pushed];

        for (const auto& tx : txs) {
            if (tail - head >= cap) break;

            // Encode origin_hi flags exactly as the CUDA / Metal driver
            // (kNeedsState = 0x80000000, kNeedsExec = 0x40000000). The CPU
            // reference does the same encoding — byte-equal contract.
            uint32_t origin_lo = static_cast<uint32_t>(tx.origin & 0xFFFFFFFFu);
            uint32_t origin_hi = static_cast<uint32_t>(tx.origin >> 32);
            origin_hi &= 0x3FFFFFFFu;
            if (tx.needs_state) origin_hi |= 0x80000000u;
            if (tx.needs_exec)  origin_hi |= 0x40000000u;

            // IngressTx u32-pack (8 words):
            //   [0] blob_offset    (host: 0, kernel doesn't read tx bytes)
            //   [1] blob_size      (host: tx.bytes.size())
            //   [2] gas_limit_lo
            //   [3] gas_limit_hi
            //   [4] nonce
            //   [5] _pad0
            //   [6] origin_lo
            //   [7] origin_hi (status flag bits live in upper 2 bits)
            const uint32_t slot = (tail & mask) * stride;
            uint32_t* dst = round_.shadow_data.data() + arena_w + slot;
            dst[0] = 0u;                                              // blob_offset
            dst[1] = static_cast<uint32_t>(tx.bytes.size());
            dst[2] = static_cast<uint32_t>(tx.gas_limit & 0xFFFFFFFFu);
            dst[3] = static_cast<uint32_t>(tx.gas_limit >> 32);
            dst[4] = tx.nonce;
            dst[5] = 0u;
            dst[6] = origin_lo;
            dst[7] = origin_hi;

            ++tail;
            ++pushed_ctr;
        }
    }

    // -------------------------------------------------------------------------
    // push_votes — no-op on the WGSL backend (kernel doesn't implement Vote).
    // -------------------------------------------------------------------------
    void push_votes(QuasarRoundHandle h,
                    std::span<const HostVote> /*votes*/) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h)) return;
        // The WGSL kernel doesn't drain Vote / QuorumOut yet (the four
        // services with no cross-service shared mutable state are the only
        // ones wired up). Silently accept; the host-side BLS / Ringtail /
        // ML-DSA verifiers live in quasar_bls_verifier.cpp etc. and can be
        // composed on top by callers that need the vote lane.
    }

    // -------------------------------------------------------------------------
    // poll_state_requests — no-op on the WGSL backend.
    // -------------------------------------------------------------------------
    std::vector<HostStateRequest>
        poll_state_requests(QuasarRoundHandle /*h*/) override
    {
        return {};
    }

    // -------------------------------------------------------------------------
    // push_state_pages — no-op on the WGSL backend.
    // -------------------------------------------------------------------------
    void push_state_pages(QuasarRoundHandle /*h*/,
                          std::span<const HostStatePage> /*pages*/) override
    {
    }

    // -------------------------------------------------------------------------
    // poll_quorum_certs — no-op on the WGSL backend.
    // -------------------------------------------------------------------------
    std::vector<HostQuorumCert>
        poll_quorum_certs(QuasarRoundHandle /*h*/) override
    {
        return {};
    }

    // -------------------------------------------------------------------------
    // run_epoch — one wave-tick dispatch.
    // -------------------------------------------------------------------------
    QuasarRoundResult run_epoch(QuasarRoundHandle h) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h)) return QuasarRoundResult{};
        if (!round_.device_ready) return round_.shadow_result;

        WGPUDevice dev   = eng_->device();
        WGPUQueue  queue = eng_->queue();

        // Sync descriptor (wave_tick_index + closing_flag may have changed
        // since begin_round, and they're read on every kernel dispatch). Sync
        // sched_state in full — push_txs mutates ring tail/pushed counters,
        // and the kernel reads/writes the entire counter bank atomically.
        wgpuQueueWriteBuffer(queue, round_.desc_buf, 0,
                             &round_.desc, sizeof(QuasarRoundDescriptor));
        wgpuQueueWriteBuffer(queue, round_.sched_state_buf, 0,
                             round_.shadow_state.data(),
                             round_.sched_state_words * 4u);
        // Push the entire ring data arena — the WGSL kernel does in-place
        // re-pushes on output-ring-full, and the canonical CUDA driver does
        // the same (it ships the full items arena on push_txs even though
        // only the new segment is dirty — we follow the same shape).
        wgpuQueueWriteBuffer(queue, round_.sched_data_buf, 0,
                             round_.shadow_data.data(),
                             round_.sched_data_words * 4u);

        // Encode kernel dispatch + copy-back. Workgroups = kNumServices
        // (one per service), threads = 32 (only invocation 0 drains).
        WGPUCommandEncoderDescriptor ed{};
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, &ed);
        {
            WGPUComputePassDescriptor pd{};
            WGPUComputePassEncoder pass =
                wgpuCommandEncoderBeginComputePass(enc, &pd);
            wgpuComputePassEncoderSetPipeline(pass, eng_->pipeline());
            wgpuComputePassEncoderSetBindGroup(pass, 0, round_.bind_group,
                                               0, nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(pass, kNumServices, 1, 1);
            wgpuComputePassEncoderEnd(pass);
            wgpuComputePassEncoderRelease(pass);
        }
        // Copy device → staging for all buffers we want to read back.
        wgpuCommandEncoderCopyBufferToBuffer(enc,
            round_.sched_state_buf, 0, round_.staging_state, 0,
            round_.sched_state_words * 4u);
        wgpuCommandEncoderCopyBufferToBuffer(enc,
            round_.sched_data_buf, 0, round_.staging_data, 0,
            round_.sched_data_words * 4u);
        wgpuCommandEncoderCopyBufferToBuffer(enc,
            round_.result_atom_buf, 0, round_.staging_atom, 0,
            kResultAtomicsBytes);
        wgpuCommandEncoderCopyBufferToBuffer(enc,
            round_.result_hash_buf, 0, round_.staging_hash, 0,
            kResultHashBytes);

        WGPUCommandBufferDescriptor cbd{};
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);

        drain(eng_->instance(), dev);

        // Map staging buffers and copy into host shadows.
        if (!map_into(round_.staging_state, round_.sched_state_words * 4u,
                      round_.shadow_state.data())) {
            std::fprintf(stderr, "quasar(wgpu) run_epoch: state map failed\n");
        }
        if (!map_into(round_.staging_data, round_.sched_data_words * 4u,
                      round_.shadow_data.data())) {
            std::fprintf(stderr, "quasar(wgpu) run_epoch: data map failed\n");
        }
        if (!map_into(round_.staging_atom, kResultAtomicsBytes,
                      round_.shadow_atomics.data())) {
            std::fprintf(stderr, "quasar(wgpu) run_epoch: atomics map failed\n");
        }
        if (!map_into(round_.staging_hash, kResultHashBytes,
                      round_.shadow_hash.data())) {
            std::fprintf(stderr, "quasar(wgpu) run_epoch: hash map failed\n");
        }

        assemble_shadow_result_locked();
        round_.desc.wave_tick_index += 1u;
        return round_.shadow_result;
    }

    // -------------------------------------------------------------------------
    // run_until_done — keep dispatching epochs until status flips.
    //
    // Drives the round to terminal status by: (1) flushing the ingress pipeline
    // until tx_count == ingress.pushed, then (2) flipping closing_flag and
    // dispatching one more epoch to finalize block_hash + mode_root. Mirrors
    // the Metal "fast lane" pattern from quasar_gpu_engine.mm: the kernel sets
    // result.status = 1 only after the closing flag is observed AND the
    // commit ring is fully drained.
    // -------------------------------------------------------------------------
    QuasarRoundResult run_until_done(QuasarRoundHandle h,
                                     std::size_t max_epochs) override
    {
        QuasarRoundResult last{};
        const uint32_t ingress_idx = static_cast<uint32_t>(ServiceId::Ingress);
        // Two-phase loop:
        //   Phase A: drain until tx_count == ingress.pushed (closing_flag=0)
        //   Phase B: flip closing_flag, dispatch one more epoch
        bool closed = false;
        for (std::size_t i = 0; i < max_epochs; ++i) {
            last = run_epoch(h);
            if (last.status != 0) break;

            std::lock_guard<std::mutex> g(mu_);
            const uint32_t hb = round_.hdr_base_word[ingress_idx];
            const uint32_t pushed_total =
                round_.shadow_state[hb + kRH_Pushed];
            if (!closed && pushed_total > 0 &&
                last.tx_count >= pushed_total) {
                round_.desc.closing_flag = 1u;
                closed = true;
            }
        }
        return last;
    }

    // -------------------------------------------------------------------------
    QuasarRoundResult poll_round_result(QuasarRoundHandle h) const override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h)) return QuasarRoundResult{};
        return round_.shadow_result;
    }

    void request_close(QuasarRoundHandle h) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h)) return;
        round_.desc.closing_flag = 1u;
    }

    void end_round(QuasarRoundHandle h) override
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!check_handle(h)) return;
        free_round_locked();
    }

    RingStats ring_stats(QuasarRoundHandle h, ServiceId s) const override
    {
        std::lock_guard<std::mutex> g(mu_);
        RingStats out{};
        if (!check_handle(h)) return out;
        const uint32_t hb = round_.hdr_base_word[static_cast<uint32_t>(s)];
        out.pushed   = round_.shadow_state[hb + kRH_Pushed];
        out.consumed = round_.shadow_state[hb + kRH_Consumed];
        out.head     = round_.shadow_state[hb + kRH_Head];
        out.tail     = round_.shadow_state[hb + kRH_Tail];
        out.capacity = round_.shadow_state[hb + kRH_Capacity];
        return out;
    }

private:
    bool check_handle(QuasarRoundHandle h) const
    {
        return round_.handle.valid() && round_.handle.opaque == h.opaque;
    }

    bool map_into(WGPUBuffer staging, std::size_t size, void* dst)
    {
        WGPUDevice dev = eng_->device();
        if (!wait_map(eng_->instance(), dev, staging,
                      WGPUMapMode_Read, 0, size)) {
            return false;
        }
        const void* mapped = wgpuBufferGetConstMappedRange(staging, 0, size);
        bool ok = mapped != nullptr;
        if (ok) std::memcpy(dst, mapped, size);
        wgpuBufferUnmap(staging);
        return ok;
    }

    // After a successful round-trip, fold the raw atomic counters + hash
    // arena into the canonical QuasarRoundResult struct.
    void assemble_shadow_result_locked()
    {
        QuasarRoundResult& r = round_.shadow_result;

        // Atomic counter bank — 22 u32 in canonical order matching the
        // struct's first 22 fields. Copy them via a uint32_t* alias.
        static_assert(offsetof(QuasarRoundResult, status) == 0,
                      "QuasarRoundResult layout: status must be first");
        std::memcpy(&r, round_.shadow_atomics.data(),
                    kResultAtomicsCount * 4u);
        // mode is at u32-word 18 in the atomic block; the kernel writes its
        // wave_tick_count/etc. counters but doesn't write mode (begin_round
        // seeded it). Restore from descriptor in case the kernel zeroed it.
        if (r.mode == 0u) r.mode = round_.desc.mode;

        // Hash arena (kernel writes 5 × 32-byte hashes at u32 offsets
        // {16, 24, 32, 40, 48}). Re-map into the QuasarRoundResult struct
        // fields at their CURRENT byte offsets — the struct grew in v0.42
        // but the kernel wasn't re-numbered; that drift is the host's
        // responsibility to bridge (see file header).
        const uint32_t* h = round_.shadow_hash.data();
        std::memcpy(r.block_hash,     h + kResHash_BlockHashW0,     32);
        std::memcpy(r.state_root,     h + kResHash_StateRootW0,     32);
        std::memcpy(r.receipts_root,  h + kResHash_ReceiptsRootW0,  32);
        std::memcpy(r.execution_root, h + kResHash_ExecutionRootW0, 32);
        std::memcpy(r.mode_root,      h + kResHash_ModeRootW0,      32);

        // The 9-chain echoes + cert_subject_echo were stamped by begin_round
        // from the descriptor; the kernel doesn't touch them. Leave them
        // intact so consumers get a complete record back.
    }

    void free_round_locked()
    {
        auto release_buf = [](WGPUBuffer& b) {
            if (b) { wgpuBufferRelease(b); b = nullptr; }
        };
        if (round_.bind_group) {
            wgpuBindGroupRelease(round_.bind_group);
            round_.bind_group = nullptr;
        }
        release_buf(round_.sched_state_buf);
        release_buf(round_.sched_data_buf);
        release_buf(round_.desc_buf);
        release_buf(round_.result_atom_buf);
        release_buf(round_.result_hash_buf);
        release_buf(round_.staging_state);
        release_buf(round_.staging_data);
        release_buf(round_.staging_atom);
        release_buf(round_.staging_hash);
        round_ = Round{};
    }

    std::unique_ptr<Engine> eng_;
    mutable std::mutex      mu_;
    Round                   round_;
    uint64_t                next_handle_ = 0;
};

}  // namespace

// =============================================================================
// Factory entry point — used by the runtime dispatcher when EVM_WGPU is on
// and __APPLE__ + EVM_CUDA are off.
// =============================================================================

std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_wgpu()
{
    auto eng = std::make_unique<Engine>();
    if (!eng->initialize()) return nullptr;
    return std::make_unique<QuasarGPUEngineWgpu>(std::move(eng));
}

}  // namespace quasar::gpu

#else  // !LUX_CEVM_HAS_WGPU_RUNTIME

// Stub when the wgpu-native runtime isn't present. The factory returns
// nullptr; the runtime dispatcher then yields nullptr from
// QuasarGPUEngine::create() and callers fall back to the CPU reference
// (quasar::gpu::ref::run_reference) directly.

namespace quasar::gpu {

std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_wgpu()
{
    return nullptr;
}

}  // namespace quasar::gpu

#endif  // LUX_CEVM_HAS_WGPU_RUNTIME
