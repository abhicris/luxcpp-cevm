// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// QuasarGPU wgpu-native smoke test. Runs a fast-lane round (needs_state=
// false, needs_exec=false) through the WGSL wave kernel and asserts the
// resulting execution_root / receipts_root are byte-equal to the CPU
// reference oracle. Same byte-equality contract the Metal substrate's
// quasar_stm_red_review_test enforces on every PR — see
// quasar::gpu::ref::run_reference in quasar_cpu_reference.hpp.
//
// SKIPs when the wgpu-native runtime isn't present (no GPU adapter,
// headless CI). The build wired the backend; the runtime needs a device
// to dispatch.

#include "quasar_cpu_reference.hpp"
#include "quasar_gpu_engine.hpp"
#include "quasar_gpu_layout.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace quasar::gpu {
// Direct factory binding — the smoke test exercises the WGSL backend
// specifically, not the runtime dispatcher (which on Apple yields the
// Metal backend instead, and that's covered by quasar-stm-red-review-test
// + friends). Forward-declare here to avoid pulling the dispatcher TU.
std::unique_ptr<QuasarGPUEngine> create_quasar_gpu_engine_wgpu();
}  // namespace quasar::gpu

namespace {

std::string hex(const uint8_t* p, std::size_t n)
{
    static const char* d = "0123456789abcdef";
    std::string s; s.reserve(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        s.push_back(d[p[i] >> 4]);
        s.push_back(d[p[i] & 0xfu]);
    }
    return s;
}

int expect_eq32(const char* label, const uint8_t* got, const uint8_t* want)
{
    if (std::memcmp(got, want, 32) == 0) {
        std::fprintf(stderr, "[ OK   ] %s\n  hash: %s\n",
                     label, hex(got, 32).c_str());
        return 0;
    }
    std::fprintf(stderr, "[ FAIL ] %s\n  got:  %s\n  want: %s\n",
                 label, hex(got, 32).c_str(), hex(want, 32).c_str());
    return 1;
}

// Build a deterministic 4-tx batch — same shape as the Metal substrate's
// fast-lane workload (no exec, no state-fault). The CPU reference and the
// WGSL kernel both consume HostTxBlob via push_txs and produce the same
// roots from these fields.
std::vector<quasar::gpu::HostTxBlob> make_fast_batch(std::size_t n = 4)
{
    std::vector<quasar::gpu::HostTxBlob> txs;
    txs.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        quasar::gpu::HostTxBlob t{};
        t.bytes.assign(8, uint8_t(i));            // dummy payload
        t.gas_limit  = 100000ULL + uint64_t(i) * 1000ULL;
        t.nonce      = uint32_t(i);
        t.origin     = 0x0000c0ffeeULL + uint64_t(i);
        t.needs_state = false;
        t.needs_exec  = false;
        txs.push_back(std::move(t));
    }
    return txs;
}

// CPU reference takes HostInputTx; pivot HostTxBlob into the shape it
// expects. Same projection as the Metal substrate uses in its CPU branch
// (see quasar_gpu_engine.mm — host_input_mirror is populated identically).
std::vector<quasar::gpu::ref::HostInputTx>
project_for_reference(const std::vector<quasar::gpu::HostTxBlob>& txs)
{
    std::vector<quasar::gpu::ref::HostInputTx> out;
    out.reserve(txs.size());
    for (const auto& t : txs) {
        quasar::gpu::ref::HostInputTx ht{};
        ht.gas_limit   = t.gas_limit;
        ht.origin      = t.origin;
        ht.needs_state = t.needs_state;
        ht.needs_exec  = t.needs_exec;
        out.push_back(ht);
    }
    return out;
}

quasar::gpu::QuasarRoundDescriptor make_desc()
{
    quasar::gpu::QuasarRoundDescriptor d{};
    d.chain_id         = 0x4C5558u;     // "LUX"
    d.round            = 7u;
    d.timestamp_ns     = 0x1234567890ULL;
    d.deadline_ns      = 0x1234567890ULL + 1'000'000'000ULL;
    d.gas_limit        = 30'000'000ULL;
    d.base_fee         = 1'000'000'000ULL;
    d.wave_tick_budget = 256u;
    d.wave_tick_index  = 0u;
    d.closing_flag     = 0u;
    d.mode             = uint32_t(quasar::gpu::QuasarMode::Nova);
    d.epoch            = 1u;
    d.total_stake      = 1u << 16;
    d.validator_count  = 4u;
    return d;
}

}  // namespace

int main()
{
    using namespace quasar::gpu;

    auto engine = create_quasar_gpu_engine_wgpu();
    if (!engine) {
        std::fprintf(stderr,
            "[ SKIP ] cevm-wgsl-quasar-smoke: create_quasar_gpu_engine_wgpu "
            "returned null (no GPU adapter / headless CI / wgpu-native "
            "stub build). The build wired the WGSL backend correctly, "
            "but the runtime needs a device to dispatch — skipping.\n");
        return 0;
    }

    std::fprintf(stderr, "[ INFO ] device: %s\n", engine->device_name());

    auto txs  = make_fast_batch(4);
    auto desc = make_desc();

    // ---- Dispatch through the WGSL substrate. -------------------------------
    auto h = engine->begin_round(desc);
    if (!h.valid()) {
        std::fprintf(stderr, "[ FAIL ] begin_round returned invalid handle\n");
        return 1;
    }

    engine->push_txs(h, std::span<const HostTxBlob>{txs.data(), txs.size()});

    // run_until_done flips closing_flag once tx_count catches up; max 64
    // epochs is generous for a 4-tx round (kernel drains all 4 in the first
    // dispatch + 1 closing epoch).
    auto result = engine->run_until_done(h, /*max_epochs=*/64);

    auto final_result = engine->poll_round_result(h);
    if (std::memcmp(&result, &final_result, sizeof(result)) != 0) {
        // poll_round_result must mirror the last run_epoch return.
        std::fprintf(stderr,
            "[ WARN ] run_until_done returned struct differs from "
            "poll_round_result (status=%u vs %u)\n",
            result.status, final_result.status);
    }

    if (final_result.status != 1u) {
        std::fprintf(stderr,
            "[ FAIL ] round did not finalize: status=%u, tx_count=%u\n",
            final_result.status, final_result.tx_count);
        engine->end_round(h);
        return 1;
    }
    if (final_result.tx_count != txs.size()) {
        std::fprintf(stderr,
            "[ FAIL ] tx_count mismatch: got %u, want %zu\n",
            final_result.tx_count, txs.size());
        engine->end_round(h);
        return 1;
    }

    // ---- CPU reference oracle. ----------------------------------------------
    auto ref_in  = project_for_reference(txs);
    auto ref_out = ref::run_reference(
        desc, std::span<const ref::HostInputTx>{ref_in.data(), ref_in.size()});

    // ---- Byte-equality of the canonical commitments. ------------------------
    int failures = 0;
    failures += expect_eq32("receipts_root",
                            final_result.receipts_root, ref_out.receipts_root);
    failures += expect_eq32("execution_root",
                            final_result.execution_root, ref_out.execution_root);
    failures += expect_eq32("block_hash",
                            final_result.block_hash, ref_out.block_hash);
    failures += expect_eq32("mode_root",
                            final_result.mode_root, ref_out.mode_root);

    if (final_result.gas_used() != ref_out.gas_used) {
        std::fprintf(stderr,
            "[ FAIL ] gas_used mismatch: got %llu, want %llu\n",
            (unsigned long long)final_result.gas_used(),
            (unsigned long long)ref_out.gas_used);
        ++failures;
    } else {
        std::fprintf(stderr, "[ OK   ] gas_used = %llu\n",
            (unsigned long long)final_result.gas_used());
    }

    engine->end_round(h);
    if (engine->round_active()) {
        std::fprintf(stderr, "[ FAIL ] round still active after end_round\n");
        ++failures;
    }

    if (failures != 0) {
        std::fprintf(stderr, "FAILED: %d byte-equality check(s)\n", failures);
        return 1;
    }
    std::fprintf(stderr, "PASSED: WGSL wave kernel byte-equals CPU reference\n");
    return 0;
}
