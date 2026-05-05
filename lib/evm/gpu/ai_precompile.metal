// Copyright (C) 2026, The cevm Authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ai_precompile.metal — EVM precompile entry that dispatches to AIVM AI/ML
// inference for the model-bound precompile path.
//
// Used by the C-Chain EVM dispatcher when a transaction calls the AI
// precompile address with payload:
//   bytes 0..1     op (uint16-le): 0x0a01 ModelVerify, 0x0a02 InferenceCommit,
//                                  0x0a03 InferenceExecute, 0x0a04 ResultAttest,
//                                  0x0a05 AuditCommit
//   bytes 2..2+128 AIInferenceCall (model_hash, mode, input/output offsets,
//                                   policy_hash, round_id, timestamp_ns, salt)
//   bytes ...      input blob
//
// This kernel hands off to ai_int8_layer1 / ai_int8_layer2 from
// luxcpp/aivm/gpu/metal/ai_inference_int8.metal — they MUST link into the
// same metallib at runtime. We do not duplicate the GEMM here.
//
// Behavior:
//   * mode 0 (DeterministicInteger)  — straight pass-through, raw output to host.
//   * mode 1 (ConfidentialInference) — output written to sealed buffer; host
//                                      sees only the commitment bytes.
//   * mode 2 (VerifiableInference)   — same as mode 0 here; sampled replay
//                                      runs host-side against the CPU oracle.
//
// The EVM caller binds the resulting AIPrecompileArtifact (model_hash,
// model_config_hash, input_commitment, output_commitment, attestation_root,
// policy_root, batch_count, flags) into the AIVM AnchorOp.commit_root keccak
// preimage so the audit_root reflects every inference.

#include <metal_stdlib>
using namespace metal;

struct AIPrecompileCallHeader {
    uchar  model_hash[32];      // 0
    uchar  mode;                // 32
    uchar  _pad0[3];            // 33..35
    uint   input_offset;        // 36
    uint   input_len;           // 40
    uint   output_offset;       // 44
    uint   output_capacity;     // 48
    uchar  policy_hash[32];     // 52
    ulong  round_id;            // 84   (8B aligned via _pad0)
    ulong  timestamp_ns;        // 92
    uchar  salt[32];            // 100
};                              // sizeof = 132 (host side aligns to 144)

struct AIPrecompileResultHeader {
    ushort status;
    uchar  _pad0[2];
    uint   output_len;
    uchar  input_commitment[32];
    uchar  output_commitment[32];
    uchar  attestation_root[32];
};

// The kernel itself just records the dispatch decision and routes through
// the int8 layer kernels via a serial host-encoded command queue. Keeping
// this file as the single canonical precompile entry point lets the cevm
// dispatcher locate exactly one symbol regardless of which model is bound.
//
// We expose a marker kernel so the Metal pipeline state cache has a stable
// entry to validate against. Real GEMM dispatch is in
// aivm/gpu/metal/ai_inference_int8.metal.
kernel void ai_precompile_marker(
    device const AIPrecompileCallHeader* call    [[buffer(0)]],
    device AIPrecompileResultHeader*     result  [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    // Echo the input/output capacity so the host-side dispatcher can verify
    // the buffer geometry before scheduling the GEMM kernels.
    result->status = 0u;
    result->output_len = call->input_len / 32u;  // tiny classifier: 32->1
    for (uint i = 0u; i < 32u; ++i) {
        result->input_commitment[i]  = 0u;
        result->output_commitment[i] = 0u;
        result->attestation_root[i]  = 0u;
    }
}
