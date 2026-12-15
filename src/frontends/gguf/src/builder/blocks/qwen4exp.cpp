// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// qwen4exp-only blocks, transcribed op-by-op from llama.cpp src/models/qwen4exp.cpp:
// hyper-connection mix/combine (build_hc_mix / build_hc_combine) and the PLE n-gram module
// (build_inp_ple / build_ple; the row hash itself runs host-side in the plugin, as in
// llm_graph_input_qwen4exp_ple -- ggml has no int64 and no xor). The dsv4_hc_* and
// lightning_indexer fused ops are never emitted; the graph uses the same unfused fallbacks
// llama.cpp uses when fusion is off (and the indexer path is only active with
// attention.compress_ratios, which this GGUF does not carry).
//
// Layout convention: the hc-wide residual is [1, T, hc, n_embd] (llama.cpp's [n_embd, hc, nt]
// in OpenVINO order); per-stream shapes [1, T, hc, D] broadcast against [hc, D] gammas.

#include "builder/blocks/qwen4exp.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include "builder/blocks/attention.hpp"
#include "builder/blocks/common.hpp"
#include "builder/blocks/ffn.hpp"
#include "builder/blocks/gated_delta_net.hpp"
#include "openvino/core/except.hpp"

namespace ov::frontend::gguf::blocks {

namespace {
ov::PartialShape ps(std::vector<int64_t> dims) {
    ov::PartialShape shape;
    for (const auto d : dims)
        shape.push_back(d == -1 ? ov::Dimension::dynamic() : ov::Dimension(d));
    return shape;
}

std::string sigmoid(GraphEmitter& e, const std::string& x, const std::string& name) {
    return e.add_op("GGML_UNARY_OP_SIGMOID", name, {x});
}

std::string silu(GraphEmitter& e, const std::string& x, const std::string& name) {
    return e.add_op("GGML_UNARY_OP_SILU", name, {x});
}

std::string add(GraphEmitter& e, const std::string& a, const std::string& b, const std::string& name) {
    return e.add_op("GGML_OP_ADD", name, {a, b});
}

std::string mul(GraphEmitter& e, const std::string& a, const std::string& b, const std::string& name) {
    return e.add_op("GGML_OP_MUL", name, {a, b});
}

// llama.cpp's grouped norm: RMSNorm over one stream (the last axis), then the [hc, n_embd]
// gamma scales every stream. The file stores the gamma flat [hc*n_embd] (stream-major), so it
// is reshaped to [1, 1, hc, n_embd] for the broadcast.
std::string grouped_norm(GraphEmitter& e,
                         const DecoderConfig& cfg,
                         const std::string& x,
                         const std::string& weight,
                         const std::string& name) {
    e.add_weight(weight);
    const auto norm = e.add_op("GGML_OP_RMS_NORM", name + "_rms", {x}, 0, {{"eps", cfg.rms_eps}});
    const auto gamma = reshape(e, weight, {1, 1, cfg.hc_count, cfg.n_embd}, name + "_gamma");
    return mul(e, norm, gamma, name);
}
}  // namespace

std::pair<std::string, std::string> hc_mix(GraphEmitter& e,
                                           const DecoderConfig& cfg,
                                           const std::string& x,
                                           const std::string& prefix,
                                           const std::string& name) {
    const int64_t hc = cfg.hc_count;
    const int64_t hc_dim = hc * cfg.n_embd;
    OPENVINO_ASSERT(hc > 1 && cfg.hc_low_rank > 0, "[GGUF] qwen4exp requires hyper_connection.count > 1");

    // grouped RMSNorm + gamma: x [1, T, hc, D] -> [1, T, hc, D]
    const auto xn = grouped_norm(e, cfg, x, prefix + "norm.weight", name + "_norm");
    const auto xn_2d = reshape(e, xn, {1, 1, -1, hc_dim}, name + "_2d");

    const std::string down_inject_w = prefix + "down_inject.weight";
    const bool combined = e.has_weight(down_inject_w);
    // One matmul for both: the hc_down rows, then the hc_inject rows.
    e.add_weight(combined ? down_inject_w : prefix + "down.weight");
    auto lo_inject =
        e.add_op("GGML_OP_MUL_MAT", name + "_down_inject", {combined ? down_inject_w : prefix + "down.weight", xn_2d});
    // scale the combined rows before the split; both lo and inject use 1/hc
    lo_inject = scale(e, lo_inject, 1.0f / static_cast<float>(hc), name + "_down_inject_scaled");

    const int64_t low_rank = cfg.hc_low_rank;
    std::string lo;
    std::string inject;
    if (combined) {
        lo = e.add_op("GGML_OP_VIEW",
                      name + "_lo",
                      {lo_inject},
                      3,
                      {{"view_slice", std::vector<int64_t>{3, 0, low_rank}}});
        inject = e.add_op("GGML_OP_VIEW",
                          name + "_inject",
                          {lo_inject},
                          3,
                          {{"view_slice", std::vector<int64_t>{3, low_rank, hc}}});
    } else {
        lo = lo_inject;
    }

    lo = silu(e, lo, name + "_lo_silu");
    e.add_weight(prefix + "up.weight");
    auto gate = e.add_op("GGML_OP_MUL_MAT", name + "_gate", {prefix + "up.weight", lo});
    gate = reshape(e, gate, {1, -1, hc, cfg.n_embd}, name + "_gate_4d");

    // mixed = mean over the streams of xn * sigmoid(gate): flatten the stream axis next to the
    // feature axis and add the hc slices sequentially, exactly as llama.cpp does (bit-exact order).
    auto gated = mul(e, xn, sigmoid(e, gate, name + "_gate_sig"), name + "_gated");
    const auto flat = reshape(e, gated, {1, 1, -1, hc_dim}, name + "_flat");
    std::string mixed = e.add_op("GGML_OP_VIEW",
                                 name + "_s0",
                                 {flat},
                                 3,
                                 {{"view_slice", std::vector<int64_t>{3, 0, cfg.n_embd}}});
    for (int64_t c = 1; c < hc; ++c) {
        const auto s = e.add_op("GGML_OP_VIEW",
                                name + "_s" + std::to_string(c),
                                {flat},
                                3,
                                {{"view_slice", std::vector<int64_t>{3, c * cfg.n_embd, cfg.n_embd}}});
        mixed = add(e, mixed, s, name + "_sum" + std::to_string(c));
    }
    mixed = scale(e, mixed, 1.0f / static_cast<float>(hc), name);

    if (!combined && e.has_weight(prefix + "inject.weight")) {
        e.add_weight(prefix + "inject.weight");
        auto inj =
            e.add_op("GGML_OP_MUL_MAT", name + "_inject_mm", {prefix + "inject.weight", xn_2d});
        inject = scale(e, inj, 1.0f / static_cast<float>(hc), name + "_inject_scaled");
    }

    return {mixed, inject};
}

std::string hc_combine(GraphEmitter& e,
                       const DecoderConfig& cfg,
                       const std::string& residual,
                       const std::string& block_out,
                       const std::string& inject,
                       const std::string& name) {
    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add.
    auto w = sigmoid(e, inject, name + "_sig");
    w = scale(e, w, 2.0f, name + "_w2");
    w = reshape(e, w, {1, -1, cfg.hc_count, 1}, name + "_w4d");

    auto b = reshape(e, block_out, {1, -1, 1, cfg.n_embd}, name + "_b3d");
    b = e.add_op("GGML_OP_REPEAT",
                 name + "_b",
                 {b},
                 0,
                 {{"repeats", std::vector<int64_t>{1, 1, cfg.hc_count, 1}}});
    return add(e, residual, mul(e, b, w, name + "_bw"), name);
}

std::string ple(GraphEmitter& e, const DecoderConfig& cfg, int il, const std::string& hidden) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const int64_t hc = cfg.hc_count;
    const int64_t hc_dim = hc * cfg.n_embd;
    OPENVINO_ASSERT(cfg.has_ple && cfg.ple_n_heads > 0, "[GGUF] qwen4exp PLE layer without ple metadata");

    // Host-computed rows: one per head and token, I32 [n_heads * T] (declared 4-D like every model
    // input; GET_ROWS squeezes it back to 1-D). The plugin fills it with the n-gram XOR-rolling
    // hash (see decoder_runner.cpp); ggml has no int64 and no xor, as llama.cpp notes, so this is
    // an input, not a graph op.
    const std::string rows = "leaf_ple_rows";
    if (!e.has_model_input(rows))
        e.add_input(rows, ov::element::i32, ps({1, 1, 1, -1}));

    // gather then flatten the heads: get_rows lays the head dimension out slowest
    e.add_weight("per_layer_token_embd.weight");
    auto emb = e.add_op("GGML_OP_GET_ROWS", p + "ple_gather", {"per_layer_token_embd.weight", rows});
    emb = reshape(e, emb, {1, 1, -1, cfg.ple_n_heads * cfg.ple_head_dim}, p + "ple_embd");

    // key projects the n-gram embedding onto the full hc-wide width; the value projects a single
    // stream and is broadcast across the streams (llama.cpp build_ple).
    e.add_weight(p + "ple_key.weight");
    auto key = e.add_op("GGML_OP_MUL_MAT", p + "ple_key_mm", {p + "ple_key.weight", emb});
    key = reshape(e, key, {1, -1, hc, cfg.n_embd}, p + "ple_key_3d");
    e.add_weight(p + "ple_value.weight");
    auto value = e.add_op("GGML_OP_MUL_MAT", p + "ple_value_mm", {p + "ple_value.weight", emb});
    value = reshape(e, value, {1, -1, 1, cfg.n_embd}, p + "ple_value_3d");
    value = e.add_op("GGML_OP_REPEAT",
                     p + "ple_value",
                     {value},
                     0,
                     {{"repeats", std::vector<int64_t>{1, 1, hc, 1}}});

    key = grouped_norm(e, cfg, key, p + "ple_norm_key.weight", p + "ple_key_normed");
    auto query = grouped_norm(e, cfg, hidden, p + "ple_norm_query.weight", p + "ple_query_normed");

    // per-stream dot product, then a signed square root before the sigmoid
    auto s = e.add_op("GGML_OP_SUM_ROWS", p + "ple_dot", {mul(e, key, query, p + "ple_kq")});
    s = scale(e, s, 1.0f / std::sqrt(static_cast<float>(cfg.n_embd)), p + "ple_dot_scaled");
    const auto abs_s = e.add_op("GGML_UNARY_OP_ABS", p + "ple_abs", {s});
    const auto clamped = e.add_op("GGML_OP_CLAMP",
                                  p + "ple_clamp",
                                  {abs_s},
                                  0,
                                  {{"clamp_min", 1e-6f}, {"clamp_max", std::numeric_limits<float>::infinity()}});
    const auto mag = e.add_op("GGML_OP_SQRT", p + "ple_mag", {clamped});
    const auto sgn = e.add_op("GGML_UNARY_OP_SGN", p + "ple_sgn", {s});
    auto gate = sigmoid(e, mul(e, sgn, mag, p + "ple_signed_mag"), p + "ple_gate");

    // value broadcast across the streams, scaled by the gate
    auto gated = mul(e, value, reshape(e, gate, {1, -1, hc, 1}, p + "ple_gate_3d"), p + "ple_gated_value");

    const auto normalized = grouped_norm(e, cfg, gated, p + "ple_norm_conv.weight", p + "ple_normed");

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // (llama.cpp avoids ggml_conv_1d_dw, which is documented as unreliable). The conv history is
    // a recurrent state, so a chunked prefill matches a single-shot one.
    const int64_t kern = cfg.ple_conv_kernel;
    const int64_t dil = cfg.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    const std::string cs = "ple_conv_state_l" + std::to_string(il);
    if (!e.has_model_input(cs))
        e.add_input(cs, ov::element::f32, ps({1, 1, hc_dim, hist}));

    auto norm_t = reshape(e, normalized, {1, 1, -1, hc_dim}, p + "ple_norm_2d");
    norm_t = e.add_op("GGML_OP_TRANSPOSE", p + "ple_norm_t", {norm_t});
    auto padded = e.add_op("GGML_OP_CONCAT", p + "ple_padded", {cs, norm_t}, 0, {{"concat_axis", int{0}}});

    auto& graph = *e.graph();
    const auto tail_slice = std::vector<int64_t>{3, -hist, hist};
    const auto cs_out = e.add_op("GGML_OP_VIEW", cs + "_out", {padded}, 3, {{"view_slice", tail_slice}});
    graph.model_output_names.push_back(cs_out);
    graph.recurrent_states.emplace_back(cs, cs_out);

    // each tap k reads (kern-1-k)*dilation positions back; column k of the [kern, hc_dim] kernel
    // is one weight per channel. The kernel is small and its columns are contiguous, so they are
    // sliced at build time into generated weights (the plugin's weight views support whole-axis
    // permutations only, and a generated weight is uploaded once either way).
    // The tap window is [start, start+T) of the [hist+T] padded axis: a fixed start with a dynamic
    // length, expressed as start-anchored + trimmed to the axis end.
    e.add_weight(p + "ple_conv1d.weight");
    const auto& kernel = e.weight_source(p + "ple_conv1d.weight").data;
    OPENVINO_ASSERT(kernel.get_shape().size() == 2 &&
                        kernel.get_shape()[0] == static_cast<size_t>(hc_dim) &&
                        kernel.get_shape()[1] == static_cast<size_t>(kern),
                    "[GGUF] unexpected qwen4exp PLE conv kernel layout");
    const size_t es = kernel.get_element_type().size();
    std::string conv_out;
    for (int64_t k = 0; k < kern; ++k) {
        const std::string wk_name = p + "ple_wk" + std::to_string(k);
        if (!e.has_weight(wk_name)) {
            // Store the column as F32: the CPU element-wise kernels take no F16 second operand.
            ov::Tensor col(ov::element::f32, ov::Shape{static_cast<size_t>(hc_dim)});
            float* out = col.data<float>();
            const auto* src =
                reinterpret_cast<const ov::float16*>(static_cast<const uint8_t*>(kernel.data()) +
                                                     static_cast<size_t>(k) * hc_dim * es);
            for (int64_t c = 0; c < hc_dim; ++c)
                out[c] = static_cast<float>(src[c]);
            e.add_generated_weight(wk_name, col);
        }
        const int64_t start = hist - (kern - 1 - k) * dil;
        // Negative length = start-anchored window trimmed by -len from the axis end: [start, T)
        // of the [hist+T] padded axis (both the converter and the plugin implement this).
        auto shifted = e.add_op("GGML_OP_VIEW",
                                p + "ple_shifted" + std::to_string(k),
                                {padded},
                                3,
                                {{"view_slice", std::vector<int64_t>{3, start, -(hist - start)}}});
        shifted = e.add_op("GGML_OP_TRANSPOSE", p + "ple_shifted_t" + std::to_string(k), {shifted});
        // the shifted view is strided; the CPU kernels need a contiguous operand (llama.cpp
        // wraps the same transpose in ggml_cont)
        shifted = e.add_op("GGML_OP_CONT", p + "ple_shifted_c" + std::to_string(k), {shifted}, 1);
        auto term = mul(e, shifted, wk_name, p + "ple_term" + std::to_string(k));
        conv_out = conv_out.empty() ? term : add(e, conv_out, term, p + "ple_conv_sum" + std::to_string(k));
    }
    conv_out = silu(e, conv_out, p + "ple_conv_silu");
    conv_out = reshape(e, conv_out, {1, -1, hc, cfg.n_embd}, p + "ple_conv_out");

    return add(e, hidden, add(e, gated, conv_out, p + "ple_merge"), p + "ple_out");
}

std::string qwen4exp_layer(GraphEmitter& e,
                           const DecoderConfig& cfg,
                           const KvCachePlan& kv,
                           int il,
                           const std::string& res_hc) {
    const std::string p = "blk." + std::to_string(il) + ".";

    auto current = res_hc;
    if (cfg.layer_has_ple(il))
        current = ple(e, cfg, il, current);

    const auto attn_mix = hc_mix(e, cfg, current, p + "hc_attn_", p + "hc_attn_mix");
    auto cur = attn_mix.first;

    if (cfg.is_recurrent_layer(il)) {
        cur = gated_delta_net(e, cfg, il, cur);
    } else {
        // Dense attention: the GGML emitter has no QSA ops, and at the contexts the GGML device
        // runs the sparse token budget selects every block, so this matches llama.cpp.
        cur = attention(e, cfg, kv, il, cur, /*force_dense=*/true);
    }

    // last layer: crop to the output rows before the per-token tail (llama.cpp crop_before_nextn)
    if (il == cfg.n_layer - 1) {
        cur = e.add_op("GGML_OP_GET_ROWS", p + "attn_out_g", {cur, "inp_out_ids"});
        auto inject = attn_mix.second.empty()
                          ? std::string{}
                          : e.add_op("GGML_OP_GET_ROWS", p + "attn_inject_g", {attn_mix.second, "inp_out_ids"});
        auto res = reshape(e, current, {1, 1, -1, cfg.hc_count * cfg.n_embd}, p + "res_flat");
        res = e.add_op("GGML_OP_GET_ROWS", p + "res_g", {res, "inp_out_ids"});
        res = reshape(e, res, {1, -1, cfg.hc_count, cfg.n_embd}, p + "res_cropped");
        current = inject.empty() ? add(e, res, cur, p + "hc_attn_comb") : hc_combine(e, cfg, res, cur, inject, p + "hc_attn_comb");
    } else if (!attn_mix.second.empty()) {
        current = hc_combine(e, cfg, current, cur, attn_mix.second, p + "hc_attn_comb");
    } else {
        current = add(e, current, cur, p + "hc_attn_comb");
    }

    const auto ffn_mix = hc_mix(e, cfg, current, p + "hc_ffn_", p + "hc_ffn_mix");
    cur = moe_ffn(e, cfg, p, ffn_mix.first);

    if (il == cfg.n_layer - 1) {
        if (ffn_mix.second.empty()) {
            current = add(e, current, cur, p + "hc_ffn_comb");
        } else {
            current = hc_combine(e, cfg, current, cur, ffn_mix.second, p + "hc_ffn_comb");
        }
    } else if (!ffn_mix.second.empty()) {
        current = hc_combine(e, cfg, current, cur, ffn_mix.second, p + "hc_ffn_comb");
    } else {
        current = add(e, current, cur, p + "hc_ffn_comb");
    }
    return current;
}

}  // namespace ov::frontend::gguf::blocks
