// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "encoder_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>

#include "openvino/core/except.hpp"

namespace ov {
namespace ggml_plugin {

namespace {

// The input recipe kinds the encoder fills.
const std::set<InputKind> ENCODER_INPUTS{InputKind::TokenIds,
                                         InputKind::Positions,
                                         InputKind::LearnedPositions,
                                         InputKind::OutIds,
                                         InputKind::BidirMask,
                                         InputKind::T5RelPosBucket};

}  // namespace

EncoderRunner::EncoderRunner(std::shared_ptr<GgmlModel> model, const RunnerConfig& config) {
    auto add = [&](std::shared_ptr<GgmlModel> m) {
        InputPlan plan(*m, "EncoderRunner", ENCODER_INPUTS);
        const size_t tokens = plan.require(InputKind::TokenIds).size;
        for (const auto& in : plan.inputs()) {
            OPENVINO_ASSERT(in.kind != InputKind::Positions || in.streams == 1,
                            "[GGML] EncoderRunner fills one position per token; input ",
                            in.name,
                            " has ",
                            in.streams,
                            " streams");
            OPENVINO_ASSERT(in.kind != InputKind::BidirMask || in.size == tokens * tokens,
                            "[GGML] EncoderRunner: mask ",
                            in.name,
                            " is not tokens x tokens");
        }
        m_graphs.push_back({tokens, std::move(m), std::move(plan)});
    };
    add(model);
    for (const auto& path : config.buckets) {
        add(GgmlModel::from_cgraph(path.string(), model));
    }
    std::sort(m_graphs.begin(), m_graphs.end(), [](const Graph& a, const Graph& b) {
        return a.tokens < b.tokens;
    });
    const auto& g = m_graphs.front();
    // Per-token hidden states fill [tokens, hidden]; a classifier head leaves fewer values than tokens.
    m_per_token = g.model->output_size() >= g.tokens && g.model->output_size() % g.tokens == 0;
    m_out_per_seq = m_per_token ? g.model->output_size() / g.tokens : g.model->output_size();
    for (const auto& other : m_graphs) {
        OPENVINO_ASSERT(m_per_token ? other.model->output_size() == other.tokens * m_out_per_seq
                                    : other.model->output_size() == m_out_per_seq,
                        "[GGML] encoder graphs disagree on the output size");
    }
}

std::vector<PortDesc> EncoderRunner::inputs() const {
    return {{"input_ids", ov::element::i64, ov::PartialShape{-1, -1}},
            {"attention_mask", ov::element::i64, ov::PartialShape{-1, -1}},
            {"token_type_ids", ov::element::i64, ov::PartialShape{-1, -1}}};
}

std::vector<PortDesc> EncoderRunner::outputs() const {
    const auto n = static_cast<int64_t>(m_out_per_seq);
    if (m_per_token) {
        return {{"last_hidden_state", ov::element::f32, ov::PartialShape{-1, -1, n}}};
    }
    return {{"logits", ov::element::f32, ov::PartialShape{-1, n}}};
}

std::string EncoderRunner::backend_name() const {
    return m_graphs.front().model->backend_name();
}

void EncoderRunner::warmup() {
    for (const auto& g : m_graphs) {
        g.model->warmup();
    }
}

void EncoderRunner::infer(const TensorMap& inputs, const TensorMap& outputs) {
    const auto shape = inputs.at("input_ids")->get_shape();
    OPENVINO_ASSERT(shape.size() == 2, "[GGML] encoder input_ids must be [batch, seq]");
    const size_t batch = shape[0], seq = shape[1];
    const auto* ids = inputs.at("input_ids")->data<int64_t>();
    const auto* attn = inputs.at("attention_mask")->data<int64_t>();

    const auto it = std::find_if(m_graphs.begin(), m_graphs.end(), [&](const Graph& g) {
        return g.tokens >= seq;
    });
    OPENVINO_ASSERT(it != m_graphs.end(),
                    "[GGML] sequence of ",
                    seq,
                    " tokens exceeds the encoder graphs (largest: ",
                    m_graphs.back().tokens,
                    "); re-dump with a larger N_TOKENS or add GGML_BUCKETS");
    auto& model = *it->model;
    const auto& plan = it->plan;
    const size_t n = it->tokens;

    auto& out = outputs.at(m_per_token ? "last_hidden_state" : "logits");
    if (m_per_token) {
        out->set_shape({batch, seq, m_out_per_seq});
    } else {
        out->set_shape({batch, m_out_per_seq});
    }
    auto* dst = out->data<float>();

    std::vector<int32_t> tok(n), pos(n);
    std::vector<float> mask_f(n * n);
    std::vector<uint16_t> mask_h(n * n);
    std::vector<float> hidden(model.output_size());
    for (size_t b = 0; b < batch; b++) {
        const int64_t* row_ids = ids + b * seq;
        const int64_t* row_attn = attn + b * seq;
        // Positions count real tokens only, so a left-padded row starts at 0 like an unpadded one.
        int32_t next_pos = 0;
        std::vector<bool> real(n);
        for (size_t i = 0; i < n; i++) {
            real[i] = i < seq && row_attn[i] != 0;
            tok[i] = i < seq ? static_cast<int32_t>(row_ids[i]) : 0;
            pos[i] = real[i] ? next_pos++ : 0;
        }
        for (const auto& in : plan.inputs()) {
            switch (in.kind) {
            case InputKind::TokenIds:
                model.write_input(in.name, tok.data(), tok.size() * sizeof(int32_t));
                break;
            case InputKind::Positions:
            case InputKind::LearnedPositions:
                model.write_input(in.name, pos.data(), pos.size() * sizeof(int32_t));
                break;
            case InputKind::OutIds: {
                std::vector<int32_t> out_ids(in.size);
                for (size_t i = 0; i < out_ids.size(); i++) {
                    out_ids[i] = static_cast<int32_t>(i);
                }
                model.write_input(in.name, out_ids.data(), out_ids.size() * sizeof(int32_t));
                break;
            }
            case InputKind::T5RelPosBucket: {
                std::vector<int32_t> bucket(n * n);
                for (size_t j = 0; j < n; j++) {
                    for (size_t i = 0; i < n; i++) {
                        bucket[j * n + i] = t5_rel_pos_bucket(in, pos[i], pos[j]);
                    }
                }
                model.write_input(in.name, bucket.data(), bucket.size() * sizeof(int32_t));
                break;
            }
            case InputKind::BidirMask: {
                // Row q (a query) sees key k when both are real tokens; any other row sees only itself, so a
                // padded row never softmaxes over nothing. A local-attention layer's mask also hides keys
                // beyond llama.cpp's symmetric window, |q - k| <= window / 2. ALiBi models (Jina-BERT v2)
                // carry the distance penalty in the mask: -|pos_q - pos_k|.
                for (size_t q = 0; q < n; q++) {
                    for (size_t k = 0; k < n; k++) {
                        const auto dist = std::abs(static_cast<int64_t>(q) - static_cast<int64_t>(k));
                        const bool in_window = in.window <= 0 || dist <= in.window / 2;
                        const float bias = in.alibi ? -static_cast<float>(std::abs(pos[q] - pos[k])) : 0.0f;
                        mask_f[q * n + k] = (real[q] ? real[k] && in_window : k == q) ? bias : -INFINITY;
                    }
                }
                if (in.type == "f16") {
                    std::transform(mask_f.begin(), mask_f.end(), mask_h.begin(), [](float v) {
                        return to_half(v);
                    });
                    model.write_input(in.name, mask_h.data(), mask_h.size() * sizeof(uint16_t));
                } else {
                    model.write_input(in.name, mask_f.data(), mask_f.size() * sizeof(float));
                }
                break;
            }
            default:
                OPENVINO_THROW("[GGML] EncoderRunner: unexpected input kind ", in.kind_name);
            }
        }
        OPENVINO_ASSERT(model.compute(), "[GGML] encoder compute failed");
        model.read_output(hidden.data());
        if (m_per_token) {
            std::copy_n(hidden.data(), seq * m_out_per_seq, dst + b * seq * m_out_per_seq);
        } else {
            std::copy_n(hidden.data(), m_out_per_seq, dst + b * m_out_per_seq);
        }
    }
}

}  // namespace ggml_plugin
}  // namespace ov
