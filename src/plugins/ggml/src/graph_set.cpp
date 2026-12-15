// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "graph_set.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>

#include "openvino/core/except.hpp"

namespace ov {
namespace ggml_plugin {

size_t GraphSet::rows_of(const GgmlModel& model) {
    const size_t tokens = model.input_size("inp_tokens");
    return tokens ? tokens : model.input_size("inp_pos");
}

size_t GraphSet::positions_per_token(const GgmlModel& model) {
    const size_t rows = rows_of(model), pos = model.input_size("inp_pos");
    return rows && pos ? pos / rows : 0;
}

GraphSet::GraphSet(std::shared_ptr<GgmlModel> main, const RunnerConfig& config) {
    const size_t main_tokens = rows_of(*main);
    const size_t main_n_kv = main->context_size();
    OPENVINO_ASSERT(main_n_kv > 0, "[GGML] decoder graph reports no context size");
    m_graphs.push_back({main_tokens, main_n_kv, std::move(main)});
    const bool recurrent = m_graphs.front().model->has_recurrent_state();
    // Recurrent models take bucket graphs too, but only the stateful runner uses them: it feeds a
    // bucket only whole chunks, so no padding row enters a recurrent state (the paged runner packs
    // rows from several sequences and keeps the 1-token graphs). A partial prompt remainder then
    // falls to the smaller bucket sizes: recurrent buckets also halve down to 2, so a remainder
    // decomposes into at most log2(bucket) passes instead of one-token steps.
    std::vector<size_t> bucket_sizes = (recurrent && config.paged) ? std::vector<size_t>{} : config.prefill_buckets;
    if (recurrent && !config.paged && !bucket_sizes.empty()) {
        for (size_t tokens = bucket_sizes.back() / 2; tokens >= 2; tokens /= 2) {
            bucket_sizes.push_back(tokens);
        }
    }
    for (size_t tokens : bucket_sizes) {
        // The paged runner packs at most one KV block of rows per pass and samples any of them.
        if (config.paged) {
            tokens = std::min<size_t>(tokens, 32);
        }
        const bool emitted = std::any_of(m_graphs.begin(), m_graphs.end(), [&](const Graph& g) {
            return g.tokens == tokens;
        });
        if (emitted || tokens >= main_n_kv) {
            continue;
        }
        const GraphShape shape{tokens, main_n_kv, config.paged ? tokens : 1};
        auto model = GgmlModel::from_gguf(m_graphs.front().model, shape);
        m_graphs.push_back({rows_of(*model), model->context_size(), std::move(model)});
    }

    // A decode step attends over its graph's whole window, so the step graph also comes in windows
    // of 512, 1024, ... slots below the context: views of the first slots of the same cache, used
    // while a sequence fits in them. Prefill passes are dominated by the matmuls and keep the full
    // window. GGML_NO_KV_WINDOWS=1 (debugging) emits the full window only.
    if (!std::getenv("GGML_NO_KV_WINDOWS")) {
        for (size_t window = 512; window < main_n_kv; window *= 2) {
            const GraphShape shape{main_tokens, window, main_tokens};
            auto model = GgmlModel::from_gguf(m_graphs.front().model, shape);
            m_graphs.push_back({rows_of(*model), model->context_size(), std::move(model)});
        }
    }

    // Attention temperature: the constants live in the GGUF for Mistral-3 and DeepSeek-2; Llama-4 hard-codes them.
    if (m_graphs.front().model->input_size("inp_attn_scale") > 0) {
        const GgmlModel& m = *m_graphs.front().model;
        std::string arch;
        m.gguf_meta_str("general.architecture", arch);
        if (arch == "llama4") {
            m_temp_scale = 0.1f, m_temp_offset = 1.0f, m_temp_floor = 8192;
        } else {
            m.gguf_meta_f32(arch + ".attention.temperature_scale", m_temp_scale);
            m_temp_offset = 0.0f;
            const char* floor_key = arch == "mistral3" ? ".rope.scaling.original_context_length" : ".attention.temperature_length";
            m.gguf_meta_i32(arch + floor_key, m_temp_floor);
        }
        OPENVINO_ASSERT(m_temp_scale != 0.0f && m_temp_floor > 0,
                        "[GGML] the graph takes an attention temperature input, but the model's GGUF gives no scale/length for ",
                        arch);
    }
}

void GraphSet::write_attn_scale(GgmlModel& model, const std::vector<int32_t>& positions) const {
    if (m_temp_scale == 0.0f || model.input_size("inp_attn_scale") == 0) {
        return;
    }
    std::vector<float> scale(model.input_size("inp_attn_scale"), 1.0f);
    for (size_t i = 0; i < positions.size() && i < scale.size(); i++) {
        const float steps = std::floor((static_cast<float>(positions[i]) + m_temp_offset) / static_cast<float>(m_temp_floor));
        scale[i] = std::log(steps + 1.0f) * m_temp_scale + 1.0f;
    }
    model.write_input("inp_attn_scale", scale.data(), scale.size() * sizeof(float));
}

size_t GraphSet::max_tokens() const {
    size_t m = 0;
    for (const auto& g : m_graphs) {
        m = std::max(m, g.tokens);
    }
    return m;
}

const GraphSet::Graph& GraphSet::pick(size_t remaining,
                                      const std::function<size_t(size_t rows)>& slots_needed,
                                      bool whole_chunks) const {
    std::set<size_t> token_counts;
    for (const auto& g : m_graphs) {
        token_counts.insert(g.tokens);
    }
    // With whole_chunks (recurrent models) a graph may take only its full token count: a partial
    // chunk's padding rows would enter a recurrent state. The 1-token step graph always qualifies.
    auto t = token_counts.lower_bound(remaining);
    const size_t preferred = whole_chunks ? (t != token_counts.begin() ? *std::prev(t) : 1)
                                          : (t != token_counts.end() ? *t : *token_counts.rbegin());
    // A token count may only exist for small windows; fall back to fewer rows per pass then.
    size_t need = 0;
    for (auto it = token_counts.rbegin(); it != token_counts.rend(); ++it) {
        if (*it > preferred) {
            continue;
        }
        need = slots_needed(std::min(remaining, *it));
        const Graph* best = nullptr;
        for (const auto& g : m_graphs) {
            if (g.tokens == *it && g.n_kv >= need && (!best || g.n_kv < best->n_kv)) {
                best = &g;
            }
        }
        if (best) {
            return *best;
        }
    }
    OPENVINO_THROW("[GGML] ", need, " KV slots are needed but no graph covers them; compile with a larger GGML_CONTEXT_SIZE");
}

}  // namespace ggml_plugin
}  // namespace ov
