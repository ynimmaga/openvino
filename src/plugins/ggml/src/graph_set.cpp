// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "graph_set.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "openvino/core/except.hpp"

namespace ov {
namespace ggml_plugin {

GraphSet::GraphSet(std::shared_ptr<GgmlModel> main,
                   const RunnerConfig& config,
                   const std::string& runner,
                   const std::set<InputKind>& allowed) {
    const size_t main_tokens = main->token_count();
    const size_t main_n_kv = main->context_size();
    OPENVINO_ASSERT(main_tokens > 0, "[GGML] decoder artifact reports no token count");
    OPENVINO_ASSERT(main_n_kv > 0, "[GGML] decoder artifact reports no context size");
    InputPlan main_plan(*main, runner, allowed);
    m_graphs.push_back({main_tokens, main_n_kv, std::move(main), std::move(main_plan)});
    for (const auto& path : config.buckets) {
        auto model = GgmlModel::from_cgraph(path.string(), m_graphs.front().model);
        Graph g{model->token_count(), model->context_size(), model, InputPlan(*model, runner, allowed)};
        OPENVINO_ASSERT(g.tokens > 0, "[GGML] ", path, " reports no token count");
        OPENVINO_ASSERT(g.n_kv > 0, "[GGML] ", path, " reports no context size");
        OPENVINO_ASSERT(g.n_kv <= main_n_kv,
                        "[GGML] ",
                        path,
                        " has n_kv ",
                        g.n_kv,
                        " > the main artifact's ",
                        main_n_kv,
                        ": the main artifact must be the largest window (it owns the KV cache)");
        OPENVINO_ASSERT(model->logits_size() == m_graphs.front().model->logits_size(),
                        "[GGML] all graphs must share one vocabulary");
        // The graphs share the main artifact's KV cache, so they must rotate Q/K with the same RoPE
        // factors. LongRoPE models (Phi-3/Phi-4) bind rope_factors_long or _short by the dump's
        // llama.cpp context size, so a small window dumped with its own n_kv as context can differ.
        const auto& main_rope = m_graphs.front().model->rope_factor_weights();
        const auto& rope = model->rope_factor_weights();
        if (rope != main_rope) {
            const auto join = [](const std::set<std::string>& s) {
                std::string r;
                for (const auto& n : s) {
                    r += (r.empty() ? "" : ", ") + n;
                }
                return r.empty() ? std::string("(none)") : r;
            };
            OPENVINO_THROW("[GGML] ",
                           path,
                           " binds RoPE factor weights [",
                           join(rope),
                           "] but the main artifact binds [",
                           join(main_rope),
                           "]; both share one KV cache. Re-export the window with N_CTX set to the "
                           "same context size used to export the main artifact.");
        }
        m_graphs.push_back(std::move(g));
    }
    // The runners write `tokens` mask rows of stride n_kv; refuse a mask too small for that
    // (e.g. a NO_FILL reference dump, whose masks are only the occupancy padded to 256 wide).
    for (const auto& g : m_graphs) {
        for (const auto& in : g.plan.inputs()) {
            OPENVINO_ASSERT(in.kind != InputKind::CausalMask || in.size / g.n_kv >= g.tokens,
                            "[GGML] ",
                            runner,
                            ": attention mask ",
                            in.name,
                            " has ",
                            in.size,
                            " elements, fewer than tokens x n_kv = ",
                            g.tokens,
                            " x ",
                            g.n_kv,
                            " [producer: ",
                            g.model->producer().summary(),
                            "]");
        }
    }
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
                                      bool exact_only) const {
    std::set<size_t> token_counts;
    for (const auto& g : m_graphs) {
        if (!exact_only || g.tokens <= remaining) {
            token_counts.insert(g.tokens);
        }
    }
    OPENVINO_ASSERT(!token_counts.empty(),
                    "[GGML] no graph with <= ",
                    remaining,
                    " rows is available for an exact-fill pass");
    size_t preferred = 0;
    if (exact_only) {
        preferred = *token_counts.rbegin();
    } else {
        auto t = token_counts.lower_bound(remaining);
        preferred = t != token_counts.end() ? *t : *token_counts.rbegin();
    }
    // A token count may only be dumped for small windows; fall back to fewer rows per pass then.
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
    OPENVINO_THROW("[GGML] ", need, " KV slots are needed but no graph covers them; re-dump with a larger n_kv");
}

}  // namespace ggml_plugin
}  // namespace ov
