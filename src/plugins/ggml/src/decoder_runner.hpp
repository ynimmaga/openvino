// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "graph_set.hpp"

namespace ov {
namespace ggml_plugin {

using ov::ggml_cgraph_loader::GgmlModel;

class DecoderRunner : public Runner {
public:
    DecoderRunner(std::shared_ptr<GgmlModel> model, const RunnerConfig& config);

    std::vector<PortDesc> inputs() const override;
    std::vector<PortDesc> outputs() const override;
    void infer(const TensorMap& inputs, const TensorMap& outputs) override;
    std::vector<ov::SoPtr<ov::IVariableState>> states() const override;
    std::string backend_name() const override;
    ov::AnyMap properties() const override;
    void warmup() override;

private:
    struct Rows {
        size_t first_index = 0;  // sequence index of the first row; rows are consecutive
        std::vector<int32_t> positions;
        const int64_t* tokens = nullptr;
        const float* embeds = nullptr;
        const int64_t* mask = nullptr;  // attention_mask over the sequence
    };

    void forward(const Rows& rows, const GraphSet::Graph& graph);
    size_t kv_capacity() const;  // usable slots; sequences past this wrap around the ring

    GraphSet m_graphs;
    std::shared_ptr<GgmlModel> m_active;  // graph that ran last (holds the logits)
    bool m_embeds = false;
    size_t m_hidden = 0;
    size_t m_vocab = 0;
    size_t m_scratch_slots = 0;
    size_t m_cached = 0;  // tokens ever sent (absolute length; slots are S + index % kv_capacity)
    // Recurrent layers (Mamba / RWKV / linear attention) fold every token into a state that cannot
    // be rewound: a new sequence zeroes it, and it never sees padding rows.
    bool m_recurrent = false;
    // An "ngram_ple_hash" input (Qwen3.8-Flash-Next) hashes each token with its predecessors, so the
    // runner keeps the sequence's token ids.
    bool m_ple = false;
    std::vector<int64_t> m_history;  // the sequence's token ids so far (n-gram contexts)
    // GGML_ALL_LOGITS: infer() returns logits for every new row (graphs dumped with ALL_LOGITS=1).
    bool m_all_logits = false;
    std::vector<float> m_row_logits;  // scratch for a padded chunk's full output
    ov::SoPtr<ov::IVariableState> m_state;
};

}  // namespace ggml_plugin
}  // namespace ov
