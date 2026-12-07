// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The input recipe kinds this plugin implements. An ov-cgraph artifact gives every per-step graph
// input a recipe (kind + parameters, see ggml-cgraph-generator's dump_cgraph.cpp, which also checks
// each recipe against the values llama.cpp filled in); a runner binds the recipes of its graph once
// (InputPlan) and fills each input by kind. A kind the runner cannot fill, or bad parameters, fail
// at compile time with the leaf and the artifact's producer.

#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "openvino/ggml_cgraph_loader/ggml_model.hpp"

namespace ov {
namespace ggml_plugin {

using ov::ggml_cgraph_loader::GgmlModel;

enum class InputKind {
    TokenIds,            // "token_ids": the rows' token ids (i32)
    Embeddings,          // "embeddings": the rows' input embeddings (f32 [hidden, rows]); params: hidden
    Zeros,               // "zeros": an index the graph reads but whose value does not matter (in range at 0)
    Positions,           // "positions": RoPE positions (i32); params: streams (1, or 4 = M-RoPE, section-major)
    LearnedPositions,    // "learned_positions": rows into a learned positional-embedding table (i32)
    KvIdx,               // "kv_idx": the cache slot each row writes (i64)
    OutIds,              // "out_ids": the rows that produce outputs (i32)
    CausalMask,          // "causal_mask": [n_kv, rows] (f16 / f32); params: window (0 = full), alibi
    BidirMask,           // "bidir_mask": [rows, rows] (f16 / f32); params: window (symmetric, 0 = full), alibi
    AttnTempScale,       // "attn_temp_scale": log(floor((pos + offset) / floor) + 1) * scale + 1 (f32)
    NgramPleHash,        // "ngram_ple_hash": n-gram hashed per-layer embedding rows (i32 [n_heads, rows])
    T5RelPosBucket,      // "t5_rel_pos_bucket": bucketed relative positions (i32 [rows, rows])
    RecurrentStateCopy,  // "recurrent_state_copy": the recurrent-state row of each sequence (i32)
    Image,               // "image": one CHW image tile (f32)
    AudioFeatures,       // "audio_features": log-mel spectrogram (f32 [frames, n_mels])
    EncoderStates,       // "encoder_states": the audio encoder output (f32)
    DitLatent,           // "dit_latent": packed latent tokens (f32); params: channels
    DitContext,          // "dit_context": text-encoder hidden states (f32); params: context
    DitTimestep,         // "dit_timestep": the diffusion timestep (f32)
    DitPe,               // "dit_pe": rotary cos/sin table (f32); params: head_dim
    DitTextMask,         // "dit_text_mask": text-token attention mask (f32 [text, text])
};

/// One graph input bound to its recipe. Only the parameters of `kind` are set.
struct BoundInput {
    InputKind kind;
    std::string kind_name;
    std::string name;       // write_input() key: the input's leaf id
    std::string leaf_name;  // the raw ggml name, for messages
    std::string type;       // ggml type name ("i32", "f16", ...)
    size_t size = 0;        // elements

    int64_t streams = 1;                     // Positions
    int64_t window = 0;                      // CausalMask, BidirMask
    bool alibi = false;                      // CausalMask, BidirMask
    double temp_scale = 0, temp_offset = 0;  // AttnTempScale
    int64_t temp_floor = 0;
    int64_t ngram = 0, per_gram = 0, n_heads = 0, eos = 0;  // NgramPleHash
    std::vector<uint64_t> multipliers, offsets, vocab;
    int64_t n_buckets = 0, max_distance = 0;          // T5RelPosBucket
    int64_t hidden = 0;                               // Embeddings
    int64_t channels = 0, context = 0, head_dim = 0;  // DitLatent, DitContext, DitPe
};

/// The recipes of one graph, bound and validated for a runner that can fill `allowed`.
class InputPlan {
public:
    InputPlan() = default;
    InputPlan(const GgmlModel& model, const std::string& runner, const std::set<InputKind>& allowed);

    const std::vector<BoundInput>& inputs() const {
        return m_inputs;
    }
    /// The first input of `kind`, or nullptr.
    const BoundInput* find(InputKind kind) const;
    /// The input of `kind`; throws if the graph has none.
    const BoundInput& require(InputKind kind) const;
    bool has(InputKind kind) const {
        return find(kind) != nullptr;
    }

private:
    std::string m_runner;
    std::vector<BoundInput> m_inputs;
};

/// llama.cpp's llm_graph_input_attn_temp: the attention temperature of a row at `pos`.
float attn_temp_scale(const BoundInput& in, int32_t pos);

/// RoPE positions of `rows` tokens in a graph of `bucket` rows; padding rows get 0. M-RoPE text
/// tokens get [p, p, p, 0], section-major, as llama.cpp fills them.
std::vector<int32_t> rope_positions(const BoundInput& in, const int32_t* pos, size_t rows, size_t bucket);

/// llama.cpp's llm_graph_input_ple::set_input: per row, hash the token at sequence index
/// first + i with its predecessors in `history` (an EOS, or the start of the sequence, cuts the
/// context) for each n-gram size and head. Returns [n_heads, bucket] row indices.
std::vector<int32_t> ngram_ple_rows(const BoundInput& in,
                                    const std::vector<int64_t>& history,
                                    size_t first,
                                    size_t rows,
                                    size_t bucket);

/// llama.cpp's llama_relative_position_bucket(x, y, n_buckets, bidirectional = true).
int32_t t5_rel_pos_bucket(const BoundInput& in, int32_t x, int32_t y);

}  // namespace ggml_plugin
}  // namespace ov
