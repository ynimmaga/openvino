// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Causal LM decoder (dump_cgraph, optionally DUMP_VLM_DECODER) behind the interface of a stateful
// OpenVINO LLM: input_ids (or inputs_embeds), attention_mask, position_ids, beam_idx -> logits,
// with the KV cache held as state between calls.

#include "decoder_runner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

#include "openvino/core/except.hpp"
#include "sequence_state.hpp"

namespace ov {
namespace ggml_plugin {

namespace {

constexpr uint16_t FP16_NEG_INF = 0xFC00;

// The input recipe kinds the stateful decoder fills.
const std::set<InputKind> DECODER_INPUTS{InputKind::TokenIds,
                                         InputKind::Embeddings,
                                         InputKind::Zeros,
                                         InputKind::Positions,
                                         InputKind::KvIdx,
                                         InputKind::OutIds,
                                         InputKind::CausalMask,
                                         InputKind::AttnTempScale,
                                         InputKind::NgramPleHash,
                                         InputKind::RecurrentStateCopy};

}  // namespace

DecoderRunner::DecoderRunner(std::shared_ptr<GgmlModel> model, const RunnerConfig& config)
    : m_graphs(std::move(model), config, "DecoderRunner", DECODER_INPUTS) {
    const auto& main = m_graphs.main();
    const auto& plan = m_graphs.graphs().front().plan;
    m_vocab = main.logits_size();
    if (const BoundInput* embd = plan.find(InputKind::Embeddings)) {
        m_embeds = true;
        m_hidden = static_cast<size_t>(embd->hidden);
    }
    m_ple = plan.has(InputKind::NgramPleHash);
    m_all_logits = config.all_logits;
    for (const auto& g : m_graphs.graphs()) {
        if (m_all_logits) {
            // A 1-token graph already outputs its only row, so the normal b1 graph qualifies.
            OPENVINO_ASSERT(g.model->output_size() == g.tokens * m_vocab,
                            "[GGML] GGML_ALL_LOGITS=YES requires graphs dumped with ALL_LOGITS=1 (graph has ",
                            g.tokens,
                            " tokens, output_size=",
                            g.model->output_size(),
                            ", expected ",
                            g.tokens * m_vocab,
                            ")");
            if (const BoundInput* oi = g.plan.find(InputKind::OutIds)) {
                OPENVINO_ASSERT(oi->size == g.tokens, "[GGML] GGML_ALL_LOGITS=YES requires out_ids size == n_tokens");
            }
        }
        OPENVINO_ASSERT(g.plan.has(InputKind::Embeddings) == m_embeds,
                        "[GGML] all decoder graphs must take the same input (token ids or embeddings)");
        OPENVINO_ASSERT(!m_embeds || (!g.plan.has(InputKind::TokenIds) && !g.plan.has(InputKind::NgramPleHash)),
                        "[GGML] a decoder taking embeddings cannot also take token ids or n-gram embeddings");
        for (const auto& in : g.plan.inputs()) {
            OPENVINO_ASSERT(in.kind != InputKind::CausalMask || in.type == "f16",
                            "[GGML] DecoderRunner fills f16 attention masks; input ",
                            in.name,
                            " is ",
                            in.type);
        }
    }
    // Padding rows of a partially filled graph write their K/V to the bottom slots, which every
    // window contains; sequence index i lives in slot m_scratch_slots + i (m_scratch_slots is
    // 256-aligned, see below).
    m_recurrent = main.has_recurrent_state();
    if (m_recurrent) {
        bool has_full_single = false;
        for (const auto& g : m_graphs.graphs()) {
            if (g.tokens == 1 && g.n_kv == m_graphs.max_n_kv()) {
                has_full_single = true;
                break;
            }
        }
        OPENVINO_ASSERT(has_full_single,
                        "[GGML] recurrent models require a 1-token graph covering the full context (",
                        m_graphs.max_n_kv(),
                        " slots) for tail tokens and decode");
    }
    // Recurrent models never pad a graph (exact_only=true), so they need no scratch KV slots.
    m_scratch_slots = m_recurrent ? 0 : m_graphs.max_tokens() - 1;
    // Start the sequence on a 256-slot boundary, as llama.cpp starts it at slot 0: flash attention
    // walks the KV in fixed-width blocks, and an unaligned start changes which tokens share a block
    // and with it the rounding (measured: Llama-3.2-1B / Qwen3-4B batch logits differ from
    // llama.cpp at offset 63, match bit for bit at offset 0, 64 or 256).
    constexpr size_t KV_ALIGN = 256;
    m_scratch_slots = (m_scratch_slots + KV_ALIGN - 1) / KV_ALIGN * KV_ALIGN;
    OPENVINO_ASSERT(m_scratch_slots < m_graphs.max_n_kv(),
                    "[GGML] largest graph exceeds the context size: ",
                    m_scratch_slots,
                    " scratch slots (largest bucket - 1, rounded up to ",
                    KV_ALIGN,
                    ") leave no room in ",
                    m_graphs.max_n_kv());
    m_state = {std::make_shared<SequenceState>("ggml_kv_cache", m_cached), nullptr};
}

std::vector<PortDesc> DecoderRunner::inputs() const {
    std::vector<PortDesc> in;
    if (m_embeds) {
        in.push_back({"inputs_embeds", ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(m_hidden)}});
    } else {
        in.push_back({"input_ids", ov::element::i64, ov::PartialShape{-1, -1}});
    }
    in.push_back({"attention_mask", ov::element::i64, ov::PartialShape{-1, -1}});
    in.push_back({"position_ids", ov::element::i64, ov::PartialShape{-1, -1}});
    in.push_back({"beam_idx", ov::element::i32, ov::PartialShape{-1}});
    return in;
}

std::vector<PortDesc> DecoderRunner::outputs() const {
    return {{"logits", ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(m_vocab)}}};
}

std::vector<ov::SoPtr<ov::IVariableState>> DecoderRunner::states() const {
    return {m_state};
}

std::string DecoderRunner::backend_name() const {
    return m_graphs.main().backend_name();
}

void DecoderRunner::warmup() {
    for (const auto& g : m_graphs.graphs()) {
        g.model->warmup();
    }
}

size_t DecoderRunner::kv_capacity() const {
    // Usable KV slots: once a sequence passes this many, slots wrap around the ring
    // (llama.cpp --ctx-shift semantics: the oldest positions are evicted).
    return m_graphs.max_n_kv() - m_scratch_slots;
}

ov::AnyMap DecoderRunner::properties() const {
    // Informational: a hard limit for recurrent models, the visible-window size for the ring.
    return {{"GGML_KV_CAPACITY", static_cast<uint64_t>(kv_capacity())}};
}

void DecoderRunner::forward(const Rows& rows, const GraphSet::Graph& graph) {
    auto& model = graph.model;
    m_active = model;
    const size_t bucket = graph.tokens;
    const size_t chunk = rows.positions.size();
    OPENVINO_ASSERT(!m_recurrent || chunk == bucket,
                    "[GGML] padding rows (",
                    chunk,
                    "/",
                    bucket,
                    ") must not enter recurrent state");

    const size_t U = kv_capacity();
    std::vector<int64_t> slot(bucket, 0);
    for (size_t i = 0; i < chunk; i++) {
        // Ring: positions are absolute, slots wrap once the sequence outgrows the cache.
        slot[i] = static_cast<int64_t>(m_scratch_slots + (rows.first_index + i) % U);
    }
    for (size_t i = chunk; i < bucket; i++) {
        slot[i] = static_cast<int64_t>(i - chunk);
    }
    for (const auto& in : graph.plan.inputs()) {
        switch (in.kind) {
        case InputKind::TokenIds: {
            std::vector<int32_t> tok(bucket, 0);
            for (size_t i = 0; i < chunk; i++) {
                tok[i] = static_cast<int32_t>(rows.tokens[i]);
            }
            model->write_input(in.name, tok.data(), tok.size() * sizeof(int32_t));
            break;
        }
        case InputKind::Embeddings: {
            std::vector<float> embd(bucket * m_hidden, 0.0f);
            std::memcpy(embd.data(), rows.embeds, chunk * m_hidden * sizeof(float));
            model->write_input(in.name, embd.data(), embd.size() * sizeof(float));
            break;
        }
        case InputKind::Zeros:
        case InputKind::RecurrentStateCopy: {
            // An index nothing reads only has to be in range; the one sequence owns recurrent-state row 0.
            const std::vector<uint8_t> zeros(model->input_nbytes(in.name), 0);
            model->write_input(in.name, zeros.data(), zeros.size());
            break;
        }
        case InputKind::Positions: {
            const auto pos = rope_positions(in, rows.positions.data(), chunk, bucket);
            model->write_input(in.name, pos.data(), pos.size() * sizeof(int32_t));
            break;
        }
        case InputKind::AttnTempScale: {
            std::vector<float> scale(in.size, 1.0f);  // padding rows get 1
            for (size_t i = 0; i < chunk && i < scale.size(); i++) {
                scale[i] = attn_temp_scale(in, rows.positions[i]);
            }
            model->write_input(in.name, scale.data(), scale.size() * sizeof(float));
            break;
        }
        case InputKind::NgramPleHash: {
            const auto idx = ngram_ple_rows(in, m_history, rows.first_index, chunk, bucket);
            model->write_input(in.name, idx.data(), idx.size() * sizeof(int32_t));
            break;
        }
        case InputKind::OutIds: {
            if (m_all_logits) {
                // Every row, padding included; infer() copies out only the first `chunk` rows.
                std::vector<int32_t> out_ids(in.size);
                for (size_t i = 0; i < out_ids.size(); i++) {
                    out_ids[i] = static_cast<int32_t>(i);
                }
                model->write_input(in.name, out_ids.data(), out_ids.size() * sizeof(int32_t));
            } else {
                const int32_t out_id = static_cast<int32_t>(chunk) - 1;
                model->write_input(in.name, &out_id, sizeof(out_id));
            }
            break;
        }
        case InputKind::KvIdx:
            model->write_input(in.name, slot.data(), slot.size() * sizeof(int64_t));
            break;
        case InputKind::CausalMask: {
            // Row r (sequence index first_index + r) sees every earlier token the attention mask
            // keeps; a padding row sees only its own scratch slot. Under the ring, only the last U
            // positions keep cells -- older positions are evicted and stay -inf in the freshly
            // initialised buffer. A multi-row chunk that spans the wrap point also overwrites the
            // cells of its own prefix: positions below first + chunk - U are replaced by this
            // chunk's rows BEFORE the compute, so every row of the chunk must mask them too.
            // A sliding-window mask additionally keeps only the last `window` positions visible
            // (llama.cpp STANDARD: p1-p0 >= n_swa is masked; window 0 means full causal). A row
            // sees the intersection [q-U+1, q] ∩ [q-window+1, q]; the lower bounds below compose by max().
            const size_t window = static_cast<size_t>(in.window);
            const size_t chunk_evict = rows.first_index + chunk > U ? rows.first_index + chunk - U : 0;
            std::vector<uint16_t> mask(in.size, FP16_NEG_INF);
            for (size_t r = 0; r < bucket; r++) {
                uint16_t* row = mask.data() + r * graph.n_kv;
                if (r >= chunk) {
                    row[slot[r]] = 0;
                    continue;
                }
                const size_t q = rows.first_index + r;
                const size_t ring_low = q >= U ? q - U + 1 : 0;
                const size_t window_low = window > 0 ? q - std::min(q, window - 1) : 0;
                const size_t c0 = std::max({ring_low, chunk_evict, window_low});
                for (size_t c = c0; c <= q; c++) {
                    if (rows.mask[c] != 0) {
                        row[m_scratch_slots + c % U] = in.alibi ? to_half(-static_cast<float>(q - c)) : 0;
                    }
                }
            }
            model->write_input(in.name, mask.data(), mask.size() * sizeof(uint16_t));
            // GGML_DUMP_MASK=<dir>: write this mask input to <dir>/<leaf id>.bin after each
            // forward (the last forward wins), so a test can compare the replay's mask against
            // llama.cpp's own values (the generator's REF_OUT .inputs).
            if (const char* d = std::getenv("GGML_DUMP_MASK")) {
                std::string p = std::string(d) + "/" + in.name + ".bin";
                if (FILE* f = fopen(p.c_str(), "wb")) {
                    fwrite(mask.data(), sizeof(uint16_t), mask.size(), f);
                    fclose(f);
                }
            }
            break;
        }
        default:
            OPENVINO_THROW("[GGML] DecoderRunner: unexpected input kind ", in.kind_name);
        }
    }
    OPENVINO_ASSERT(model->compute(), "[GGML] decoder compute failed at index ", rows.first_index);
}

void DecoderRunner::infer(const TensorMap& inputs, const TensorMap& outputs) {
    const auto& ids = inputs.at(m_embeds ? "inputs_embeds" : "input_ids");
    const auto& mask = inputs.at("attention_mask");
    const auto ids_shape = ids->get_shape();
    OPENVINO_ASSERT(ids_shape.at(0) == 1,
                    "[GGML] the stateful decoder holds one sequence (batch ",
                    ids_shape.at(0),
                    " requested). For batches, beam search or num_return_sequences > 1, compile with "
                    "GGML_PAGED=YES and use LLMPipeline(compiled_model, tokenizer, SchedulerConfig) or "
                    "ContinuousBatchingPipeline");
    const size_t n_new = ids_shape.at(1);
    const size_t total = mask->get_shape().at(1);
    OPENVINO_ASSERT(n_new > 0 && total >= n_new, "[GGML] attention_mask is shorter than the new tokens");
    const size_t past = total - n_new;
    OPENVINO_ASSERT(past <= m_cached,
                    "[GGML] attention_mask covers ",
                    past,
                    " past tokens but the KV cache holds ",
                    m_cached);
    if (m_recurrent) {
        OPENVINO_ASSERT(past == 0 || past == m_cached,
                        "[GGML] the recurrent state cannot be rewound (",
                        m_cached,
                        " tokens folded in, ",
                        past,
                        " kept); chat history reuse needs the full history re-sent");
        if (past == 0) {
            m_graphs.main().zero_recurrent_state();
        }
    }
    const size_t usable = kv_capacity();
    if (m_recurrent) {
        // Folded recurrent state cannot be evicted from a ring; llama.cpp also cannot serve past
        // the context for these models.
        OPENVINO_ASSERT(total <= usable,
                        "[GGML] sequence length ",
                        total,
                        " exceeds the recurrent artifact's context (",
                        usable,
                        " usable of ",
                        m_graphs.max_n_kv(),
                        " slots); re-dump with a larger n_kv");
    }
    // Non-recurrent: sequences longer than `usable` wrap around the ring (llama.cpp --ctx-shift
    // semantics) -- the oldest positions are evicted and masked out.

    if (auto it = inputs.find("beam_idx"); it != inputs.end() && it->second->get_size() > 0) {
        OPENVINO_ASSERT(it->second->get_size() == 1 && static_cast<const int32_t*>(it->second->data())[0] == 0,
                        "[GGML] the stateful decoder cannot reorder beams; for beam search compile with "
                        "GGML_PAGED=YES and use LLMPipeline(compiled_model, tokenizer, SchedulerConfig)");
    }
    std::vector<int32_t> positions(n_new);
    const auto pos_it = inputs.find("position_ids");
    const bool have_pos = pos_it != inputs.end() && pos_it->second->get_size() == n_new;
    for (size_t i = 0; i < n_new; i++) {
        positions[i] = have_pos ? static_cast<int32_t>(static_cast<const int64_t*>(pos_it->second->data())[i])
                                : static_cast<int32_t>(past + i);
    }

    if (m_ple) {
        if (past == 0) {
            m_history.clear();
        }
        OPENVINO_ASSERT(m_history.size() >= past, "[GGML] the n-gram history is shorter than the kept context");
        m_history.resize(past);
        const auto* new_ids = static_cast<const int64_t*>(ids->data());
        m_history.insert(m_history.end(), new_ids, new_ids + n_new);
    }
    const auto* mask_data = static_cast<const int64_t*>(mask->data());
    auto& logits = outputs.at("logits");
    float* logits_dst = nullptr;
    if (m_all_logits) {
        logits->set_shape({1, n_new, m_vocab});
        logits_dst = static_cast<float*>(logits->data());
    }
    size_t done = 0;
    while (done < n_new) {
        const size_t first = past + done;
        const auto& graph = m_graphs.pick(
            n_new - done,
            [&](size_t rows) {
                // The ring needs at most U slots; once `first` passes U, only the full-width graph
                // (n_kv == max_n_kv) covers the wrapped cells.
                return m_scratch_slots + std::min(first + rows, usable);
            },
            m_recurrent);
        const size_t chunk = std::min(n_new - done, graph.tokens);
        Rows rows;
        rows.first_index = first;
        rows.positions.assign(positions.begin() + done, positions.begin() + done + chunk);
        rows.mask = mask_data;
        if (m_embeds) {
            rows.embeds = static_cast<const float*>(ids->data()) + done * m_hidden;
        } else {
            rows.tokens = static_cast<const int64_t*>(ids->data()) + done;
        }
        forward(rows, graph);
        if (m_all_logits) {
            if (chunk == graph.tokens) {
                graph.model->read_output(logits_dst + done * m_vocab);
            } else {
                // Padded chunk: the graph outputs graph.tokens rows; keep the first `chunk`.
                m_row_logits.resize(graph.model->output_size());
                graph.model->read_output(m_row_logits.data());
                std::memcpy(logits_dst + done * m_vocab, m_row_logits.data(), chunk * m_vocab * sizeof(float));
            }
        }
        done += chunk;
    }
    m_cached = total;

    if (!m_all_logits) {
        // Only the last row's logits are computed, as after GenAI's slice-before-matmul.
        logits->set_shape({1, 1, m_vocab});
        m_active->read_logits(static_cast<float*>(logits->data()));
    }
}

}  // namespace ggml_plugin
}  // namespace ov
