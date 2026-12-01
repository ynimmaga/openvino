// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// EXPERIMENTAL. Executes a GGUF model on a ggml backend (Vulkan, CPU, CUDA, Metal, ...).
//
// The graph comes from the GGUF frontend's native builder (frontend::gguf::build_graph), which
// describes the model in the GGML op vocabulary; from_gguf() emits it as a ggml graph for one
// static shape (tokens per pass, KV slots, logits rows). Nothing is dumped offline and llama.cpp
// is not involved.
//
// LAYERING: the GGML plugin is the only place ggml appears; it links ggml statically.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct ggml_tensor;

namespace ov {
namespace frontend {
namespace gguf {
struct GgufGraph;
}  // namespace gguf
}  // namespace frontend

namespace ggml_plugin {

/// A graph input that a runner did not claim.
struct UnboundInputInfo {
    std::string id;
    std::string name;
    std::vector<std::string> aliases;
    int64_t ne[4] = {1, 1, 1, 1};
};

/// The static shape a graph is emitted for.
struct GraphShape {
    size_t tokens = 1;   // rows per forward pass
    size_t n_kv = 0;     // KV slots attention spans; 0 = the model default, min(context_length, 4096)
    size_t outputs = 1;  // rows that produce logits (inp_out_ids); at most `tokens`
};

/// A GGUF model built into a ggml graph, ready to execute on a ggml backend.
///
/// Owns the ggml contexts and the weight/graph buffers. `externals()` exposes the graph inputs
/// (tokens, positions, KV write index, attention mask) and the KV caches, which persist across
/// compute() calls so a generate loop can step the model.
class GgmlModel {
public:
    /// Emit `graph` for `shape` on a ggml backend (empty name: GPU, else integrated GPU, else CPU),
    /// uploading the weights from `gguf_path`. The graph inputs keep the builder's names
    /// (inp_tokens / inp_pos / inp_out_ids / inp_kv_idx / self_kq_mask(_swa) / cache_k_l* /
    /// cache_v_l*), with the types and layouts llama.cpp gives them.
    static std::shared_ptr<GgmlModel> from_gguf(const std::shared_ptr<const ov::frontend::gguf::GgufGraph>& graph,
                                                const std::string& gguf_path,
                                                const std::string& backend_name,
                                                const GraphShape& shape);

    /// How a graph built over `base` treats the KV / state caches.
    enum class CacheMode {
        Shared,  // bind matching caches to base's (same device buffer, no copying)
        Fresh,   // allocate this graph's own caches; the weights are still shared
    };

    /// Another graph of base's model -- e.g. a different token count or context size -- reusing
    /// `base`'s backend and uploaded weights. With CacheMode::Shared a cache of matching name and type
    /// binds to base's cache, or to a view of its first slots when this graph spans fewer KV slots
    /// (slots are rows of the cache, [row, n_kv]); the graphs then read and write one cache with no
    /// copying. Use Shared only when the graphs are steps of one sequence; with CacheMode::Fresh
    /// every cache is this graph's own, so concurrent requests never write into one buffer.
    static std::shared_ptr<GgmlModel> from_gguf(const std::shared_ptr<GgmlModel>& base,
                                                const GraphShape& shape,
                                                CacheMode cache_mode = CacheMode::Shared);

    ~GgmlModel();

    /// The builder graph this model was emitted from; other shapes are emitted from it again.
    const std::shared_ptr<const ov::frontend::gguf::GgufGraph>& graph() const;

    /// True when attention applies ALiBi (a flash-attention or softmax node with max_bias > 0). The
    /// KQ mask must then carry -|query_pos - key_pos| in its visible slots instead of 0, as
    /// llama.cpp fills it; the kernel scales that by a per-head slope.
    bool uses_alibi() const;

    /// Copy `n` KV cache slots from `src` to `dst` in every "cache_*" tensor whose second dimension
    /// is the slot axis (llama.cpp's K/V layout, [row, n_kv]). Used to fork a sequence's KV.
    void copy_cache_slots(size_t src, size_t dst, size_t n);

    /// Zero every "cache_*" tensor whose name starts with `prefix`. Returns how many tensors were zeroed.
    size_t zero_caches(const std::string& prefix);

    /// Recurrent state (Mamba conv/ssm, RWKV, ...) is folded from every token and cannot be rewound.
    bool has_recurrent_state() const;
    /// Zero all of it, to start a new sequence.
    void zero_recurrent_state();

    /// KV slots the graph was built for.
    size_t context_size() const;

    /// Where the graph came from (architecture, shape), for diagnostics.
    const std::string& description() const;

    /// Run one forward pass. Inputs must already be written via write_input().
    bool compute();

    /// Copy `bytes` into the named graph input. Returns false if there is no such input --
    /// architectures differ in which of inp_tokens / inp_pos / inp_kv_idx / self_kq_mask they
    /// declare, so callers write opportunistically rather than assuming a fixed set.
    bool write_input(const std::string& name, const void* data, size_t bytes);

    /// Element count of a graph input, for sizing a mask or position buffer.
    size_t input_size(const std::string& name) const;

    /// Sliding-window width of the attention-mask input `name`, from the GGUF metadata.
    /// 0 means full causal (no SWA).
    int mask_window(const std::string& name) const;

    /// Names of the graph inputs and KV caches.
    std::vector<std::string> input_names() const;

    /// Return every graph input whose tensor is not matched by any name in `claimed_names`.
    std::vector<UnboundInputInfo> find_unbound_inputs(const std::set<std::string>& claimed_names) const;

    /// Vocabulary size, i.e. the length of one logits row.
    size_t logits_size() const;

    /// Copy the first logits row out after compute(). `out` must hold logits_size() floats.
    void read_logits(float* out) const;

    /// Total elements in the output (outputs x vocabulary), and a copy of all of them.
    size_t output_size() const;
    void read_output(float* out) const;

    /// Graph inputs and KV caches as raw ggml handles, for callers that do link ggml.
    const std::map<std::string, ggml_tensor*>& externals() const;

    /// Byte size of a named external tensor (input or KV cache). 0 if there is no such name.
    size_t input_nbytes(const std::string& name) const;

    /// Copy `bytes` out of a named external tensor -- the read counterpart of write_input().
    bool read_input(const std::string& name, void* dst, size_t bytes) const;

    /// Read a GGUF metadata key from the .gguf this model was built from.
    bool gguf_meta_i32(const std::string& key, int32_t& out) const;
    bool gguf_meta_f32(const std::string& key, float& out) const;
    bool gguf_meta_str(const std::string& key, std::string& out) const;
    bool gguf_meta_f32_array(const std::string& key, std::vector<float>& out) const;
    bool gguf_meta_u64_array(const std::string& key, std::vector<uint64_t>& out) const;

    /// The logits tensor produced by the graph.
    ggml_tensor* logits() const;

    size_t node_count() const;
    std::string backend_name() const;

    /// Internal state, defined only in ggml_model_impl.hpp.
    struct Impl;

private:
    GgmlModel();
    std::unique_ptr<Impl> m_impl;
};

}  // namespace ggml_plugin
}  // namespace ov
