// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// EXPERIMENTAL. Executes a GGUF model on a ggml backend (Vulkan, CPU, CUDA, Metal, ...) from a
// graph topology dumped offline from llama.cpp.
//
// The topology is captured once, offline, by the dump_cgraph tool into an "ov-cgraph-v2"
// artifact; from_cgraph() replays it op by op against ggml tensors. llama.cpp is a BUILD-TIME
// tool only and never enters the runtime -- the executor here links ggml alone.
//
// LAYERING: this component is the only place ggml appears. Build it with
// -DENABLE_GGML_CGRAPH_LOADER=ON; it is OFF by default.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/ggml_cgraph_loader/visibility.hpp"

struct ggml_tensor;
struct ggml_context;
struct ggml_cgraph;

namespace ov {
namespace ggml_cgraph_loader {

/// A backend buffer (weights, KV caches and inputs, or the graph's compute buffer) could not be
/// allocated. The GGML plugin catches it to compile the model on the CPU backend instead.
class OutOfMemory : public ov::Exception {
public:
    explicit OutOfMemory(const std::string& what) : ov::Exception(what) {}
};

/// Producer metadata recorded in an "ov-cgraph-v2" artifact.
struct ProducerInfo {
    std::string project;
    std::string commit;
    std::string ggml_version;
    std::string generator_commit;
    std::map<std::string, std::string> flags;

    std::string summary() const {
        if (project.empty()) {
            return "unknown producer";
        }
        std::string s = project + "@" + commit + " (ggml " + ggml_version;
        if (!generator_commit.empty()) {
            s += ", generator@" + generator_commit;
        }
        s += ")";
        return s;
    }
};

/// How a per-step graph input must be filled, from the artifact's "input_recipes". `kind` names the
/// rule (e.g. "positions", "causal_mask"); `params_json` is that kind's parameters as a JSON
/// object, interpreted by whoever implements the kind. The input is written by `leaf_id`.
struct InputRecipe {
    std::string leaf_id;
    std::string leaf_name;  // the raw ggml name, for messages only (not unique)
    std::string kind;
    std::string params_json;
    std::string type;  // ggml type name of the input tensor ("i32", "f16", ...)
    int64_t ne[4] = {1, 1, 1, 1};
};

/// A GGUF model built into a ggml graph, ready to execute on a ggml backend.
///
/// Owns the ggml contexts and the weight/graph buffers. `externals()` exposes the graph inputs
/// (tokens, positions, KV write index, attention mask) and the KV caches, which persist across
/// compute() calls so a generate loop can step the model.
class OV_GGML_CGRAPH_LOADER_API GgmlModel {
public:
    /// Build from a dumped llama.cpp cgraph artifact ("ov-cgraph-v1", produced offline by the
    /// dump_cgraph tool) plus the .gguf the weights live in. llama.cpp is NOT needed at runtime.
    ///
    /// The artifact is shape-static: n_tokens and n_kv were baked in when it was dumped, so one
    /// artifact serves one configuration. Every per-step graph input carries an input recipe
    /// (input_recipes()) and is written by its leaf id; an artifact with an input that has no
    /// recipe is rejected.
    static std::shared_ptr<GgmlModel> from_cgraph(const std::string& cgraph_json,
                                                  const std::string& gguf_path,
                                                  const std::string& backend_name = "",
                                                  int n_threads = 0);

    /// How a graph built over `base` treats the KV / state caches.
    enum class CacheMode {
        Shared,  // bind matching caches to base's (same device buffer, no copying)
        Fresh,   // allocate this graph's own caches; the weights are still shared
    };

    /// Another graph over the same model -- e.g. a different token count or context size -- reusing
    /// `base`'s backend and uploaded weights. With CacheMode::Shared a "cache_*" leaf of matching
    /// name and type binds to base's cache, or to a view of its first slots when this graph was
    /// dumped for a smaller n_kv (slots are rows of the cache, [row, n_kv]); the graphs then read
    /// and write one cache with no copying. Use Shared only when the graphs are steps of one
    /// sequence; with CacheMode::Fresh every cache is this graph's own, so concurrent compiled
    /// models never write into one buffer (e.g. whisper's cross-attention cache, which is a
    /// separate host-round-tripped copy of the decoder's).
    static std::shared_ptr<GgmlModel> from_cgraph(const std::string& cgraph_json,
                                                  const std::shared_ptr<GgmlModel>& base,
                                                  CacheMode cache_mode = CacheMode::Shared);

    ~GgmlModel();

    /// One recipe per per-step graph input, in the artifact's order.
    const std::vector<InputRecipe>& input_recipes() const;

    /// Copy `n` KV cache slots from `src` to `dst` in every "cache_*" tensor whose second dimension
    /// is the slot axis (llama.cpp's K/V layout, [row, n_kv]). Used to fork a sequence's KV.
    void copy_cache_slots(size_t src, size_t dst, size_t n);

    /// Zero every "cache_*" tensor whose name starts with `prefix` (e.g. "cache_r_", "cache_s_":
    /// the recurrent state of Mamba / RWKV layers, which a new sequence must start from zero).
    /// Returns how many tensors were zeroed.
    size_t zero_caches(const std::string& prefix);

    /// Recurrent state (Mamba conv/ssm, RWKV, ...) is folded from every token and cannot be rewound.
    bool has_recurrent_state() const;
    /// True when `name` is a persistent cache or recurrent state leaf owned by this model.
    bool is_persistent_state(const std::string& name) const;
    /// Zero all of it, to start a new sequence.
    void zero_recurrent_state();
    /// Copy all of it to / from host memory, to switch between sequences.
    void save_recurrent_state(std::vector<uint8_t>& dst) const;
    void load_recurrent_state(const std::vector<uint8_t>& src);

    /// Named results besides the last node: nodes the artifact flags "is_output" (e.g. whisper's
    /// cross-attention scores). They are kept intact through compute(); f32 only.
    std::vector<std::string> output_names() const;
    size_t named_output_size(const std::string& name) const;
    bool read_named_output(const std::string& name, float* dst) const;

    /// KV slots the graph was built for. 0 if the source did not record it.
    size_t context_size() const;
    /// Rows (tokens) per forward pass the graph was built for. 0 if the source did not record it.
    size_t token_count() const;
    /// GGUF names of the RoPE factor weights the graph binds (rope_freqs, rope_factors_long/short).
    /// Empty when the model has none. Graphs sharing one KV cache must bind the same set, or the
    /// cached K and the new Q/K are rotated with different frequencies.
    const std::set<std::string>& rope_factor_weights() const;

    /// Producer metadata recorded in the "ov-cgraph-v2" artifact.
    const ProducerInfo& producer() const;

    /// Run one forward pass. Inputs must already be written via write_input().
    bool compute();

    /// Trigger lazy backend compilation (e.g. Vulkan shader pipelines) by running the graph once
    /// with its current inputs and synchronizing. No-op on the CPU backend; bypasses debug hooks.
    void warmup();

    /// Copy `bytes` into the named graph input (a recipe's leaf id, or a raw ggml name). Returns
    /// false if there is no such input; throws if `bytes` exceeds its size.
    bool write_input(const std::string& name, const void* data, size_t bytes);

    /// Element count of a graph input, for sizing a mask or position buffer.
    size_t input_size(const std::string& name) const;

    /// Names of the graph inputs and KV caches.
    std::vector<std::string> input_names() const;

    /// Vocabulary size, i.e. the length of one logits row.
    size_t logits_size() const;

    /// Copy the logits row out after compute(). `out` must hold logits_size() floats -- this
    /// is ne[0] only, correct for a decoder. For a vision tower (ne[1] > 1, one row per patch)
    /// use output_size()/read_output() instead.
    void read_logits(float* out) const;

    /// Total elements in the last graph node, and a copy of all of them.
    size_t output_size() const;
    void read_output(float* out) const;

    /// Graph inputs and KV caches as raw ggml handles, for callers that do link ggml.
    const std::map<std::string, ggml_tensor*>& externals() const;

    /// Byte size of a named external tensor (input or KV cache). 0 if there is no such name.
    size_t input_nbytes(const std::string& name) const;

    /// Copy `bytes` out of a named external tensor -- the read counterpart of write_input(),
    /// e.g. for moving KV cache state between two GgmlModel instances built for different batch
    /// sizes over the same architecture (their cache tensors share shape, only query-side
    /// inputs differ per bucket).
    bool read_input(const std::string& name, void* dst, size_t bytes) const;

    /// Byte size of a named weight as loaded from the .gguf (by its original gguf tensor name,
    /// not a graph node id). 0 if absent. No dequantization -- useful as-is only for an
    /// F16/F32 tensor, e.g. a VLM's token_embd.weight (needed since an embedding-input decoder
    /// has no GET_ROWS path, so the caller must look up a token's row itself).
    size_t weight_nbytes(const std::string& gguf_name) const;

    /// Copy `nbytes` starting at `offset_bytes` out of a named weight's backend storage.
    bool read_weight(const std::string& gguf_name, size_t offset_bytes, void* dst,
                     size_t nbytes) const;

    /// Read a GGUF metadata key from the .gguf this model was built from (e.g. a VLM's
    /// clip.vision.image_size / image_mean / image_std, needed to reimplement preprocessing).
    bool gguf_meta_i32(const std::string& key, int32_t& out) const;
    bool gguf_meta_f32(const std::string& key, float& out) const;
    bool gguf_meta_str(const std::string& key, std::string& out) const;
    bool gguf_meta_f32_array(const std::string& key, std::vector<float>& out) const;
    /// Integer / raw byte / string arrays, e.g. a whisper model's vocabulary (whisper.vocab.bytes
    /// + whisper.vocab.offsets) and language codes (whisper.languages).
    bool gguf_meta_i32_array(const std::string& key, std::vector<int32_t>& out) const;
    bool gguf_meta_u64_array(const std::string& key, std::vector<uint64_t>& out) const;
    bool gguf_meta_u8_array(const std::string& key, std::vector<uint8_t>& out) const;
    bool gguf_meta_str_array(const std::string& key, std::vector<std::string>& out) const;

    /// The logits tensor produced by the last graph node.
    ggml_tensor* logits() const;

    /// Ops in the artifact that could not be translated. Empty on success.
    const std::set<std::string>& unsupported_ops() const;

    size_t node_count() const;
    std::string backend_name() const;
    /// Resolved CPU thread count configured on CPU / fallback-CPU backends.
    int n_threads() const;

    /// Internal state, defined only in the component's private model_impl.hpp (which is not
    /// installed). Public so the graph-source implementation can reach it; opaque to callers.
    struct Impl;

private:
    GgmlModel();
    std::unique_ptr<Impl> m_impl;
};

}  // namespace ggml_cgraph_loader
}  // namespace ov
