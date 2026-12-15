// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Emits the GGUF frontend's builder graph (a GgufGraph: GGML-vocabulary ops with OpenVINO-convention
// attributes) as a ggml graph of one static shape.
//
// THE TWO CONVENTIONS
//
// The builder describes every tensor in OpenVINO order with OpenVINO ranks, because its op
// translators produce an ov::Model: a [1, 1, T, n_embd] activation is ggml's [n_embd, T, 1, 1], and
// a rank-2 weight [rows, cols] is ggml's [cols, rows]. So every value here is a ggml tensor plus its
// OpenVINO rank r: its OpenVINO dims are ne[r-1] ... ne[0], and ne[d] == 1 for d >= r. Axes in
// attributes (reshape targets, view slices, concat axes, permutations) are OpenVINO axes and are
// mapped to ggml dims as d = r - 1 - axis.
//
// The ranks are not guessed: the builder translated every op eagerly when it built the graph, so
// GgufGraph::values holds each tensor's ov::Output, whose rank this file adopts and whose static
// dims it checks against what ggml computed. The token, KV and output-row axes are dynamic there;
// the GraphShape fixes them.
//
// THE MODEL INPUTS
//
// The builder's stateless inputs carry llama.cpp's names and meaning, and are created here with the
// types and layouts llama.cpp's graph has, which is what the runners write: inp_tokens / inp_pos /
// inp_out_ids I32, inp_kv_idx I64, the attention masks F16 [n_kv, tokens], and the per-layer caches
// F16 [head * n_head_kv, n_kv] (rows are KV slots), seen by the graph as [head, n_head_kv, n_kv].

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <type_traits>

#include "ggml_model.hpp"
#include "ggml_model_impl.hpp"
#include "openvino/frontend/gguf/builder/gguf_graph.hpp"

namespace ov {
namespace ggml_plugin {

namespace {

using ov::frontend::gguf::GgufGraph;
using ov::frontend::gguf::GgufOp;
using ov::frontend::gguf::RopeConfig;

// Default context: the model's training context, capped (D4).
constexpr size_t DEFAULT_CONTEXT_CAP = 4096;

struct Value {
    ggml_tensor* t = nullptr;
    int rank = 0;
};

bool starts_with(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::string ne_str(const ggml_tensor* t) {
    std::ostringstream ss;
    ss << "[" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3] << "]";
    return ss.str();
}

template <typename T>
T attr(const GgufOp& op, const std::string& name, const T& fallback) {
    const auto it = op.attributes.find(name);
    if (it == op.attributes.end()) {
        return fallback;
    }
    if constexpr (std::is_same_v<T, int64_t>) {
        if (it->second.is<int>()) {
            return it->second.as<int>();
        }
    } else if constexpr (std::is_same_v<T, int>) {
        if (it->second.is<int64_t>()) {
            return static_cast<int>(it->second.as<int64_t>());
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (it->second.is<double>()) {
            return static_cast<float>(it->second.as<double>());
        }
    }
    return it->second.as<T>();
}

template <typename T>
T required_attr(const GgufOp& op, const std::string& name) {
    OPENVINO_ASSERT(op.attributes.count(name), "[GGML] ", op.op_type, " '", op.name, "' has no attribute ", name);
    return attr<T>(op, name, T{});
}

ggml_type ggml_type_of(const ov::element::Type& type) {
    switch (type) {
    case ov::element::f32:
        return GGML_TYPE_F32;
    case ov::element::f16:
        return GGML_TYPE_F16;
    case ov::element::bf16:
        return GGML_TYPE_BF16;
    case ov::element::i32:
        return GGML_TYPE_I32;
    case ov::element::i16:
        return GGML_TYPE_I16;
    case ov::element::i8:
        return GGML_TYPE_I8;
    case ov::element::i64:
        return GGML_TYPE_I64;
    default:
        OPENVINO_THROW("[GGML] no ggml type for element type ", type);
    }
}

class Emitter {
public:
    Emitter(GgmlModel::Impl& im, const GgufGraph& graph, const GraphShape& shape)
        : m_im(im),
          m_graph(graph),
          m_shape(shape),
          m_ctx(im.ctx_g),
          m_trace(std::getenv("GGML_TRACE_EMIT") != nullptr) {}

    void run() {
        for (const auto& op : m_graph.nodes) {
            emit(op);
        }
        OPENVINO_ASSERT(!m_graph.model_output_names.empty(), "[GGML] the builder graph has no outputs");
        const Value logits = get(m_graph.model_output_names.front());
        OPENVINO_ASSERT(logits.t->type == GGML_TYPE_F32 && ggml_is_contiguous(logits.t),
                        "[GGML] the graph output '",
                        m_graph.model_output_names.front(),
                        "' is not a contiguous f32 tensor");
        OPENVINO_ASSERT(logits.t->ne[1] == static_cast<int64_t>(m_shape.outputs) && logits.t->ne[2] == 1 &&
                            logits.t->ne[3] == 1,
                        "[GGML] the graph output has ne=",
                        ne_str(logits.t),
                        ", expected one row per output (",
                        m_shape.outputs,
                        ")");
        ggml_set_output(logits.t);
        m_im.out.last = logits.t;
    }

private:
    // ---------------------------------------------------------------------------------- values

    // A value of OpenVINO rank above 4 has its extra leading axes implicit: they must be 1.
    Value make(ggml_tensor* t, int rank, const std::string& what) const {
        OPENVINO_ASSERT(rank >= 1, "[GGML] ", what, ": OpenVINO rank ", rank);
        for (int d = rank; d < 4; d++) {
            OPENVINO_ASSERT(t->ne[d] == 1,
                            "[GGML] ",
                            what,
                            ": ne=",
                            ne_str(t),
                            " does not fit OpenVINO rank ",
                            rank);
        }
        return {t, rank};
    }

    static std::vector<int64_t> ov_dims(const Value& v) {
        std::vector<int64_t> dims(v.rank);
        for (int i = 0; i < v.rank; i++) {
            const int d = v.rank - 1 - i;
            dims[i] = d < 4 ? v.t->ne[d] : 1;
        }
        return dims;
    }

    // ggml ne of OpenVINO dims; the axes in front of the last four must be 1.
    static void to_ne(const std::vector<int64_t>& dims, int64_t ne[4], const std::string& what) {
        const int rank = static_cast<int>(dims.size());
        for (int d = 0; d < 4; d++) {
            ne[d] = d < rank ? dims[rank - 1 - d] : 1;
        }
        for (int i = 0; i + 4 < rank; i++) {
            OPENVINO_ASSERT(dims[i] == 1, "[GGML] ", what, ": OpenVINO shape of rank ", rank, " has no ggml form");
        }
    }

    // ggml dim of OpenVINO axis `axis` (negative: from the end) of a rank-`rank` value.
    static int dim_of(int64_t axis, int rank) {
        if (axis < 0) {
            axis += rank;
        }
        OPENVINO_ASSERT(axis >= 0 && axis < rank, "[GGML] axis ", axis, " is out of range for rank ", rank);
        const int d = rank - 1 - static_cast<int>(axis);
        OPENVINO_ASSERT(d < 4, "[GGML] axis ", axis, " of a rank-", rank, " value is a leading axis ggml does not have");
        return d;
    }

    // The OpenVINO value the builder recorded for `name`: the rank to adopt and the dims to check.
    const ov::Output<ov::Node>* recorded(const std::string& name) const {
        const auto it = m_graph.values->find(name);
        return it == m_graph.values->end() ? nullptr : &it->second;
    }

    int recorded_rank(const std::string& name, int fallback) const {
        const auto* out = recorded(name);
        if (!out || out->get_partial_shape().rank().is_dynamic()) {
            return fallback;
        }
        return static_cast<int>(out->get_partial_shape().rank().get_length());
    }

    void check_recorded(const GgufOp& op, const Value& v) const {
        const auto* out = recorded(op.output_name);
        if (!out || out->get_partial_shape().rank().is_dynamic()) {
            return;
        }
        const auto& ps = out->get_partial_shape();
        const auto dims = ov_dims(v);
        bool ok = static_cast<int>(ps.rank().get_length()) == v.rank;
        for (int i = 0; ok && i < v.rank; i++) {
            ok = ps[i].is_dynamic() || ps[i].get_length() == dims[i];
        }
        OPENVINO_ASSERT(ok,
                        "[GGML] ",
                        op.op_type,
                        " '",
                        op.name,
                        "' emitted ne=",
                        ne_str(v.t),
                        " (rank ",
                        v.rank,
                        ") but the builder recorded ",
                        ps);
    }

    Value get(const std::string& name) {
        if (const auto it = m_values.find(name); it != m_values.end()) {
            OPENVINO_ASSERT(it->second.t,
                            "[GGML] the concatenated weight '",
                            name,
                            "' is used by an op other than MUL_MAT, which the GGML device does not emit yet");
            return it->second;
        }
        if (m_graph.model_inputs.count(name)) {
            return m_values[name] = input(name);
        }
        OPENVINO_THROW("[GGML] the builder graph references '", name, "', which no op produced");
    }

    // ---------------------------------------------------------------------------------- leaves

    ggml_tensor* new_external(ggml_type type, int64_t ne0, int64_t ne1, const std::string& name) {
        ggml_tensor* t = ggml_new_tensor_2d(m_im.ctx_ext, type, ne0, ne1);
        ggml_set_name(t, name.c_str());
        return t;
    }

    // The base model's cache of this name for a graph built over it with CacheMode::Shared: the cache
    // itself, or a view of its first n_kv slots.
    ggml_tensor* base_cache(const std::string& name, ggml_type type, int64_t row, int64_t n_kv) const {
        if (!m_im.base || m_im.fresh_caches) {
            return nullptr;
        }
        const auto& ext = m_im.base->externals();
        const auto it = ext.find(name);
        if (it == ext.end() || it->second->type != type) {
            return nullptr;
        }
        ggml_tensor* c = it->second;
        if (c->ne[0] != row || c->ne[1] < n_kv) {
            return nullptr;
        }
        return c->ne[1] == n_kv ? c : ggml_view_2d(m_ctx, c, row, n_kv, c->nb[1], 0);
    }

    bool is_recurrent_state(const std::string& name) const {
        return std::any_of(m_graph.recurrent_states.begin(), m_graph.recurrent_states.end(), [&](const auto& state) {
            return state.first == name;
        });
    }

    // The base model's recurrent state of this name (CacheMode::Shared), if it has the same shape.
    ggml_tensor* base_state(const std::string& name, const int64_t ne[4]) const {
        if (!m_im.base || m_im.fresh_caches) {
            return nullptr;
        }
        const auto& ext = m_im.base->externals();
        const auto it = ext.find(name);
        if (it == ext.end() || it->second->type != GGML_TYPE_F32) {
            return nullptr;
        }
        for (int d = 0; d < 4; d++) {
            if (it->second->ne[d] != ne[d]) {
                return nullptr;
            }
        }
        return it->second;
    }

    void record_input(const std::string& name, ggml_tensor* t) {
        ggml_set_input(t);
        GgmlModel::Impl::GraphInputRecord rec;
        rec.id = name;
        rec.name = name;
        for (int d = 0; d < 4; d++) {
            rec.ne[d] = t->ne[d];
        }
        rec.tensor = t;
        m_im.graph_inputs.push_back(std::move(rec));
        m_im.out.externals[name] = t;
    }

    Value input(const std::string& name) {
        const auto& ps = m_graph.model_inputs.at(name)->get_output_partial_shape(0);
        const int rank = static_cast<int>(ps.rank().get_length());
        const auto T = static_cast<int64_t>(m_shape.tokens);
        const auto KV = static_cast<int64_t>(m_shape.n_kv);
        ggml_tensor* t = nullptr;
        if (name == "inp_tokens") {
            t = new_external(GGML_TYPE_I32, T, 1, name);
        } else if (name == "inp_pos") {
            // M-RoPE takes four position streams per token, stored section-major.
            t = new_external(GGML_TYPE_I32, T * (m_graph.rope_config.is_imrope ? 4 : 1), 1, name);
        } else if (name == "inp_out_ids") {
            t = new_external(GGML_TYPE_I32, static_cast<int64_t>(m_shape.outputs), 1, name);
        } else if (name == "inp_kv_idx") {
            t = new_external(GGML_TYPE_I64, T, 1, name);
        } else if (name == "leaf_ple_rows") {
            // qwen4exp PLE n-gram index rows: host-computed by the runners from the token history
            // (see decoder_runner.cpp), one int32 row per head and token.
            const auto it = m_graph.model_rt_info.find("ple_n_heads");
            OPENVINO_ASSERT(it != m_graph.model_rt_info.end(),
                            "[GGML] the graph has a leaf_ple_rows input without ple_n_heads rt_info");
            t = new_external(GGML_TYPE_I32, it->second.as<int>() * T, 1, name);
        } else if (starts_with(name, "self_kq_mask")) {
            t = new_external(GGML_TYPE_F16, KV, T, name);
            if (name == "self_kq_mask_swa" && m_graph.swa_window_size > 0) {
                m_im.swa_window[name] = m_graph.swa_window_size;
            }
        } else if (starts_with(name, "cache_k_l") || starts_with(name, "cache_v_l")) {
            OPENVINO_ASSERT(rank == 4 && ps[2].is_static() && ps[3].is_static(),
                            "[GGML] unexpected cache shape ",
                            ps,
                            " for ",
                            name);
            const int64_t heads = ps[2].get_length(), head = ps[3].get_length();
            ggml_tensor* cache = base_cache(name, GGML_TYPE_F16, head * heads, KV);
            if (cache) {
                m_im.shared_caches.insert(cache);
            } else {
                cache = new_external(GGML_TYPE_F16, head * heads, KV, name);
            }
            m_im.out.externals[name] = cache;
            return make(ggml_reshape_4d(m_ctx, cache, head, heads, KV, 1), rank, name);
        } else if (is_recurrent_state(name)) {
            // Recurrent state (Gated DeltaNet conv and ssm states): f32, kept across compute() calls,
            // zeroed for a new sequence, and the same tensor in every graph built over the base.
            OPENVINO_ASSERT(ps.is_static(), "[GGML] the recurrent state ", name, " has a dynamic shape ", ps);
            const auto shape = ps.to_shape();
            int64_t ne[4];
            to_ne(std::vector<int64_t>(shape.begin(), shape.end()), ne, name);
            ggml_tensor* state = base_state(name, ne);
            if (state) {
                m_im.shared_caches.insert(state);
            } else {
                state = ggml_new_tensor_4d(m_im.ctx_ext, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
                ggml_set_name(state, name.c_str());
            }
            m_im.out.externals[name] = state;
            m_im.out.state_names.insert(name);
            return make(state, rank, name);
        } else {
            OPENVINO_THROW("[GGML] the builder graph has an input this plugin does not drive: ", name, " ", ps);
        }
        record_input(name, t);
        // The token/KV inputs are flat in ggml ([n]) and [1, 1, 1, n] in the builder; a mask is
        // [n_kv, tokens] in ggml and [1, 1, tokens, n_kv] in the builder.
        return make(t, rank, name);
    }

    Value weight(const GgufOp& op) {
        const auto w = ov::frontend::gguf::graph_weight(op);
        const int rank = recorded_rank(op.output_name, static_cast<int>(std::max<size_t>(w.shape.size(), 1)));
        int64_t ne[4];
        to_ne(std::vector<int64_t>(w.shape.begin(), w.shape.end()), ne, op.name);
        ggml_tensor* t = nullptr;
        if (w.native) {
            const auto it = m_im.wmap.find(w.source_name);
            OPENVINO_ASSERT(it != m_im.wmap.end(), "[GGML] weight '", w.source_name, "' is not in the model file");
            t = it->second;
            if (t->ne[0] != ne[0] || t->ne[1] != ne[1] || t->ne[2] != ne[2] || t->ne[3] != ne[3]) {
                OPENVINO_ASSERT(ggml_nelements(t) == ne[0] * ne[1] * ne[2] * ne[3] && ggml_is_contiguous(t) &&
                                    ne[0] % ggml_blck_size(t->type) == 0,
                                "[GGML] weight '",
                                w.source_name,
                                "' is ",
                                ne_str(t),
                                " in the file but the builder uses ",
                                w.shape);
                t = ggml_reshape_4d(m_ctx, t, ne[0], ne[1], ne[2], ne[3]);
            }
        } else {
            // Data the builder generated (e.g. a repacked or synthesized tensor): uploaded once.
            const ggml_type type = ggml_type_of(w.data.get_element_type());
            t = ggml_new_tensor_4d(m_im.ctx_ext, type, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(t, op.name.c_str());
            OPENVINO_ASSERT(w.data.get_byte_size() == ggml_nbytes(t),
                            "[GGML] generated weight '",
                            op.name,
                            "' has ",
                            w.data.get_byte_size(),
                            " bytes, expected ",
                            ggml_nbytes(t));
            const auto* bytes = static_cast<const uint8_t*>(w.data.data());
            m_im.constants.emplace_back(t, std::vector<uint8_t>(bytes, bytes + w.data.get_byte_size()));
        }
        return make(t, rank, op.name);
    }

    // ---------------------------------------------------------------------------------- ops

    // The CPU element-wise kernels take F32 / F16 second operands; a BF16 weight (a norm scale) is widened first.
    ggml_tensor* operand(ggml_tensor* b) const {
        return b->type == GGML_TYPE_BF16 ? ggml_cast(m_ctx, b, GGML_TYPE_F32) : b;
    }

    ggml_tensor* contiguous(ggml_tensor* t) const {
        return ggml_is_contiguous(t) ? t : ggml_cont(m_ctx, t);
    }

    ggml_tensor* binary(const GgufOp& op, ggml_tensor* a, ggml_tensor* b) const {
        const std::string& type = op.op_type;
        const bool commutative = type == "GGML_OP_ADD" || type == "GGML_OP_MUL";
        b = operand(b);
        if (!ggml_can_repeat(b, a)) {
            if (commutative && ggml_can_repeat(a, b)) {
                std::swap(a, b);
                b = operand(b);
            } else {
                // Two-sided broadcast: widen the first operand to the result shape.
                int64_t ne[4];
                for (int d = 0; d < 4; d++) {
                    ne[d] = std::max(a->ne[d], b->ne[d]);
                    OPENVINO_ASSERT(ne[d] % a->ne[d] == 0 && ne[d] % b->ne[d] == 0,
                                    "[GGML] ",
                                    type,
                                    " '",
                                    op.name,
                                    "': ",
                                    ne_str(a),
                                    " and ",
                                    ne_str(b),
                                    " do not broadcast");
                }
                a = ggml_repeat_4d(m_ctx, a, ne[0], ne[1], ne[2], ne[3]);
            }
        }
        if (type == "GGML_OP_ADD") {
            return ggml_add(m_ctx, a, b);
        } else if (type == "GGML_OP_MUL") {
            return ggml_mul(m_ctx, a, b);
        } else if (type == "GGML_OP_SUB") {
            return ggml_sub(m_ctx, a, b);
        }
        return ggml_div(m_ctx, a, b);
    }

    // OpenVINO Reshape(x, target, special_zero), or the reference form that copies dims of a
    // second tensor (attribute shape_axes).
    ggml_tensor* reshape(const GgufOp& op, const Value& x, int out_rank) {
        const auto in = ov_dims(x);
        std::vector<int64_t> target = required_attr<std::vector<int64_t>>(op, "reshape_target");
        bool special_zero = attr<bool>(op, "special_zero", false);
        if (op.input_names.size() == 2) {
            const auto axes = required_attr<std::vector<int64_t>>(op, "shape_axes");
            OPENVINO_ASSERT(axes.size() == target.size(), "[GGML] RESHAPE '", op.name, "': invalid shape_axes");
            const auto ref = ov_dims(get(op.input_names[1]));
            for (size_t i = 0; i < target.size(); i++) {
                if (axes[i] >= 0) {
                    OPENVINO_ASSERT(static_cast<size_t>(axes[i]) < ref.size(), "[GGML] RESHAPE '", op.name, "': bad axis");
                    target[i] = ref[axes[i]];
                }
            }
            special_zero = false;
        } else {
            OPENVINO_ASSERT(op.op_case == 0 || op.op_case == 6,
                            "[GGML] RESHAPE '",
                            op.name,
                            "': op_case ",
                            op.op_case,
                            " is not a builder reshape");
        }
        OPENVINO_ASSERT(static_cast<int>(target.size()) == out_rank,
                        "[GGML] RESHAPE '",
                        op.name,
                        "': target rank ",
                        target.size(),
                        " differs from the recorded rank ",
                        out_rank);
        int64_t known = 1, infer = -1;
        for (size_t i = 0; i < target.size(); i++) {
            if (target[i] == 0 && special_zero) {
                OPENVINO_ASSERT(i < in.size(), "[GGML] RESHAPE '", op.name, "': no input dim to copy at ", i);
                target[i] = in[i];
            }
            if (target[i] == -1) {
                OPENVINO_ASSERT(infer < 0, "[GGML] RESHAPE '", op.name, "': more than one -1");
                infer = static_cast<int64_t>(i);
            } else {
                known *= target[i];
            }
        }
        const int64_t total = ggml_nelements(x.t);
        if (infer >= 0) {
            OPENVINO_ASSERT(known > 0 && total % known == 0, "[GGML] RESHAPE '", op.name, "': cannot infer -1");
            target[infer] = total / known;
        }
        int64_t ne[4];
        to_ne(target, ne, op.name);
        OPENVINO_ASSERT(ne[0] * ne[1] * ne[2] * ne[3] == total,
                        "[GGML] RESHAPE '",
                        op.name,
                        "': ",
                        ne_str(x.t),
                        " has ",
                        total,
                        " elements, the target ",
                        ne[0] * ne[1] * ne[2] * ne[3]);
        return ggml_reshape_4d(m_ctx, contiguous(x.t), ne[0], ne[1], ne[2], ne[3]);
    }

    // OpenVINO Transpose(x, perm): output axis i is input axis perm[i].
    ggml_tensor* permute(const Value& x, const std::vector<int64_t>& perm) const {
        OPENVINO_ASSERT(static_cast<int>(perm.size()) == x.rank, "[GGML] permutation rank mismatch");
        int axes[4] = {0, 1, 2, 3};
        for (int i = 0; i < x.rank; i++) {
            // ggml_permute places source dim s at destination axes[s].
            axes[dim_of(perm[i], x.rank)] = dim_of(i, x.rank);
        }
        return ggml_permute(m_ctx, x.t, axes[0], axes[1], axes[2], axes[3]);
    }

    // SUM_ROWS. Summing a transpose of x adds whole rows of x, as the MoE expert aggregation does;
    // those are added one by one like llama.cpp's build_moe_ffn, which neither materializes the
    // transpose nor accumulates in double the way ggml_sum_rows does.
    ggml_tensor* sum_rows(ggml_tensor* t) const {
        const ggml_tensor* x = t->src[0];
        const bool transposed = t->op == GGML_OP_PERMUTE && x && t->ne[0] == x->ne[1] && t->ne[1] == x->ne[0] &&
                                t->nb[0] == x->nb[1] && t->nb[1] == x->nb[0] && t->ne[2] == x->ne[2] &&
                                t->ne[3] == x->ne[3];
        if (!transposed || x->ne[0] == 1 || x->ne[1] > 32) {
            return ggml_sum_rows(m_ctx, contiguous(t));
        }
        ggml_tensor* sum = nullptr;
        for (int64_t i = 0; i < x->ne[1]; i++) {
            ggml_tensor* row = ggml_view_3d(m_ctx, t->src[0], x->ne[0], x->ne[2], x->ne[3], x->nb[2], x->nb[3], i * x->nb[1]);
            sum = sum ? ggml_add(m_ctx, sum, row) : row;
        }
        return ggml_reshape_4d(m_ctx, contiguous(sum), 1, x->ne[0], x->ne[2], x->ne[3]);
    }

    // `length` elements of ggml dim `d` from `start`, as a view.
    ggml_tensor* slice(const Value& x, int d, int64_t start, int64_t length, const GgufOp& op) const {
        OPENVINO_ASSERT(start >= 0 && length > 0 && start + length <= x.t->ne[d],
                        "[GGML] ",
                        op.op_type,
                        " '",
                        op.name,
                        "': [",
                        start,
                        ", +",
                        length,
                        ") is out of range of ne=",
                        ne_str(x.t));
        int64_t ne[4] = {x.t->ne[0], x.t->ne[1], x.t->ne[2], x.t->ne[3]};
        ne[d] = length;
        return ggml_view_4d(m_ctx, x.t, ne[0], ne[1], ne[2], ne[3], x.t->nb[1], x.t->nb[2], x.t->nb[3], start * x.t->nb[d]);
    }

    // Apply a row op (one that works along ne[0]) along ggml dim `d`, which must be the first dim
    // that is not 1: a reshape moves it to dim 0 and back.
    template <typename F>
    ggml_tensor* along_dim0(ggml_tensor* x, int d, F&& row_op) const {
        if (d == 0) {
            return row_op(x);
        }
        for (int i = 0; i < d; i++) {
            OPENVINO_ASSERT(x->ne[i] == 1, "[GGML] a row op along dim ", d, " of ne=", ne_str(x), " is not supported");
        }
        int64_t ne[4] = {1, 1, 1, 1};
        for (int i = d; i < 4; i++) {
            ne[i - d] = x->ne[i];
        }
        ggml_tensor* y = row_op(ggml_reshape_4d(m_ctx, contiguous(x), ne[0], ne[1], ne[2], ne[3]));
        return ggml_reshape_4d(m_ctx, y, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    }

    ggml_tensor* rope(const GgufOp& op, const Value& x, const Value& pos, ggml_tensor* freq) const {
        const auto cfg = required_attr<RopeConfig>(op, "rope_config");
        const int mode = (op.op_case >> 16) & 0xFFFF;
        OPENVINO_ASSERT(pos.t->type == GGML_TYPE_I32, "[GGML] ROPE '", op.name, "': positions must be i32");
        OPENVINO_ASSERT(cfg.n_dims > 0, "[GGML] ROPE '", op.name, "' rotates no dims");
        ggml_tensor* r = nullptr;
        if (mode == 0 || mode == 1) {
            r = ggml_rope_ext(m_ctx,
                              x.t,
                              pos.t,
                              freq,
                              cfg.n_dims,
                              mode == 1 ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL,
                              cfg.n_ctx_orig,
                              cfg.freq_base,
                              cfg.freq_scale,
                              cfg.ext_factor,
                              cfg.attn_factor,
                              cfg.beta_fast,
                              cfg.beta_slow);
        } else {
            OPENVINO_ASSERT(mode == 2 || mode == 3, "[GGML] ROPE '", op.name, "': unknown mode ", mode);
            int sections[GGML_MROPE_SECTIONS];
            for (int k = 0; k < GGML_MROPE_SECTIONS; k++) {
                sections[k] = cfg.sections[k];
            }
            r = ggml_rope_multi(m_ctx,
                                x.t,
                                pos.t,
                                freq,
                                cfg.n_dims,
                                sections,
                                mode == 2 ? GGML_ROPE_TYPE_IMROPE : GGML_ROPE_TYPE_VISION,
                                cfg.n_ctx_orig,
                                cfg.freq_base,
                                cfg.freq_scale,
                                cfg.ext_factor,
                                cfg.attn_factor,
                                cfg.beta_fast,
                                cfg.beta_slow);
        }
        if (const auto offset = attr<int64_t>(op, "rope_offset", 0)) {
            ggml_rope_set_offset(r, static_cast<int>(offset));
        }
        return r;
    }

    // SET_ROWS(values, indices, cache): write `values` [head, n_head_kv, tokens] into the cache rows
    // `indices`. ggml writes rows of a 2D tensor, [head * n_head_kv, slots]; the result is a view of
    // the cache, so the attention that reads it after this op sees the new rows.
    ggml_tensor* set_rows(const GgufOp& op, const Value& src, const Value& idx, const Value& dst) const {
        ggml_tensor* d = dst.t;
        ggml_tensor* s = src.t;
        OPENVINO_ASSERT(d->ne[3] == 1 && s->ne[3] == 1 && s->ne[0] * s->ne[1] == d->ne[0] * d->ne[1] &&
                            ggml_nelements(idx.t) == s->ne[2],
                        "[GGML] SET_ROWS '",
                        op.name,
                        "': values ",
                        ne_str(s),
                        ", indices ",
                        ne_str(idx.t),
                        ", cache ",
                        ne_str(d));
        if (s->type != GGML_TYPE_F32) {
            s = ggml_cast(m_ctx, s, GGML_TYPE_F32);
        }
        ggml_tensor* rows = ggml_reshape_2d(m_ctx, contiguous(s), s->ne[0] * s->ne[1], s->ne[2]);
        ggml_tensor* cache = ggml_reshape_2d(m_ctx, d, d->ne[0] * d->ne[1], d->ne[2]);
        ggml_tensor* written = ggml_set_rows(m_ctx, cache, rows, idx.t);
        return ggml_reshape_4d(m_ctx, written, d->ne[0], d->ne[1], d->ne[2], 1);
    }

    ggml_tensor* flash_attn(const GgufOp& op) {
        OPENVINO_ASSERT(op.op_case == 100,
                        "[GGML] FLASH_ATTN_EXT '",
                        op.name,
                        "': op_case ",
                        op.op_case,
                        " is not the builder layout");
        OPENVINO_ASSERT(op.input_names.size() >= 3, "[GGML] FLASH_ATTN_EXT '", op.name, "' needs q, k, v");
        // Builder layout [1, tokens, heads, head] = ggml [head, heads, tokens]; ggml attends over
        // [head, tokens, heads].
        ggml_tensor* q = ggml_permute(m_ctx, get(op.input_names[0]).t, 0, 2, 1, 3);
        ggml_tensor* k = ggml_permute(m_ctx, get(op.input_names[1]).t, 0, 2, 1, 3);
        ggml_tensor* v = ggml_permute(m_ctx, get(op.input_names[2]).t, 0, 2, 1, 3);
        ggml_tensor* mask = nullptr;
        ggml_tensor* sinks = nullptr;
        for (size_t i = 3; i < op.input_names.size(); i++) {
            const Value x = get(op.input_names[i]);
            if (starts_with(op.input_names[i], "self_kq_mask")) {
                mask = x.t;
            } else {
                sinks = x.t->type == GGML_TYPE_F32 ? x.t : ggml_cast(m_ctx, x.t, GGML_TYPE_F32);
            }
        }
        if (q->type != GGML_TYPE_F32) {
            q = ggml_cast(m_ctx, q, GGML_TYPE_F32);
        }
        ggml_tensor* r = ggml_flash_attn_ext(m_ctx,
                                             q,
                                             k,
                                             v,
                                             mask,
                                             required_attr<float>(op, "scale"),
                                             attr<float>(op, "max_bias", 0.0f),
                                             attr<float>(op, "kq_soft_cap", 0.0f));
        ggml_flash_attn_ext_set_prec(r, GGML_PREC_F32);
        if (sinks) {
            ggml_flash_attn_ext_add_sinks(r, sinks);
        }
        if (attr<float>(op, "max_bias", 0.0f) > 0.0f) {
            m_im.alibi = true;
        }
        return r;
    }

    ggml_tensor* glu(const GgufOp& op) {
        const std::string name = op.op_type.substr(std::string("GGML_GLU_OP_").size());
        const bool swapped = attr<bool>(op, "swapped", false);
        ggml_tensor* a = get(op.input_names[0]).t;
        ggml_tensor* b = op.input_names.size() > 1 ? get(op.input_names[1]).t : nullptr;
        if (name == "SWIGLU_OAI") {
            OPENVINO_ASSERT(b, "[GGML] fused SWIGLU_OAI is not supported");
            return ggml_swiglu_oai(m_ctx,
                                   swapped ? b : a,
                                   swapped ? a : b,
                                   required_attr<float>(op, "glu_alpha"),
                                   required_attr<float>(op, "glu_limit"));
        }
        for (int g = 0; g < GGML_GLU_OP_COUNT; g++) {
            const auto gop = static_cast<ggml_glu_op>(g);
            if (name == ggml_glu_op_name(gop)) {
                if (b) {
                    return swapped ? ggml_glu_split(m_ctx, b, a, gop) : ggml_glu_split(m_ctx, a, b, gop);
                }
                return ggml_glu(m_ctx, a, gop, swapped);
            }
        }
        return nullptr;
    }

    ggml_tensor* unary(const GgufOp& op, ggml_tensor* x) const {
        const std::string name = op.op_type.substr(std::string("GGML_UNARY_OP_").size());
        for (int u = 0; u < GGML_UNARY_OP_COUNT; u++) {
            if (name == ggml_unary_op_name(static_cast<ggml_unary_op>(u))) {
                return ggml_unary(m_ctx, contiguous(x), static_cast<ggml_unary_op>(u));
            }
        }
        return nullptr;
    }

    void reject_unsupported_attributes(const GgufOp& op) const {
        for (const char* name : {"hadamard_block", "relative_shift", "gather_elements"}) {
            OPENVINO_ASSERT(!op.attributes.count(name) || (op.attributes.at(name).is<bool>() &&
                                                           !op.attributes.at(name).as<bool>()),
                            "[GGML] ",
                            op.op_type,
                            " '",
                            op.name,
                            "' uses '",
                            name,
                            "', which the GGML device does not emit yet");
        }
        OPENVINO_ASSERT(op.extra_output_names.empty(),
                        "[GGML] ",
                        op.op_type,
                        " '",
                        op.name,
                        "' has several outputs, which the GGML device does not emit yet");
    }

    // Weights the builder derives from other weights. Slices and aliases are ggml views; two kinds
    // are not done to the weight at all:
    //  - a permutation of rows or columns (VIEW op_case 105), with which the OpenVINO path groups
    //    Gated DeltaNet V heads per K head; ggml pairs the heads in the file's order, so every such
    //    weight is used as stored, consistently;
    //  - concatenated rows (CONCAT), which ggml cannot do to quantized weights at run time: a MUL_MAT
    //    over them runs one matmul per part and concatenates the outputs.
    bool derive_weight(const GgufOp& op) {
        const bool from_weights = !op.input_names.empty() &&
                                  std::all_of(op.input_names.begin(), op.input_names.end(), [&](const std::string& n) {
                                      return m_weight_names.count(n) > 0;
                                  });
        if (!from_weights) {
            return false;
        }
        const int rank = recorded_rank(op.output_name, 2);
        if (op.op_type == "GGML_OP_CONCAT") {
            OPENVINO_ASSERT(required_attr<int>(op, "concat_axis") == rank - 1,
                            "[GGML] CONCAT '",
                            op.name,
                            "': weights are concatenated along their rows only");
            std::vector<ggml_tensor*> parts;
            for (const auto& name : op.input_names) {
                const auto it = m_weight_parts.find(name);
                if (it != m_weight_parts.end()) {
                    parts.insert(parts.end(), it->second.begin(), it->second.end());
                } else {
                    parts.push_back(get(name).t);
                }
            }
            m_weight_parts[op.output_name] = std::move(parts);
            m_weight_names.insert(op.output_name);
            m_values[op.output_name] = {nullptr, rank};
            return true;
        }
        if (op.op_type == "GGML_OP_VIEW" && op.op_case == 105) {
            const Value x = get(op.input_names[0]);
            const auto indices = required_attr<std::vector<int64_t>>(op, "gather_indices");
            const int d = dim_of(required_attr<int64_t>(op, "gather_axis"), x.rank);
            std::vector<int64_t> sorted = indices;
            std::sort(sorted.begin(), sorted.end());
            bool permutation = static_cast<int64_t>(sorted.size()) == x.t->ne[d];
            for (size_t i = 0; permutation && i < sorted.size(); i++) {
                permutation = sorted[i] == static_cast<int64_t>(i);
            }
            OPENVINO_ASSERT(permutation,
                            "[GGML] VIEW '",
                            op.name,
                            "': only a permutation of a whole weight axis is supported, as a grouping of heads");
            m_weight_names.insert(op.output_name);
            m_values[op.output_name] = make(ggml_view_tensor(m_ctx, x.t), x.rank, op.name);
            return true;
        }
        return false;
    }

    // llama.cpp's build_gdn_l2_norm: x / ||x|| written as a scaled RMS norm.
    ggml_tensor* gdn_l2_norm(ggml_tensor* x, float eps) const {
        const float n = static_cast<float>(x->ne[0]);
        return ggml_scale(m_ctx, ggml_rms_norm(m_ctx, x, eps / n), 1.0f / std::sqrt(n));
    }

    // GATED_DELTA_NET(q, k, v, g, beta, state) -> attention, new state (its extra output), as
    // llama.cpp's build_delta_net: one ggml result holding both.
    ggml_tensor* gated_delta_net(const GgufOp& op) {
        OPENVINO_ASSERT(op.input_names.size() == 6 && op.extra_output_names.size() == 1 &&
                            attr<int64_t>(op, "gdn_state_slots", 1) == 1,
                        "[GGML] GATED_DELTA_NET '",
                        op.name,
                        "': only one state slot with the state as a second output is supported");
        const auto in = [&](size_t i) {
            return get(op.input_names[i]).t;
        };
        ggml_tensor* q = contiguous(in(0));
        ggml_tensor* k = contiguous(in(1));
        if (attr<bool>(op, "fuse_qk_l2norm", false)) {
            const float eps = required_attr<float>(op, "qk_l2_norm_eps");
            q = gdn_l2_norm(q, eps);
            k = gdn_l2_norm(k, eps);
        }
        ggml_tensor* v = contiguous(in(2));
        ggml_tensor* r = ggml_gated_delta_net(m_ctx, q, k, v, contiguous(in(3)), contiguous(in(4)), in(5), 1);
        const int64_t S_v = v->ne[0], H_v = v->ne[1], T = v->ne[2];
        const auto row = [&](int64_t n) {
            return ggml_row_size(r->type, n);
        };
        ggml_tensor* state = ggml_view_4d(m_ctx, r, S_v, S_v, H_v, 1, row(S_v), row(S_v * S_v), row(S_v * S_v * H_v), row(S_v * H_v * T));
        const std::string& state_name = op.extra_output_names[0];
        m_values[state_name] = make(state, recorded_rank(state_name, 4), state_name);
        write_back_state(state_name, state);
        return ggml_view_4d(m_ctx, r, S_v, H_v, T, 1, row(S_v), row(S_v * H_v), row(S_v * H_v * T), 0);
    }

    // When `name` is the new value of a recurrent state, copy it into the state tensor right away, as
    // llama.cpp does: the reads of the state in this graph all come before.
    void write_back_state(const std::string& name, ggml_tensor* value) {
        for (const auto& [state_name, output_name] : m_graph.recurrent_states) {
            if (output_name != name) {
                continue;
            }
            ggml_tensor* state = m_im.out.externals.at(state_name);
            OPENVINO_ASSERT(ggml_nelements(value) == ggml_nelements(state),
                            "[GGML] the new value of ",
                            state_name,
                            " has ne=",
                            ne_str(value),
                            ", the state ",
                            ne_str(state));
            m_im.out.order.push_back(ggml_cpy(m_ctx, value, state));
        }
    }

    void emit(const GgufOp& op) {
        if (op.op_type == "GGML_OP_NONE") {
            m_values[op.output_name] = weight(op);
            m_weight_names.insert(op.output_name);
            return;
        }
        if (derive_weight(op)) {
            return;
        }
        const bool topk_with_weights = op.op_type == "GGML_OP_TOP_K" && attr<bool>(op, "normalized_weights", false);
        if (op.op_type != "GGML_OP_GATED_DELTA_NET" && !topk_with_weights) {
            reject_unsupported_attributes(op);
        }
        const std::string& type = op.op_type;
        const int rank = recorded_rank(op.output_name, 4);
        const auto in = [&](size_t i) {
            OPENVINO_ASSERT(op.input_names.size() > i, "[GGML] ", type, " '", op.name, "' needs input ", i);
            return get(op.input_names[i]);
        };
        ggml_tensor* t = nullptr;
        if (type == "GGML_OP_GET_ROWS" && op.op_case == 10) {
            // MoE routing weights: each token's expert probabilities [E, tokens] read at its selected
            // experts [K, tokens] -> [1, K, tokens], as llama.cpp's build_moe_ffn does.
            ggml_tensor* data = contiguous(in(0).t);
            ggml_tensor* ids = in(1).t;
            const int64_t experts = data->ne[0];
            if (attr<bool>(op, "shared_row", false)) {
                // One row shared by every token (per-expert scales), read at all K x tokens ids.
                ggml_tensor* rows = ggml_reshape_2d(m_ctx, data, 1, ggml_nelements(data));
                ggml_tensor* flat = ggml_reshape_1d(m_ctx, contiguous(ids), ggml_nelements(ids));
                t = ggml_reshape_3d(m_ctx, ggml_get_rows(m_ctx, rows, flat), 1, ids->ne[0], ids->ne[1]);
            } else {
                t = ggml_get_rows(m_ctx, ggml_reshape_3d(m_ctx, data, 1, experts, ggml_nelements(data) / experts), ids);
            }
        } else if (type == "GGML_OP_GET_ROWS") {
            const Value a = in(0), b = in(1);
            OPENVINO_ASSERT(b.t->type == GGML_TYPE_I32 && a.t->ne[2] == b.t->ne[1] && a.t->ne[3] == b.t->ne[2],
                            "[GGML] GET_ROWS '",
                            op.name,
                            "': rows ",
                            ne_str(a.t),
                            ", indices ",
                            ne_str(b.t));
            t = ggml_get_rows(m_ctx, a.t, b.t);
        } else if (type == "GGML_OP_TOP_K") {
            OPENVINO_ASSERT(attr<int>(op, "expert_groups", 1) <= 1,
                            "[GGML] TOP_K '",
                            op.name,
                            "': grouped expert selection is not supported yet");
            // llama.cpp selects experts with argsort + view: the indices come sorted by value.
            t = ggml_argsort_top_k(m_ctx, contiguous(in(0).t), static_cast<int>(required_attr<int64_t>(op, "k")));
            if (attr<bool>(op, "normalized_weights", false)) {
                // The top-k values divided by their sum over K, as the second output: the builder's
                // topk-weights router form. The frontend reshapes this into [1, K, tokens, 1] itself;
                // llama.cpp's 6.1e-5 floor on the sum cannot bind (the k largest of E softmax values
                // sum to at least k / E), matching the OpenVINO translator.
                OPENVINO_ASSERT(op.extra_output_names.size() == 1,
                                "[GGML] TOP_K '",
                                op.name,
                                "': normalized_weights needs exactly one extra output");
                const int64_t K = t->ne[0], tokens = t->ne[1];
                ggml_tensor* data = contiguous(in(0).t);
                // ggml_get_rows pairs rows over ne[2]; promote [E, tokens] to [1, E, tokens] like the
                // op_case-10 routing gather.
                ggml_tensor* values = ggml_get_rows(m_ctx, ggml_reshape_3d(m_ctx, data, 1, data->ne[0], tokens), t);
                ggml_tensor* sum = ggml_sum_rows(m_ctx, ggml_permute(m_ctx, values, 1, 0, 2, 3));
                ggml_tensor* norm = ggml_div(m_ctx, values, ggml_repeat(m_ctx, sum, values));
                // [K, tokens], matching the OpenVINO translator's TopK values output; the frontend
                // reshapes this into the 4D routing weights itself.
                ggml_tensor* weights = ggml_reshape_2d(m_ctx, norm, K, tokens);
                const std::string& weights_name = op.extra_output_names[0];
                m_values[weights_name] = make(weights, recorded_rank(weights_name, 2), weights_name);
            }
        } else if (type == "GGML_OP_MUL_MAT_ID") {
            const Value experts = in(0), b = in(1), ids = in(2);
            ggml_tensor* x = b.t;
            // ggml takes the activations as [k, 1 | n_used, tokens]; the routed input comes as rows [k, tokens].
            if (x->ne[2] != ids.t->ne[1] && x->ne[1] == ids.t->ne[1] && x->ne[2] == 1) {
                x = ggml_reshape_3d(m_ctx, contiguous(x), x->ne[0], 1, x->ne[1]);
            }
            t = ggml_mul_mat_id(m_ctx, experts.t, x, ids.t);
        } else if (type == "GGML_OP_ADD_ID") {
            t = ggml_add_id(m_ctx, in(0).t, operand(in(1).t), in(2).t);
        } else if (type == "GGML_OP_SOFT_MAX") {
            OPENVINO_ASSERT(op.input_names.size() == 1, "[GGML] SOFT_MAX '", op.name, "': a masked softmax is not supported yet");
            const Value x = in(0);
            const float s = attr<float>(op, "scale", 1.0f), max_bias = attr<float>(op, "max_bias", 0.0f);
            t = along_dim0(x.t, dim_of(attr<int64_t>(op, "softmax_axis", -1), x.rank), [&](ggml_tensor* y) {
                return ggml_soft_max_ext(m_ctx, y, nullptr, s, max_bias);
            });
        } else if (type == "GGML_OP_MUL_MAT" && m_weight_parts.count(op.input_names.at(0))) {
            const Value b = in(1);
            for (ggml_tensor* part : m_weight_parts.at(op.input_names[0])) {
                ggml_tensor* rows = ggml_mul_mat(m_ctx, part, b.t);
                t = t ? ggml_concat(m_ctx, t, rows, 0) : rows;
            }
        } else if (type == "GGML_OP_GATED_DELTA_NET") {
            t = gated_delta_net(op);
        } else if (type == "GGML_OP_SSM_CONV") {
            // [d_conv - 1 + tokens, channels] x [d_conv, channels] -> [channels, tokens]
            t = ggml_ssm_conv(m_ctx, contiguous(in(0).t), in(1).t);
            if (attr<bool>(op, "fuse_silu", false)) {
                t = ggml_silu(m_ctx, t);
            }
        } else if (type == "GGML_OP_MUL_MAT") {
            OPENVINO_ASSERT(op.op_case == 0, "[GGML] MUL_MAT '", op.name, "': op_case ", op.op_case);
            const Value a = in(0), b = in(1);
            OPENVINO_ASSERT(a.t->ne[0] == b.t->ne[0] && b.t->ne[2] % a.t->ne[2] == 0 && b.t->ne[3] % a.t->ne[3] == 0,
                            "[GGML] MUL_MAT '",
                            op.name,
                            "': ",
                            ne_str(a.t),
                            " x ",
                            ne_str(b.t));
            t = ggml_mul_mat(m_ctx, a.t, b.t);
        } else if (type == "GGML_OP_ADD" || type == "GGML_OP_MUL" || type == "GGML_OP_SUB" || type == "GGML_OP_DIV") {
            t = binary(op, in(0).t, in(1).t);
        } else if (type == "GGML_OP_RMS_NORM") {
            t = ggml_rms_norm(m_ctx, contiguous(in(0).t), required_attr<float>(op, "eps"));
        } else if (type == "GGML_OP_NORM") {
            t = ggml_norm(m_ctx, contiguous(in(0).t), required_attr<float>(op, "eps"));
        } else if (type == "GGML_OP_SCALE") {
            ggml_tensor* x = in(0).t;
            const float s = attr<float>(op, "scale", 1.0f), b = attr<float>(op, "bias", 0.0f);
            if (x->type != GGML_TYPE_F32) {  // the CPU kernel scales F32 only; go through F32 and back
                t = ggml_cast(m_ctx, ggml_scale_bias(m_ctx, ggml_cast(m_ctx, x, GGML_TYPE_F32), s, b), x->type);
            } else {
                t = ggml_scale_bias(m_ctx, x, s, b);
            }
        } else if (type == "GGML_OP_RESHAPE") {
            t = reshape(op, in(0), rank);
        } else if (type == "GGML_OP_ROPE") {
            ggml_tensor* freq = op.input_names.size() > 2 ? in(2).t : nullptr;
            t = rope(op, in(0), in(1), freq);
        } else if (type == "GGML_OP_SET_ROWS") {
            t = set_rows(op, in(0), in(1), in(2));
        } else if (type == "GGML_OP_FLASH_ATTN_EXT") {
            t = flash_attn(op);
        } else if (starts_with(type, "GGML_GLU_OP_")) {
            t = glu(op);
        } else if (starts_with(type, "GGML_UNARY_OP_")) {
            t = unary(op, in(0).t);
        } else if (type == "GGML_OP_CPY") {
            const auto dst = attr<ov::element::Type>(op, "dst_type", ov::element::dynamic);
            OPENVINO_ASSERT(dst.is_static() && op.input_names.size() == 1,
                            "[GGML] CPY '",
                            op.name,
                            "': only a type conversion is supported");
            t = ggml_cast(m_ctx, in(0).t, ggml_type_of(dst));
        } else if (type == "GGML_OP_CONT") {
            t = ggml_cont(m_ctx, in(0).t);
        } else if (type == "GGML_OP_TRANSPOSE") {
            t = permute(in(0), attr<std::vector<int64_t>>(op, "perm", {0, 1, 3, 2}));
        } else if (type == "GGML_OP_PERMUTE") {
            OPENVINO_ASSERT(op.op_case == 1, "[GGML] PERMUTE '", op.name, "': op_case ", op.op_case);
            t = permute(in(0), attr<std::vector<int64_t>>(op, "perm", {0, 2, 1, 3}));
        } else if (type == "GGML_OP_CONCAT") {
            // Unlike the other axis attributes, concat_axis is a ggml dim.
            const int dim = required_attr<int>(op, "concat_axis");
            OPENVINO_ASSERT(dim >= 0 && dim < 4, "[GGML] CONCAT '", op.name, "': dim ", dim);
            ggml_tensor *a = in(0).t, *b = in(1).t;
            if (b->type != a->type) {
                b = ggml_cast(m_ctx, b, a->type);
            }
            t = ggml_concat(m_ctx, a, b, dim);
        } else if (type == "GGML_OP_VIEW" && op.op_case == 104) {
            // One layer of the layer-major per-layer embeddings [pe, tokens, n_layer] (gemma4); the
            // second input only tells the OpenVINO translator the layout.
            const Value x = in(0);
            t = slice(x, dim_of(1, x.rank), required_attr<int64_t>(op, "layer_idx"), 1, op);
        } else if (type == "GGML_OP_VIEW" && op.op_case == 3 && !op.attributes.count("view_slice")) {
            // The whole tensor under another name (MQA tie-V: V reads K's weight; LongRoPE factors).
            ggml_tensor* x = in(0).t;
            // LongRoPE: the builder names the short-context factors; llama.cpp reads the long ones once
            // the model's context exceeds rope.scaling.original_context_length (every graph alike, as
            // they share one cache).
            const size_t context = m_im.base ? std::max(m_shape.n_kv, m_im.base->context_size()) : m_shape.n_kv;
            if (op.input_names[0] == "rope_factors_short.weight" &&
                context > static_cast<size_t>(m_graph.rope_config.n_ctx_orig)) {
                const auto it = m_im.wmap.find("rope_factors_long.weight");
                OPENVINO_ASSERT(it != m_im.wmap.end(), "[GGML] the model has short RoPE factors but no long ones");
                x = it->second;
            }
            t = ggml_view_tensor(m_ctx, x);
        } else if (type == "GGML_OP_VIEW") {
            OPENVINO_ASSERT(op.op_case == 3, "[GGML] VIEW '", op.name, "': op_case ", op.op_case, " is not supported yet");
            const Value x = in(0);
            const auto view = required_attr<std::vector<int64_t>>(op, "view_slice");
            OPENVINO_ASSERT(view.size() == 3, "[GGML] VIEW '", op.name, "': view_slice is {axis, start, length}");
            // As the translator reads it: a negative start counts from the end, and a negative length
            // stops that many elements before the end.
            const int d = dim_of(view[0], x.rank);
            const int64_t dim = x.t->ne[d];
            const int64_t start = view[1] < 0 ? view[1] + dim : view[1];
            // A non-positive length is start-anchored and end-relative: [start, dim + len); the
            // qwen4exp PLE conv taps use this for dynamic token windows (the last tap has len 0).
            const int64_t length = view[2] <= 0 ? dim + view[2] - start : view[2];
            t = slice(x, d, start, length, op);
        } else if (type == "GGML_OP_SQR") {
            t = ggml_sqr(m_ctx, in(0).t);
        } else if (type == "GGML_OP_SQRT") {
            t = ggml_sqrt(m_ctx, in(0).t);
        } else if (type == "GGML_OP_LOG") {
            t = ggml_log(m_ctx, in(0).t);
        } else if (type == "GGML_OP_SIN") {
            t = ggml_sin(m_ctx, in(0).t);
        } else if (type == "GGML_OP_COS") {
            t = ggml_cos(m_ctx, in(0).t);
        } else if (type == "GGML_OP_SUM_ROWS") {
            t = sum_rows(in(0).t);
        } else if (type == "GGML_OP_MEAN") {
            t = ggml_mean(m_ctx, contiguous(in(0).t));
        } else if (type == "GGML_OP_CLAMP") {
            t = ggml_clamp(m_ctx, in(0).t, required_attr<float>(op, "clamp_min"), required_attr<float>(op, "clamp_max"));
        } else if (type == "GGML_OP_REPEAT") {
            // "repeats" is in OpenVINO axis order; ggml axes are reversed. The pinned ggml's
            // ggml_repeat takes a shape tensor, so build one from the repeated input shape.
            const auto repeats = required_attr<std::vector<int64_t>>(op, "repeats");
            OPENVINO_ASSERT(repeats.size() <= 4, "[GGML] REPEAT repeats must have at most 4 entries");
            int64_t rep[4] = {1, 1, 1, 1};
            for (size_t d = 0; d < repeats.size(); ++d)
                rep[repeats.size() - 1 - d] = repeats[d];
            ggml_tensor* shape =
                ggml_new_tensor_4d(m_ctx, in(0).t->type, in(0).t->ne[0] * rep[0], in(0).t->ne[1] * rep[1],
                                   in(0).t->ne[2] * rep[2], in(0).t->ne[3] * rep[3]);
            t = ggml_repeat(m_ctx, in(0).t, shape);
        }
        if (!t) {
            std::string attrs;
            for (const auto& [k, v] : op.attributes) {
                attrs += (attrs.empty() ? "" : ", ") + k;
            }
            OPENVINO_THROW("[GGML] cannot emit ",
                           type,
                           " '",
                           op.name,
                           "' (op_case ",
                           op.op_case,
                           ", attributes {",
                           attrs,
                           "}) for architecture ",
                           m_graph.architecture);
        }
        const Value v = make(t, rank, op.name);
        check_recorded(op, v);
        ggml_set_name(t, op.name.c_str());
        if (m_trace) {
            fprintf(stderr, "[GGML emit] %-24s %-40s ne=%s rank %d\n", type.c_str(), op.name.c_str(), ne_str(t).c_str(), rank);
        }
        m_values[op.output_name] = v;
        m_im.out.order.push_back(t);
        // A view of a weight (a fused-QKV slice, MQA tie-V) is a weight too.
        if (type == "GGML_OP_VIEW" && m_weight_names.count(op.input_names.at(0))) {
            m_weight_names.insert(op.output_name);
        }
        write_back_state(op.output_name, t);
    }

    GgmlModel::Impl& m_im;
    const GgufGraph& m_graph;
    const GraphShape m_shape;
    std::set<std::string> m_weight_names;
    std::map<std::string, std::vector<ggml_tensor*>> m_weight_parts;  // concatenated weights, by part
    ggml_context* m_ctx;
    const bool m_trace;
    std::map<std::string, Value> m_values;
};

size_t default_context(const GgmlModel::Impl& im) {
    std::string arch;
    int64_t id = gguf_find_key(im.gg, "general.architecture");
    if (id >= 0 && gguf_get_kv_type(im.gg, id) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(im.gg, id);
    }
    size_t context = 0;
    id = gguf_find_key(im.gg, (arch + ".context_length").c_str());
    if (id >= 0) {
        switch (gguf_get_kv_type(im.gg, id)) {
        case GGUF_TYPE_UINT32:
            context = gguf_get_val_u32(im.gg, id);
            break;
        case GGUF_TYPE_INT32:
            context = static_cast<size_t>(std::max(0, gguf_get_val_i32(im.gg, id)));
            break;
        case GGUF_TYPE_UINT64:
            context = static_cast<size_t>(gguf_get_val_u64(im.gg, id));
            break;
        default:
            break;
        }
    }
    return context ? std::min(context, DEFAULT_CONTEXT_CAP) : DEFAULT_CONTEXT_CAP;
}

void emit(GgmlModel::Impl& im, const std::shared_ptr<const GgufGraph>& graph, GraphShape shape) {
    OPENVINO_ASSERT(graph, "[GGML] no builder graph");
    if (shape.n_kv == 0) {
        shape.n_kv = im.base ? im.base->context_size() : default_context(im);
    }
    OPENVINO_ASSERT(shape.tokens > 0 && shape.outputs > 0 && shape.outputs <= shape.tokens && shape.tokens <= shape.n_kv,
                    "[GGML] invalid graph shape: ",
                    shape.tokens,
                    " tokens, ",
                    shape.outputs,
                    " outputs, ",
                    shape.n_kv,
                    " KV slots");
    im.graph = graph;
    im.n_kv = shape.n_kv;
    im.description = "GGUF builder graph of " + graph->architecture + " (" + std::to_string(shape.tokens) +
                     " tokens, " + std::to_string(shape.n_kv) + " KV slots, " + std::to_string(shape.outputs) +
                     " outputs)";
    im.init_contexts();
    Emitter(im, *graph, shape).run();
    im.finalize();
}

}  // namespace

std::shared_ptr<GgmlModel> GgmlModel::from_gguf(const std::shared_ptr<const GgufGraph>& graph,
                                                const std::string& gguf_path,
                                                const std::string& backend_name,
                                                const GraphShape& shape) {
    std::shared_ptr<GgmlModel> model(new GgmlModel());
    auto& im = *model->m_impl;
    im.init_backend(backend_name);
    im.load_weights(gguf_path);
    emit(im, graph, shape);
    return model;
}

std::shared_ptr<GgmlModel> GgmlModel::from_gguf(const std::shared_ptr<GgmlModel>& base,
                                                const GraphShape& shape,
                                                CacheMode cache_mode) {
    OPENVINO_ASSERT(base, "[GGML] from_gguf: base model is null");
    std::shared_ptr<GgmlModel> model(new GgmlModel());
    model->m_impl->fresh_caches = cache_mode == CacheMode::Fresh;
    model->m_impl->share_from(base, *base->m_impl);
    emit(*model->m_impl, base->m_impl->graph, shape);
    return model;
}

}  // namespace ggml_plugin
}  // namespace ov
