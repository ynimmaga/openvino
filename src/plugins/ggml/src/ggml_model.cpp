// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The GgmlModel surface: backend/buffer plumbing, input and output access, metadata read-back.
// The graph itself is emitted from the GGUF frontend's builder graph (gguf_emitter.cpp).
//
// This file links ggml; the runners, which include ggml_model.hpp only, do not.

#include "ggml_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ggml_model_impl.hpp"

namespace ov {
namespace ggml_plugin {

GgmlModel::GgmlModel() : m_impl(new Impl()) {}
GgmlModel::~GgmlModel() = default;

namespace {

// GGML_COMPARE_CPU=<step>: on that compute() call, run the graph node by node on the model's backend
// and on a CPU copy, and print the nodes whose results diverge most (debugging backend numerics).
struct CompareState {
    int printed = 0;
};

bool compare_node(int index, ggml_tensor* t1, ggml_tensor* t2, void* user_data) {
    auto* st = static_cast<CompareState*>(user_data);
    if (t1->type != GGML_TYPE_F32 || st->printed >= 12) {
        return true;
    }
    const size_t n = ggml_nelements(t1);
    std::vector<float> a(n), b(n);
    ggml_backend_tensor_get(t1, a.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(t2, b.data(), 0, n * sizeof(float));
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < n; i++) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(a[i] - b[i])));
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(b[i])));
    }
    const double rel = max_diff / (max_ref + 1e-6);
    if (rel > 1e-2 || std::isnan(max_diff)) {
        fprintf(stderr, "[GGML compare] node %d %s (%s): max |diff| %.4g, max |cpu| %.4g, rel %.3g\n", index,
                ggml_get_name(t1), ggml_op_desc(t1), max_diff, max_ref, rel);
        st->printed++;
    }
    return true;
}

}  // namespace

bool GgmlModel::compute() {
    static const int compare_step = std::getenv("GGML_COMPARE_CPU") ? std::atoi(std::getenv("GGML_COMPARE_CPU")) : -1;
    static int step = 0;
    if (compare_step >= 0 && step++ == compare_step && !m_impl->sched) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        CompareState st;
        const bool ok = ggml_backend_compare_graph_backend(m_impl->backend, cpu, m_impl->gf, compare_node, &st, nullptr, 0);
        ggml_backend_free(cpu);
        fprintf(stderr, "[GGML compare] step %d done, %d diverging nodes printed\n", compare_step, st.printed);
        return ok;
    }
    if (m_impl->sched) {
        return ggml_backend_sched_graph_compute(m_impl->sched, m_impl->gf) == GGML_STATUS_SUCCESS;
    }
    return ggml_backend_graph_compute(m_impl->backend, m_impl->gf) == GGML_STATUS_SUCCESS;
}

bool GgmlModel::write_input(const std::string& name, const void* data, size_t bytes) {
    auto it = m_impl->out.externals.find(name);
    if (it == m_impl->out.externals.end()) {
        return false;
    }
    OPENVINO_ASSERT(bytes <= ggml_nbytes(it->second),
                    "[GGML] write_input('", name, "'): ", bytes, " bytes exceeds tensor size ",
                    ggml_nbytes(it->second));
    ggml_backend_tensor_set(it->second, data, 0, bytes);
    return true;
}

size_t GgmlModel::input_size(const std::string& name) const {
    auto it = m_impl->out.externals.find(name);
    return it == m_impl->out.externals.end() ? 0 : static_cast<size_t>(ggml_nelements(it->second));
}

int GgmlModel::mask_window(const std::string& name) const {
    const auto it = m_impl->swa_window.find(name);
    return it == m_impl->swa_window.end() ? 0 : it->second;
}

const std::string& GgmlModel::description() const {
    return m_impl->description;
}

const std::shared_ptr<const ov::frontend::gguf::GgufGraph>& GgmlModel::graph() const {
    return m_impl->graph;
}

std::vector<std::string> GgmlModel::input_names() const {
    std::vector<std::string> names;
    names.reserve(m_impl->out.externals.size());
    for (const auto& kv : m_impl->out.externals) {
        names.push_back(kv.first);
    }
    return names;
}

std::vector<UnboundInputInfo> GgmlModel::find_unbound_inputs(const std::set<std::string>& claimed_names) const {
    std::vector<UnboundInputInfo> unbound;
    for (const auto& rec : m_impl->graph_inputs) {
        bool bound = claimed_names.count(rec.name) > 0;
        std::vector<std::string> aliases;
        for (const auto& [alias, tensor] : m_impl->out.externals) {
            if (tensor == rec.tensor) {
                aliases.push_back(alias);
                if (claimed_names.count(alias) > 0) {
                    bound = true;
                }
            }
        }
        if (!bound) {
            UnboundInputInfo info;
            info.id = rec.id;
            info.name = rec.name;
            info.aliases = std::move(aliases);
            for (int d = 0; d < 4; d++) {
                info.ne[d] = rec.ne[d];
            }
            unbound.push_back(std::move(info));
        }
    }
    return unbound;
}

size_t GgmlModel::logits_size() const {
    return static_cast<size_t>(m_impl->out.last->ne[0]);
}

void GgmlModel::read_logits(float* out) const {
    // With a scheduler the logits may live on the CPU fallback backend; read through the one that owns them.
    ggml_backend_t backend =
        m_impl->sched ? ggml_backend_sched_get_tensor_backend(m_impl->sched, m_impl->out.last) : m_impl->backend;
    if (!backend) {
        ggml_backend_tensor_get(m_impl->out.last, out, 0, logits_size() * sizeof(float));
        return;
    }
    ggml_backend_tensor_get_async(backend, m_impl->out.last, out, 0, logits_size() * sizeof(float));
    ggml_backend_synchronize(backend);
}

size_t GgmlModel::output_size() const {
    const ggml_tensor* t = m_impl->out.last;
    return static_cast<size_t>(t->ne[0]) * t->ne[1] * t->ne[2] * t->ne[3];
}

void GgmlModel::read_output(float* out) const {
    ggml_backend_tensor_get(m_impl->out.last, out, 0, output_size() * sizeof(float));
}

const std::map<std::string, ggml_tensor*>& GgmlModel::externals() const {
    return m_impl->out.externals;
}

size_t GgmlModel::input_nbytes(const std::string& name) const {
    auto it = m_impl->out.externals.find(name);
    return it == m_impl->out.externals.end() ? 0 : ggml_nbytes(it->second);
}

bool GgmlModel::read_input(const std::string& name, void* dst, size_t bytes) const {
    auto it = m_impl->out.externals.find(name);
    if (it == m_impl->out.externals.end() || bytes > ggml_nbytes(it->second)) {
        return false;
    }
    ggml_backend_tensor_get(it->second, dst, 0, bytes);
    return true;
}

bool GgmlModel::gguf_meta_f32(const std::string& key, float& out) const {
    if (!m_impl->gg) {
        return false;
    }
    const int64_t id = gguf_find_key(m_impl->gg, key.c_str());
    if (id < 0 || gguf_get_kv_type(m_impl->gg, id) != GGUF_TYPE_FLOAT32) {
        return false;
    }
    out = gguf_get_val_f32(m_impl->gg, id);
    return true;
}

bool GgmlModel::gguf_meta_str(const std::string& key, std::string& out) const {
    if (!m_impl->gg) {
        return false;
    }
    const int64_t id = gguf_find_key(m_impl->gg, key.c_str());
    if (id < 0 || gguf_get_kv_type(m_impl->gg, id) != GGUF_TYPE_STRING) {
        return false;
    }
    out = gguf_get_val_str(m_impl->gg, id);
    return true;
}

bool GgmlModel::gguf_meta_i32(const std::string& key, int32_t& out) const {
    if (!m_impl->gg) {
        return false;
    }
    const int64_t id = gguf_find_key(m_impl->gg, key.c_str());
    if (id < 0) {
        return false;
    }
    // GGUF writers vary on the signedness of a plain integer field (e.g. image_size is UINT32
    // here); gguf_get_val_i32/u32 assert on an exact type match, so try both.
    switch (gguf_get_kv_type(m_impl->gg, id)) {
    case GGUF_TYPE_INT32:
        out = gguf_get_val_i32(m_impl->gg, id);
        return true;
    case GGUF_TYPE_UINT32:
        out = static_cast<int32_t>(gguf_get_val_u32(m_impl->gg, id));
        return true;
    default:
        return false;
    }
}

bool GgmlModel::gguf_meta_f32_array(const std::string& key, std::vector<float>& out) const {
    if (!m_impl->gg) {
        return false;
    }
    const int64_t id = gguf_find_key(m_impl->gg, key.c_str());
    if (id < 0 || gguf_get_arr_type(m_impl->gg, id) != GGUF_TYPE_FLOAT32) {
        return false;
    }
    const size_t n = gguf_get_arr_n(m_impl->gg, id);
    const float* data = static_cast<const float*>(gguf_get_arr_data(m_impl->gg, id));
    out.assign(data, data + n);
    return true;
}

namespace {

// Raw element data of a GGUF array of exactly `type`, or nullptr.
const void* gguf_array(gguf_context* gg, const std::string& key, gguf_type type, size_t& n) {
    if (!gg) {
        return nullptr;
    }
    const int64_t id = gguf_find_key(gg, key.c_str());
    if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gg, id) != type) {
        return nullptr;
    }
    n = gguf_get_arr_n(gg, id);
    return gguf_get_arr_data(gg, id);
}

}  // namespace

bool GgmlModel::gguf_meta_u64_array(const std::string& key, std::vector<uint64_t>& out) const {
    size_t n = 0;
    const auto* data = static_cast<const uint64_t*>(gguf_array(m_impl->gg, key, GGUF_TYPE_UINT64, n));
    if (!data) {
        return false;
    }
    out.assign(data, data + n);
    return true;
}

ggml_tensor* GgmlModel::logits() const {
    return m_impl->out.last;
}

size_t GgmlModel::node_count() const {
    return static_cast<size_t>(ggml_graph_n_nodes(m_impl->gf));
}

bool GgmlModel::uses_alibi() const {
    return m_impl->alibi;
}

std::string GgmlModel::backend_name() const {
    std::string name = ggml_backend_name(m_impl->backend);
    if (!m_impl->fallback_ops.empty()) {
        name += " (CPU for";
        for (const auto& op : m_impl->fallback_ops) {
            name += " " + op;
        }
        name += ")";
    }
    return name;
}

bool GgmlModel::has_recurrent_state() const {
    if (!m_impl->out.state_names.empty()) {
        return true;
    }
    for (const auto& kv : m_impl->out.externals) {
        if (kv.first.rfind("cache_r_", 0) == 0 || kv.first.rfind("cache_s_", 0) == 0) {
            return true;
        }
    }
    return false;
}

void GgmlModel::zero_recurrent_state() {
    for (const auto& kv : m_impl->out.externals) {
        if (kv.first.rfind("cache_r_", 0) == 0 || kv.first.rfind("cache_s_", 0) == 0 || m_impl->out.state_names.count(kv.first)) {
            ggml_backend_tensor_memset(kv.second, 0, 0, ggml_nbytes(kv.second));
        }
    }
}

size_t GgmlModel::zero_caches(const std::string& prefix) {
    size_t n = 0;
    for (const auto& kv : m_impl->out.externals) {
        if (kv.first.rfind(prefix, 0) == 0) {
            ggml_backend_tensor_memset(kv.second, 0, 0, ggml_nbytes(kv.second));
            n++;
        }
    }
    return n;
}

void GgmlModel::copy_cache_slots(size_t src, size_t dst, size_t n) {
    std::vector<uint8_t> rows;
    for (const auto& kv : m_impl->out.externals) {
        ggml_tensor* t = kv.second;
        if (kv.first.rfind("cache_", 0) != 0 || static_cast<size_t>(t->ne[1]) < std::max(src, dst) + n) {
            continue;
        }
        const size_t row = t->nb[1];
        rows.resize(n * row);
        ggml_backend_tensor_get(t, rows.data(), src * row, rows.size());
        ggml_backend_tensor_set(t, rows.data(), dst * row, rows.size());
    }
}

size_t GgmlModel::context_size() const {
    return m_impl->n_kv;
}

}  // namespace ggml_plugin
}  // namespace ov
