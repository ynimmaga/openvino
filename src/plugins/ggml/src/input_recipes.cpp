// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "input_recipes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <nlohmann/json.hpp>

#include "openvino/core/except.hpp"

namespace ov {
namespace ggml_plugin {

namespace {

using json = nlohmann::json;

const std::map<std::string, InputKind>& kinds() {
    static const std::map<std::string, InputKind> k{
        {"token_ids", InputKind::TokenIds},
        {"embeddings", InputKind::Embeddings},
        {"zeros", InputKind::Zeros},
        {"positions", InputKind::Positions},
        {"learned_positions", InputKind::LearnedPositions},
        {"kv_idx", InputKind::KvIdx},
        {"out_ids", InputKind::OutIds},
        {"causal_mask", InputKind::CausalMask},
        {"bidir_mask", InputKind::BidirMask},
        {"attn_temp_scale", InputKind::AttnTempScale},
        {"ngram_ple_hash", InputKind::NgramPleHash},
        {"t5_rel_pos_bucket", InputKind::T5RelPosBucket},
        {"recurrent_state_copy", InputKind::RecurrentStateCopy},
        {"image", InputKind::Image},
        {"audio_features", InputKind::AudioFeatures},
        {"encoder_states", InputKind::EncoderStates},
        {"dit_latent", InputKind::DitLatent},
        {"dit_context", InputKind::DitContext},
        {"dit_timestep", InputKind::DitTimestep},
        {"dit_pe", InputKind::DitPe},
        {"dit_text_mask", InputKind::DitTextMask},
    };
    return k;
}

/// Reads one recipe's parameters by the kind's schema (an integer parameter must be a JSON
/// integer, a number one may be either), failing with the leaf and producer on any mismatch.
class Params {
public:
    Params(const std::string& text, const std::string& where) : m_where(where) {
        try {
            m_p = json::parse(text);
        } catch (const json::exception& e) {
            fail(std::string("malformed params: ") + e.what());
        }
        if (!m_p.is_object()) {
            fail("params must be a JSON object");
        }
    }

    int64_t integer(const char* key) const {
        const auto& v = at(key);
        if (!v.is_number_integer()) {
            fail(std::string("'") + key + "' must be an integer");
        }
        return v.get<int64_t>();
    }
    double number(const char* key) const {
        const auto& v = at(key);
        if (!v.is_number()) {
            fail(std::string("'") + key + "' must be a number");
        }
        return v.get<double>();
    }
    bool boolean(const char* key) const {
        const auto& v = at(key);
        if (!v.is_boolean()) {
            fail(std::string("'") + key + "' must be true or false");
        }
        return v.get<bool>();
    }
    std::vector<uint64_t> u64s(const char* key) const {
        const auto& v = at(key);
        if (!v.is_array()) {
            fail(std::string("'") + key + "' must be an array of non-negative integers");
        }
        std::vector<uint64_t> out;
        for (const auto& e : v) {
            if (!e.is_number_unsigned() && !(e.is_number_integer() && e.get<int64_t>() >= 0)) {
                fail(std::string("'") + key + "' must be an array of non-negative integers");
            }
            out.push_back(e.get<uint64_t>());
        }
        return out;
    }

    [[noreturn]] void fail(const std::string& what) const {
        OPENVINO_THROW("[GGML] ", m_where, ": ", what);
    }

private:
    const json& at(const char* key) const {
        if (!m_p.contains(key)) {
            fail(std::string("missing parameter '") + key + "'");
        }
        return m_p.at(key);
    }

    json m_p;
    std::string m_where;
};

}  // namespace

InputPlan::InputPlan(const GgmlModel& model, const std::string& runner, const std::set<InputKind>& allowed)
    : m_runner(runner) {
    for (const auto& r : model.input_recipes()) {
        const std::string where = runner + ": input recipe '" + r.kind + "' for leaf '" + r.leaf_id + "' (name '" +
                                  r.leaf_name + "', " + r.type + ") [producer: " + model.producer().summary() + "]";
        const auto k = kinds().find(r.kind);
        OPENVINO_ASSERT(k != kinds().end(),
                        "[GGML] ",
                        where,
                        ": this plugin does not implement the kind; the artifact needs a newer GGML plugin");
        OPENVINO_ASSERT(allowed.count(k->second), "[GGML] ", where, ": ", runner, " cannot fill this kind of input");
        const Params p(r.params_json, where);
        auto require_type = [&](std::initializer_list<const char*> types) {
            for (const char* t : types) {
                if (r.type == t) {
                    return;
                }
            }
            p.fail("unexpected tensor type " + r.type);
        };
        BoundInput in;
        in.kind = k->second;
        in.kind_name = r.kind;
        in.name = r.leaf_id;
        in.leaf_name = r.leaf_name;
        in.type = r.type;
        in.size = static_cast<size_t>(r.ne[0] * r.ne[1] * r.ne[2] * r.ne[3]);
        switch (in.kind) {
        case InputKind::TokenIds:
        case InputKind::LearnedPositions:
        case InputKind::OutIds:
        case InputKind::RecurrentStateCopy:
            require_type({"i32"});
            break;
        case InputKind::KvIdx:
            require_type({"i64"});
            break;
        case InputKind::Zeros:
            break;
        case InputKind::Embeddings:
            require_type({"f32"});
            in.hidden = p.integer("hidden");
            if (in.hidden <= 0 || r.ne[0] != in.hidden) {
                p.fail("'hidden' must be the input's row width " + std::to_string(r.ne[0]));
            }
            break;
        case InputKind::Positions:
            require_type({"i32"});
            in.streams = p.integer("streams");
            if ((in.streams != 1 && in.streams != 4) || in.size % static_cast<size_t>(in.streams) != 0) {
                p.fail("'streams' must be 1 or 4 and divide the input's " + std::to_string(in.size) + " elements");
            }
            break;
        case InputKind::CausalMask:
        case InputKind::BidirMask:
            require_type({"f16", "f32"});
            in.window = p.integer("window");
            in.alibi = p.boolean("alibi");
            if (in.window < 0) {
                p.fail("'window' must be >= 0");
            }
            break;
        case InputKind::AttnTempScale:
            require_type({"f32"});
            in.temp_scale = p.number("scale");
            in.temp_offset = p.number("offset");
            in.temp_floor = p.integer("floor");
            if (in.temp_scale == 0 || in.temp_floor <= 0) {
                p.fail("'scale' must be non-zero and 'floor' > 0");
            }
            break;
        case InputKind::NgramPleHash:
            require_type({"i32"});
            in.ngram = p.integer("ngram");
            in.per_gram = p.integer("per_gram");
            in.eos = p.integer("eos");
            in.multipliers = p.u64s("multipliers");
            in.offsets = p.u64s("offsets");
            in.vocab = p.u64s("vocab");
            if (in.ngram < 2 || in.per_gram < 1) {
                p.fail("'ngram' must be >= 2 and 'per_gram' >= 1");
            }
            // bound both by the table lengths first, so the product below cannot overflow
            if (in.multipliers.size() < static_cast<size_t>(in.ngram) ||
                in.offsets.size() < static_cast<size_t>(in.per_gram)) {
                p.fail("the n-gram tables do not match ngram / per_gram or the input's size");
            }
            in.n_heads = (in.ngram - 1) * in.per_gram;
            if (in.offsets.size() != static_cast<size_t>(in.n_heads) ||
                in.vocab.size() != static_cast<size_t>(in.n_heads) || in.size % static_cast<size_t>(in.n_heads) != 0) {
                p.fail("the n-gram tables do not match ngram / per_gram or the input's size");
            }
            for (const uint64_t v : in.vocab) {
                if (v == 0) {
                    p.fail("'vocab' sizes must be > 0");
                }
            }
            break;
        case InputKind::T5RelPosBucket:
            require_type({"i32"});
            in.n_buckets = p.integer("n_buckets");
            in.max_distance = p.integer("max_distance");
            // the exact range is n_buckets / 4 wide; the log range runs out to max_distance
            if (in.n_buckets < 4 || in.max_distance <= in.n_buckets / 4) {
                p.fail("'n_buckets' must be >= 4 and 'max_distance' > n_buckets / 4");
            }
            break;
        case InputKind::Image:
        case InputKind::AudioFeatures:
        case InputKind::EncoderStates:
        case InputKind::DitTimestep:
        case InputKind::DitTextMask:
            require_type({"f32"});
            break;
        case InputKind::DitLatent:
            require_type({"f32"});
            in.channels = p.integer("channels");
            if (in.channels <= 0 || in.size % static_cast<size_t>(in.channels) != 0) {
                p.fail("'channels' must divide the input's " + std::to_string(in.size) + " elements");
            }
            break;
        case InputKind::DitContext:
            require_type({"f32"});
            in.context = p.integer("context");
            if (in.context <= 0 || in.size % static_cast<size_t>(in.context) != 0) {
                p.fail("'context' must divide the input's " + std::to_string(in.size) + " elements");
            }
            break;
        case InputKind::DitPe:
            require_type({"f32"});
            in.head_dim = p.integer("head_dim");
            if (in.head_dim <= 0 || in.head_dim % 2 != 0) {
                p.fail("'head_dim' must be even and > 0");
            }
            break;
        }
        m_inputs.push_back(std::move(in));
    }
}

const BoundInput* InputPlan::find(InputKind kind) const {
    for (const auto& in : m_inputs) {
        if (in.kind == kind) {
            return &in;
        }
    }
    return nullptr;
}

const BoundInput& InputPlan::require(InputKind kind) const {
    if (const BoundInput* in = find(kind)) {
        return *in;
    }
    std::string name = "?";
    for (const auto& [n, k] : kinds()) {
        if (k == kind) {
            name = n;
        }
    }
    OPENVINO_THROW("[GGML] ", m_runner, ": the artifact has no '", name, "' input");
}

float attn_temp_scale(const BoundInput& in, int32_t pos) {
    const double steps = std::floor((static_cast<double>(pos) + in.temp_offset) / static_cast<double>(in.temp_floor));
    return static_cast<float>(std::log(steps + 1.0) * in.temp_scale + 1.0);
}

std::vector<int32_t> rope_positions(const BoundInput& in, const int32_t* pos, size_t rows, size_t bucket) {
    const size_t streams = static_cast<size_t>(in.streams);
    std::vector<int32_t> out(bucket * streams, 0);
    for (size_t i = 0; i < rows; i++) {
        for (size_t s = 0; s < streams; s++) {
            out[s * bucket + i] = (streams == 4 && s == 3) ? 0 : pos[i];
        }
    }
    return out;
}

std::vector<int32_t> ngram_ple_rows(const BoundInput& in,
                                    const std::vector<int64_t>& history,
                                    size_t first,
                                    size_t rows,
                                    size_t bucket) {
    const int64_t n_prev = in.ngram - 1;
    std::vector<int32_t> idx(static_cast<size_t>(in.n_heads) * bucket, 0);
    std::vector<int64_t> ctx(static_cast<size_t>(in.ngram));
    for (size_t i = 0; i < rows; i++) {
        const int64_t at = static_cast<int64_t>(first + i);
        ctx[0] = history.at(static_cast<size_t>(at));
        bool cut = false;
        for (int64_t s = 1; s <= n_prev; s++) {
            const int64_t t = (cut || at - s < 0) ? -1 : history[static_cast<size_t>(at - s)];
            cut = cut || t < 0 || t == in.eos;
            ctx[s] = cut ? in.eos : t;
        }
        for (int64_t n = 2; n <= in.ngram; n++) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * in.multipliers[0];
            for (int64_t j = 1; j < n; j++) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * in.multipliers[j];
            }
            for (int64_t g = 0; g < in.per_gram; g++) {
                const size_t h = static_cast<size_t>((n - 2) * in.per_gram + g);
                idx[i * in.n_heads + h] = static_cast<int32_t>(mixed % in.vocab[h] + in.offsets[h]);
            }
        }
    }
    return idx;
}

int32_t t5_rel_pos_bucket(const BoundInput& in, int32_t x, int32_t y) {
    const int32_t n_buckets = static_cast<int32_t>(in.n_buckets) >> 1;
    const int64_t max_exact = n_buckets >> 1;
    int32_t rel = x - y;
    const int32_t bucket = (rel > 0) * n_buckets;
    rel = std::abs(rel);
    if (rel < max_exact) {
        return bucket + rel;  // before the log: log(0) is -inf, and casting it to int is UB
    }
    int32_t large =
        static_cast<int32_t>(std::floor(max_exact + std::log(1.0 * rel / max_exact) * (n_buckets - max_exact) /
                                                        std::log(1.0 * in.max_distance / max_exact)));
    large = std::min<int32_t>(large, n_buckets - 1);
    return bucket + large;
}

}  // namespace ggml_plugin
}  // namespace ov
