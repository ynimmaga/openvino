// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "runner.hpp"

#include <algorithm>
#include <limits>
#include <sstream>

#include "decoder_runner.hpp"
#include "dit_runner.hpp"
#include "encoder_runner.hpp"
#include "paged_runner.hpp"
#include "vlm_runner.hpp"
#include "whisper_runner.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace ggml_plugin {

namespace {
int parse_thread_count(const ov::Any& value, const char* key) {
    int64_t n = 0;
    if (value.is<int32_t>()) {
        n = value.as<int32_t>();
    } else if (value.is<int64_t>()) {
        n = value.as<int64_t>();
    } else if (value.is<uint32_t>()) {
        n = static_cast<int64_t>(value.as<uint32_t>());
    } else if (value.is<uint64_t>()) {
        const uint64_t u = value.as<uint64_t>();
        OPENVINO_ASSERT(u <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                        "[GGML] ",
                        key,
                        " is out of range: ",
                        u);
        return static_cast<int>(u);
    } else {
        const std::string s = value.as<std::string>();
        size_t pos = 0;
        try {
            n = std::stoll(s, &pos);
        } catch (const std::exception&) {
            OPENVINO_THROW("[GGML] invalid ", key, " value: '", s, "'");
        }
        OPENVINO_ASSERT(pos == s.size(), "[GGML] invalid ", key, " value: '", s, "'");
    }
    OPENVINO_ASSERT(n >= 0 && n <= std::numeric_limits<int>::max(),
                    "[GGML] ",
                    key,
                    " must be >= 0 (0 = auto physical cores), got ",
                    n);
    return static_cast<int>(n);
}
}  // namespace

RunnerConfig RunnerConfig::parse(const ov::AnyMap& properties) {
    RunnerConfig config;
    if (auto it = properties.find("GGML_WEIGHTS"); it != properties.end()) {
        config.weights = it->second.as<std::string>();
    }
    if (auto it = properties.find("GGML_BACKEND"); it != properties.end()) {
        config.backend = it->second.as<std::string>();
    }
    if (auto it = properties.find("GGML_PAGED"); it != properties.end()) {
        const auto v = it->second.as<std::string>();
        config.paged = v == "YES" || v == "TRUE" || v == "true" || v == "1";
    }
    if (auto it = properties.find("GGML_CROSS"); it != properties.end()) {
        config.cross = it->second.as<std::string>();
    }
    const auto it_ov_threads = properties.find(ov::inference_num_threads.name());
    const auto it_ggml_threads = properties.find("GGML_THREADS");
    if (it_ov_threads != properties.end() && it_ggml_threads != properties.end()) {
        const int ov_n = parse_thread_count(it_ov_threads->second, ov::inference_num_threads.name());
        const int ggml_n = parse_thread_count(it_ggml_threads->second, "GGML_THREADS");
        OPENVINO_ASSERT(ov_n == ggml_n,
                        "[GGML] conflicting thread counts: INFERENCE_NUM_THREADS=",
                        ov_n,
                        " vs GGML_THREADS=",
                        ggml_n);
        config.n_threads = ggml_n;
    } else if (it_ggml_threads != properties.end()) {
        config.n_threads = parse_thread_count(it_ggml_threads->second, "GGML_THREADS");
    } else if (it_ov_threads != properties.end()) {
        config.n_threads = parse_thread_count(it_ov_threads->second, ov::inference_num_threads.name());
    }
    // "4:/path/decoder_b4.json;8:/path/decoder_b8.json"
    if (auto it = properties.find("GGML_BUCKETS"); it != properties.end()) {
        std::stringstream ss(it->second.as<std::string>());
        std::string entry;
        while (std::getline(ss, entry, ';')) {
            if (entry.empty()) {
                continue;
            }
            // "<tokens>:<artifact>" is accepted too; the token count and window come from the artifact.
            const auto colon = entry.find(':');
            const bool counted = colon != std::string::npos && colon > 0 &&
                                 entry.find_first_not_of("0123456789") == colon;
            config.buckets.emplace_back(counted ? entry.substr(colon + 1) : entry);
        }
    }
    return config;
}

RunnerResult make_runner(const std::filesystem::path& artifact, const RunnerConfig& config,
                         const std::shared_ptr<GgmlModel>& base) {
    OPENVINO_ASSERT(!config.weights.empty(), "[GGML] GGML_WEIGHTS (the .gguf with the model weights) is required");
    auto model = base ? GgmlModel::from_cgraph(artifact.string(), base, GgmlModel::CacheMode::Fresh)
                      : GgmlModel::from_cgraph(artifact.string(), config.weights.string(), config.backend, config.n_threads);
    const auto names = model->input_names();
    const auto has = [&](const char* name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    // stable-diffusion.cpp's Qwen-Image 2.1 transformer, with its inputs named by the capture hook
    if (has("dit_latent") && has("dit_context") && has("dit_pe")) {
        auto runner = std::make_shared<DitRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    // A causal decoder writes a KV cache (inp_kv_idx); positions may be absent (ALiBi).
    // Recurrent (Mamba / RWKV) layers keep per-sequence state selected by rs_s_copy instead.
    const bool decoder = (has("inp_kv_idx") || has("rs_s_copy")) && !has("KQ_mask");
    if (decoder && config.paged) {
        auto runner = std::make_shared<PagedDecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (decoder) {
        auto runner = std::make_shared<DecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (has("mel")) {
        auto runner = std::make_shared<WhisperEncoderRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    if (has("KQ_mask") && has("position")) {
        OPENVINO_ASSERT(!config.cross.empty(),
                        "[GGML] the whisper decoder needs GGML_CROSS (whisper.cross.json from dump_whisper SPLIT_CROSS=1)");
        // The cross graph weighs the same GGUF as the decoder: share its upload (the decoder
        // uploaded on a miss, or the registry base already held it) and keep separate caches --
        // project_cross round-trips its own cross K/V per audio window.
        auto cross = GgmlModel::from_cgraph(config.cross.string(), model, GgmlModel::CacheMode::Fresh);
        auto runner = std::make_shared<WhisperDecoderRunner>(model, std::move(cross));
        return {std::move(runner), std::move(model)};
    }
    if (has("inp_raw")) {
        auto runner = std::make_shared<VisionRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    // A bidirectional encoder: token ids, positions and a full (non-causal) mask, no KV cache.
    if (has("inp_tokens") && has("self_kq_mask") && has("out_ids")) {
        auto runner = std::make_shared<EncoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (has("inp_tokens") && model->node_count() <= 2) {
        auto runner = std::make_shared<TokenEmbeddingsRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    OPENVINO_THROW("[GGML] unrecognized artifact ", artifact, ": no runner handles its inputs");
}

void validate_claimed_inputs(const ov::ggml_cgraph_loader::GgmlModel& model,
                             const std::set<std::string>& claimed,
                             const std::string& runner_name) {
    const auto unbound = model.find_unbound_inputs(claimed);
    if (unbound.empty()) {
        return;
    }
    std::string detail;
    for (const auto& u : unbound) {
        if (!detail.empty()) {
            detail += "; ";
        }
        detail += u.id + " (name='" + u.name + "', ne=[" + std::to_string(u.ne[0]) + "," +
                  std::to_string(u.ne[1]) + "," + std::to_string(u.ne[2]) + "," +
                  std::to_string(u.ne[3]) + "]";
        if (!u.aliases.empty()) {
            detail += ", aliases=";
            for (size_t i = 0; i < u.aliases.size(); i++) {
                if (i > 0) detail += "/";
                detail += u.aliases[i];
            }
        }
        detail += ")";
    }
    OPENVINO_THROW("[GGML] ",
                   runner_name,
                   " cannot bind ",
                   unbound.size(),
                   " graph input(s): ",
                   detail,
                   " [producer: ",
                   model.producer().summary(),
                   "]. The artifact may contain a new upstream input that this plugin does not handle yet.");
}

}  // namespace ggml_plugin
}  // namespace ov
