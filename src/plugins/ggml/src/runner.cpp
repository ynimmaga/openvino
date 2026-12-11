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
    if (auto it = properties.find("GGML_ALL_LOGITS"); it != properties.end()) {
        const auto v = it->second.as<std::string>();
        config.all_logits = v == "YES" || v == "TRUE" || v == "true" || v == "1";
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
    // The runner is chosen by the kinds of the artifact's input recipes.
    std::set<std::string> kinds;
    for (const auto& r : model->input_recipes()) {
        kinds.insert(r.kind);
    }
    const auto has = [&](const char* kind) {
        return kinds.count(kind) > 0;
    };
    // stable-diffusion.cpp's Qwen-Image 2.1 transformer
    if (has("dit_latent")) {
        auto runner = std::make_shared<DitRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    // A causal decoder writes a KV cache (kv_idx); recurrent (Mamba / RWKV) layers keep per-sequence
    // state instead. Whisper's decoder also writes a KV cache but reads learned positions.
    const bool decoder = (has("kv_idx") || has("recurrent_state_copy")) && !has("learned_positions");
    if (decoder && config.paged) {
        auto runner = std::make_shared<PagedDecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (decoder) {
        auto runner = std::make_shared<DecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (has("audio_features")) {
        auto runner = std::make_shared<WhisperEncoderRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    if (has("learned_positions") && has("kv_idx")) {
        OPENVINO_ASSERT(!config.cross.empty(),
                        "[GGML] the whisper decoder needs GGML_CROSS (whisper.cross.json from dump_whisper SPLIT_CROSS=1)");
        // The cross graph weighs the same GGUF as the decoder: share its upload (the decoder
        // uploaded on a miss, or the registry base already held it) and keep separate caches --
        // project_cross round-trips its own cross K/V per audio window.
        auto cross = GgmlModel::from_cgraph(config.cross.string(), model, GgmlModel::CacheMode::Fresh);
        auto runner = std::make_shared<WhisperDecoderRunner>(model, std::move(cross));
        return {std::move(runner), std::move(model)};
    }
    if (has("image")) {
        auto runner = std::make_shared<VisionRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    // A bidirectional encoder: token ids, positions and a full (non-causal) mask, no KV cache.
    if (has("token_ids") && has("bidir_mask")) {
        auto runner = std::make_shared<EncoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (kinds == std::set<std::string>{"token_ids"} && model->node_count() <= 2) {
        auto runner = std::make_shared<TokenEmbeddingsRunner>(model);
        return {std::move(runner), std::move(model)};
    }
    OPENVINO_THROW("[GGML] unrecognized artifact ", artifact, ": no runner handles its inputs");
}

}  // namespace ggml_plugin
}  // namespace ov
