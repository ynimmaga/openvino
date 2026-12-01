// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "runner.hpp"

#include <algorithm>
#include <sstream>

#include "decoder_runner.hpp"
#include "ggml_model.hpp"
#include "openvino/core/except.hpp"
#include "paged_runner.hpp"

namespace ov {
namespace ggml_plugin {

namespace {

size_t parse_count(const ov::Any& value, const char* property) {
    const std::string text = value.as<std::string>();
    size_t pos = 0;
    unsigned long long count = 0;
    try {
        count = std::stoull(text, &pos);
    } catch (const std::exception&) {
        pos = 0;
    }
    OPENVINO_ASSERT(pos > 0 && pos == text.size(), "[GGML] ", property, " must be a token count, got '", text, "'");
    return static_cast<size_t>(count);
}

bool parse_flag(const ov::Any& value) {
    if (value.is<bool>()) {
        return value.as<bool>();
    }
    const auto v = value.as<std::string>();
    return v == "YES" || v == "TRUE" || v == "true" || v == "1";
}

}  // namespace

RunnerConfig RunnerConfig::parse(const ov::AnyMap& properties) {
    for (const char* removed : {"GGML_WEIGHTS", "GGML_BUCKETS", "GGML_CROSS"}) {
        OPENVINO_ASSERT(!properties.count(removed),
                        "[GGML] ",
                        removed,
                        " belongs to the dumped-artifact flow; compile the .gguf itself: "
                        "core.compile_model(\"<model>.gguf\", \"GGML\")");
    }
    RunnerConfig config;
    if (auto it = properties.find("GGML_BACKEND"); it != properties.end()) {
        config.backend = it->second.as<std::string>();
    }
    if (auto it = properties.find("GGML_PAGED"); it != properties.end()) {
        config.paged = parse_flag(it->second);
    }
    if (auto it = properties.find("GGML_CONTEXT_SIZE"); it != properties.end()) {
        config.context = parse_count(it->second, "GGML_CONTEXT_SIZE");
    }
    // "64" or "16,64"; empty for none.
    if (auto it = properties.find("GGML_PREFILL_BUCKETS"); it != properties.end()) {
        config.prefill_buckets.clear();
        std::stringstream ss(it->second.as<std::string>());
        std::string entry;
        while (std::getline(ss, entry, ',')) {
            entry.erase(std::remove(entry.begin(), entry.end(), ' '), entry.end());
            if (entry.empty()) {
                continue;
            }
            const size_t tokens = parse_count(entry, "GGML_PREFILL_BUCKETS");
            if (tokens > 1) {
                config.prefill_buckets.push_back(tokens);
            }
        }
    }
    std::sort(config.prefill_buckets.begin(), config.prefill_buckets.end());
    config.prefill_buckets.erase(std::unique(config.prefill_buckets.begin(), config.prefill_buckets.end()),
                                 config.prefill_buckets.end());
    return config;
}

RunnerResult make_runner(const std::shared_ptr<const ov::frontend::gguf::GgufGraph>& graph,
                         const std::filesystem::path& gguf,
                         const RunnerConfig& config,
                         const std::shared_ptr<GgmlModel>& base) {
    // The main graph steps one token; the paged runner needs every row's logits.
    const GraphShape shape{1, config.context, 1};
    auto model = base ? GgmlModel::from_gguf(base, shape, GgmlModel::CacheMode::Fresh)
                      : GgmlModel::from_gguf(graph, gguf.string(), config.backend, shape);
    const auto names = model->input_names();
    const auto has = [&](const char* name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    // A causal decoder writes a KV cache (inp_kv_idx).
    if (has("inp_kv_idx") && config.paged) {
        auto runner = std::make_shared<PagedDecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    if (has("inp_kv_idx")) {
        auto runner = std::make_shared<DecoderRunner>(model, config);
        return {std::move(runner), std::move(model)};
    }
    OPENVINO_THROW("[GGML] ", model->description(), ": no runner handles its inputs");
}

void validate_claimed_inputs(const GgmlModel& model, const std::set<std::string>& claimed, const std::string& runner_name) {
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
                   " [",
                   model.description(),
                   "]. The builder graph has an input that this plugin does not handle yet.");
}

}  // namespace ggml_plugin
}  // namespace ov
