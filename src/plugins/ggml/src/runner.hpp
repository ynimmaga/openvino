// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/ivariable_state.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace frontend {
namespace gguf {
struct GgufGraph;
}  // namespace gguf
}  // namespace frontend

namespace ggml_plugin {

class GgmlModel;

struct PortDesc {
    std::string name;
    ov::element::Type type;
    ov::PartialShape shape;
};

using TensorMap = std::map<std::string, ov::SoPtr<ov::ITensor>>;

/// Executes a model's ggml graphs behind an OpenVINO-style interface. Each runner translates the
/// inputs/outputs an OpenVINO model of the same role would have (e.g. input_ids/attention_mask ->
/// logits for a stateful LLM) into the ggml graph inputs.
class Runner {
public:
    virtual ~Runner() = default;

    virtual std::vector<PortDesc> inputs() const = 0;
    virtual std::vector<PortDesc> outputs() const = 0;

    /// `outputs` holds one tensor per output port; the runner reshapes and fills it.
    virtual void infer(const TensorMap& inputs, const TensorMap& outputs) = 0;

    virtual std::vector<ov::SoPtr<ov::IVariableState>> states() const {
        return {};
    }

    virtual std::string backend_name() const = 0;

    /// Read-only compiled model properties specific to this runner (e.g. KV cache capacity).
    virtual ov::AnyMap properties() const {
        return {};
    }
};

/// Properties accepted by core.compile_model("<model>.gguf", "GGML", ...).
struct RunnerConfig {
    std::string backend;  // GGML_BACKEND: ggml device name ("Vulkan0", "CPU"); empty = auto
    size_t context = 0;   // GGML_CONTEXT_SIZE: KV slots; 0 = min(the model's context_length, 4096)
    std::vector<size_t> prefill_buckets{64};  // GGML_PREFILL_BUCKETS: token counts of the extra prefill graphs
    bool paged = false;  // GGML_PAGED: decoder with GenAI's paged attention (continuous batching) interface

    static RunnerConfig parse(const ov::AnyMap& properties);
};

/// Runner plus the GgmlModel behind it. The caller registers `model` as the weight base for the
/// (model file, GGML_BACKEND) pair when it uploaded the weights itself.
struct RunnerResult {
    std::shared_ptr<Runner> runner;
    std::shared_ptr<GgmlModel> model;
};

/// Emits the model's graphs and picks the runner from the inputs they declare. `base`, when
/// non-null, is the already-uploaded model of the same GGUF: the new graphs share its backend and
/// weights and keep their own KV caches (CacheMode::Fresh).
RunnerResult make_runner(const std::shared_ptr<const ov::frontend::gguf::GgufGraph>& graph,
                         const std::filesystem::path& gguf,
                         const RunnerConfig& config,
                         const std::shared_ptr<GgmlModel>& base = nullptr);

/// Fails fast if `model` declares any graph input not matched by `claimed`.
void validate_claimed_inputs(const GgmlModel& model, const std::set<std::string>& claimed, const std::string& runner_name);

}  // namespace ggml_plugin
}  // namespace ov
