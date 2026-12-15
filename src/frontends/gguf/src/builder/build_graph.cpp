// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The builder's GGML op graph for consumers that execute it themselves (dev API).

#include "builder/arch_registry.hpp"
#include "builder/gguf_builder.hpp"
#include "builder/gguf_graph.hpp"
#include "op_table.hpp"
#include "openvino/core/except.hpp"
#include "quant/gguf.hpp"

namespace ov::frontend::gguf {

namespace {
// The GGML device runs the generic decoder-family builders (GGML ops, translated by the plugin's
// own emitter). The catalog's dedicated qwen4exp builder emits OpenVINO ops (QSAIndexer,
// SparseAttention, NGramHashFunction) that only the OpenVINO devices translate, so for the GGML
// device qwen4exp resolves back to the decoder family with the qwen4exp blocks.
const ArchRegistry& ggml_device_arch_registry() {
    static const ArchRegistry registry = [] {
        ArchRegistry r(builtin_architectures());
        r.add(make_decoder_architecture("qwen4exp", RopeMode::Interleaved), RegistrationMode::Replace);
        return r;
    }();
    return registry;
}
}  // namespace

std::shared_ptr<const GgufGraph> build_graph(const std::filesystem::path& file) {
    // The component selects the graph the architecture builds; "" is the main decoder graph
    // (the only component the GGML device runs). ggml_device keeps the blocks on ggml-emittable
    // ops (no converter-only layouts).
    return make_gguf_builder(get_gguf_data(file), ggml_device_arch_registry(), /*ggml_device=*/true)(
        get_supported_ops(), /*component=*/"");
}

std::shared_ptr<const GgufGraph> build_graph(const std::vector<std::filesystem::path>& files) {
    return make_gguf_builder(get_gguf_data(files), ggml_device_arch_registry(), /*ggml_device=*/true)(
        get_supported_ops(), /*component=*/"");
}

GgufGraphWeight graph_weight(const GgufOp& op) {
    OPENVINO_ASSERT(op.op_type == "GGML_OP_NONE", "[GGUF] ", op.name, " is not a weight leaf");
    const auto source = op.attributes.find("gguf_source");
    OPENVINO_ASSERT(source != op.attributes.end(), "[GGUF] weight leaf ", op.name, " has no gguf_source");
    const auto& weight = source->second.as<GgufWeight>();
    return {weight.source_name, weight.shape, static_cast<int>(weight.qtype), weight.native, weight.data};
}

}  // namespace ov::frontend::gguf
