// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "builder/blocks/attention.hpp"

namespace ov::frontend::gguf {

struct DecoderConfig;
class GraphEmitter;

namespace blocks {

// qwen4exp hyper-connection mixer: grouped RMSNorm + down/up gate pair over the hc parallel
// streams, collapsed by their mean (llama.cpp build_hc_mix). Returns {mixed [1,1,T,n_embd],
// inject [1,1,T,hc] ("" when the weights carry no inject rows)}. `prefix` selects the weight
// family: "blk.N.hc_attn_" / "blk.N.hc_ffn_" / "output_hc_" (the head mixer has no inject).
std::pair<std::string, std::string> hc_mix(GraphEmitter& e,
                                           const DecoderConfig& cfg,
                                           const std::string& x,
                                           const std::string& prefix,
                                           const std::string& name);

// qwen4exp hyper-connection combiner: residual + block_out broadcast over the hc streams and
// scaled by 2*sigmoid(inject) (llama.cpp build_hc_combine).
std::string hc_combine(GraphEmitter& e,
                       const DecoderConfig& cfg,
                       const std::string& residual,
                       const std::string& block_out,
                       const std::string& inject,
                       const std::string& name);

// qwen4exp PLE n-gram module (llama.cpp build_ple + build_inp_ple): gathers n_heads rows of
// per_layer_token_embd at the host-computed "ple_rows" indices, gates the projection with a
// signed-sqrt sigmoid, adds a dilated depthwise conv over a recurrent history, and adds both to
// the hc-wide hidden state. Registers the "ple_rows" model input and the conv state.
std::string ple(GraphEmitter& e, const DecoderConfig& cfg, int il, const std::string& hidden);

// One qwen4exp layer over the hc-wide residual: PLE (when present), hyper-connection attention
// mix, full attention | gated delta-net, hc combine, hyper-connection FFN mix, MoE + shared
// expert, hc combine. Returns the next hc-wide residual (llama.cpp graph ctor loop).
std::string qwen4exp_layer(GraphEmitter& e,
                           const DecoderConfig& cfg,
                           const KvCachePlan& kv,
                           int il,
                           const std::string& res_hc);

}  // namespace blocks
}  // namespace ov::frontend::gguf
