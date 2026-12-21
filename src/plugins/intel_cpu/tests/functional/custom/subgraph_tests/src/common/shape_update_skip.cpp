// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {
/*
 * The graph updates shapes only of the nodes whose inputs changed since the previous inference
 * (Graph::ShapeUpdatePlan). The target shapes repeat and change back and forth, and the value-dependent Reshape gets
 * new target values while its input shapes stay the same:
 *
 *   data [?, 16]                                       target [2] (values change every inference)
 *       |
 *   12 x Add / Multiply / Relu
 *       |----------------------------|-------------------------|
 *   Reshape(target)          Reshape(ShapeOf -> [N, 4, 4])   Softmax (always updated)
 *       |                            |                          |
 *   ReduceSum(axis 1)            Multiply                     Add
 *       |                            |                          |
 *    result                       result                     result
 *
 * Single-threaded inference uses the sequential update strategy, multi-threaded the parallel one. One infer request
 * is used for all the inferences.
 */
using ShapeUpdateSkipParams = bool;  // single thread

class ShapeUpdateSkipTest : public testing::WithParamInterface<ShapeUpdateSkipParams>, public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ShapeUpdateSkipParams>& obj) {
        return obj.param ? "single_thread" : "multi_thread";
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        if (GetParam()) {
            configuration[ov::inference_num_threads.name()] = 1;
        }

        const InputShape dataShape = {{-1, 16}, {{2, 16}, {2, 16}, {7, 16}, {7, 16}, {2, 16}, {2, 16}, {7, 16}}};
        const InputShape targetShape = {{2}, {{2}, {2}, {2}, {2}, {2}, {2}, {2}}};
        init_input_shapes({dataShape, targetShape});

        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        auto target = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, inputDynamicShapes[1]);

        ov::Output<ov::Node> chain = data;
        for (size_t i = 0; i < 12; i++) {
            auto c = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16}, std::vector<float>(16, 0.5f + i));
            if (i % 3 == 0) {
                chain = std::make_shared<ov::op::v1::Add>(chain, c);
            } else if (i % 3 == 1) {
                chain = std::make_shared<ov::op::v1::Multiply>(chain, c);
            } else {
                chain = std::make_shared<ov::op::v0::Relu>(chain);
            }
        }

        // not a direct producer of a result (those are updated always); the sum makes the result depend on its shape
        auto valueReshape = std::make_shared<ov::op::v1::Reshape>(chain, target, false);
        auto valueSum =
            std::make_shared<ov::op::v1::ReduceSum>(valueReshape,
                                                    ov::op::v0::Constant::create(ov::element::i32, {1}, {1}),
                                                    false);

        auto rows = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(chain, ov::element::i32),
                                                         ov::op::v0::Constant::create(ov::element::i32, {1}, {0}),
                                                         ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
        auto shape = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{rows, ov::op::v0::Constant::create(ov::element::i32, {2}, {4, 4})},
            0);
        auto shapeReshape = std::make_shared<ov::op::v1::Reshape>(chain, shape, false);
        auto scaled = std::make_shared<ov::op::v1::Multiply>(
            shapeReshape,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {2.0f}));

        auto softmax = std::make_shared<ov::op::v8::Softmax>(chain, 1);
        auto shifted =
            std::make_shared<ov::op::v1::Add>(softmax, ov::op::v0::Constant::create(ov::element::f32, {1}, {1.0f}));

        function = std::make_shared<ov::Model>(ov::OutputVector{valueSum, scaled, shifted},
                                               ov::ParameterVector{data, target},
                                               "shape_update_skip");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        const auto rows = static_cast<int32_t>(targetInputStaticShapes[0][0]);
        // different target values, same target shape, on every inference
        const std::vector<std::vector<int32_t>> targets = {{rows, 16}, {rows * 2, 8}, {rows * 16, 1}};
        const auto& values = targets[m_inferCount++ % targets.size()];

        ov::test::utils::InputGenerateData inData(-5, 10, 100);
        inputs.insert({funcInputs[0].get_node_shared_ptr(),
                       utils::create_and_fill_tensor(ov::element::f32, targetInputStaticShapes[0], inData)});
        ov::Tensor target{ov::element::i32, targetInputStaticShapes[1]};
        std::copy(values.begin(), values.end(), target.data<int32_t>());
        inputs.insert({funcInputs[1].get_node_shared_ptr(), target});
    }

    // one request for all the inferences, so its port lookups cached at creation are reused with new tensors
    void infer() override {
        if (!inferRequest) {
            inferRequest = compiledModel.create_infer_request();
        }
        for (const auto& input : inputs) {
            inferRequest.set_tensor(input.first, input.second);
        }
        inferRequest.infer();
    }

private:
    size_t m_inferCount = 0;
};

TEST_P(ShapeUpdateSkipTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ShapeUpdateSkip,
                         ShapeUpdateSkipTest,
                         ::testing::Values(true, false),
                         ShapeUpdateSkipTest::getTestCaseName);

}  // namespace test
}  // namespace ov
