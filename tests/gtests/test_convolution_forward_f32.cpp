/*******************************************************************************
* Copyright 2016 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include <algorithm>
#include <array>
#include <unordered_map>

#include "dnnl_test_common.hpp"
#include "gtest/gtest.h"

#include "oneapi/dnnl/dnnl.hpp"
#include "test_convolution_forward_common.hpp"
namespace dnnl {

using convolution_test = convolution_forward_test_t<float, float, float, float>;

TEST_P(convolution_test, TestConvolution) {}

namespace {

enum class zero_ic_post_ops_t { none, sum_relu, binary_add };

struct zero_ic_params_t {
    bool with_bias;
    int groups;
    memory::format_tag data_format;
    zero_ic_post_ops_t post_ops;
};

class convolution_zero_ic_test_t
    : public ::testing::TestWithParam<zero_ic_params_t> {};

TEST_P(convolution_zero_ic_test_t, WritesDestination) {
    using dt = memory::data_type;
    using tag = memory::format_tag;
    const auto &params = GetParam();
    const auto eng = get_test_engine();
    constexpr int batches = 2;
    constexpr int channels = 4;
    constexpr int height = 3;
    constexpr int width = 3;
    constexpr int spatial = height * width;

    const auto src_md = memory::desc(
            {batches, 0, height, width}, dt::f32, params.data_format);
    const auto weights_md = params.groups == 1
            ? memory::desc({channels, 0, 1, 1}, dt::f32, tag::oihw)
            : memory::desc({params.groups, channels / params.groups, 0, 1, 1},
                      dt::f32, tag::goihw);
    const auto bias_md = params.with_bias
            ? memory::desc({channels}, dt::f32, tag::x)
            : memory::desc();
    const auto dst_md = memory::desc(
            {batches, channels, height, width}, dt::f32, params.data_format);
    const auto binary_md
            = memory::desc({1, channels, 1, 1}, dt::f32, tag::nchw);

    post_ops ops;
    if (params.post_ops == zero_ic_post_ops_t::sum_relu) {
        ops.append_sum(0.5f);
        ops.append_eltwise(algorithm::eltwise_relu, 0.0f, 0.0f);
    } else if (params.post_ops == zero_ic_post_ops_t::binary_add) {
        ops.append_binary(algorithm::binary_add, binary_md);
    }
    primitive_attr attr;
    attr.set_post_ops(ops);

    const auto pd = convolution_forward::primitive_desc(eng,
            prop_kind::forward_inference, algorithm::convolution_direct, src_md,
            weights_md, bias_md, dst_md, {1, 1}, {0, 0}, {0, 0}, attr);

    std::array<float, channels> biases {{-2.0f, -1.0f, 1.0f, 2.0f}};
    std::array<float, channels> binary_values {{10.0f, 20.0f, 30.0f, 40.0f}};
    std::array<float, batches * channels * spatial> dst_values, expected;
    for (int n = 0; n < batches; ++n) {
        for (int c = 0; c < channels; ++c) {
            for (int s = 0; s < spatial; ++s) {
                const int index = params.data_format == tag::nchw
                        ? (n * channels + c) * spatial + s
                        : (n * spatial + s) * channels + c;
                const float old_dst = (n + c + s) % 2 == 0 ? 8.0f : -8.0f;
                dst_values[index] = old_dst;
                float value = params.with_bias ? biases[c] : 0.0f;
                if (params.post_ops == zero_ic_post_ops_t::sum_relu)
                    value = std::max(0.0f, value + 0.5f * old_dst);
                else if (params.post_ops == zero_ic_post_ops_t::binary_add)
                    value += binary_values[c];
                expected[index] = value;
            }
        }
    }

    std::unordered_map<int, memory> args {
            {DNNL_ARG_SRC, memory(src_md, eng, DNNL_MEMORY_NONE)},
            {DNNL_ARG_WEIGHTS, memory(weights_md, eng, DNNL_MEMORY_NONE)},
            {DNNL_ARG_DST, memory(dst_md, eng, dst_values.data())},
    };
    if (params.with_bias)
        args.emplace(DNNL_ARG_BIAS, memory(bias_md, eng, biases.data()));
    if (params.post_ops == zero_ic_post_ops_t::binary_add)
        args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1,
                memory(binary_md, eng, binary_values.data()));

    stream strm(eng);
    convolution_forward(pd).execute(strm, args);
    strm.wait();
    EXPECT_EQ(dst_values, expected);
}

CPU_INSTANTIATE_TEST_SUITE_P(ZeroInputChannels, convolution_zero_ic_test_t,
        ::testing::Values(zero_ic_params_t {false, 1, memory::format_tag::nchw,
                                  zero_ic_post_ops_t::none},
                zero_ic_params_t {true, 1, memory::format_tag::nchw,
                        zero_ic_post_ops_t::none},
                zero_ic_params_t {false, 1, memory::format_tag::nchw,
                        zero_ic_post_ops_t::sum_relu},
                zero_ic_params_t {true, 1, memory::format_tag::nchw,
                        zero_ic_post_ops_t::sum_relu},
                zero_ic_params_t {false, 1, memory::format_tag::nchw,
                        zero_ic_post_ops_t::binary_add},
                zero_ic_params_t {true, 1, memory::format_tag::nhwc,
                        zero_ic_post_ops_t::sum_relu},
                zero_ic_params_t {true, 2, memory::format_tag::nchw,
                        zero_ic_post_ops_t::binary_add}));

} // namespace

#define FP32
#define DIRECTION_FORWARD
#include "convolution_common.h"

} // namespace dnnl
