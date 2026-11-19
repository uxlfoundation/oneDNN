/*******************************************************************************
* Copyright 2022 Intel Corporation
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

#include "dnnl_memory.hpp"

#include "self/self.hpp"

namespace self {

static int check_bool_operator() {
    dnnl_dim_t dims {1};
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> md;
    DNN_SAFE(dnn_mem_t::init_md(md, 1, &dims, dnnl_f32, tag::abx), WARN);
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> md0;
    DNN_SAFE(dnn_mem_t::init_md(md0, 0, &dims, dnnl_f32, tag::abx), WARN);
    {
        dnn_mem_t m;
        SELF_CHECK_EQ(bool(m), false);
    }
    {
        dnn_mem_t m(md, get_test_engine(), /* prefill = */ false);
        SELF_CHECK_EQ(bool(m), true);
        dnn_mem_t n(md0, get_test_engine(), /* prefill = */ false);
        SELF_CHECK_EQ(bool(n), false);
    }
    {
        dnn_mem_t m(1, &dims, dnnl_f32, tag::abx, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(m), true);
        dnn_mem_t n(0, &dims, dnnl_f32, tag::abx, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(n), false);
    }
    {
        dnn_mem_t m(1, &dims, dnnl_f32, &dims /* strides */, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(m), true);
        dnn_mem_t n(0, &dims, dnnl_f32, &dims /* strides */, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(n), false);
    }
    {
        dnn_mem_t m(md, dnnl_f32, tag::abx, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(m), true);
        dnn_mem_t n(md0, dnnl_f32, tag::abx, get_test_engine(),
                /* prefill = */ false);
        SELF_CHECK_EQ(bool(n), false);
    }
    return OK;
}

static int check_init_md_status() {
    dnnl_dims_t dims {2, 16};
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> md;
    SELF_CHECK_EQ(
            dnn_mem_t::init_md(md, 2, dims, dnnl_f32, "ab"), dnnl_success);
    // A tag with more letters than `ndims` must return an error instead of
    // terminating the run.
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> bad_md;
    SELF_CHECK_EQ(dnn_mem_t::init_md(bad_md, 2, dims, dnnl_f32, "abcd"),
            dnnl_invalid_arguments);
    return OK;
}

#if DNNL_EXPERIMENTAL_GROUPED_MEMORY
static int check_logical_dims() {
    // A grouped md has `total` at the variable dim, and a mask over it drops G
    dnnl_dims_t var_m_dims = {4, DNNL_VARIABLE_DIM_VAL, 32};
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> var_m;
    SELF_CHECK_EQ(
            dnn_mem_t::init_grouped_md(var_m, 3, var_m_dims, dnnl_f32, 16),
            dnnl_success);
    dnnl_dims_t dims {};
    int mask = 3;
    get_logical_dims(var_m, dims, mask);
    SELF_CHECK_EQ(dims[0], 4);
    SELF_CHECK_EQ(dims[1], 16);
    SELF_CHECK_EQ(dims[2], 32);
    SELF_CHECK_EQ(mask, 2);
    mask = 5;
    get_logical_dims(var_m, dims, mask);
    SELF_CHECK_EQ(mask, 5);

    dnnl_dims_t var_k_dims = {4, 24, DNNL_VARIABLE_DIM_VAL};
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> var_k;
    SELF_CHECK_EQ(
            dnn_mem_t::init_grouped_md(var_k, 3, var_k_dims, dnnl_f32, 128),
            dnnl_success);
    mask = 7;
    get_logical_dims(var_k, dims, mask);
    SELF_CHECK_EQ(dims[1], 24);
    SELF_CHECK_EQ(dims[2], 128);
    SELF_CHECK_EQ(mask, 6);

    // Dense mds are as is
    dnnl_dims_t dense_dims = {4, 16, 32};
    benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> dense;
    SELF_CHECK_EQ(dnn_mem_t::init_md(dense, 3, dense_dims, dnnl_f32, tag::abx),
            dnnl_success);
    mask = 7;
    get_logical_dims(dense, dims, mask);
    SELF_CHECK_EQ(dims[1], 16);
    SELF_CHECK_EQ(mask, 7);
    return OK;
}
#endif

void memory() {
    RUN(check_bool_operator());
    RUN(check_init_md_status());
#if DNNL_EXPERIMENTAL_GROUPED_MEMORY
    RUN(check_logical_dims());
#endif
}

} // namespace self
