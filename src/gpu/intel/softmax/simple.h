/*******************************************************************************
* Copyright 2024 Intel Corporation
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

#ifndef GPU_INTEL_SOFTMAX_SIMPLE_H
#define GPU_INTEL_SOFTMAX_SIMPLE_H

#include "gpu/intel/include/post_ops.h"
#include "gpu/intel/include/types.h"

#define CONCAt2(a, b) a##b
#define CONCAT2(a, b) CONCAt2(a, b)

#define IS_HALF_half 1
#define IS_HALF(dt) CONCAT2(IS_HALF_, dt)

#if IS_FWD
#define DD(i) CONCAt2(DST_D, i)
#elif IS_BWD
#define DD(i) CONCAt2(SRC_D, i)
#else
#error unsupported data parameter
#endif

// `prefix` selects the layout defined by `set_offsets()`.
#define OFF(prefix, dim, idx) \
    (dim % CONCAT2(prefix##_B, idx)) * CONCAT2(prefix##_SB, idx) \
            + (dim / CONCAT2(prefix##_B, idx)) * CONCAT2(prefix##_S, idx)

#if SOFTMAX_AXIS_IDX == 0
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, softmax_dim, 0) + OFF(prefix, dim0, 1) + OFF(prefix, dim1, 2) \
            + OFF(prefix, dim2, 3) + OFF(prefix, dim3, 4) \
            + OFF(prefix, dim4, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    softmax_dim >= DD(0) || dim0 >= DD(1) || dim1 >= DD(2) || dim2 >= DD(3) \
            || dim3 >= DD(4) || dim4 >= DD(5)
#elif SOFTMAX_AXIS_IDX == 1
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, dim0, 0) + OFF(prefix, softmax_dim, 1) + OFF(prefix, dim1, 2) \
            + OFF(prefix, dim2, 3) + OFF(prefix, dim3, 4) \
            + OFF(prefix, dim4, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    dim0 >= DD(0) || softmax_dim >= DD(1) || dim1 >= DD(2) || dim2 >= DD(3) \
            || dim3 >= DD(4) || dim4 >= DD(5)
#elif SOFTMAX_AXIS_IDX == 2
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, dim0, 0) + OFF(prefix, dim1, 1) + OFF(prefix, softmax_dim, 2) \
            + OFF(prefix, dim2, 3) + OFF(prefix, dim3, 4) \
            + OFF(prefix, dim4, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    dim0 >= DD(0) || dim1 >= DD(1) || softmax_dim >= DD(2) || dim2 >= DD(3) \
            || dim3 >= DD(4) || dim4 >= DD(5)
#elif SOFTMAX_AXIS_IDX == 3
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, dim0, 0) + OFF(prefix, dim1, 1) + OFF(prefix, dim2, 2) \
            + OFF(prefix, softmax_dim, 3) + OFF(prefix, dim3, 4) \
            + OFF(prefix, dim4, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    dim0 >= DD(0) || dim1 >= DD(1) || dim2 >= DD(2) || softmax_dim >= DD(3) \
            || dim3 >= DD(4) || dim4 >= DD(5)
#elif SOFTMAX_AXIS_IDX == 4
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, dim0, 0) + OFF(prefix, dim1, 1) + OFF(prefix, dim2, 2) \
            + OFF(prefix, dim3, 3) + OFF(prefix, softmax_dim, 4) \
            + OFF(prefix, dim4, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    dim0 >= DD(0) || dim1 >= DD(1) || dim2 >= DD(2) || dim3 >= DD(3) \
            || softmax_dim >= DD(4) || dim4 >= DD(5)
#elif SOFTMAX_AXIS_IDX == 5
#define LAYOUT_OFF(prefix, dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    OFF(prefix, dim0, 0) + OFF(prefix, dim1, 1) + OFF(prefix, dim2, 2) \
            + OFF(prefix, dim3, 3) + OFF(prefix, dim4, 4) \
            + OFF(prefix, softmax_dim, 5)
#define NEEDS_PADDING(dim0, dim1, dim2, dim3, dim4, softmax_dim) \
    dim0 >= DD(0) || dim1 >= DD(1) || dim2 >= DD(2) || dim3 >= DD(3) \
            || dim4 >= DD(4) || softmax_dim >= DD(5)
#else
#error unsupported softmax dimension
#endif

#define DATA_OFF(...) LAYOUT_OFF(DATA, __VA_ARGS__)
#define DST_DATA_OFF(...) LAYOUT_OFF(DST_DATA, __VA_ARGS__)
#define SRC_DATA_OFF(...) LAYOUT_OFF(SRC_DATA, __VA_ARGS__)

#endif // GPU_INTEL_SOFTMAX_SIMPLE_H
