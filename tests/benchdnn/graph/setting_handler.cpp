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

#include "graph/setting_handler.hpp"
#include "graph/utils.hpp"

#include "utils/parser.hpp"

namespace graph {

#define DNN_GRAPH_CHECK_SETTINGS(ret, res) \
    if (!(ret)) { \
        BENCHDNN_PRINT(0, "error settings: [%s:%d] \n", __PRETTY_FUNCTION__, \
                __LINE__); \
        (res)->state = INVALID_ARGUMENTS; \
    }

void assign_stride_padding_val(bool has_h, bool has_d, int64_t &w, int64_t &h,
        int64_t &d, const std::vector<int64_t> &val_, int64_t default_val) {
    if (has_d) { // 3d tensor, attr input is DHW
        d = val_[0];
        h = val_[1];
        w = val_[2];
    } else if (has_h) { // 2d tensor
        d = default_val;
        h = val_[0];
        w = val_[1];
    } else { // 1d tensor
        d = default_val;
        h = default_val;
        w = val_[0];
    }
}

void assign_dilation_val(bool has_h, bool has_d, int64_t &w, int64_t &h,
        int64_t &d, const std::vector<int64_t> &val_, int64_t default_val) {
    if (has_d) { // 3d tensor, attr input is DHW
        d = val_[0] - 1;
        h = val_[1] - 1;
        w = val_[2] - 1;
    } else if (has_h) { // 2d tensor
        d = default_val;
        h = val_[0] - 1;
        w = val_[1] - 1;
    } else { // 1d tensor
        d = default_val;
        h = default_val;
        w = val_[0] - 1;
    }
}

void assign_shape_val(int64_t &c, int64_t &w, int64_t &h, int64_t &d,
        const std::vector<int64_t> &ncx_shape) {
    auto ndims = ncx_shape.size();
    bool has_w = ndims > 2;
    bool has_h = ndims > 3;
    bool has_d = ndims > 4;
    // NCDHW
    c = ncx_shape[1];
    w = has_w ? ncx_shape[ndims - 1] : 1;
    h = has_h ? ncx_shape[ndims - 2] : 1;
    d = has_d ? ncx_shape[2] : 1;
}

bool get_graph_attr(const deserialized_op_t &base_op_ref,
        attr_t::fpmath_mode_t &arg_fpmath_mode) {

    const auto &op_kind = base_op_ref.kind_;
    static const std::unordered_set<std::string> accept_fpmath_op {"MatMul",
            "Convolution", "ConvolutionBackwardData",
            "ConvolutionBackwardWeights", "ConvTranspose",
            "ConvTransposeBackwardData", "ConvTransposeBackwardWeights"};

    if (accept_fpmath_op.find(op_kind) != accept_fpmath_op.end()) {
        const auto &fpmath_mode = base_op_ref.fpmath_mode_;
        bool fpmath_mode_apply_to_int
                = !base_op_ref.fpmath_mode_apply_to_int_.empty()
                ? parser::parsers::str2bool(
                          base_op_ref.fpmath_mode_apply_to_int_)
                : false;
        arg_fpmath_mode.set(
                str2fpmath_mode(fpmath_mode.c_str()), fpmath_mode_apply_to_int);
    }

    return true;
}

bool get_graph_attr(
        const deserialized_op_t &base_op_ref, attr_t::dropout_t &arg_dropout) {

    if (base_op_ref.kind_ != "Dropout") return true;

    // Use fixed seed for reproducibility and easier debugging.
    arg_dropout.seed = 123456;

    // Use fixed offset for reproducibility and easier debugging.
    arg_dropout.offset = 1;

    // Use fixed probability for reproducibility and easier debugging.
    // Note: A higher probability value drops more elements and keeps fewer
    // non-zeros, which may help with better accuracy control during testing.
    arg_dropout.p = 0.5f;

    if (base_op_ref.out_lts_.size() == 1) {
        // no output mask
        arg_dropout.tag = tag::undef;
    }

    return true;
}

bool get_driver_tag_by_idx(const deserialized_op_t &base_op_ref,
        std::string &tag, int idx = 0, bool from_output = false) {
    logical_tensor::dims dims = from_output ? base_op_ref.out_lts_[idx].shape_
                                            : base_op_ref.in_lts_[idx].shape_;
    logical_tensor::dims strides = from_output
            ? base_op_ref.out_lts_[idx].stride_
            : base_op_ref.in_lts_[idx].stride_;
    if (base_op_ref.has_NXC_format()) {
        // convert the strides to data_format = NCX
        change_format_to_ncx(strides);
    }
    tag = strides2memory_tag(dims, strides, true);
    return true;
}

// A tag keeps only the order of dimensions. Padded strides are passed as is,
// so the reference memory matches the graph memory size and can be copied.
// The check uses the exact tag of the strides because `is_contiguous_memory`
// doesn't interpret meta-tags.
dims_t get_padded_strides(const dims_t &dims, dims_t strides) {
    const auto tag = strides2memory_tag(dims, strides, false);
    if (is_contiguous_memory(strides, dims, tag)) return {};
    return strides;
}

// A driver may extend a graph tensor with unit dims. They get a zero stride
// that fits any layout of the other dims, and no stride when the graph tensor
// is dense so that the tag defines the layout.
void insert_unit_dim_strides(dims_t &strides, size_t pos, size_t count = 1) {
    if (strides.empty()) return;
    strides.insert(strides.begin() + pos, count, 0);
}

bool get_driver_strides_by_idx(const deserialized_op_t &base_op_ref,
        dims_t &strides, int idx = 0, bool from_output = false) {
    const auto &lt = from_output ? base_op_ref.out_lts_[idx]
                                 : base_op_ref.in_lts_[idx];
    dims_t dims = lt.shape_;
    dims_t lt_strides = lt.stride_;
    if (base_op_ref.has_NXC_format()) change_format_to_ncx(dims, lt_strides);
    strides = get_padded_strides(dims, std::move(lt_strides));
    return true;
}

bool get_driver_strides(const deserialized_op_t &base_op_ref,
        dims_t &src_strides, dims_t &dst_strides) {
    return get_driver_strides_by_idx(base_op_ref, src_strides)
            && get_driver_strides_by_idx(base_op_ref, dst_strides, 0, true);
}

// Backward drivers share a stride slot between tensors, e.g. `src` and
// `diff_src`, which graph may lay out differently, so only forward is covered.
bool get_driver_fwd_strides(const deserialized_op_t &base_op_ref, dir_t dir,
        dims_t &src_strides, dims_t &dst_strides) {
    if (!(dir & FLAG_FWD)) return true;
    return get_driver_strides(base_op_ref, src_strides, dst_strides);
}

bool get_driver_tag(const deserialized_op_t &base_op_ref, std::string &tag,
        bool from_output = false) {
    return get_driver_tag_by_idx(base_op_ref, tag, 0, from_output);
}

bool get_driver_stag_and_dtag(const deserialized_op_t &base_op_ref,
        std::string &stag, std::string &dtag, bool from_output = false) {
    bool ret = get_driver_tag(base_op_ref, stag, from_output);
    dtag = stag;
    return ret;
}

bool get_driver_axis(const deserialized_op_t &base_op_ref, int &axis) {
    int64_t val = 0;
    base_op_ref.get_attr_s64(val, "axis");
    axis = val >= 0
            ? val
            : val + static_cast<int>(base_op_ref.in_lts_.front().shape_.size());
    return true;
}

bool get_driver_bia_dt(const deserialized_op_t &base_op_ref,
        dnnl_data_type_t &bia_dt, const dnnl_data_type_t dt) {
    if (base_op_ref.in_lts_.size() <= 2)
        bia_dt = dnnl_data_type_undef;
    else if (is_integral_dt(dt)) {
        bia_dt = convert_dt(base_op_ref.in_lts_[2].get_data_type());
    } else {
        bia_dt = dt;
    }
    return true;
}

bool get_prb_dims(const deserialized_op_t &base_op_ref, prb_dims_t &prb_dims) {
    prb_dims.dims = base_op_ref.in_lts_.front().shape_;
    prb_dims.ndims = static_cast<int>(prb_dims.dims.size());
    return true;
}

// extend shape in src to match the ndims
// if the rank in tensor is less than ndims, we need to insert 1
void extend_dims(::graph::deserialized_lt_t &lt, size_t ndims) {
    size_t nelem = 1;
    for (size_t i = 0; i < lt.shape_.size(); i++) {
        nelem *= lt.shape_[i];
    }
    while (lt.shape_.size() < ndims) {
        lt.shape_.insert(lt.shape_.begin(), 1);
    }
    while (lt.stride_.size() < ndims) {
        lt.stride_.insert(lt.stride_.begin(), nelem);
    }
}

namespace custom {

::custom::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::custom::settings_t op_setting;
    auto opkind = opstr2kind(base_op_ref.kind_);
    switch (opkind) {
        case ::graph::op::kind::GenIndex:
            op_setting.alg = ::custom::alg_t::GENINDEX;
            base_op_ref.get_attr_s64(op_setting.axis, "axis");
            break;
        case ::graph::op::kind::StaticTranspose:
            op_setting.alg = ::custom::alg_t::TRANSPOSE;
            base_op_ref.get_attr_s64_vector(op_setting.order, "order");
            break;
        case ::graph::op::kind::StaticReshape:
            op_setting.alg = ::custom::alg_t::RESHAPE;
            break;
        default:
            op_setting.alg = ::custom::alg_t::ALG_UNKNOWN;
            assert(!"unknown alg");
            res->state = res_state_t::INVALID_ARGUMENTS;
            return op_setting;
    }

    for (size_t i = 0; i < base_op_ref.in_lts_.size(); i++) {
        const auto arg = get_prim_arg_name_from_graph_op_input_offset(
                opkind, static_cast<int>(i));
        const auto &lt = base_op_ref.in_lts_[i];
        auto dim = lt.shape_;
        const auto dt = dnnl_f32;
        auto tag = strides2memory_tag(lt.shape_, lt.stride_, false);

        // 0-dim means scalar input in graph, extend to 1-dim to match behavior.
        if (dim.empty()) {
            dim.push_back(1);
            tag = "a";
        }
        op_setting.arg_mds_[arg] = ::std::make_tuple(tag, dim, dt);
    }
    for (size_t i = 0; i < base_op_ref.out_lts_.size(); i++) {
        auto arg = get_prim_arg_name_from_graph_op_output_offset(
                opkind, static_cast<int>(i));
        const auto &lt = base_op_ref.out_lts_[i];
        auto dim = lt.shape_;
        const auto dt = dnnl_f32;
        auto tag = strides2memory_tag(lt.shape_, lt.stride_, false);

        // 0-dim means scalar input in graph, extend to 1-dim to match behavior.
        if (dim.empty()) {
            dim.push_back(1);
            tag = "a";
        }
        op_setting.arg_mds_[arg] = ::std::make_tuple(tag, dim, dt);
    }
    return op_setting;
}

} // namespace custom

namespace binary {
bool get_binary_prb_vdims_and_strides(const deserialized_op_t &base_op_ref,
        ::binary::settings_t &op_setting) {
    // since base_op_ref is a copy from the original
    // it is safe to modify it
    deserialized_op_t &base_op = const_cast<deserialized_op_t &>(base_op_ref);

    auto &src0_dims = base_op.in_lts_[0].shape_;
    auto &src1_dims = base_op.in_lts_[1].shape_;
    auto &dst_dims = base_op.out_lts_[0].shape_;
    const auto &ndims = dst_dims.size();

    auto &src0_strides = base_op.in_lts_[0].stride_;
    auto &src1_strides = base_op.in_lts_[1].stride_;
    auto &dst_strides = base_op.out_lts_[0].stride_;
    // TODO: Binary Select currently does not support setting strides
    // because it involves three inputs, whereas the current stride
    // configuration only supports two. This will be extended as needed.
    if (base_op_ref.kind_ == "Select") {
        const auto &src2_dims = base_op.in_lts_[2].shape_;

        ::graph::extend_dims(base_op.in_lts_[0], ndims);
        ::graph::extend_dims(base_op.in_lts_[1], ndims);
        ::graph::extend_dims(base_op.in_lts_[2], ndims);
        op_setting.prb_vdims = prb_vdims_t({src1_dims, src2_dims, src0_dims});
        return true;
    }
    // use Add to implement BiasAdd, need to align channel dims of src1
    if (base_op_ref.kind_ == "BiasAdd") {
        if (ndims == 1 && src0_dims[0] != src1_dims[0] && src1_dims[0] != 1) {
            return false;
        }
        // src0: [M,N] ---> src1:[1,1] / [M,1] / [1,N]
        else if (ndims == 2) {
            if (src1_dims[0] == 1 || src1_dims[0] == src0_dims[0]) {
                src1_dims.insert(src1_dims.end(), 1);
                // [1,1]/[M, 1] strides: [1,1]
                src1_strides.insert(src1_strides.end(), 1);
            } else if (src1_dims[0] == src0_dims[1]) {
                src1_dims.insert(src1_dims.begin(), 1);
                // [1,N] strides: [N,1]
                src1_strides.insert(src1_strides.begin(), src1_dims[1]);
            } else {
                return false;
            }
        }
        // src0: [N,X,C] / [N,C,X] ---> src1:[1,1..,C] / [1,C,1..]
        else if (ndims > 2) {
            dims_t src1_dims_tmp(ndims, 1);
            dims_t src1_strides_tmp(ndims, 1);
            // default NCX
            size_t channel_idx = 1;
            if (base_op_ref.has_NXC_format()) { channel_idx = ndims - 1; }
            src1_dims_tmp[channel_idx] = src0_dims[channel_idx];
            src1_dims = std::move(src1_dims_tmp);

            // calculate src1 strides
            for (size_t i = 0; i < ndims; i++) {
                if (i >= channel_idx)
                    src1_strides_tmp[i] = 1;
                else
                    src1_strides_tmp[i] = src1_dims[channel_idx];
            }
            src1_strides = std::move(src1_strides_tmp);

            // convert NXC to NCX
            if (base_op_ref.has_NXC_format()) {
                change_format_to_ncx(src0_dims, src1_dims, dst_dims);
                change_format_to_ncx(src0_strides, src1_strides, dst_strides);
            }
        }
    } else {
        ::graph::extend_dims(base_op.in_lts_[0], ndims);
        ::graph::extend_dims(base_op.in_lts_[1], ndims);
    }

    op_setting.prb_vdims = prb_vdims_t({src0_dims, src1_dims});
    op_setting.strides.front()
            = vdims_t({src0_strides, src1_strides, dst_strides});
    return true;
}

bool get_binary_sdt_and_ddt(const deserialized_op_t &base_op_ref,
        ::binary::settings_t &op_setting) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Select") {
        auto sdt1 = convert_dt(base_op_ref.in_lts_[1].get_data_type());
        auto sdt2 = convert_dt(base_op_ref.in_lts_[2].get_data_type());
        op_setting.sdt = {{sdt1, sdt2}};
    } else {
        auto sdt0 = convert_dt(base_op_ref.in_lts_[0].get_data_type());
        auto sdt1 = convert_dt(base_op_ref.in_lts_[1].get_data_type());
        op_setting.sdt = {{sdt0, sdt1}};
    }

    auto ddt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    op_setting.ddt.front() = ddt;
    return true;
}

bool get_binary_stag_and_dtag(const deserialized_op_t &base_op_ref,
        ::binary::settings_t &op_setting) {
    // src1, src2 and dst could have different tags.
    std::string stag0, stag1, dtag;
    if (!get_driver_tag_by_idx(base_op_ref, dtag, 0, true)
            || !get_driver_tag_by_idx(base_op_ref, stag1, 1, false)
            || !get_driver_tag_by_idx(base_op_ref, stag0, 0, false)) {
        return false;
    }

    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Select") {
        std::string stag2;
        if (!get_driver_tag_by_idx(base_op_ref, stag2, 2, false)) return false;
        op_setting.stag
                = {{std::move(stag1), std::move(stag2), std::move(stag0)}};
    } else {
        op_setting.stag = {{std::move(stag0), std::move(stag1)}};
    }
    op_setting.dtag.front() = std::move(dtag);
    return true;
}

bool get_binary_alg(
        const deserialized_op_t &base_op_ref, ::binary::alg_t &alg) {
    static const std::unordered_map<std::string, ::binary::alg_t>
            map_kind_to_alg {{"Add", ::binary::alg_t::ADD},
                    {"BiasAdd", ::binary::alg_t::ADD},
                    {"Divide", ::binary::alg_t::DIV},
                    {"Maximum", ::binary::alg_t::MAX},
                    {"Minimum", ::binary::alg_t::MIN},
                    {"Multiply", ::binary::alg_t::MUL},
                    {"Subtract", ::binary::alg_t::SUB},
                    {"GreaterEqual", ::binary::alg_t::GE},
                    {"Select", ::binary::alg_t::SELECT}};

    const auto &op_kind = base_op_ref.kind_;
    if (map_kind_to_alg.find(op_kind) == map_kind_to_alg.end()) return false;
    alg = map_kind_to_alg.at(op_kind);

    return true;
}

::binary::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::binary::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            binary::get_binary_prb_vdims_and_strides(base_op_ref, op_setting),
            res);

    DNN_GRAPH_CHECK_SETTINGS(
            binary::get_binary_sdt_and_ddt(base_op_ref, op_setting), res);

    DNN_GRAPH_CHECK_SETTINGS(
            binary::get_binary_stag_and_dtag(base_op_ref, op_setting), res);

    DNN_GRAPH_CHECK_SETTINGS(
            binary::get_binary_alg(base_op_ref, op_setting.alg.front()), res);

    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    return op_setting;
}

} // namespace binary

namespace bnorm {

bool get_bnorm_desc(const deserialized_op_t &base_op_ref, ::bnorm::desc_t &d) {
    const auto &src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
    d.mb = src_ncx_shape[0];
    d.ndims = static_cast<int>(src_ncx_shape.size());
    assign_shape_val(d.ic, d.iw, d.ih, d.id, src_ncx_shape);
    base_op_ref.get_attr_f32(d.eps, "epsilon");
    return true;
}

bool get_bnorm_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "BatchNormForwardTraining") {
        dir = dir_t::FWD_D;
    } else if (op_kind == "BatchNormInference") {
        dir = dir_t::FWD_I;
    } else if (op_kind == "BatchNormTrainingBackward") {
        if (base_op_ref.out_lts_.size() == 1) {
            dir = dir_t::BWD_D;
        } else if (base_op_ref.out_lts_.size() == 3) {
            dir = dir_t::BWD_DW;
        } else {
            return false;
        }
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

bool get_bnorm_dt(const deserialized_op_t &base_op_ref, dnnl_data_type_t &dt) {
    dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    return true;
}

bool get_bnorm_flag(
        const deserialized_op_t &base_op_ref, ::bnorm::flags_t &flag) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "BatchNormForwardTraining") {
        if (base_op_ref.in_lts_.size() == 3) {
            flag = ::bnorm::NONE;
        } else if (base_op_ref.in_lts_.size() == 5) {
            flag = ::bnorm::USE_SCALE | ::bnorm::USE_SHIFT;
        } else {
            return false;
        }
    } else if (op_kind == "BatchNormInference") {
        flag = ::bnorm::GLOB_STATS | ::bnorm::USE_SCALE | ::bnorm::USE_SHIFT;
    } else if (op_kind == "BatchNormTrainingBackward") {
        if (base_op_ref.out_lts_.size() == 1) {
            flag = ::bnorm::GLOB_STATS;
        } else if (base_op_ref.out_lts_.size() == 3) {
            flag = ::bnorm::USE_SCALE | ::bnorm::USE_SHIFT;
        } else {
            return false;
        }
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

::bnorm::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::bnorm::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            bnorm::get_bnorm_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            bnorm::get_bnorm_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            bnorm::get_bnorm_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            bnorm::get_bnorm_flag(base_op_ref, op_setting.flags.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    return op_setting;
}

} // namespace bnorm

namespace concat {

bool get_concat_prb_vdims(
        const deserialized_op_t &base_op_ref, prb_vdims_t &prb_vdims) {
    std::vector<dims_t> vdims;
    vdims.reserve(base_op_ref.in_lts_.size());
    for (const auto &in : base_op_ref.in_lts_) {
        vdims.push_back(in.shape_);
    }
    prb_vdims = prb_vdims_t(vdims);
    return true;
}

bool get_concat_sdt_and_ddt(const deserialized_op_t &base_op_ref,
        ::concat::settings_t &op_setting) {
    const auto &dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    op_setting.sdt.front() = dt;
    op_setting.ddt.front() = dt;
    return true;
}

bool get_concat_stag_and_dtag(const deserialized_op_t &base_op_ref,
        ::concat::settings_t &op_setting) {
    size_t in_size = base_op_ref.in_lts_.size();
    std::vector<std::string> stags(in_size);
    std::string dtag;
    for (int i = 0; i < (int)in_size; ++i) {
        if (!get_driver_tag_by_idx(base_op_ref, stags[i], i)) { return false; }
    }
    if (!get_driver_tag_by_idx(base_op_ref, dtag, 0, true)) { return false; }

    op_setting.stag.front() = std::move(stags);
    op_setting.dtag.front() = std::move(dtag);
    return true;
}

::concat::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::concat::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            concat::get_concat_prb_vdims(base_op_ref, op_setting.prb_vdims),
            res);

    DNN_GRAPH_CHECK_SETTINGS(
            concat::get_concat_sdt_and_ddt(base_op_ref, op_setting), res);
    DNN_GRAPH_CHECK_SETTINGS(
            concat::get_concat_stag_and_dtag(base_op_ref, op_setting), res);

    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_axis(base_op_ref, op_setting.axis.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace concat

namespace conv {

bool get_conv_desc(const deserialized_op_t &base_op_ref, ::conv::desc_t &d) {
    d.g = 1;
    d.sd = d.sh = d.sw = 1;
    d.pd = d.ph = d.pw = -1;

    std::string data_format {}, weights_format {};
    std::vector<int64_t> pads_begin {}, pads_end {}, strides {}, dilations {};
    int64_t g = 1;

    base_op_ref.get_attr_string(data_format, "data_format");
    base_op_ref.get_attr_string(weights_format, "weights_format");
    base_op_ref.get_attr_s64_vector(pads_begin, "pads_begin");
    base_op_ref.get_attr_s64_vector(pads_end, "pads_end");
    base_op_ref.get_attr_s64_vector(strides, "strides");
    base_op_ref.get_attr_s64_vector(dilations, "dilations");
    base_op_ref.get_attr_s64(g, "groups");

    logical_tensor::dims src_ncx_shape {}, wei_dims {}, dst_ncx_shape {};
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Convolution") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        wei_dims = base_op_ref.in_lts_[1].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, false);
    } else if (op_kind == "ConvolutionBackwardData") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, false);
        wei_dims = base_op_ref.in_lts_[1].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, true);
    } else if (op_kind == "ConvolutionBackwardWeights") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        wei_dims = base_op_ref.out_lts_[0].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(1, true);
    } else {
        assert(!"unexpected op_kind");
        return false;
    }

    d.ndims = static_cast<int>(src_ncx_shape.size());
    d.mb = src_ncx_shape[0];

    assign_shape_val(d.ic, d.iw, d.ih, d.id, src_ncx_shape);
    assign_shape_val(d.oc, d.ow, d.oh, d.od, dst_ncx_shape);

    bool has_h = d.ndims > 3;
    bool has_d = d.ndims > 4;
    if (weights_format == "OIX") {
        // oiw, oihw, oidhw
        d.kw = wei_dims[d.ndims - 1];
        d.kh = has_h ? wei_dims[d.ndims - 2] : 1;
        d.kd = has_d ? wei_dims[2] : 1;
    } else if (weights_format == "XIO") {
        // wio, hwio, dhwio
        d.kw = wei_dims[d.ndims - 3];
        d.kh = has_h ? wei_dims[d.ndims - 4] : 1;
        d.kd = has_d ? wei_dims[0] : 1;
    } else {
        return FAIL;
    }

    assign_stride_padding_val(has_h, has_d, d.sw, d.sh, d.sd, strides, 1);
    assign_dilation_val(has_h, has_d, d.dw, d.dh, d.dd, dilations, 0);
    assign_stride_padding_val(has_h, has_d, d.pw, d.ph, d.pd, pads_begin, 0);
    assign_stride_padding_val(
            has_h, has_d, d.pw_r, d.ph_r, d.pd_r, pads_end, 0);

    if (g > 1) { // has group
        d.g = g;
        d.has_groups = true;
    }

    if (d.has_groups && d.g <= 0) return false;
    if (d.ic == 0 || d.oc == 0) return false;
    if (d.sd <= 0 || d.sh <= 0 || d.sw <= 0) return false;

    return true;
}

bool get_conv_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Convolution") {
        dir = dir_t::FWD_I;
    } else if (op_kind == "ConvolutionBackwardData") {
        dir = dir_t::BWD_D;
    } else if (op_kind == "ConvolutionBackwardWeights") {
        dir = dir_t::BWD_W;
    } else {
        assert(!"unexpected op_kind");
        return false;
    }
    return true;
}

bool get_conv_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    dnnl_data_type_t src_dt, wei_dt, dst_dt;
    auto in_lt0_dt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    auto in_lt1_dt = convert_dt(base_op_ref.in_lts_[1].get_data_type());
    auto out_lt_dt = convert_dt(base_op_ref.out_lts_[0].get_data_type());

    const auto &op_kind = base_op_ref.kind_;

    if (op_kind == "Convolution") {
        src_dt = in_lt0_dt;
        wei_dt = in_lt1_dt;
        dst_dt = out_lt_dt;
    } else if (op_kind == "ConvolutionBackwardData") {
        src_dt = out_lt_dt;
        wei_dt = in_lt1_dt;
        dst_dt = in_lt0_dt;
    } else if (op_kind == "ConvolutionBackwardWeights") {
        src_dt = in_lt0_dt;
        wei_dt = out_lt_dt;
        dst_dt = in_lt1_dt;
    } else {
        assert(!"unexpected op_kind");
        return false;
    }

    dt = {src_dt, wei_dt, dst_dt};

    return true;
}

// Brings graph weights to the driver `[g]OIX` order.
bool get_conv_wei_shape_and_strides(const deserialized_op_t &base_op_ref,
        logical_tensor::dims &shape, logical_tensor::dims &strides) {
    std::string weights_format {};
    if (!base_op_ref.get_attr_string(weights_format, "weights_format"))
        return false;

    if (base_op_ref.kind_ == "ConvolutionBackwardWeights") {
        strides = base_op_ref.out_lts_[0].stride_;
        shape = base_op_ref.out_lts_[0].shape_;
    } else {
        strides = base_op_ref.in_lts_[1].stride_;
        shape = base_op_ref.in_lts_[1].shape_;
    }

    if (weights_format == "XIO") {
        // convert from XIO to OIX
        strides.insert(strides.begin(), strides[strides.size() - 1]);
        strides.insert(strides.begin() + 1, strides[strides.size() - 2]);
        strides.erase(strides.end() - 2, strides.end());

        shape.insert(shape.begin(), shape[shape.size() - 1]);
        shape.insert(shape.begin() + 1, shape[shape.size() - 2]);
        shape.erase(shape.end() - 2, shape.end());
    }

    int64_t groups = 1;
    bool has_group = base_op_ref.get_attr_s64(groups, "groups");
    if (has_group && groups > 1) {
        // convert from w/o group to w/ group
        dnnl::memory::dim shape_oc = shape[0]; // OIX
        dnnl::memory::dim stride_oc = strides[0]; // OIX
        shape.insert(shape.begin(), groups); // OIX -> GOIX
        shape[1] = shape_oc / groups; // GOIX
        strides.insert(strides.begin(), stride_oc * shape_oc / groups); // GOIX
    }
    return true;
}

bool get_conv_wtag(const deserialized_op_t &base_op_ref, std::string &tag) {
    logical_tensor::dims shape, strides;
    if (!get_conv_wei_shape_and_strides(base_op_ref, shape, strides))
        return false;
    tag = strides2memory_tag(shape, strides, true);
    return true;
}

// `weights` and `diff_weights` share a stride slot, so only forward is covered.
bool get_conv_wei_strides(
        const deserialized_op_t &base_op_ref, dir_t dir, dims_t &wei_strides) {
    if (!(dir & FLAG_FWD)) return true;
    logical_tensor::dims shape, strides;
    if (!get_conv_wei_shape_and_strides(base_op_ref, shape, strides))
        return false;
    wei_strides = get_padded_strides(shape, std::move(strides));
    return true;
}

bool get_conv_stag_and_dtag(
        const deserialized_op_t &base_op_ref, ::conv::settings_t &op_setting) {
    std::string stag, dtag;
    if (base_op_ref.kind_ == "Convolution") {
        if (!get_driver_tag_by_idx(base_op_ref, stag, 0)
                || !get_driver_tag_by_idx(base_op_ref, dtag, 0, true)) {
            return false;
        }
    } else if (base_op_ref.kind_ == "ConvolutionBackwardData") {
        if (!get_driver_tag_by_idx(base_op_ref, dtag, 0)
                || !get_driver_tag_by_idx(base_op_ref, stag, 0, true)) {
            return false;
        }
    } else if (base_op_ref.kind_ == "ConvolutionBackwardWeights") {
        if (!get_driver_tag_by_idx(base_op_ref, stag, 0)
                || !get_driver_tag_by_idx(base_op_ref, dtag, 1)) {
            return false;
        }
    } else {
        assert(!"unexpected op_kind");
        return false;
    }
    op_setting.stag.front() = std::move(stag);
    op_setting.dtag.front() = std::move(dtag);
    return true;
}

::conv::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::conv::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_bia_dt(base_op_ref, op_setting.bia_dt.front(),
                    op_setting.dt.front()[0]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_stag_and_dtag(base_op_ref, op_setting), res);
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_wtag(base_op_ref, op_setting.wtag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_SRC],
                    op_setting.strides.front()[STRIDES_DST]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            conv::get_conv_wei_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_WEI]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace conv

namespace deconv {

bool get_deconv_desc(
        const deserialized_op_t &base_op_ref, ::deconv::desc_t &d) {
    d.g = 1;
    d.sd = d.sh = d.sw = 1;
    d.pd = d.ph = d.pw = -1;

    std::string data_format {}, weights_format {};
    std::vector<int64_t> pads_begin, pads_end, strides, dilations;
    int64_t g = 1;

    base_op_ref.get_attr_string(data_format, "data_format");
    base_op_ref.get_attr_string(weights_format, "weights_format");
    base_op_ref.get_attr_s64_vector(pads_begin, "pads_begin");
    base_op_ref.get_attr_s64_vector(pads_end, "pads_end");
    base_op_ref.get_attr_s64_vector(strides, "strides");
    base_op_ref.get_attr_s64_vector(dilations, "dilations");
    base_op_ref.get_attr_s64(g, "groups");

    logical_tensor::dims src_ncx_shape {}, wei_dims {}, dst_ncx_shape {};
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "ConvTranspose") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        wei_dims = base_op_ref.in_lts_[1].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, false);
    } else if (op_kind == "ConvTransposeBackwardData") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, false);
        wei_dims = base_op_ref.in_lts_[1].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, true);
    } else if (op_kind == "ConvTransposeBackwardWeights") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        wei_dims = base_op_ref.out_lts_[0].shape_;
        dst_ncx_shape = base_op_ref.get_NCX_shape(1, true);
    } else {
        assert(!"unexpected op_kind");
        return false;
    }

    d.ndims = static_cast<int>(src_ncx_shape.size());
    d.mb = src_ncx_shape[0];

    assign_shape_val(d.ic, d.iw, d.ih, d.id, src_ncx_shape);
    assign_shape_val(d.oc, d.ow, d.oh, d.od, dst_ncx_shape);

    bool has_h = d.ndims > 3;
    bool has_d = d.ndims > 4;
    if (weights_format == "IOX") {
        // iow, iohw, iodhw
        d.kw = wei_dims[d.ndims - 1];
        d.kh = has_h ? wei_dims[d.ndims - 2] : 1;
        d.kd = has_d ? wei_dims[2] : 1;
    } else if (weights_format == "XOI") {
        // woi, hwoi, dhwoi
        d.kw = wei_dims[d.ndims - 3];
        d.kh = has_h ? wei_dims[d.ndims - 4] : 1;
        d.kd = has_d ? wei_dims[0] : 1;
    } else {
        return false;
    }

    assign_dilation_val(has_h, has_d, d.dw, d.dh, d.dd, dilations, 0);
    assign_stride_padding_val(has_h, has_d, d.sw, d.sh, d.sd, strides, 1);
    assign_stride_padding_val(has_h, has_d, d.pw, d.ph, d.pd, pads_begin, 0);
    assign_stride_padding_val(
            has_h, has_d, d.pw_r, d.ph_r, d.pd_r, pads_end, 0);

    if (g > 1) { // has group
        d.g = g;
        d.has_groups = true;
    }
    return true;
}

bool get_deconv_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "ConvTranspose") {
        dir = dir_t::FWD_I;
    } else if (op_kind == "ConvTransposeBackwardData") {
        dir = dir_t::BWD_D;
    } else if (op_kind == "ConvTransposeBackwardWeights") {
        dir = dir_t::BWD_W;
    } else {
        assert(!"unexpected op_kind");
        return false;
    }
    return true;
}

bool get_deconv_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    dnnl_data_type_t src_dt, wei_dt, dst_dt;
    auto in_lt0_dt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    auto in_lt1_dt = convert_dt(base_op_ref.in_lts_[1].get_data_type());
    auto out_lt_dt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    const auto &op_kind = base_op_ref.kind_;

    if (op_kind == "ConvTranspose") {
        src_dt = in_lt0_dt;
        wei_dt = in_lt1_dt;
        dst_dt = out_lt_dt;
    } else if (op_kind == "ConvTransposeBackwardData") {
        src_dt = out_lt_dt;
        wei_dt = in_lt1_dt;
        dst_dt = in_lt0_dt;
    } else if (op_kind == "ConvTransposeBackwardWeights") {
        src_dt = in_lt0_dt;
        wei_dt = out_lt_dt;
        dst_dt = in_lt1_dt;
    } else {
        assert(!"unexpected op_kind");
        return false;
    }

    dt = {src_dt, wei_dt, dst_dt};

    return true;
}

// Brings graph weights to the driver `[g]OIX` order.
bool get_deconv_wei_shape_and_strides(const deserialized_op_t &base_op_ref,
        logical_tensor::dims &shape, logical_tensor::dims &strides) {
    std::string weights_format {};
    if (!base_op_ref.get_attr_string(weights_format, "weights_format"))
        return false;
    if (weights_format != "XOI" && weights_format != "IOX") return false;

    if (base_op_ref.kind_ == "ConvTransposeBackwardWeights") {
        strides = base_op_ref.out_lts_[0].stride_;
        shape = base_op_ref.out_lts_[0].shape_;
    } else {
        strides = base_op_ref.in_lts_[1].stride_;
        shape = base_op_ref.in_lts_[1].shape_;
    }

    if (weights_format == "XOI") {
        // convert from XOI to OIX
        strides.insert(strides.begin(), strides[strides.size() - 2]);
        strides.insert(strides.begin() + 1, strides[strides.size() - 1]);
        strides.erase(strides.end() - 2, strides.end());

        shape.insert(shape.begin(), shape[shape.size() - 2]);
        shape.insert(shape.begin() + 1, shape[shape.size() - 1]);
        shape.erase(shape.end() - 2, shape.end());
    } else if (weights_format == "IOX") {
        // convert from IOX to OIX
        std::swap(strides[0], strides[1]);
        std::swap(shape[0], shape[1]);
    }

    int64_t groups = 1;
    bool has_group = base_op_ref.get_attr_s64(groups, "groups");
    if (has_group && groups > 1) {
        // convert from w/o group to w/ group
        dnnl::memory::dim shape_ic = shape[1]; // OIX
        dnnl::memory::dim stride_ic = strides[1]; // OIX
        shape.insert(shape.begin(), groups); // GOIX
        shape[2] = shape_ic / groups; // GOIX
        strides.insert(strides.begin(), stride_ic * shape_ic / groups); // GOIX
    }
    return true;
}

bool get_deconv_wtag(const deserialized_op_t &base_op_ref, std::string &tag) {
    logical_tensor::dims shape, strides;
    if (!get_deconv_wei_shape_and_strides(base_op_ref, shape, strides))
        return false;
    tag = strides2memory_tag(shape, strides, true);
    return true;
}

// `weights` and `diff_weights` share a stride slot, so only forward is covered.
bool get_deconv_wei_strides(
        const deserialized_op_t &base_op_ref, dir_t dir, dims_t &wei_strides) {
    if (!(dir & FLAG_FWD)) return true;
    logical_tensor::dims shape, strides;
    if (!get_deconv_wei_shape_and_strides(base_op_ref, shape, strides))
        return false;
    wei_strides = get_padded_strides(shape, std::move(strides));
    return true;
}

::deconv::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::deconv::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            deconv::get_deconv_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            deconv::get_deconv_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            deconv::get_deconv_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_bia_dt(base_op_ref, op_setting.bia_dt.front(),
                    op_setting.dt.front()[0]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_stag_and_dtag(base_op_ref, op_setting.stag.front(),
                    op_setting.dtag.front(),
                    base_op_ref.kind_ == "ConvTransposeBackwardData"),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            deconv::get_deconv_wtag(base_op_ref, op_setting.wtag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_SRC],
                    op_setting.strides.front()[STRIDES_DST]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            deconv::get_deconv_wei_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_WEI]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace deconv

namespace eltwise {
const std::unordered_map<std::string, ::eltwise::alg_t> &
get_eltwise_kind_map() {
    static const std::unordered_map<std::string, ::eltwise::alg_t> map_ {
            {"Abs", ::eltwise::alg_t::ABS},
            {"AbsBackward", ::eltwise::alg_t::ABS},
            {"Clamp", ::eltwise::alg_t::CLIP_V2},
            {"ClampBackward", ::eltwise::alg_t::CLIP_V2},
            {"Elu", ::eltwise::alg_t::ELU},
            {"EluBackward", ::eltwise::alg_t::ELU},
            {"Exp", ::eltwise::alg_t::EXP},
            {"GELU", ::eltwise::alg_t::GELU_ERF},
            {"GELUBackward", ::eltwise::alg_t::GELU_ERF},
            {"HardSigmoid", ::eltwise::alg_t::HARDSIGMOID},
            {"HardSigmoidBackward", ::eltwise::alg_t::HARDSIGMOID},
            {"HardSwish", ::eltwise::alg_t::HARDSWISH},
            {"HardSwishBackward", ::eltwise::alg_t::HARDSWISH},
            {"LeakyReLU", ::eltwise::alg_t::RELU},
            {"Log", ::eltwise::alg_t::LOG},
            {"Mish", ::eltwise::alg_t::MISH},
            {"MishBackward", ::eltwise::alg_t::MISH},
            {"Pow", ::eltwise::alg_t::POW},
            {"Reciprocal", ::eltwise::alg_t::POW},
            {"ReLU", ::eltwise::alg_t::RELU},
            {"ReLUBackward", ::eltwise::alg_t::RELU},
            {"Round", ::eltwise::alg_t::ROUND},
            {"Log", ::eltwise::alg_t::LOG},
            {"Sigmoid", ::eltwise::alg_t::LOGISTIC},
            {"SigmoidBackward", ::eltwise::alg_t::LOGISTIC},
            {"SoftPlus", ::eltwise::alg_t::SRELU},
            {"SoftPlusBackward", ::eltwise::alg_t::SRELU},
            {"Sqrt", ::eltwise::alg_t::SQRT},
            {"SqrtBackward", ::eltwise::alg_t::SQRT},
            {"Square", ::eltwise::alg_t::SQUARE},
            {"Tanh", ::eltwise::alg_t::TANH},
            {"TanhBackward", ::eltwise::alg_t::TANH},
            {"Dropout", ::eltwise::alg_t::LINEAR},
    };
    return map_;
}

bool get_flag_use_dst_for_bwd_compute(const deserialized_op_t &base_op_ref) {
    const auto it = base_op_ref.attrs_.find("use_dst");
    if (it == base_op_ref.attrs_.end()) return false;
    return it->second.bool_value_;
}

bool get_eltwise_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind.rfind("Backward") == std::string::npos) {
        dir = dir_t::FWD_D;
    } else {
        dir = dir_t::BWD_D;
    }
    return true;
}

bool get_eltwise_dt(
        const deserialized_op_t &base_op_ref, dnnl_data_type_t &dt) {
    dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    return true;
}

bool get_eltwise_alg(
        const deserialized_op_t &base_op_ref, ::eltwise::alg_t &alg) {
    static const std::unordered_map<std::string, ::eltwise::alg_t>
            map_kind_to_alg_dst {
                    {"ClampBackward", ::eltwise::alg_t::CLIP_V2_DST},
                    {"EluBackward", ::eltwise::alg_t::ELU_DST},
                    {"Exp", ::eltwise::alg_t::EXP_DST},
                    {"LeakyReLU", ::eltwise::alg_t::RELU_DST},
                    {"ReLUBackward", ::eltwise::alg_t::RELU_DST},
                    {"SigmoidBackward", ::eltwise::alg_t::LOGISTIC_DST},
                    {"SqrtBackward", ::eltwise::alg_t::SQRT_DST},
                    {"TanhBackward", ::eltwise::alg_t::TANH_DST}};
    const auto &op_kind = base_op_ref.kind_;
    if (get_flag_use_dst_for_bwd_compute(base_op_ref)) {
        if (map_kind_to_alg_dst.find(op_kind) == map_kind_to_alg_dst.end())
            return false;
        alg = map_kind_to_alg_dst.at(op_kind);
    } else {
        const auto &map_kind_to_alg = get_eltwise_kind_map();
        if (map_kind_to_alg.find(op_kind) == map_kind_to_alg.end())
            return false;
        alg = map_kind_to_alg.at(op_kind);
    }

    // check gelu mode
    if (op_kind == "GELU" || op_kind == "GELUBackward") {
        const auto it = base_op_ref.attrs_.find("mode");
        if (it != base_op_ref.attrs_.end()
                && it->second.str_value_ == "gelu_tanh")
            alg = ::eltwise::alg_t::GELU_TANH;
    }
    return true;
}

bool get_eltwise_alpha(const deserialized_op_t &base_op_ref, float &alpha) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Clamp" || op_kind == "ClampBackward") {
        base_op_ref.get_attr_f32(alpha, "min");
    } else if (op_kind == "Elu" || op_kind == "EluBackward"
            || op_kind == "LeakyReLU" || op_kind == "HardSigmoid"
            || op_kind == "HardSigmoidBackward") {
        base_op_ref.get_attr_f32(alpha, "alpha");
    } else if (op_kind == "Reciprocal") {
        alpha = 1; // Reciprocal is pow(-1)
    } else if (op_kind == "SoftPlus" || op_kind == "SoftPlusBackward") {
        // forced data type conversion due to discrepancy between setting and JSON file
        base_op_ref.get_attr_f32(alpha, "beta");
    } else if (op_kind == "HardSwish" || op_kind == "HardSwishBackward") {
        alpha = 1.f / 6.f;
    } else if (op_kind == "Pow") {
        alpha = 1; // alpha is constant 1 according to graph API Pow definition
    } else if (op_kind == "Dropout") {
        alpha = 1;
    }
    return true;
}

bool get_eltwise_beta(const deserialized_op_t &base_op_ref, float &beta) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Reciprocal") {
        beta = -1; // Reciprocal is pow(-1)
    } else if (op_kind == "Clamp" || op_kind == "ClampBackward") {
        base_op_ref.get_attr_f32(beta, "max");
    } else if (op_kind == "HardSigmoid" || op_kind == "HardSigmoidBackward"
            || op_kind == "Pow") {
        base_op_ref.get_attr_f32(beta, "beta");
    } else if (op_kind == "HardSwish" || op_kind == "HardSwishBackward") {
        beta = 1.f / 2.f;
    } else if (op_kind == "Dropout") {
        beta = 0.f;
    }
    return true;
}

::eltwise::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::eltwise::settings_t op_setting;
    const auto &map_kind_to_alg = get_eltwise_kind_map();
    DNN_GRAPH_CHECK_SETTINGS(
            map_kind_to_alg.find(base_op_ref.kind_) != map_kind_to_alg.end(),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_prb_dims(base_op_ref, op_setting.prb_dims), res);
    DNN_GRAPH_CHECK_SETTINGS(
            eltwise::get_eltwise_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            eltwise::get_eltwise_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            eltwise::get_eltwise_alg(base_op_ref, op_setting.alg.front()), res);

    DNN_GRAPH_CHECK_SETTINGS(
            eltwise::get_eltwise_alpha(base_op_ref, op_setting.alpha.front()),
            res);

    DNN_GRAPH_CHECK_SETTINGS(
            eltwise::get_eltwise_beta(base_op_ref, op_setting.beta.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.dropout.front()), res);

    return op_setting;
}

} // namespace eltwise

namespace gnorm {

bool get_gnorm_desc(const deserialized_op_t &base_op_ref, ::gnorm::desc_t &d) {
    auto src_dims = base_op_ref.in_lts_[0].shape_;
    if (base_op_ref.has_NXC_format()) {
        src_dims = base_op_ref.get_NCX_shape(0, true);
    }
    d.ndims = static_cast<int>(src_dims.size());

    base_op_ref.get_attr_s64(d.g, "groups");
    d.mb = src_dims[0];
    d.ic = src_dims[1];
    d.id = d.ndims >= 5 ? src_dims[d.ndims - 3] : 1;
    d.ih = d.ndims >= 4 ? src_dims[d.ndims - 2] : 1;
    d.iw = d.ndims >= 3 ? src_dims[d.ndims - 1] : 1;

    d.eps = 1e-5f;
    base_op_ref.get_attr_f32(d.eps, "eps");

    return true;
}

bool get_gnorm_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "GroupNorm") {
        bool keep_stats = false;

        base_op_ref.get_attr_bool(keep_stats, "keep_stats");

        const size_t out_size = base_op_ref.out_lts_.size();
        // output: dst, mean(opt), var(opt)
        if (out_size == 1) {
            dir = dir_t::FWD_I;
            if (keep_stats) return false;
        } else if (out_size == 3) {
            dir = dir_t::FWD_D;
            if (!keep_stats) return false;
        } else {
            return false;
        }
        // TODO: GroupNormBackward
    } else if (op_kind == "GroupNormBackward") {
        assert(!"GroupNormBackward is not supported for now");
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

bool get_gnorm_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    auto src_dt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    auto dst_dt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    dt = {src_dt, dst_dt};
    return true;
}

bool get_gnorm_flags(
        const deserialized_op_t &base_op_ref, ::bnorm::flags_t &flags) {
    bool use_affine = false;
    base_op_ref.get_attr_bool(use_affine, "use_affine");
    const auto &op_kind = base_op_ref.kind_;
    const size_t in_size = base_op_ref.in_lts_.size();
    if (op_kind == "GroupNorm") {
        // input: src, gamma(opt), beta(opt)
        if (use_affine) {
            if (in_size == 3) {
                flags = ::gnorm::USE_SCALE | ::gnorm::USE_SHIFT;
            } else {
                return false;
            }
        } else {
            if (in_size == 1) {
                flags = ::gnorm::NONE;
            } else {
                return false;
            }
        }
        // TODO: add GroupNormBackward
    } else if (op_kind == "GroupNormBackward") {
        assert(!"GroupNormBackward is not supported for now");
        return false;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

bool get_gnorm_stag_and_dtag(const deserialized_op_t &base_op_ref,
        std::vector<std::vector<std::string>> &tag) {
    // src and dst may have different tags.
    std::string stag, dtag;
    if (!get_driver_tag_by_idx(base_op_ref, dtag, 0, true)
            || !get_driver_tag_by_idx(base_op_ref, stag, 0, false)) {
        return false;
    }
    assert(!stag.empty() && !dtag.empty());
    tag = {{std::move(stag), std::move(dtag)}};
    return true;
}

::gnorm::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::gnorm::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(get_gnorm_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            gnorm::get_gnorm_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            gnorm::get_gnorm_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            gnorm::get_gnorm_stag_and_dtag(base_op_ref, op_setting.tag), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            gnorm::get_gnorm_flags(base_op_ref, op_setting.flags.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    return op_setting;
}

} // namespace gnorm

namespace lnorm {

bool get_lnorm_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "LayerNorm") {
        bool keep_stats = false;

        base_op_ref.get_attr_bool(keep_stats, "keep_stats");

        const size_t out_size = base_op_ref.out_lts_.size();
        // output: src, mean(opt), var(opt)
        if (out_size == 1) {
            dir = dir_t::FWD_I;
            if (keep_stats) return false;
        } else if (out_size == 3) {
            dir = dir_t::FWD_D;
            if (!keep_stats) return false;
        } else {
            return false;
        }
    } else if (op_kind == "RMSNorm") {
        // RMSNorm OP in oneDNN Graph API only have 1 output
        const size_t out_size = base_op_ref.out_lts_.size();
        if (out_size == 1) {
            dir = dir_t::FWD_I;
        } else {
            return false;
        }
    } else if (op_kind == "LayerNormBackward") {
        dir = dir_t::BWD_DW;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

bool get_lnorm_dt(const deserialized_op_t &base_op_ref, dnnl_data_type_t &dt) {
    dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    return true;
}

bool get_lnorm_eps(const deserialized_op_t &base_op_ref, float &eps) {
    auto ret = base_op_ref.get_attr_f32(eps, "epsilon");
    if (!ret) { eps = 1e-5f; }
    return true;
}

bool get_lnorm_flags(
        const deserialized_op_t &base_op_ref, ::lnorm::flags_t &flags) {
    bool use_affine = false;
    base_op_ref.get_attr_bool(use_affine, "use_affine");
    const auto &op_kind = base_op_ref.kind_;
    const size_t in_size = base_op_ref.in_lts_.size();
    if (op_kind == "LayerNorm") {
        // input: src, gamma(opt), beta(opt)
        if (use_affine) {
            if (in_size == 3) {
                flags = ::lnorm::USE_SCALE | ::lnorm::USE_SHIFT;
            } else {
                return false;
            }
        } else {
            if (in_size == 1) {
                flags = ::lnorm::NONE;
            } else {
                return false;
            }
        }
    } else if (op_kind == "RMSNorm") {
        flags = ::lnorm::USE_RMS_NORM;
        // RMSNorm input: src, gamma(opt)
        // no beta/shift parameter for RMSNorm
        if (in_size == 2) {
            // has gamma (scale only)
            flags |= ::lnorm::USE_SCALE;
        } else if (in_size == 1) {
            // no gamma
            flags |= ::lnorm::NONE;
        } else {
            return false;
        }
    } else if (op_kind == "LayerNormBackward") {
        // input: src, diff_dst, mean, var, gamma(opt), beta(opt)
        if (use_affine) {
            if (in_size == 6) {
                flags = ::lnorm::USE_SCALE | ::lnorm::USE_SHIFT;
            } else {
                return false;
            }
        } else {
            if (in_size == 4) {
                flags = ::lnorm::NONE;
            } else {
                return false;
            }
        }
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

::lnorm::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::lnorm::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            get_prb_dims(base_op_ref, op_setting.prb_dims), res);
    DNN_GRAPH_CHECK_SETTINGS(
            lnorm::get_lnorm_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            lnorm::get_lnorm_dt(base_op_ref, op_setting.dt[0].front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag[0].front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag[0].back(), true), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            lnorm::get_lnorm_flags(base_op_ref, op_setting.flags.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            lnorm::get_lnorm_eps(base_op_ref, op_setting.eps.front()), res);

    return op_setting;
}

} // namespace lnorm

namespace matmul {

// tensor type for dimension extension in matmul
enum class matmul_tensor_kind_t {
    SRC, // first input
    WEI, // second input
    BIAS, // bias tensor (optional)
    DST // output tensor
};

// extend dims for matmul to adapt numpy matmul rules to primitive matmul requirement
// NumPy matmul behavior:
// - 1D x 1D: [K] @ [K] -> scalar (but we treat as [1])
// - 1D x nD: [K] @ [..., K, N] -> [..., N] (1D prepended as [1,K], then result removes leading 1)
// - nD x 1D: [..., M, K] @ [K] -> [..., M] (1D appended as [K,1], then result removes trailing 1)
// - nD x nD: [..., M, K] @ [..., K, N] -> [..., M, N] (standard matmul with batch broadcast)
//
// For primitive matmul requirement (all tensors must have same ndims >= 2):
// - SRC:  1D: [K] -> [1, K] -> [1, ..., 1, 1, K]  (prepend 1, then prepend to ndims)
//         2D+: [..., M, K] -> [1, ..., 1, M, K] (prepend to ndims)
// - WEI:  1D: [K] -> [K, 1] -> [1, ..., 1, K, 1] (append 1, then prepend to ndims)
//         2D+: [..., K, N] -> [1, ..., 1, K, N] (prepend to ndims)
// - DST:  Shape depends on original SRC and WEI dimensions:
//         1D x 1D: [ ] -> [1, 1] (prepend and append 1 to match ndims)
//         1D x nD: [..., N] -> [..., 1, N] (prepend 1 before last dim, no further prepending)
//         nD x 1D: [..., M] -> [..., M, 1] (append 1, no prepending)
//         nD x nD: [..., M, N] stays as is (no modification)
// - BIAS: Shape depends on original SRC and WEI dimensions:
//         1D x 1D: [ ] -> [1, 1] (prepend and append 1 to match ndims)
//         1D x nD: [..., N] -> [..., 1, N] -> [1, ..., 1, 1, N] (prepend 1 before last dim, then prepend to ndims)
//         nD x 1D: [..., M] -> [..., M, 1] -> [1, ..., 1, M, 1] (append 1, then prepend to ndims)
//         nD x nD: [..., M, N] -> [1, ..., 1, M, N] (prepend to ndims)
void extend_dims_for_matmul(::graph::deserialized_lt_t &lt, size_t ndims,
        matmul_tensor_kind_t kind, size_t src_orig_ndims = 0,
        size_t wei_orig_ndims = 0) {
    const size_t orig_ndims = lt.shape_.size();
    if (orig_ndims >= ndims) return; // No need to extend

    // Calculate total elements using STL accumulate
    int64_t total_elements = std::accumulate(lt.shape_.begin(), lt.shape_.end(),
            int64_t(1), std::multiplies<int64_t>());

    if (kind == matmul_tensor_kind_t::SRC) {
        // SRC: 1D [K] -> [1, K], then prepended
        if (orig_ndims == 1) {
            // First prepend 1: [K] -> [1, K]
            lt.shape_.insert(lt.shape_.begin(), 1);
            lt.stride_.insert(lt.stride_.begin(), total_elements);
        }
        // Prepend to ndims
        while (lt.shape_.size() < ndims) {
            lt.shape_.insert(lt.shape_.begin(), 1);
            lt.stride_.insert(lt.stride_.begin(), total_elements);
        }
    } else if (kind == matmul_tensor_kind_t::WEI) {
        // WEI: 1D [K] -> [K, 1], then prepended
        if (orig_ndims == 1) {
            // First append 1: [K] -> [K, 1]
            lt.shape_.push_back(1);
            lt.stride_.push_back(1);
        }
        // Prepend to ndims
        while (lt.shape_.size() < ndims) {
            lt.shape_.insert(lt.shape_.begin(), 1);
            lt.stride_.insert(lt.stride_.begin(), total_elements);
        }
    } else if (kind == matmul_tensor_kind_t::DST) {
        // DST: Prepend or append 1 at specific position based on input dimensions
        // 1D x 1D: [] -> [1, 1] (scalar result treated as [1, 1])
        // 1D x nD: [..., M, N] -> [..., M, 1, N] (prepend 1 before last dim)
        // nD x 1D: [..., M, N] -> [..., M, N, 1] (append 1)
        // nD x nD: [..., M, N] -> [..., M, N] (no modification needed)

        if (src_orig_ndims == 1 && wei_orig_ndims == 1) {
            // 1D x 1D: [] -> [1, 1] (scalar result treated as [1, 1])
            lt.shape_ = {1, 1};
            lt.stride_ = {1, 1};
        } else if (src_orig_ndims == 1 && wei_orig_ndims >= 2) {
            // 1D x nD: prepend 1 before the last dimension
            // [..., N] -> [..., 1, N]
            if (!lt.shape_.empty()) {
                size_t insert_pos = lt.shape_.size() - 1;
                lt.shape_.insert(lt.shape_.begin() + insert_pos, 1);
                // eg. for 2D tag ab, make new tag as abc
                int64_t insert_stride
                        = lt.stride_[insert_pos] * lt.shape_.back();
                lt.stride_.insert(
                        lt.stride_.begin() + insert_pos, insert_stride);
            }
        } else if (src_orig_ndims >= 2 && wei_orig_ndims == 1) {
            // nD x 1D: append 1 at the end
            // [..., M] -> [..., M, 1]
            lt.shape_.push_back(1);
            lt.stride_.push_back(1);
        }
        // nD x nD: no modification needed, shape should already match
    } else {
        // BIAS: handle based on input dimensions, then prepended to ndims
        if (src_orig_ndims == 1 && wei_orig_ndims == 1) {
            // 1D x 1D: [] -> [1, 1] (scalar result treated as [1, 1])
            lt.shape_ = {1, 1};
            lt.stride_ = {1, 1};
        } else if (src_orig_ndims == 1 && wei_orig_ndims >= 2) {
            // 1D x nD: prepend 1 before the last dimension, then prepend to ndims
            if (!lt.shape_.empty()) {
                size_t insert_pos = lt.shape_.size() - 1;
                lt.shape_.insert(lt.shape_.begin() + insert_pos, 1);
                // eg. for 2D tag ab, make new tag as abc
                int64_t insert_stride
                        = lt.stride_[insert_pos] * lt.shape_.back();
                lt.stride_.insert(
                        lt.stride_.begin() + insert_pos, insert_stride);
            }
        } else if (src_orig_ndims >= 2 && wei_orig_ndims == 1) {
            // nD x 1D: append 1, then prepend to ndims
            lt.shape_.push_back(1);
            lt.stride_.push_back(1);
        }
        // nD x nD or any case: prepend to ndims
        while (lt.shape_.size() < ndims) {
            lt.shape_.insert(lt.shape_.begin(), 1);
            lt.stride_.insert(lt.stride_.begin(), total_elements);
        }
    }
}

bool get_matmul_prb_vdims(
        const deserialized_op_t &base_op_ref, prb_vdims_t &prb_vdims) {

    deserialized_op_t &base_op = const_cast<deserialized_op_t &>(base_op_ref);

    auto &src_dims = base_op.in_lts_[0].shape_;
    auto &wei_dims = base_op.in_lts_[1].shape_;
    auto &dst_dims = base_op.out_lts_[0].shape_;
    auto src_origin_ndims = src_dims.size();
    auto wei_origin_ndims = wei_dims.size();

    // step 1: find the max ndims among all inputs
    size_t max_ndims
            = std::max({src_dims.size(), wei_dims.size(), dst_dims.size()});
    // at least 2 for matmul primitive
    max_ndims = std::max(max_ndims, size_t(2));

    // step 2: extend all dimensions to max_ndims for broadcast calculation
    // primitive requirement: all tensors must have the same ndims
    extend_dims_for_matmul(base_op.in_lts_[0], max_ndims,
            matmul_tensor_kind_t::SRC, src_origin_ndims, wei_origin_ndims);
    extend_dims_for_matmul(base_op.in_lts_[1], max_ndims,
            matmul_tensor_kind_t::WEI, src_origin_ndims, wei_origin_ndims);
    extend_dims_for_matmul(base_op.out_lts_[0], max_ndims,
            matmul_tensor_kind_t::DST, src_origin_ndims, wei_origin_ndims);
    if (base_op.in_lts_.size() > 2) {
        extend_dims_for_matmul(base_op.in_lts_[2], max_ndims,
                matmul_tensor_kind_t::BIAS, src_origin_ndims, wei_origin_ndims);
    }

    // step 3: apply transpose and validate inner dimensions

    // transpose
    bool transpose_a = false, transpose_b = false;
    base_op_ref.get_attr_bool(transpose_a, "transpose_a");
    base_op_ref.get_attr_bool(transpose_b, "transpose_b");

    // check inner dimensions match (max_ndims is guaranteed >= 2)
    // only transpose if original ndims > 1
    if (transpose_a && src_origin_ndims > 1)
        std::swap(src_dims[max_ndims - 1], src_dims[max_ndims - 2]);
    if (transpose_b && wei_origin_ndims > 1)
        std::swap(wei_dims[max_ndims - 1], wei_dims[max_ndims - 2]);
    if (src_dims[max_ndims - 1] != wei_dims[max_ndims - 2]) return false;

    // step 4: construct prb_vdims
    prb_vdims = prb_vdims_t({src_dims, wei_dims, dst_dims});
    prb_vdims.dst_dims[max_ndims - 2] = src_dims[max_ndims - 2];
    prb_vdims.dst_dims[max_ndims - 1] = wei_dims[max_ndims - 1];
    return true;
}

bool get_matmul_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    auto src_dt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    auto wei_dt = convert_dt(base_op_ref.in_lts_[1].get_data_type());
    auto dst_dt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    dt = {src_dt, wei_dt, dst_dt};

    return true;
}

bool get_matmul_tags_or_strides(const deserialized_op_t &base_op_ref,
        std::string &stag, std::string &wtag, std::string &dtag,
        vdims_t &prb_strides, const int &ndims) {
    logical_tensor::dims src_strides = base_op_ref.in_lts_[0].stride_;
    logical_tensor::dims wei_strides = base_op_ref.in_lts_[1].stride_;
    const logical_tensor::dims &dst_strides = base_op_ref.out_lts_[0].stride_;
    // transpose
    bool transpose_a = false, transpose_b = false;
    base_op_ref.get_attr_bool(transpose_a, "transpose_a");
    base_op_ref.get_attr_bool(transpose_b, "transpose_b");
    if (ndims >= 2) {
        if (transpose_a)
            std::swap(src_strides[ndims - 1], src_strides[ndims - 2]);
        if (transpose_b)
            std::swap(wei_strides[ndims - 1], wei_strides[ndims - 2]);
    }
    stag = strides2memory_tag(base_op_ref.in_lts_[0].shape_, src_strides, true);
    wtag = strides2memory_tag(base_op_ref.in_lts_[1].shape_, wei_strides, true);
    dtag = strides2memory_tag(
            base_op_ref.out_lts_[0].shape_, dst_strides, true);

    prb_strides[STRIDES_SRC] = get_padded_strides(
            base_op_ref.in_lts_[0].shape_, std::move(src_strides));
    prb_strides[STRIDES_WEI] = get_padded_strides(
            base_op_ref.in_lts_[1].shape_, std::move(wei_strides));
    prb_strides[STRIDES_DST]
            = get_padded_strides(base_op_ref.out_lts_[0].shape_, dst_strides);
    return true;
}

bool get_matmul_bia_mask(const deserialized_op_t &base_op_ref, int &bia_mask) {
    if (base_op_ref.in_lts_.size() <= 2) return true;

    const logical_tensor::dims &bias_shape = base_op_ref.in_lts_[2].shape_;
    const logical_tensor::dims &dst_shape = base_op_ref.out_lts_[0].shape_;
    if (bias_shape.size() != dst_shape.size()) {
        if (bias_shape.size() != 1) return false;
        auto iter
                = std::find(dst_shape.begin(), dst_shape.end(), bias_shape[0]);
        if (iter == dst_shape.end()) return false;
        size_t channel_dim = iter - dst_shape.begin();
        bia_mask = 1 << channel_dim;
    } else {
        bia_mask = 0;
        for (size_t k = 0; k < dst_shape.size(); ++k) {
            if (bias_shape[k] != 1 && bias_shape[k] != dst_shape[k])
                return false;
            if (bias_shape[k] == dst_shape[k]) bia_mask |= 1 << k;
        }
    }
    return true;
}

::matmul::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::matmul::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            matmul::get_matmul_prb_vdims(base_op_ref, op_setting.prb_vdims),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            matmul::get_matmul_tags_or_strides(base_op_ref,
                    op_setting.stag.front(), op_setting.wtag.front(),
                    op_setting.dtag.front(), op_setting.strides.front(),
                    op_setting.prb_vdims.ndims),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            matmul::get_matmul_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_bia_dt(base_op_ref, op_setting.bia_dt.front(),
                    op_setting.dt.front()[0]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(matmul::get_matmul_bia_mask(
                                     base_op_ref, op_setting.bia_mask.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace matmul

namespace pool {

bool get_pool_desc(const deserialized_op_t &base_op_ref, ::pool::desc_t &d) {

    d.sd = d.sh = d.sw = 1;
    d.pd = d.ph = d.pw = -1;

    const auto &op_kind = base_op_ref.kind_;
    std::string data_format {}, rounding_type {};
    std::vector<int64_t> pads_begin {}, pads_end {}, strides {}, kernel {},
            dilations {};

    base_op_ref.get_attr_string(data_format, "data_format");
    base_op_ref.get_attr_s64_vector(pads_begin, "pads_begin");
    base_op_ref.get_attr_s64_vector(pads_end, "pads_end");
    base_op_ref.get_attr_s64_vector(strides, "strides");
    base_op_ref.get_attr_s64_vector(kernel, "kernel");

    if (op_kind == "MaxPool" || op_kind == "MaxPoolBackward") {
        base_op_ref.get_attr_s64_vector(dilations, "dilations");
    }
    if (op_kind == "MaxPool" || op_kind == "AvgPool") {
        base_op_ref.get_attr_string(rounding_type, "rounding_type");
    }

    logical_tensor::dims src_ncx_shape {}, dst_ncx_shape {};

    if (op_kind == "MaxPool" || op_kind == "AvgPool") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, false);
    } else if (op_kind == "MaxPoolBackward") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, false);
        dst_ncx_shape = base_op_ref.get_NCX_shape(1, true);
        // Backward of maxpooling has two inputs
    } else if (op_kind == "AvgPoolBackward") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, false);
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, true);
    } else
        return false;

    d.ndims = static_cast<int>(src_ncx_shape.size());
    d.mb = src_ncx_shape[0];
    assign_shape_val(d.ic, d.iw, d.ih, d.id, src_ncx_shape);
    // for pooling, ic = oc
    assign_shape_val(d.ic, d.ow, d.oh, d.od, dst_ncx_shape);

    bool has_h = d.ndims > 3;
    bool has_d = d.ndims > 4;

    if (op_kind == "MaxPool" || op_kind == "MaxPoolBackward") {
        assign_dilation_val(has_h, has_d, d.dw, d.dh, d.dd, dilations, 0);
    }

    assign_stride_padding_val(has_h, has_d, d.sw, d.sh, d.sd, strides, 1);
    assign_stride_padding_val(has_h, has_d, d.kw, d.kh, d.kd, kernel, 1);
    assign_stride_padding_val(has_h, has_d, d.pw, d.ph, d.pd, pads_begin, 0);
    assign_stride_padding_val(
            has_h, has_d, d.pw_r, d.ph_r, d.pd_r, pads_end, 0);

    if (d.ic == 0) return false;
    if (d.sd <= 0 || d.sh <= 0 || d.sw <= 0) return false;

    return true;
}

bool get_pool_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    bool ret = false;
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "MaxPool" || op_kind == "AvgPool") {
        // we only implement inference
        dir = dir_t::FWD_I;
        ret = true;
    } else if (op_kind == "AvgPoolBackward" || op_kind == "MaxPoolBackward") {
        dir = dir_t::BWD_D;
        ret = true;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return ret;
}

bool get_pool_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    auto src_dt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    auto dst_dt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    dt = {src_dt, dst_dt};
    return true;
}

bool get_pool_alg(const deserialized_op_t &base_op_ref, ::pool::alg_t &alg) {
    const auto &op_kind_ = base_op_ref.kind_;
    if (op_kind_ == "MaxPool" || op_kind_ == "MaxPoolBackward") {
        alg = ::pool::alg_t::max;
    } else if (op_kind_ == "AvgPool" || op_kind_ == "AvgPoolBackward") {
        bool exclude_pad = false;
        std::string rounding_type {};
        base_op_ref.get_attr_bool(exclude_pad, "exclude_pad");
        base_op_ref.get_attr_string(rounding_type, "rounding_type");

        if (exclude_pad)
            alg = ::pool::alg_t::avg_np;
        else {
            if (op_kind_ == "AvgPool" && rounding_type == "ceil")
                return false;
            else
                alg = ::pool::alg_t::avg_p;
        }

    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

::pool::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::pool::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            pool::get_pool_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            pool::get_pool_alg(base_op_ref, op_setting.alg.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            pool::get_pool_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            pool::get_pool_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);

    return op_setting;
}

} //namespace pool

namespace prelu {

bool get_prelu_prb_vdims(
        const deserialized_op_t &base_op_ref, prb_vdims_t &prb_vdims) {

    auto src_dims = base_op_ref.in_lts_[0].shape_;
    auto wei_dims = base_op_ref.in_lts_[1].shape_;
    const auto &op_kind = base_op_ref.kind_;
    const auto &ndims = src_dims.size();

    if (op_kind == "PReLU" || op_kind == "PReLUBackward") {
        // handle broadcast
        bool per_channel_broadcast {false};
        base_op_ref.get_attr_bool(
                per_channel_broadcast, "per_channel_broadcast");
        if (ndims != wei_dims.size()) {
            if (!per_channel_broadcast || ndims < wei_dims.size()) return false;
            if (wei_dims.size() > 1 || base_op_ref.has_NXC_format()) {
                wei_dims.insert(wei_dims.begin(), ndims - wei_dims.size(), 1);
            } else {
                // NCX and wei_dims = 1
                wei_dims.insert(wei_dims.begin(), 1);
                wei_dims.insert(wei_dims.end(), ndims - wei_dims.size(), 1);
            }
        }
    }
    // convert from NXC to NCX
    if (base_op_ref.has_NXC_format()) {
        change_format_to_ncx(src_dims, wei_dims);
    }
    prb_vdims = prb_vdims_t({src_dims, wei_dims});

    return true;
}

bool get_prelu_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    bool ret = false;
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "PReLU") {
        dir = dir_t::FWD_D;
        ret = true;
    } else if (op_kind == "PReLUBackward") {
        dir = dir_t::BWD_DW;
        ret = true;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return ret;
}

bool get_prelu_sdt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    const auto &_dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    dt = {_dt, _dt};
    return true;
}

// Unit dims are inserted at the same positions as in `get_prelu_prb_vdims`.
bool get_prelu_wei_strides(
        const deserialized_op_t &base_op_ref, dir_t dir, dims_t &wei_strides) {
    if (!(dir & FLAG_FWD)) return true;
    const auto &wei_lt = base_op_ref.in_lts_[1];
    const size_t ndims = base_op_ref.in_lts_[0].shape_.size();
    const size_t wei_ndims = wei_lt.shape_.size();
    const bool is_nxc = base_op_ref.has_NXC_format();

    dims_t strides = get_padded_strides(wei_lt.shape_, wei_lt.stride_);
    if (ndims > wei_ndims) {
        if (wei_ndims > 1 || is_nxc) {
            insert_unit_dim_strides(strides, 0, ndims - wei_ndims);
        } else {
            insert_unit_dim_strides(strides, 0);
            insert_unit_dim_strides(strides, 2, ndims - 2);
        }
    }
    if (is_nxc) change_format_to_ncx(strides);
    wei_strides = std::move(strides);
    return true;
}

bool get_prelu_stag(
        const deserialized_op_t &base_op_ref, ::prelu::settings_t &op_setting) {
    std::string tag0, tag1;
    if (!get_driver_tag_by_idx(base_op_ref, tag0)
            || !get_driver_tag_by_idx(base_op_ref, tag1, 1))
        return false;
    op_setting.stag = {{tag0, tag1}};
    return true;
}

::prelu::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::prelu::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            prelu::get_prelu_prb_vdims(base_op_ref, op_setting.prb_vdims), res);
    DNN_GRAPH_CHECK_SETTINGS(
            prelu::get_prelu_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            prelu::get_prelu_sdt(base_op_ref, op_setting.sdt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            prelu::get_prelu_stag(base_op_ref, op_setting), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_SRC],
                    op_setting.strides.front()[STRIDES_DST]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            prelu::get_prelu_wei_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[STRIDES_WEI]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace prelu

namespace reduction {

// Returns the sorted non-negative axes missing in the graph `dst`, which is
// empty with `keep_dims=true`.
bool get_reduction_squeezed_axes(
        const deserialized_op_t &base_op_ref, std::vector<int64_t> &axes) {
    const int64_t ndims = base_op_ref.in_lts_[0].shape_.size();
    base_op_ref.get_attr_s64_vector(axes, "axes");
    // -ndims <= axis <= ndims-1
    for (size_t i = 0; i < axes.size(); i++) {
        if (axes[i] < -ndims || axes[i] > ndims - 1) { return false; }
        // make axes >= 0
        if (axes[i] < 0) axes[i] += ndims;
    }

    bool keep_dims = false;
    base_op_ref.get_attr_bool(keep_dims, "keep_dims");
    if (keep_dims)
        axes.clear();
    else
        std::sort(axes.begin(), axes.end());
    return true;
}

bool get_reduction_prb_vdims(
        const deserialized_op_t &base_op_ref, prb_vdims_t &prb_vdims) {
    const auto &src_dims = base_op_ref.in_lts_[0].shape_;
    auto dst_dims = base_op_ref.out_lts_[0].shape_;

    std::vector<int64_t> axes;
    if (!get_reduction_squeezed_axes(base_op_ref, axes)) return false;
    // unsequeeze dst dims for primitive
    for (const auto &axis : axes) {
        dst_dims.insert(dst_dims.begin() + axis, 1);
    }

    prb_vdims.vdims = {src_dims, dst_dims};
    prb_vdims.ndims = static_cast<int>(src_dims.size());
    return true;
}

bool get_reduction_strides(
        const deserialized_op_t &base_op_ref, vdims_t &strides) {
    if (!get_driver_strides(base_op_ref, strides[0], strides[1])) return false;
    std::vector<int64_t> axes;
    if (!get_reduction_squeezed_axes(base_op_ref, axes)) return false;
    for (const auto &axis : axes)
        insert_unit_dim_strides(strides[1], axis);
    return true;
}

bool get_reduction_dt(const deserialized_op_t &base_op_ref,
        dnnl_data_type_t &sdt, dnnl_data_type_t &ddt) {
    sdt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    ddt = convert_dt(base_op_ref.out_lts_.front().get_data_type());
    return true;
}

bool get_reduction_alg(
        const deserialized_op_t &base_op_ref, ::reduction::alg_t &alg) {
    static const std::unordered_map<std::string, ::reduction::alg_t>
            map_kind_to_alg {{"ReduceSum", ::reduction::alg_t::sum},
                    {"ReduceProd", ::reduction::alg_t::mul},
                    {"ReduceMin", ::reduction::alg_t::min},
                    {"ReduceMax", ::reduction::alg_t::max},
                    {"ReduceMean", ::reduction::alg_t::mean},
                    {"ReduceL1", ::reduction::alg_t::norm_lp_power_p_sum},
                    {"ReduceL2", ::reduction::alg_t::norm_lp_sum}};
    const auto &op_kind = base_op_ref.kind_;
    alg = map_kind_to_alg.at(op_kind);
    return true;
}

bool get_reduction_p(const deserialized_op_t &base_op_ref, float &p) {
    const auto &op_kind = base_op_ref.kind_;
    p = (op_kind == "ReduceL2") ? 2.f : 1.f;
    return true;
}

::reduction::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::reduction::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(reduction::get_reduction_prb_vdims(
                                     base_op_ref, op_setting.prb_vdims),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            reduction::get_reduction_dt(base_op_ref, op_setting.sdt.front(),
                    op_setting.ddt.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_stag_and_dtag(base_op_ref, op_setting.stag.front(),
                    op_setting.dtag.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(reduction::get_reduction_strides(
                                     base_op_ref, op_setting.strides.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            reduction::get_reduction_alg(base_op_ref, op_setting.alg.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            reduction::get_reduction_p(base_op_ref, op_setting.p.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);

    return op_setting;
}

} // namespace reduction

namespace reorder {

bool get_reorder_dt(const deserialized_op_t &base_op_ref,
        std::vector<dnnl_data_type_t> &dt) {
    auto src_dt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    auto dst_dt = convert_dt(base_op_ref.out_lts_.front().get_data_type());

    const auto &op_kind = base_op_ref.kind_;
    // As we always use f32 computation in the reference path, to link
    // arguments correctly in the reference path, we need to always create
    // dequantize ops with f32 output.
    if (op_kind == "DynamicDequantize") { dst_dt = dnnl_f32; }
    dt = {src_dt, dst_dt};
    return true;
}

bool get_reorder_stag_and_dtag(const deserialized_op_t &base_op_ref,
        std::string &stag, std::string &dtag) {
    bool ret = get_driver_stag_and_dtag(base_op_ref, stag, dtag);
    if (!ret) return false;
    ret = get_driver_tag(base_op_ref, dtag, true);
    return ret;
}

bool get_reorder_attrs(const deserialized_op_t &base_op_ref,
        attr_t::arg_scales_t &arg_scales, attr_t::zero_points_t &zp) {

    const auto &op_kind = base_op_ref.kind_;
    int arg = 0;
    if (op_kind == "Dequantize" || op_kind == "DynamicDequantize")
        arg = DNNL_ARG_SRC;
    else if (op_kind == "Quantize" || op_kind == "DynamicQuantize")
        arg = DNNL_ARG_DST;
    else
        return false;

    if (op_kind == "Dequantize" || op_kind == "Quantize") {
        // Static quantization: scales and zps are op attributes. And there is
        // no mask attribute.
        std::string qtype {};
        base_op_ref.get_attr_string(qtype, "qtype");

        attr_t::policy_t scale_policy = attr_t::policy_t::COMMON;
        if (qtype == "per_channel") {
            int64_t axis = 1;
            base_op_ref.get_attr_s64(axis, "axis");
            const int ndims = static_cast<int>(
                    base_op_ref.in_lts_.front().shape_.size());
            if (axis < 0) axis += ndims;
            if (axis == 0)
                scale_policy = attr_t::PER_DIM_0;
            else if (axis == 1)
                scale_policy = attr_t::PER_DIM_1;
            else if (axis == 2)
                scale_policy = attr_t::PER_DIM_2;
            else if (axis == 3)
                scale_policy = attr_t::PER_DIM_3;
            else
                assert(!"unsupported axis");
        }

        std::vector<float> scales {};
        if (base_op_ref.get_attr_f32_vector(scales, "scales"))
            arg_scales.set(arg, {scale_policy, scales.front()});

        std::vector<int64_t> zps;
        if (base_op_ref.get_attr_s64_vector(zps, "zps") && !zps.empty())
            zp.set(arg, attr_t::policy_t::COMMON, zps.front());

    } else if (op_kind == "DynamicDequantize" || op_kind == "DynamicQuantize") {
        // Dynamic quantization: scales and zps are runtime inputs.
        // Use explicit mask to avoid lossy policy round-trips.
        const int ndims
                = static_cast<int>(base_op_ref.in_lts_.front().shape_.size());

        // Determine mask from explicit attribute or legacy qtype/axis.
        int64_t mask = 0;
        bool has_explicit_mask = false;
        if (base_op_ref.get_attr_s64(mask, "mask")) has_explicit_mask = true;

        std::vector<int64_t> group_shape;
        base_op_ref.get_attr_s64_vector(group_shape, "group_shape");
        std::string qtype {};
        base_op_ref.get_attr_string(qtype, "qtype");
        const bool is_per_group = !group_shape.empty() || qtype == "per_group";

        // Validate the explicit mask which should cover the last two dimensions
        // as required by the primitive API.
        if (has_explicit_mask && !group_shape.empty()) {
            if (ndims < 2) return false;
            const int64_t grouped_mask
                    = (1LL << (ndims - 2)) | (1LL << (ndims - 1));
            if ((mask & grouped_mask) != grouped_mask) return false;
        }

        if (!has_explicit_mask) {
            int64_t axis = 1;
            base_op_ref.get_attr_s64(axis, "axis");
            if (axis < 0) axis += ndims;

            if (qtype == "per_channel") {
                mask = 1LL << axis;
            } else if (is_per_group && base_op_ref.in_lts_.size() >= 2) {
                const auto &scale_shape = base_op_ref.in_lts_[1].shape_;
                for (int i = 0; i < ndims; ++i) {
                    if (static_cast<size_t>(i) < scale_shape.size()
                            && scale_shape[i] > 1)
                        mask |= (1LL << i);
                }
                // Primitive API requires mask to cover last two dims
                // when groups are specified.
                if (ndims >= 2)
                    mask |= (1LL << (ndims - 1)) | (1LL << (ndims - 2));
            }
        }

        std::vector<dnnl_dim_t> groups;
        if (is_per_group && !group_shape.empty())
            groups = {group_shape[ndims - 2], group_shape[ndims - 1]};

        // Build scale entry with explicit mask.
        attr_t::arg_scales_t::entry_t scale_entry;
        if (is_per_group) {
            scale_entry = {attr_t::COMMON, 1.f, dnnl_f32, groups};
        } else {
            // Dummy value (2) ensures is_def() returns false for memory alloc.
            scale_entry = {attr_t::COMMON, mask == 0 ? 2.f : 1.f};
        }
        if (mask != 0) {
            scale_entry.mask = mask;
            scale_entry.mask_input = attr_t::mask_input_t::mask;
        }
        arg_scales.set(arg, scale_entry);

        // zps is optional for DynamicDequantize/DynamicQuantize, default is
        // symmetric quantization
        if (base_op_ref.in_lts_.size() == 3) {
            if (is_per_group) {
                auto zp_dt = static_cast<dnnl_data_type_t>(
                        base_op_ref.in_lts_[2].get_data_type());
                attr_t::zero_points_t::entry_t zp_entry(
                        attr_t::COMMON, 0, zp_dt, groups);
                if (mask != 0) {
                    zp_entry.mask = mask;
                    zp_entry.mask_input = attr_t::mask_input_t::mask;
                }
                zp.set(arg, zp_entry);
            } else {
                zp.set(arg, attr_t::policy_t::COMMON, 1);
            }
        }
    }
    return true;
}

::reorder::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::reorder::settings_t op_setting;
    const auto &op_kind = base_op_ref.kind_;

    DNN_GRAPH_CHECK_SETTINGS(
            get_prb_dims(base_op_ref, op_setting.prb_dims), res);

    DNN_GRAPH_CHECK_SETTINGS(
            reorder::get_reorder_dt(base_op_ref, op_setting.dt.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            reorder::get_reorder_stag_and_dtag(base_op_ref,
                    op_setting.stag.front(), op_setting.dtag.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_strides(base_op_ref, op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);

    if (op_kind == "Dequantize" || op_kind == "Quantize"
            || op_kind == "DynamicDequantize" || op_kind == "DynamicQuantize") {
        DNN_GRAPH_CHECK_SETTINGS(reorder::get_reorder_attrs(base_op_ref,
                                         op_setting.scales.front(),
                                         op_setting.zero_points.front()),
                res);
    }

    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    return op_setting;
}

} // namespace reorder

namespace resampling {

bool get_resampling_desc(
        const deserialized_op_t &base_op_ref, ::resampling::desc_t &d) {
    std::string data_format {};
    base_op_ref.get_attr_string(data_format, "data_format");

    logical_tensor::dims src_ncx_shape {}, dst_ncx_shape {};
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Interpolate") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, true);
        dst_ncx_shape = base_op_ref.get_NCX_shape(0, false);
    } else if (op_kind == "InterpolateBackward") {
        src_ncx_shape = base_op_ref.get_NCX_shape(0, false);
        dst_ncx_shape = base_op_ref.get_NCX_shape(1, true);
    } else {
        return false;
    }

    d.ndims = static_cast<int>(src_ncx_shape.size());
    d.mb = src_ncx_shape[0];
    assign_shape_val(d.ic, d.iw, d.ih, d.id, src_ncx_shape);
    // for resampling, ic = oc
    assign_shape_val(d.ic, d.ow, d.oh, d.od, dst_ncx_shape);

    return true;
}

bool get_resampling_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {

    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "Interpolate") {
        dir = ::dir_t::FWD_D;
    } else if (op_kind == "InterpolateBackward") {
        dir = ::dir_t::BWD_D;
    } else {
        return false;
    }

    return true;
}

bool get_resampling_dt(const deserialized_op_t &base_op_ref,
        dnnl_data_type_t &sdt, dnnl_data_type_t &ddt) {
    sdt = convert_dt(base_op_ref.in_lts_.front().get_data_type());
    ddt = convert_dt(base_op_ref.out_lts_.front().get_data_type());
    return true;
}

bool get_resampling_alg(
        const deserialized_op_t &base_op_ref, ::resampling::alg_t &alg) {
    std::string alg_value {};
    base_op_ref.get_attr_string(alg_value, "mode");
    if (alg_value == "linear" || alg_value == "bilinear"
            || alg_value == "trilinear") {
        alg = ::resampling::alg_t::linear;
    } else if (alg_value == "nearest") {
        alg = ::resampling::alg_t::nearest;
    } else {
        return false;
    }

    return true;
}

::resampling::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::resampling::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            resampling::get_resampling_desc(base_op_ref, op_setting.desc), res);
    DNN_GRAPH_CHECK_SETTINGS(
            resampling::get_resampling_dir(base_op_ref, op_setting.dir.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            resampling::get_resampling_dt(base_op_ref, op_setting.sdt.front(),
                    op_setting.ddt.front()),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_tag(base_op_ref, op_setting.tag.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            resampling::get_resampling_alg(base_op_ref, op_setting.alg.front()),
            res);

    return op_setting;
}

} //namespace resampling

namespace softmax {

bool get_softmax_dir(const deserialized_op_t &base_op_ref, dir_t &dir) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "SoftMax" || op_kind == "LogSoftmax") {
        dir = dir_t::FWD_D;
    } else if (op_kind == "SoftMaxBackward"
            || op_kind == "LogSoftmaxBackward") {
        dir = dir_t::BWD_D;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

bool get_softmax_sdt_and_ddt(const deserialized_op_t &base_op_ref,
        ::softmax::settings_t &op_setting) {
    const auto &sdt = convert_dt(base_op_ref.in_lts_[0].get_data_type());
    op_setting.sdt.front() = sdt;
    const auto &ddt = convert_dt(base_op_ref.out_lts_[0].get_data_type());
    op_setting.ddt.front() = ddt;

    return true;
}

bool get_softmax_stag_and_dtag(const deserialized_op_t &base_op_ref,
        ::softmax::settings_t &op_setting) {
    std::string stag, dtag;

    if (!get_driver_tag_by_idx(base_op_ref, stag, 0, /*from_output*/ false)
            || !get_driver_tag_by_idx(
                    base_op_ref, dtag, 0, /*from_output*/ true))
        return false;

    op_setting.stag.front() = std::move(stag);
    op_setting.dtag.front() = std::move(dtag);
    return true;
}

bool get_softmax_alg(
        const deserialized_op_t &base_op_ref, ::softmax::alg_t &alg) {
    const auto &op_kind = base_op_ref.kind_;
    if (op_kind == "SoftMax") {
        alg = ::softmax::alg_t::SOFTMAX;

        std::string mode;
        if (base_op_ref.get_attr_string(mode, "mode")
                && mode == "inf_as_zero") {
            alg = ::softmax::alg_t::softmax_accurate_inf_as_zero;
        }
    } else if (op_kind == "SoftMaxBackward") {
        alg = ::softmax::alg_t::SOFTMAX;
    } else if (op_kind == "LogSoftmax" || op_kind == "LogSoftmaxBackward") {
        alg = ::softmax::alg_t::LOGSOFTMAX;
    } else {
        assert(!"unsupported op_kind");
        return false;
    }
    return true;
}

::softmax::settings_t get_setting(
        const deserialized_op_t &base_op_ref, res_t *res) {
    ::softmax::settings_t op_setting;
    DNN_GRAPH_CHECK_SETTINGS(
            get_prb_dims(base_op_ref, op_setting.prb_dims), res);
    DNN_GRAPH_CHECK_SETTINGS(
            softmax::get_softmax_dir(base_op_ref, op_setting.dir.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            softmax::get_softmax_sdt_and_ddt(base_op_ref, op_setting), res);
    DNN_GRAPH_CHECK_SETTINGS(
            softmax::get_softmax_stag_and_dtag(base_op_ref, op_setting), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_fwd_strides(base_op_ref, op_setting.dir.front(),
                    op_setting.strides.front()[0],
                    op_setting.strides.front()[1]),
            res);
    DNN_GRAPH_CHECK_SETTINGS(
            softmax::get_softmax_alg(base_op_ref, op_setting.alg.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_driver_axis(base_op_ref, op_setting.axis.front()), res);
    DNN_GRAPH_CHECK_SETTINGS(
            get_graph_attr(base_op_ref, op_setting.fpmath_mode.front()), res);
    // softmax has stats only when it has more than one output
    if (base_op_ref.out_lts_.size() > 1) {
        op_setting.has_stats.front() = true;
    }

    return op_setting;
}

} // namespace softmax

} // namespace graph
