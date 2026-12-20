DynamicDequantize {#dev_guide_op_dynamicdequantize}
===================================================

## General

The DynamicDequantize operation converts a quantized (`s4`, `u4`, `s8`, `u8`,
`f8_e4m3`, or `f8_e5m2`) tensor to a `bf16`, `f16`, or `f32` tensor. It supports
per-tensor, per-channel, per-group, and mask-based linear de-quantization.
Per-tensor de-quantization is not supported for `s4` and `u4` sources. The
rounding mode is defined by the library implementation. Unlike the
@ref dev_guide_op_dequantize, DynamicDequantize takes scales and zero-points as
operator source tensors.

For per-tensor de-quantization

  \f[ dst = (src - zps)*scales \f]

For per-channel de-quantization, taking channel axis = 1 as an example:
  \f[ {dst}_{\cdots,i,\cdots,\cdots} = (src_{\cdots,i,\cdots,\cdots} - zps_i)*scales_i,i\in [0,channelNum-1] \f]

For per-group de-quantization, let's take group shape = Gx1 as an example. It
indicates that one scaling factor will de adopted for G elements in the src
tensor. On the dimensions where group quantization is adopted, make channelNum
equal to the dimension of src and groupNum equal to channelNum/group size:
  \f[ {dst}_{i,\cdots} = (src_{i,\cdots} - zps_j)*scales_j,i\in [0,channelNum-1],j\in [0,groupNum-1] \f]
Where:
  \f[ i = j*groupSize+k,k\in [0,groupSize-1] \f]
On other dimensions:
  \f[ {dst}_{i,\cdots} = (src_{i,\cdots} - zps_i)*scales_i,i\in [0,channelNum-1] \f]

## Operation attributes

| Attribute Name                             | Description                                                          | Value Type | Supported Values                                                                                                                                | Required or Optional |
|:-------------------------------------------|:---------------------------------------------------------------------|:-----------|:------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------|
| [qtype](@ref dnnl::graph::op::attr::qtype) | Specifies which de-quantization type is used.                        | string     | `per_tensor` (default), `per_channel`, `per_group`                                                                                              | Optional             |
| [axis](@ref dnnl::graph::op::attr::axis)   | Specifies dimension on which per-channel de-quantization is applied. | s64        | An s64 value in the range of [-r, r-1] where r = rank(src), `1` by default. Negative values mean counting the dimension backwards from the end.  | Optional             |
| [mask](@ref dnnl::graph::op::attr::mask)   | Specifies which dimensions the scales/zps vary over. Bit `i` set means scales vary on dimension `i`. When set, `qtype` must be not set or set to default. | s64 | A non-negative integer where set bits index source dimensions. | Optional |
| [group_shape](@ref dnnl::graph::op::attr::group_shape)   | Specifies the group shape of an operation. | s64        | An s64 list indicates the group size on the dimensions where grouped quantization is adopted.  | Optional             |

@note The `mask` attribute is the recommended way to specify quantization
granularity. The `qtype` and `axis` attributes are retained for backward
compatibility and will be deprecated in the future.

## Execution arguments

The inputs and outputs must be provided according to below index order when
constructing an operation.

### Inputs

| Index | Argument Name | Required or Optional |
|:------|:--------------|:---------------------|
| 0     | `src`         | Required             |
| 1     | `scales`      | Required             |
| 2     | `zps`         | Optional             |

@note `scales` is a `bf16`/`f16`/`f32` tensor to be applied to the de-quantization
formula. For `qtype` = `per-tensor`, there should be only one element in the
`scales` tensor. For `qtype` = `per-channel`, the element number should be equal
to the element number of the src tensor along the dimension axis. For
`qtype` = `per-group`, the `scale` tensor should have the same number of
dimension as the `src` tensor. On the dimensions where grouped quantization is
applied, the dimension should be the number of groups, which equals to
`src_dim` / `group_size`, while other dimensions should match the `src` tensor.
When `mask` is specified, the `scales` tensor is a packed tensor whose dimensions
correspond to the source dimensions selected by the mask bits. For each bit `i`
set in `mask`, there is one dimension in `scales` with size equal to
`src_dims[i]` (or `src_dims[i] / group_shape[i]` when `group_shape` is also
specified).

@note `zps` is a tensor with offset values that map to zero. For `qtype` =
`per-tensor` (or `mask` = 0), there should be only one element in the `zps`
tensor, and it must not have an `s4` or `u4` data type. For `qtype` =
`per-channel`, the element number should be equal to the element number of input
tensor along the dimension axis. For `qtype` = `per-group`, the `zps` tensor
should have the same number of dimensions as the `src` tensor. On the dimensions
where grouped quantization is applied, the dimension should be the number of
groups, which equals to `src_dim` / `group_size`, while other dimensions should
match the `src` tensor. When `mask` is specified, `zps` must have the same shape
as `scales`. If omitted, the `zps` values are assumed to be zero. The `zps`
input must be omitted when `src` has an `f8_e4m3` or `f8_e5m2` data type.

### Outputs

| Index | Argument Name | Required or Optional |
|:------|:--------------|:---------------------|
| 0     | `dst`         | Required             |

## Supported data types

DynamicDequantize operation supports the following data type combinations.

| Src | Dst | Scales | Zps         |
|:----|:----|:-------|:------------|
| s8  | f16, bf16, f32 | f16, bf16, f32 | s8, u8, s32 |
| u8  | f16, bf16, f32 | f16, bf16, f32 | s8, u8, s32 |
| s4  | f16, bf16, f32 | f16, bf16, f32 | s4, u4, s32 |
| u4  | f16, bf16, f32 | f16, bf16, f32 | s4, u4, s32 |
| f8_e4m3 | f16, bf16, f32 | f16, bf16, f32 | N/A |
| f8_e5m2 | f16, bf16, f32 | f16, bf16, f32 | N/A |

It's expected that the data types of scales and dst should be the same.

## Implementation Notes

Per-channel, per-group, or mask-based `zps` are supported only when the
operation is fused into a computational operation. A partition containing a
standalone DynamicDequantize operation with such `zps` fails to compile.
