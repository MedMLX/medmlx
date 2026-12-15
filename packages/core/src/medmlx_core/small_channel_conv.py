"""Pure-FP32 direct Metal 3x3x3 convolution for small input channel counts (1..4).

MLX 0.32 pads non-mod-16 input channels up to 16 inside ``pad_and_slice_conv_3D_gpu``,
computing 4x--16x redundant products on 1--4 channel CT/MRI stems. These kernels
run on all Apple Silicon GPUs (M1--M5) with zero padding and exact FP32
``metal::fma`` accumulation in weight order.

For ``in_channels == 1`` without bias, the single-channel path matches
``mx.conv3d(..., padding=1)`` on MLX 0.32.5 bit for bit.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mlx.core import array as Array

    from medmlx_core.typing import MetalKernel, MlxRuntime

type ConvLayout = Literal["ncdhw", "ndhwc"]

# 1-channel kernel: reads 27 taps once per voxel into registers and evaluates
# each output channel in weight order with safe FP32 FMA (bit-identical to
# mx.conv3d on MLX 0.32.5 when HAS_BIAS is false).
_SOURCE_1CH = r"""
    const uint UD = dims[0], UH = dims[1], UW = dims[2];
    const uint UHW = dims[3], SPATIAL = dims[4];
    const int D = int(UD), H = int(UH), W = int(UW);
    uint voxel = thread_position_in_grid.x;
    if (voxel >= uint(values_shape[0]) * SPATIAL) return;
    uint oc_base = threadgroup_position_in_grid.y * OC_BLK;
    uint oc_end = min(oc_base + OC_BLK, uint(O));
    uint s = voxel % SPATIAL;
    uint b = voxel / SPATIAL;
    int x = int(s % UW);
    int y = int((s / UW) % UH);
    int z = int(s / UHW);
    uint plane = b * UD;
    float taps[27];
    for (int kd = 0; kd < 3; ++kd) {
        int d = z + kd - 1;
        for (int kh = 0; kh < 3; ++kh) {
            int h = y + kh - 1;
            for (int kw = 0; kw < 3; ++kw) {
                int w = x + kw - 1;
                bool inside = d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W;
                taps[(kd * 3 + kh) * 3 + kw] =
                    inside ? values[((plane + uint(d)) * UH + uint(h)) * UW + uint(w)] : 0.0f;
            }
        }
    }
    for (uint c = oc_base; c < oc_end; ++c) {
        float sum = 0.0f;
        for (int tap = 0; tap < 27; ++tap) {
            sum = metal::fma(taps[tap], weights[c * 27 + tap], sum);
        }
        if (HAS_BIAS) sum += bias[c];
        ulong out_idx = CHANNELS_LAST
            ? ulong(voxel) * O + c
            : (ulong(b) * O + c) * SPATIAL + s;
        result[out_idx] = sum;
    }
"""

# 2..4-channel kernel: tiled by OC_BLK (<= 16) outputs per y-grid slice so
# each inner channel loops over 27 taps in registers without register spill.
_SOURCE_MULTI = r"""
    const uint UD = dims[0], UH = dims[1], UW = dims[2];
    const uint UHW = dims[3], spatial = dims[4];
    const int D = int(UD), H = int(UH), W = int(UW);
    uint voxel = thread_position_in_grid.x;
    if (voxel >= uint(values_shape[0]) * spatial) return;
    uint oc_base = threadgroup_position_in_grid.y * OC_BLK;
    uint oc_count = min(uint(OC_BLK), uint(O) - oc_base);
    uint s = voxel % spatial;
    uint b = voxel / spatial;
    int x = int(s % UW);
    int y = int((s / UW) % UH);
    int z = int(s / UHW);
    float acc[16];
    for (uint i = 0; i < oc_count; ++i) acc[i] = 0.0f;
    for (uint ic = 0; ic < CIN; ++ic) {
        float taps[27];
        for (int kd = 0; kd < 3; ++kd) {
            int d = z + kd - 1;
            for (int kh = 0; kh < 3; ++kh) {
                int h = y + kh - 1;
                for (int kw = 0; kw < 3; ++kw) {
                    int w = x + kw - 1;
                    bool inside = d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W;
                    float val = 0.0f;
                    if (inside) {
                        ulong in_pos = CHANNELS_LAST
                            ? (((ulong(b) * UD + uint(d)) * UH + uint(h)) * UW + uint(w))
                              * CIN + ic
                            : ((ulong(b) * CIN + ic) * spatial
                               + (uint(d) * UH + uint(h)) * UW + uint(w));
                        val = values[in_pos];
                    }
                    taps[(kd * 3 + kh) * 3 + kw] = val;
                }
            }
        }
        for (uint i = 0; i < oc_count; ++i) {
            uint c = oc_base + i;
            float sum = acc[i];
            for (int tap = 0; tap < 27; ++tap) {
                ulong w_idx = CHANNELS_LAST
                    ? ((ulong(c) * 27 + tap) * CIN + ic)
                    : ((ulong(c) * CIN + ic) * 27 + tap);
                sum = metal::fma(taps[tap], weights[w_idx], sum);
            }
            acc[i] = sum;
        }
    }
    for (uint i = 0; i < oc_count; ++i) {
        uint c = oc_base + i;
        float val = HAS_BIAS ? acc[i] + bias[c] : acc[i];
        ulong out_idx = CHANNELS_LAST
            ? ulong(voxel) * O + c
            : (ulong(b) * O + c) * spatial + s;
        result[out_idx] = val;
    }
"""


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> tuple[MetalKernel, MetalKernel]:
    return (
        mx.fast.metal_kernel(
            name="medmlx_small_channel_conv3d_1ch",
            input_names=["values", "weights", "bias", "dims"],
            output_names=["result"],
            source=_SOURCE_1CH,
            compile_options={"math_mode": "safe"},
        ),
        mx.fast.metal_kernel(
            name="medmlx_small_channel_conv3d_multi",
            input_names=["values", "weights", "bias", "dims"],
            output_names=["result"],
            source=_SOURCE_MULTI,
            compile_options={"math_mode": "safe"},
        ),
    )


@lru_cache(maxsize=4)
def _zero_bias(mx: MlxRuntime) -> Array:
    return mx.zeros((1,), dtype=mx.float32)


@lru_cache(maxsize=64)
def _dims_array(mx: MlxRuntime, depth: int, height: int, width: int) -> Array:
    hw = height * width
    return mx.array([depth, height, width, hw, depth * hw], dtype=mx.uint32)


def _triple(value: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    return (int(value[0]), int(value[1]), int(value[2]))


def small_channel_conv3d_eligible(
    values: Array,
    weight: Array,
    *,
    layout: ConvLayout = "ndhwc",
    padding: int | tuple[int, int, int] = 1,
    stride: int | tuple[int, int, int] = 1,
    dilation: int | tuple[int, int, int] = 1,
) -> bool:
    """Return whether ``small_channel_conv3d`` supports this float32 3x3x3 layer."""
    if values.ndim != 5 or weight.ndim != 5:
        return False
    if str(values.dtype) != "mlx.core.float32" or str(weight.dtype) != "mlx.core.float32":
        return False
    if (
        _triple(padding) != (1, 1, 1)
        or _triple(stride) != (1, 1, 1)
        or _triple(dilation) != (1, 1, 1)
    ):
        return False
    if layout == "ndhwc":
        in_channels = int(values.shape[-1])
        w_in = int(weight.shape[-1])
        kernel = tuple(int(n) for n in weight.shape[1:4])
        spatial = tuple(int(n) for n in values.shape[1:4])
    elif layout == "ncdhw":
        in_channels = int(values.shape[1])
        w_in = int(weight.shape[1])
        kernel = tuple(int(n) for n in weight.shape[2:])
        spatial = tuple(int(n) for n in values.shape[2:])
    else:
        return False
    if in_channels not in (1, 2, 3, 4) or w_in != in_channels or kernel != (3, 3, 3):
        return False
    out_channels = int(weight.shape[0])
    out_elements = int(values.shape[0]) * math.prod(spatial) * out_channels
    return 0 < out_elements < 2**32


def small_channel_conv3d(
    values: Array,
    weight: Array,
    bias: Array | None = None,
    *,
    layout: ConvLayout = "ndhwc",
    mx: MlxRuntime,
) -> Array:
    """Convolve float32 1..4-channel 3D inputs with a padding-1 3x3x3 kernel."""
    if layout not in ("ndhwc", "ncdhw"):
        raise ValueError(f"Unsupported conv layout {layout!r}")
    channels_last = layout == "ndhwc"
    if values.ndim != 5 or weight.ndim != 5:
        raise ValueError("small_channel_conv3d requires 5D values and weight")
    if values.dtype != mx.float32 or weight.dtype != mx.float32:
        raise ValueError("small_channel_conv3d requires float32 values and weight")
    if channels_last:
        batch, depth, height, width, in_channels = (int(n) for n in values.shape)
        expected_w_tail = (3, 3, 3, in_channels)
        actual_w_tail = tuple(int(n) for n in weight.shape[1:])
        out_shape = (batch, depth, height, width, int(weight.shape[0]))
    else:
        batch, in_channels, depth, height, width = (int(n) for n in values.shape)
        expected_w_tail = (in_channels, 3, 3, 3)
        actual_w_tail = tuple(int(n) for n in weight.shape[1:])
        out_shape = (batch, int(weight.shape[0]), depth, height, width)
    if in_channels not in (1, 2, 3, 4) or actual_w_tail != expected_w_tail:
        raise ValueError(
            f"small_channel_conv3d requires 1..4 channels and {expected_w_tail} weight tail"
        )
    out_channels = int(weight.shape[0])
    if min(batch, depth, height, width, out_channels) <= 0:
        raise ValueError("small_channel_conv3d requires positive dimensions and out_channels")
    voxels = batch * depth * height * width
    if voxels * out_channels >= 2**32:
        raise ValueError("small_channel_conv3d output exceeds uint32 kernel index range")
    if bias is not None:
        if bias.dtype != mx.float32:
            raise ValueError(f"small_channel_conv3d requires float32 bias, got {bias.dtype}")
        if tuple(int(n) for n in bias.shape) != (out_channels,):
            raise ValueError(f"bias shape {tuple(bias.shape)} != ({out_channels},)")

    kernel_1ch, kernel_multi = _kernels(mx)
    bias_arr = bias if bias is not None else _zero_bias(mx)

    dims = _dims_array(mx, depth, height, width)

    if in_channels == 1:
        oc_blk = 16 if out_channels > 32 else out_channels
        y_blocks = -(-out_channels // oc_blk)
        return kernel_1ch(
            inputs=[values, weight, bias_arr, dims],
            template=[
                ("O", out_channels),
                ("OC_BLK", oc_blk),
                ("HAS_BIAS", bias is not None),
                ("CHANNELS_LAST", channels_last),
            ],
            grid=(voxels, y_blocks, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
        )[0]

    oc_blk = 16
    y_blocks = -(-out_channels // oc_blk)
    return kernel_multi(
        inputs=[values, weight, bias_arr, dims],
        template=[
            ("CIN", in_channels),
            ("O", out_channels),
            ("OC_BLK", oc_blk),
            ("HAS_BIAS", bias is not None),
            ("CHANNELS_LAST", channels_last),
        ],
        grid=(voxels, y_blocks, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )[0]
