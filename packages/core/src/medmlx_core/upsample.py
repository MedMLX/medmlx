"""Float32 2x transposed convolution for NCDHW decoders on MLX Metal.

``deconv2x_ncdhw`` computes a kernel=stride=2 transposed convolution with an
ordered FP32 projection. It covers the pinned SegResNet decoder configuration only.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mlx.core import array as Array

from medmlx_core.layout import require_ncdhw
from medmlx_core.precision import Float32Operators as _Float32Operators
from medmlx_core.typing import MetalKernel, MlxRuntime


@cache
def _deconv_projection(mx: MlxRuntime) -> _Float32Operators:
    """Reuse the ordered convolution kernel for the eight decoder phases.

    Its explicit float32 accumulation avoids the reduced-precision path that
    ordinary MLX matmul may select on M5. GroupNorm is unused by this projection.
    """
    return _Float32Operators(mx, groups=1, eps=0.0)


def deconv2x_ncdhw(values: Array, weight: Array, bias: Array | None, *, mx: MlxRuntime) -> Array:
    """2x NCDHW transposed convolution with all eight phases projected in full FP32.

    This covers the pinned SegResNet decoder configuration only: groups=1,
    kernel=stride=2, padding=output_padding=0.  Keeping the checkpoint's
    Torch layout avoids the generic MLX ConvTranspose3d fast path here. A single
    ordered 1x1x1 convolution computes all phase/channel outputs; bias is added
    after the reduction, matching the original transposed convolution.

    Args:
        values: Float32 ``(N, C, D, H, W)`` input.
        weight: Float32 Torch ConvTranspose3d weight of shape ``(C, O, 2, 2, 2)``.
        bias: Optional float32 ``(O,)`` bias.
        mx: MLX module.

    Returns:
        ``(N, O, 2D, 2H, 2W)`` array. It is a transposed view of channel-last
        storage, so a following channel-last op can use it without a copy.

    Raises:
        TypeError: ``values`` or ``weight`` is not float32.
        ValueError: ``values`` is not rank 5, or ``weight`` or ``bias`` has the
            wrong shape or dtype.
    """

    require_ncdhw(values, name="decoder deconvolution input")
    if values.dtype != mx.float32 or weight.dtype != mx.float32:
        raise TypeError("SegResNet decoder deconvolution requires float32 inputs")
    if len(weight.shape) != 5:
        raise ValueError("SegResNet decoder deconvolution weight must be rank 5")
    n, channels, depth, height, width = (int(size) for size in values.shape)
    out_channels = int(weight.shape[1])
    expected_weight_shape = (channels, out_channels, 2, 2, 2)
    if tuple(int(size) for size in weight.shape) != expected_weight_shape:
        raise ValueError(
            "SegResNet decoder deconvolution weight has shape "
            f"{tuple(weight.shape)}; expected {expected_weight_shape}"
        )
    if bias is not None and (
        bias.dtype != mx.float32 or tuple(int(size) for size in bias.shape) != (out_channels,)
    ):
        raise ValueError(
            "SegResNet decoder deconvolution bias must have shape "
            f"({out_channels},) and dtype float32"
        )

    # Pack phases before output channels, retaining the original D/H/W phase order.
    # An ordinary float32 matmul can use reduced-precision products on M5 even
    # with float32 inputs and outputs; this path must honor the FP32 contract
    # independently of the process-wide MLX_ENABLE_TF32 setting.
    projection = mx.reshape(
        mx.transpose(weight, (2, 3, 4, 1, 0)), (8 * out_channels, channels, 1, 1, 1)
    )
    projected = _deconv_projection(mx).conv(values, projection, None, padding=0, stride=1)
    packed = mx.reshape(
        mx.transpose(projected, (0, 2, 3, 4, 1)),
        (n, depth, height, width, 2, 2, 2, out_channels),
    )
    # Keep storage channel-last: channel-last consumers can recover it with a view.
    output = mx.reshape(
        mx.transpose(packed, (0, 1, 4, 2, 5, 3, 6, 7)),
        (n, 2 * depth, 2 * height, 2 * width, out_channels),
    )
    if bias is not None:
        output = output + mx.reshape(bias, (1, 1, 1, 1, out_channels))
    return mx.transpose(output, (0, 4, 1, 2, 3))


_UPSAMPLE_CONCAT_2D = r"""
#pragma clang fp contract(off)
const uint N = dims[0], H = dims[1], W = dims[2], CI = dims[3], CS = dims[4];
const uint OH = 2 * H, OW = 2 * W, C = CI + CS;
const uint i = thread_position_in_grid.x;
if (i >= N * OH * OW * C) return;
const uint c = i % C;
const uint pixel = i / C;
const uint ox = pixel % OW;
const uint oy = (pixel / OW) % OH;
const uint n = pixel / (OW * OH);
const bool is_skip = SKIP_FIRST ? (c < CS) : (c >= CI);
if (is_skip) {
    const uint sc = SKIP_FIRST ? c : (c - CI);
    out[i] = skip[pixel * CS + sc];
    return;
}
const uint ic = SKIP_FIRST ? (c - CS) : c;
if (NEAREST) {
    out[i] = inp[((n * H + oy / 2) * W + ox / 2) * CI + ic];
    return;
}
const float fy = min(float(oy) * scale[0], float(H - 1));
const float fx = min(float(ox) * scale[1], float(W - 1));
const uint y0 = uint(metal::floor(fy)), y1 = uint(metal::ceil(fy));
const uint x0 = uint(metal::floor(fx)), x1 = uint(metal::ceil(fx));
const float wy = fy - float(y0), wx = fx - float(x0);
const float a = ((1.0f - wy) * (1.0f - wx)) * inp[((n * H + y0) * W + x0) * CI + ic];
const float b = ((1.0f - wy) * wx) * inp[((n * H + y0) * W + x1) * CI + ic];
const float d = (wy * (1.0f - wx)) * inp[((n * H + y1) * W + x0) * CI + ic];
const float e = (wy * wx) * inp[((n * H + y1) * W + x1) * CI + ic];
out[i] = (((0.0f + a) + b) + d) + e;
"""


@lru_cache(maxsize=4)
def _upsample2d_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="medmlx_upsample_concat_2d",
        input_names=["inp", "skip", "scale", "dims"],
        output_names=["out"],
        source=_UPSAMPLE_CONCAT_2D,
        compile_options={"math_mode": "safe"},
    )


def upsample_concat2d(
    x: Array,
    skip: Array | None = None,
    *,
    mode: Literal["bilinear", "nearest"] = "bilinear",
    skip_first: bool = False,
    mx: MlxRuntime,
) -> Array:
    """Upsample FP32 NHWC ``x`` by 2x and optionally concatenate ``skip`` along channels.

    Bilinear mode matches MLX/PyTorch ``align_corners=True`` in FP32 with
    ``math_mode="safe"``; nearest mode repeats each 2x2 spatial block. Passing
    ``skip=None`` returns only the 2x upsampled tensor without an extra buffer.
    """
    if mode not in ("bilinear", "nearest"):
        raise ValueError(f"Unsupported 2D upsample mode {mode!r}")
    if x.ndim != 4 or x.dtype != mx.float32:
        raise ValueError("upsample_concat2d requires float32 NHWC input")
    n, h, w, ci = (int(dim) for dim in x.shape)
    if min(n, h, w, ci) < 1:
        raise ValueError("upsample_concat2d requires positive input dimensions")
    if skip is not None:
        if skip.ndim != 4 or skip.dtype != mx.float32:
            raise ValueError("upsample_concat2d requires float32 NHWC skip input")
        if tuple(int(dim) for dim in skip.shape[:3]) != (n, 2 * h, 2 * w):
            raise ValueError(
                f"skip shape {tuple(skip.shape)} != ({n}, {2 * h}, {2 * w}, C)"
            )
        cs = int(skip.shape[3])
        if cs < 1:
            raise ValueError("skip must have positive channels")
        skip_arr = skip
    else:
        cs = 0
        skip_arr = x
    total = n * (2 * h) * (2 * w) * (ci + cs)
    if total > 2**31 - 1:
        raise ValueError("upsample_concat2d output exceeds 32-bit Metal grid indexing")
    scale = mx.array([(h - 1) / (2 * h - 1), (w - 1) / (2 * w - 1)], dtype=mx.float32)
    dims = mx.array([n, h, w, ci, cs], dtype=mx.uint32)
    return _upsample2d_kernel(mx)(
        inputs=[x, skip_arr, scale, dims],
        template=[("NEAREST", mode == "nearest"), ("SKIP_FIRST", skip_first)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, 2 * h, 2 * w, ci + cs)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = ["deconv2x_ncdhw", "upsample_concat2d"]
