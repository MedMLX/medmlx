"""Shared dynamic-dims 2D Metal image/mask resizing primitives."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array as Array


_BILINEAR_SOURCE = r"""
const uint PLANES = dims[0], H = dims[1], W = dims[2], OH = dims[3], OW = dims[4];
uint i = thread_position_in_grid.x;
if (i >= PLANES * OH * OW) return;
uint ox = i % OW;
uint oy = (i / OW) % OH;
uint plane = i / (OW * OH);
float sy = metal::max((float(oy) + 0.5f) * (float(H) / float(OH)) - 0.5f, 0.0f);
float sx = metal::max((float(ox) + 0.5f) * (float(W) / float(OW)) - 0.5f, 0.0f);
uint y0 = metal::min(uint(metal::floor(sy)), uint(H - 1));
uint x0 = metal::min(uint(metal::floor(sx)), uint(W - 1));
uint y1 = metal::min(y0 + 1, uint(H - 1));
uint x1 = metal::min(x0 + 1, uint(W - 1));
float dy = sy - float(y0), dx = sx - float(x0);
size_t base = size_t(plane) * H * W;
float left = (1.0f - dy) * inp[base + y0 * W + x0] + dy * inp[base + y1 * W + x0];
float right = (1.0f - dy) * inp[base + y0 * W + x1] + dy * inp[base + y1 * W + x1];
out[i] = (1.0f - dx) * left + dx * right;
"""

_RESIZE_HEADER = r"""#pragma clang fp contract(off)
inline float medmlx_cubic_wt(int offset, float t) {
    constexpr float a = -0.75f;
    if (offset == 0) return ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    if (offset == 1) {
        float omt = 1.0f - t;
        return ((a + 2.0f) * omt - (a + 3.0f)) * omt * omt + 1.0f;
    }
    float d = offset < 0 ? (t + 1.0f) : (2.0f - t);
    return ((a * d - 5.0f * a) * d + 8.0f * a) * d - 4.0f * a;
}
inline void medmlx_aa_bounds(
    uint out_idx, uint in_len, uint out_len,
    thread int& low, thread int& high, thread float& scale, thread float& center
) {
    scale = float(in_len) / float(out_len);
    center = (float(out_idx) + 0.5f) * scale;
    low = metal::max(int(center - scale + 0.5f), 0);
    high = metal::min(int(center + scale + 0.5f), int(in_len));
}
"""


def _separable_1d_source(mode: str, axis: str) -> str:
    is_y = axis == "y"
    coord = "oy" if is_y else "ox"
    in_len = "H" if is_y else "W"
    out_len = "OH" if is_y else "OW"
    out_w = "W" if is_y else "OW"
    out_h = "OH"
    base_expr = (
        "size_t base = size_t(p) * size_t(H) * size_t(W) + size_t(ox);"
        if is_y
        else "size_t base = (size_t(p) * size_t(OH) + size_t(oy)) * size_t(W);"
    )
    stride_expr = "size_t(W)" if is_y else "size_t(1)"
    if mode == "bicubic":
        body = f"""
            float real = (float({in_len}) / float({out_len})) * (float({coord}) + 0.5f) - 0.5f;
            int kbase = int(metal::floor(real));
            float t = real - float(kbase);
            float acc = 0.0f;
            for (int off = -1; off <= 2; ++off) {{
                int k = metal::clamp(kbase + off, 0, int({in_len}) - 1);
                acc += medmlx_cubic_wt(off, t) * inp[base + size_t(k) * {stride_expr}];
            }}
        """
    else:
        body = f"""
            float acc = 0.0f;
            if (ANTIALIAS != 0u && {in_len} > {out_len}) {{
                int low, high;
                float scale, center;
                medmlx_aa_bounds({coord}, {in_len}, {out_len}, low, high, scale, center);
                float total = 0.0f;
                for (int k = low; k < high; ++k) {{
                    float d = metal::abs((float(k) - center + 0.5f) / scale);
                    float wt = d < 1.0f ? (1.0f - d) : 0.0f;
                    total += wt;
                    acc += wt * inp[base + size_t(k) * {stride_expr}];
                }}
                acc = total != 0.0f ? acc / total : 0.0f;
            }} else {{
                float ratio = float({in_len}) / float({out_len});
                float s = metal::max((float({coord}) + 0.5f) * ratio - 0.5f, 0.0f);
                uint k0 = metal::min(uint(metal::floor(s)), uint({in_len} - 1));
                uint k1 = metal::min(k0 + 1u, uint({in_len} - 1));
                float d = s - float(k0);
                acc = (1.0f - d) * inp[base + size_t(k0) * {stride_expr}]
                    + d * inp[base + size_t(k1) * {stride_expr}];
            }}
        """
    return f"""
        const uint PLANES = dims[0], H = dims[1], W = dims[2];
        const uint OH = dims[3], OW = dims[4], ANTIALIAS = dims[5];
        uint ox = thread_position_in_grid.x;
        uint oy = thread_position_in_grid.y;
        uint p = thread_position_in_grid.z;
        if (ox >= {out_w} || oy >= {out_h} || p >= PLANES) return;
        {base_expr}
        {body}
        out[(size_t(p) * size_t({out_h}) + size_t(oy)) * size_t({out_w}) + size_t(ox)] = acc;
    """


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> dict[tuple[str, str], MetalKernel]:
    return {
        ("bilinear", "2d"): mx.fast.metal_kernel(
            name="medmlx_bilinear_fp32",
            input_names=["inp", "dims"],
            output_names=["out"],
            header="#pragma clang fp contract(off)\n",
            compile_options={"math_mode": "safe"},
            source=_BILINEAR_SOURCE,
        ),
        **{
            (mode, axis): mx.fast.metal_kernel(
                name=f"medmlx_{mode}_{axis}_fp32",
                input_names=["inp", "dims"],
                output_names=["out"],
                header=_RESIZE_HEADER,
                compile_options={"math_mode": "safe"},
                source=_separable_1d_source(mode, axis),
            )
            for mode in ("bicubic", "bilinear_aa")
            for axis in ("y", "x")
        },
    }


def _separable_resize(
    x: Array, size: tuple[int, int], *, mode: str, antialias: bool, mx: MlxRuntime
) -> Array:
    height, width = int(x.shape[-2]), int(x.shape[-1])
    out_height, out_width = size
    planes = math.prod(int(s) for s in x.shape[:-2])
    cur = x if x.dtype == mx.float32 else x.astype(mx.float32)
    kernels = _kernels(mx)
    dims = mx.array(
        [planes, height, width, out_height, out_width, int(antialias)], dtype=mx.uint32
    )
    if out_height != height:
        tg_x = min(32, width)
        tg_y = min(256 // tg_x, out_height)
        cur = kernels[(mode, "y")](
            inputs=[cur, dims],
            grid=(width, out_height, planes),
            threadgroup=(tg_x, tg_y, 1),
            output_shapes=[(*x.shape[:-2], out_height, width)],
            output_dtypes=[mx.float32],
        )[0]
    if out_width != width:
        tg_x = min(32, out_width)
        tg_y = min(256 // tg_x, out_height)
        cur = kernels[(mode, "x")](
            inputs=[cur, dims],
            grid=(out_width, out_height, planes),
            threadgroup=(tg_x, tg_y, 1),
            output_shapes=[(*x.shape[:-2], out_height, out_width)],
            output_dtypes=[mx.float32],
        )[0]
    return cur


def interpolate_bilinear(
    x: Array, size: tuple[int, int], *, antialias: bool = False, mx: MlxRuntime
) -> Array:
    """``F.interpolate(x, size, mode="bilinear", align_corners=False)`` on ``(..., H, W)``."""
    if x.ndim < 2:
        raise ValueError(f"interpolate_bilinear requires at least 2D input, got {x.shape}")
    height, width = int(x.shape[-2]), int(x.shape[-1])
    out_height, out_width = size
    if out_height < 0 or out_width < 0:
        raise ValueError(f"Interpolation target size must be non-negative, got {size}")
    if (height, width) == (out_height, out_width):
        return x
    shape = (*x.shape[:-2], out_height, out_width)
    if int(x.size) == 0 or out_height == 0 or out_width == 0:
        return mx.zeros(shape, dtype=mx.float32)
    output_size = math.prod(int(s) for s in shape)
    fp32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
    if (not antialias or (out_height >= height and out_width >= width)) and max(
        int(fp32.size), output_size
    ) <= 2**31 - 1:
        planes = math.prod(int(s) for s in fp32.shape[:-2])
        dims = mx.array([planes, height, width, out_height, out_width], dtype=mx.uint32)
        return _kernels(mx)[("bilinear", "2d")](
            inputs=[fp32, dims],
            grid=(output_size, 1, 1),
            threadgroup=(min(256, output_size), 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )[0]
    return _separable_resize(fp32, size, mode="bilinear_aa", antialias=antialias, mx=mx)


def interpolate_bicubic(
    x: Array, size: tuple[int, int], *, mx: MlxRuntime
) -> Array:
    """``F.interpolate(x, size, mode="bicubic", align_corners=False)`` on ``(..., H, W)``."""
    if x.ndim < 2:
        raise ValueError(f"interpolate_bicubic requires at least 2D input, got {x.shape}")
    height, width = int(x.shape[-2]), int(x.shape[-1])
    out_height, out_width = size
    if out_height < 0 or out_width < 0:
        raise ValueError(f"Interpolation target size must be non-negative, got {size}")
    if (height, width) == (out_height, out_width):
        return x if x.dtype == mx.float32 else x.astype(mx.float32)
    shape = (*x.shape[:-2], out_height, out_width)
    if int(x.size) == 0 or out_height == 0 or out_width == 0:
        return mx.zeros(shape, dtype=mx.float32)
    return _separable_resize(x, size, mode="bicubic", antialias=False, mx=mx)


__all__ = ["interpolate_bicubic", "interpolate_bilinear"]
