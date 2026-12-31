"""Native NCDHW group normalization with an optional fused SiLU.

Conditioned mode does not need the source-ordered Welford cascade in
``_source_half``. In NCDHW each ``(batch, group)`` is one contiguous run of
``C / G * D * H * W`` values, so statistics take three Metal dispatches:

1. Every threadgroup reads a ``CHUNK``-value slice of one group twice: once for
   its mean, then for the FP32 mean and M2 centered on it.
2. One thread per group merges the chunks with Chan's parallel update and
   writes each channel's FP32 scale and offset.
3. A vectorized pass applies ``scale * x + offset`` and, optionally,
   ``y / (1 + exp(-y))``, rounding once to the input dtype.

Centering on the chunk mean keeps the sums well conditioned even when a group's
first value is an outlier, as padded scan corners often are; the chunk merge
avoids the global ``E[x^2] - E[x]^2`` cancellation. Results match FP32
statistics to FP32 rounding. For FP16 inputs the single rounding
after SiLU differs from normalizing, rounding to FP16 and then applying SiLU.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import Dtype, array

_CHUNK = 16384
_THREADS = 256
GROUP_NORM_CHUNK = _CHUNK
GROUP_NORM_THREADS = _THREADS
_ACTIVATIONS: dict[str, int] = {"none": 0, "silu": 1, "relu": 2, "leaky_relu": 3}


_LOAD = r"""
// MLX binds small inputs (including the unused residual) in constant memory.
template <typename T>
METAL_FUNC float4 load4(const device T* p) {
  return float4(*reinterpret_cast<const device vec<T, 4>*>(p));
}
template <typename T>
METAL_FUNC float4 load4(const constant T* p) {
  return float4(p[0], p[1], p[2], p[3]);
}
"""

_PARTIAL = r"""
const uint SIZE = dims[0], CHUNKS = dims[1];
const uint chunk = threadgroup_position_in_grid.x, bg = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const ulong base = ulong(bg) * SIZE;
const uint start = chunk * CHUNK, stop = min(start + CHUNK, uint(SIZE));
const float n = float(stop - start);
threadgroup float reduced[2][TG / 32];
threadgroup float center;
float s = 0.0f, ss = 0.0f;
for (uint i = start + tid * 4; i < stop; i += TG * 4) {
  const float4 v = load4(x + base + i);
  s += v.x + v.y + v.z + v.w;
}
s = simd_sum(s);
if (thread_index_in_simdgroup == 0) reduced[0][simdgroup_index_in_threadgroup] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f;
  for (uint i = 0; i < TG / 32; i++) a += reduced[0][i];
  center = a / n;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float middle = center;
s = 0.0f;
for (uint i = start + tid * 4; i < stop; i += TG * 4) {
  const float4 v = load4(x + base + i) - middle;
  s += v.x + v.y + v.z + v.w;
  ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
}
s = simd_sum(s);
ss = simd_sum(ss);
if (thread_index_in_simdgroup == 0) {
  reduced[0][simdgroup_index_in_threadgroup] = s;
  reduced[1][simdgroup_index_in_threadgroup] = ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f, b = 0.0f;
  for (uint i = 0; i < TG / 32; i++) { a += reduced[0][i]; b += reduced[1][i]; }
  partials[(bg * CHUNKS + chunk) * 2] = middle + a / n;
  partials[(bg * CHUNKS + chunk) * 2 + 1] = max(b - a * (a / n), 0.0f);
}
"""

_AFFINE = r"""
const uint B = dims[0], G = dims[1], C = dims[2], SIZE = dims[3], CHUNKS = dims[4];
const uint ANCHOR_STRIDE = dims[5];
const uint bg = thread_position_in_grid.x;
if (bg >= B * G) return;
const uint g = bg % G, b = bg / G;
// MOMENTS partials hold each chunk's (mean, M2). Otherwise they hold its sum and
// sum of squares about the group's first anchor value.
const float reference = MOMENTS ? partials[bg * CHUNKS * 2]
                                : float(x[(ulong(b) * C + g * (C / G)) * ANCHOR_STRIDE]);
float count = 0.0f, mean = 0.0f, m2 = 0.0f;
for (uint c = 0; c < CHUNKS; c++) {
  const float n = float(min(uint(CHUNK), uint(SIZE) - c * CHUNK));
  const float s = partials[(bg * CHUNKS + c) * 2], ss = partials[(bg * CHUNKS + c) * 2 + 1];
  const float chunk_mean = MOMENTS ? s - reference : s / n;
  const float chunk_m2 = MOMENTS ? ss : max(ss - s * chunk_mean, 0.0f);
  const float total = count + n;
  const float delta = chunk_mean - mean;
  mean += delta * (n / total);
  m2 += chunk_m2 + delta * delta * (count * n / total);
  count = total;
}
mean += reference;
const float rstd = metal::precise::rsqrt(m2 / count + epsilon[0]);
for (uint j = 0; j < C / G; j++) {
  const uint c = g * (C / G) + j;
  const float scale = rstd * float(weight[c]);
  affine[(b * C + c) * 2] = scale;
  affine[(b * C + c) * 2 + 1] = float(bias[c]) - mean * scale;
}
"""

_APPLY = r"""
const uint SPATIAL = dims[0];
const uint vector = thread_position_in_grid.x;
const uint bc = thread_position_in_grid.y;
if (vector * 4 >= SPATIAL) return;
const ulong index = ulong(bc) * SPATIAL + vector * 4;
const float scale = affine[bc * 2], offset = affine[bc * 2 + 1];
float4 y = load4(x + index) * scale + offset;
if (ADD_RESIDUAL) y = y + load4(res + index);
if (ACT == 1) {
  y = y / (1.0f + metal::precise::exp(-y));
} else if (ACT == 2) {
  for (short k = 0; k < 4; ++k) y[k] = metal::isnan(y[k]) ? y[k] : metal::max(y[k], 0.0f);
} else if (ACT == 3) {
  const float s = slope[0];
  for (short k = 0; k < 4; ++k) y[k] = y[k] >= 0.0f ? y[k] : y[k] * s;
}
*reinterpret_cast<device vec<OT, 4>*>(out + index) = vec<OT, 4>(y);
"""


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> tuple[MetalKernel, MetalKernel, MetalKernel]:
    return (
        mx.fast.metal_kernel(
            name="medmlx_group_norm_partial",
            input_names=["x", "dims"],
            output_names=["partials"],
            header=_LOAD,
            source=_PARTIAL,
        ),
        mx.fast.metal_kernel(
            name="medmlx_group_norm_affine",
            input_names=["x", "partials", "weight", "bias", "epsilon", "dims"],
            output_names=["affine"],
            source=_AFFINE,
        ),
        mx.fast.metal_kernel(
            name="medmlx_group_norm_apply",
            input_names=["x", "affine", "res", "slope", "dims"],
            output_names=["out"],
            header=_LOAD,
            source=_APPLY,
        ),
    )


@lru_cache(maxsize=16)
def _epsilon(eps: float, mx: MlxRuntime) -> array:
    return mx.array([eps], dtype=mx.float32)


@lru_cache(maxsize=4)
def _zero_scalar(mx: MlxRuntime) -> array:
    return mx.zeros((1,), dtype=mx.float32)


def native_group_norm_eligible(x: array, groups: int) -> bool:
    """Whether NCDHW ``x`` fits the vectorized kernels: rank 5, ``groups | C``, ``4 | DHW``."""
    if x.ndim != 5 or groups <= 0:
        return False
    if str(x.dtype) not in ("mlx.core.float16", "mlx.core.float32"):
        return False
    batch, channels = int(x.shape[0]), int(x.shape[1])
    spatial = math.prod(int(size) for size in x.shape[2:])
    if batch <= 0 or channels <= 0 or spatial <= 0 or channels % groups != 0 or spatial % 4 != 0:
        return False
    size = (channels // groups) * spatial
    return size <= 2**24 or size % _CHUNK == 0


def _validate_weight_bias(weight: array, bias: array, channels: int, mx: MlxRuntime) -> None:
    if tuple(int(s) for s in weight.shape) != (channels,):
        raise ValueError(f"group_norm weight shape {tuple(weight.shape)} != ({channels},)")
    if tuple(int(s) for s in bias.shape) != (channels,):
        raise ValueError(f"group_norm bias shape {tuple(bias.shape)} != ({channels},)")
    if weight.dtype not in (mx.float16, mx.float32):
        raise ValueError(f"group_norm weight must be float16 or float32, got {weight.dtype}")
    if bias.dtype not in (mx.float16, mx.float32):
        raise ValueError(f"group_norm bias must be float16 or float32, got {bias.dtype}")


def group_norm_affine_from_partials(
    anchor: array,
    partials: array,
    weight: array,
    bias: array,
    *,
    batch: int,
    groups: int,
    channels: int,
    size: int,
    anchor_channel_stride: int,
    eps: float,
    mx: MlxRuntime,
) -> array:
    """Reduce chunked group partials and ``weight``/``bias`` into FP32 affine pairs.

    ``partials`` holds each chunk's sum and sum of squares about its group's reference
    shift, which ``anchor`` supplies at channel ``g * (C // G)`` with stride
    ``anchor_channel_stride`` elements per channel. A shift far from the group mean
    costs FP32 precision, which ``group_norm_affine_from_moments`` avoids.
    """
    return _affine_from_partials(
        anchor,
        partials,
        weight,
        bias,
        batch=batch,
        groups=groups,
        channels=channels,
        size=size,
        anchor_channel_stride=anchor_channel_stride,
        eps=eps,
        moments=False,
        mx=mx,
    )


def _affine_from_partials(
    anchor: array,
    partials: array,
    weight: array,
    bias: array,
    *,
    batch: int,
    groups: int,
    channels: int,
    size: int,
    anchor_channel_stride: int,
    eps: float,
    moments: bool,
    mx: MlxRuntime,
) -> array:
    if batch <= 0 or groups <= 0 or channels <= 0 or size <= 0 or anchor_channel_stride <= 0:
        raise ValueError("Group normalization requires positive dimensions")
    if channels % groups != 0 or size % 4 != 0:
        raise ValueError(f"Invalid groups={groups} for channels={channels}, size={size}")
    if size > 2**24 and size % _CHUNK != 0:
        raise ValueError(f"Group size {size} exceeds 2^24 and is not a multiple of {_CHUNK}")
    _validate_weight_bias(weight, bias, channels, mx)
    chunks = -(-size // _CHUNK)
    if partials.dtype != mx.float32 or int(partials.size) != batch * groups * chunks * 2:
        raise ValueError(
            f"Expected float32 partials of size {batch * groups * chunks * 2}, "
            f"got shape {tuple(partials.shape)}, dtype {partials.dtype}"
        )
    epsilon = _epsilon(float(eps), mx)
    affine_dims = mx.array(
        [batch, groups, channels, size, chunks, anchor_channel_stride], dtype=mx.uint32
    )
    _, affine_kernel, _ = _kernels(mx)
    return affine_kernel(
        inputs=[anchor, partials, weight, bias, epsilon, affine_dims],
        template=[("CHUNK", _CHUNK), ("MOMENTS", moments)],
        grid=(batch * groups, 1, 1),
        threadgroup=(min(32, batch * groups), 1, 1),
        output_shapes=[(batch * channels * 2,)],
        output_dtypes=[mx.float32],
    )[0]


def group_norm_moments(x: array, *, groups: int, mx: MlxRuntime) -> array:
    """Return the FP32 mean and M2 of every ``GROUP_NORM_CHUNK``-value chunk of each group.

    A volume can be reduced in depth slabs. If every slab's ``D * H * W`` is a multiple
    of ``GROUP_NORM_CHUNK``, call this on each slab with ``groups=C`` and concatenate
    the results on axis 2. ``group_norm_affine_from_moments`` then returns the same
    bits as ``group_norm_affine`` on the whole volume.

    Args:
        x: Contiguous ``(B, C, D, H, W)`` float16 or float32 input satisfying
            ``native_group_norm_eligible``.
        groups: Number of groups dividing ``C``.
        mx: The imported ``mlx.core`` module.

    Returns:
        FP32 ``(B, groups, chunks, 2)`` array of (mean, sum of squared deviations).
    """
    if not native_group_norm_eligible(x, groups):
        raise ValueError(
            f"x shape {tuple(x.shape)} dtype {x.dtype} is not eligible "
            f"for native_group_norm(groups={groups})"
        )
    batch = int(x.shape[0])
    size = int(x.size) // (batch * groups)
    chunks = -(-size // _CHUNK)
    return _kernels(mx)[0](
        inputs=[x, mx.array([size, chunks], dtype=mx.uint32)],
        template=[
            ("CHUNK", _CHUNK),
            ("TG", _THREADS),
        ],
        grid=(_THREADS * chunks, batch * groups, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(batch, groups, chunks, 2)],
        output_dtypes=[mx.float32],
    )[0]


def group_norm_affine_from_moments(
    moments: array,
    weight: array,
    bias: array,
    *,
    batch: int,
    groups: int,
    channels: int,
    size: int,
    eps: float,
    mx: MlxRuntime,
) -> array:
    """Merge ``group_norm_moments`` chunks and ``weight``/``bias`` into FP32 affine pairs.

    ``size`` is the number of values in one group, ``C / groups * D * H * W``. The
    result has the layout ``group_norm_affine`` returns.
    """
    return _affine_from_partials(
        moments,  # The kernel reads no anchor in this mode.
        moments,
        weight,
        bias,
        batch=batch,
        groups=groups,
        channels=channels,
        size=size,
        anchor_channel_stride=1,
        eps=eps,
        moments=True,
        mx=mx,
    )


def group_norm_affine(
    x: array, weight: array, bias: array, *, groups: int, eps: float, mx: MlxRuntime
) -> array:
    """Fold NCDHW group statistics and the affine into per-channel FP32 pairs.

    Args:
        x: Contiguous ``(B, C, D, H, W)`` float16 or float32 input satisfying
            ``native_group_norm_eligible``.
        weight: Per-channel scale ``(C,)``.
        bias: Per-channel shift ``(C,)``.
        groups: Number of groups dividing ``C``.
        eps: Variance epsilon.
        mx: The imported ``mlx.core`` module.

    Returns:
        FP32 ``(B * C * 2)`` array; entries ``2 i`` and ``2 i + 1`` are the
        scale and offset that normalize channel ``i = b * C + c`` as
        ``x * scale + offset``.
    """
    moments = group_norm_moments(x, groups=groups, mx=mx)
    batch, channels = int(x.shape[0]), int(x.shape[1])
    return group_norm_affine_from_moments(
        moments,
        weight,
        bias,
        batch=batch,
        groups=groups,
        channels=channels,
        size=int(x.size) // (batch * groups),
        eps=eps,
        mx=mx,
    )


def native_group_norm(
    x: array,
    weight: array,
    bias: array,
    *,
    groups: int,
    eps: float,
    silu: bool = False,
    mx: MlxRuntime,
    activation: Literal["none", "silu", "relu", "leaky_relu"] | None = None,
    leaky_slope: float = 0.01,
    residual: array | None = None,
    output_dtype: Dtype | None = None,
) -> array:
    """Group-normalize NCDHW ``x`` with per-channel affine and optional residual/activation.

    Args:
        x: ``(B, C, D, H, W)`` float16 or float32 input satisfying
            ``native_group_norm_eligible``.
        weight: Per-channel scale ``(C,)``.
        bias: Per-channel shift ``(C,)``.
        groups: Number of groups dividing ``C``.
        eps: Variance epsilon.
        silu: Legacy flag equivalent to ``activation="silu"``.
        mx: The imported ``mlx.core`` module.
        activation: Optional epilogue activation (``"none"``, ``"silu"``, ``"relu"``,
            or ``"leaky_relu"``); defaults to ``"silu"`` when ``silu=True``.
        leaky_slope: Slope when ``activation="leaky_relu"``.
        residual: Optional same-shape float16/float32 tensor added in FP32 after affine.
        output_dtype: Optional output dtype (``mx.float16`` or ``mx.float32``);
            defaults to ``x.dtype``.

    Returns:
        Contiguous array with ``x``'s shape and ``output_dtype`` (or ``x.dtype``).
    """
    if not native_group_norm_eligible(x, groups):
        raise ValueError(
            f"x shape {tuple(x.shape)} dtype {x.dtype} is not eligible "
            f"for native_group_norm(groups={groups})"
        )
    if activation is not None and silu:
        raise ValueError("Specify either silu=True or activation, not both")
    act_name = "silu" if silu else ("none" if activation is None else activation)
    if act_name not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation {act_name!r}")
    out_dtype = x.dtype if output_dtype is None else output_dtype
    if out_dtype not in (mx.float16, mx.float32):
        raise ValueError(
            f"native_group_norm requires float16/float32 output_dtype; got {out_dtype}"
        )
    if residual is not None:
        if tuple(residual.shape) != tuple(x.shape):
            raise ValueError(f"residual shape {tuple(residual.shape)} != x {tuple(x.shape)}")
        if residual.dtype not in (mx.float16, mx.float32):
            raise ValueError(f"residual must be float16 or float32; got {residual.dtype}")
    channels = int(x.shape[1])
    _validate_weight_bias(weight, bias, channels, mx)
    # Every kernel reads x; one shared contiguous copy avoids three.
    x = mx.contiguous(x)
    affine = group_norm_affine(x, weight, bias, groups=groups, eps=eps, mx=mx)
    res_in = mx.contiguous(residual) if residual is not None else affine
    slope_arr = (
        mx.array([leaky_slope], dtype=mx.float32)
        if act_name == "leaky_relu"
        else _zero_scalar(mx)
    )
    spatial = math.prod(int(size) for size in x.shape[2:])
    apply_dims = mx.array([spatial], dtype=mx.uint32)
    return _kernels(mx)[2](
        inputs=[x, affine, res_in, slope_arr, apply_dims],
        template=[
            ("OT", out_dtype),
            ("ADD_RESIDUAL", residual is not None),
            ("ACT", _ACTIVATIONS[act_name]),
        ],
        grid=(spatial // 4, int(x.shape[0]) * int(x.shape[1]), 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[out_dtype],
    )[0]
