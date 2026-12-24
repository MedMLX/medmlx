"""Native NDHWC instance normalization with fused LeakyReLU and residual epilogues.

In NDHWC layout channels are contiguous at each voxel, so a two-level
reduction streams ``[B, D*H*W, C]`` with coalesced SIMD loads across channel
tiles, centers each chunk near its own mean, merges the chunk means and M2 via
Chan's parallel formula in FP32, and emits
the ``(B * C * 2,)`` per-channel ``(scale, offset)`` table consumed directly by
:func:`medmlx_core.nax_conv.nax_conv3d` (``layout="ndhwc", affine=...``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import Dtype, array

_CHUNK = 4096
_THREADS = 256
_APPLY_THREADS = 256


_PARTIAL_NDHWC = r"""
const uint S = dims[0], C = dims[1], CHUNKS = dims[2];
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c = threadgroup_position_in_grid.x * CB + tx;
const uint chunk = threadgroup_position_in_grid.y;
const uint b = threadgroup_position_in_grid.z;
const bool valid_c = c < C;
const ulong base = ulong(b) * S;
const uint start = chunk * CHUNK;
const uint stop = min(start + CHUNK, S);
const float n = float(stop - start);
threadgroup float red_s[VC][CB];
threadgroup float red_ss[VC][CB];
threadgroup float center[CB];
// Center on the mean of every eighth row of voxels, not on one voxel: a corner voxel
// can sit tens of standard deviations out, and FP32 squares around it lose the
// variance. An eighth of a chunk averages within sqrt(7) deviations of its mean.
const uint stride = 8 * VC;
const uint sampled = (stop - start) / stride * VC + min((stop - start) % stride, uint(VC));
float s = 0.0f, ss = 0.0f;
if (valid_c) {
  for (uint v = start + ty; v < stop; v += stride) s += float(x[(base + v) * C + c]);
}
red_s[ty][tx] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ty == 0) {
  float ts = 0.0f;
  for (uint r = 0; r < VC; ++r) ts += red_s[r][tx];
  center[tx] = ts / float(sampled);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float middle = center[tx];
s = 0.0f;
if (valid_c) {
  for (uint v = start + ty; v < stop; v += VC) {
    const float val = float(x[(base + v) * C + c]) - middle;
    s += val;
    ss = fma(val, val, ss);
  }
}
red_s[ty][tx] = s;
red_ss[ty][tx] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ty == 0 && valid_c) {
  float ts = 0.0f, tss = 0.0f;
  for (uint r = 0; r < VC; ++r) {
    ts += red_s[r][tx];
    tss += red_ss[r][tx];
  }
  const ulong out_idx = ((ulong(b) * C + c) * CHUNKS + chunk) * 2;
  partials[out_idx] = middle + ts / n;
  partials[out_idx + 1] = max(tss - ts * (ts / n), 0.0f);
}
"""

_MERGE_NDHWC = r"""
const uint B = dims[0], C = dims[1], S = dims[2], CHUNKS = dims[3];
const uint bc = thread_position_in_grid.x;
if (bc >= B * C) return;
const float first = partials[ulong(bc) * CHUNKS * 2];
float count = 0.0f, mean = 0.0f, m2 = 0.0f;
for (uint k = 0; k < CHUNKS; ++k) {
  const float n = float(min(uint(CHUNK), uint(S) - k * CHUNK));
  const ulong idx = (ulong(bc) * CHUNKS + k) * 2;
  const float total = count + n;
  const float delta = (partials[idx] - first) - mean;
  mean += delta * (n / total);
  m2 += partials[idx + 1] + delta * delta * (count * n / total);
  count = total;
}
mean += first;
const float scale = metal::precise::rsqrt(m2 / count + epsilon[0]);
affine[bc * 2] = CENTERED ? mean : scale;
affine[bc * 2 + 1] = CENTERED ? scale : (-mean * scale);
"""

_MERGE_GROUP_NDHWC = r"""
const uint B = dims[0], G = dims[1], C = dims[2], S = dims[3], CHUNKS = dims[4];
const uint bg = thread_position_in_grid.x;
if (bg >= B * G) return;
const uint b = bg / G, g = bg % G, g_size = C / G;
float g_count = 0.0f, g_mean = 0.0f, g_m2 = 0.0f;
for (uint j = 0; j < g_size; ++j) {
  const uint c = g * g_size + j;
  const uint bc = b * C + c;
  const float first = partials[ulong(bc) * CHUNKS * 2];
  float count = 0.0f, mean = 0.0f, m2 = 0.0f;
  for (uint k = 0; k < CHUNKS; ++k) {
    const float n = float(min(uint(CHUNK), uint(S) - k * CHUNK));
    const ulong idx = (ulong(bc) * CHUNKS + k) * 2;
    const float total = count + n;
    const float delta = (partials[idx] - first) - mean;
    mean += delta * (n / total);
    m2 += partials[idx + 1] + delta * delta * (count * n / total);
    count = total;
  }
  mean += first;
  const float g_total = g_count + count;
  const float g_delta = mean - g_mean;
  g_mean += g_delta * (count / g_total);
  g_m2 += m2 + g_delta * g_delta * (g_count * count / g_total);
  g_count = g_total;
}
const float rstd = metal::precise::rsqrt(g_m2 / g_count + epsilon[0]);
for (uint j = 0; j < g_size; ++j) {
  const uint c = g * g_size + j;
  const uint bc = b * C + c;
  const float scale = rstd * float(weight[c]);
  affine[bc * 2] = scale;
  affine[bc * 2 + 1] = float(bias[c]) - g_mean * scale;
}
"""

_APPLY_NDHWC = r"""
const ulong TOTAL = ulong(dims[0]) * ulong(dims[1]) * ulong(dims[2]);
const uint S = dims[1], C = dims[2];
const ulong i = ulong(thread_position_in_grid.x);
if (i >= TOTAL) return;
const uint c = uint(i % C);
const uint b = uint(i / (ulong(S) * C));
const uint bc = b * C + c;
float y = (float(x[i]) - affine[bc * 2]) * affine[bc * 2 + 1];
if (ACT) y = y >= 0.0f ? y : y * slope[0];
out[i] = OT(y);
"""

_DUAL_ADD_ACT_NDHWC = r"""
const ulong TOTAL = ulong(dims[0]) * ulong(dims[1]) * ulong(dims[2]);
const uint S = dims[1], C = dims[2];
const ulong i = ulong(thread_position_in_grid.x);
if (i >= TOTAL) return;
const uint c = uint(i % C);
const uint b = uint(i / (ulong(S) * C));
const uint bc = b * C + c;
const float vy = (float(y[i]) - aff_y[bc * 2]) * aff_y[bc * 2 + 1];
const float vx = NORM_X ? ((float(x[i]) - aff_x[bc * 2]) * aff_x[bc * 2 + 1]) : float(x[i]);
float summed = vy + vx;
summed = summed >= 0.0f ? summed : summed * slope[0];
out[i] = OT(summed);
"""


@lru_cache(maxsize=4)
def _kernels(
    mx: MlxRuntime,
) -> tuple[MetalKernel, MetalKernel, MetalKernel, MetalKernel, MetalKernel]:
    return (
        mx.fast.metal_kernel(
            name="medmlx_instance_norm_ndhwc_partial",
            input_names=["x", "dims"],
            output_names=["partials"],
            source=_PARTIAL_NDHWC,
        ),
        mx.fast.metal_kernel(
            name="medmlx_instance_norm_ndhwc_merge",
            input_names=["partials", "epsilon", "dims"],
            output_names=["affine"],
            source=_MERGE_NDHWC,
        ),
        mx.fast.metal_kernel(
            name="medmlx_instance_norm_ndhwc_apply",
            input_names=["x", "affine", "slope", "dims"],
            output_names=["out"],
            source=_APPLY_NDHWC,
        ),
        mx.fast.metal_kernel(
            name="medmlx_dual_instance_norm_add_act_ndhwc",
            input_names=["y", "aff_y", "x", "aff_x", "slope", "dims"],
            output_names=["out"],
            source=_DUAL_ADD_ACT_NDHWC,
        ),
        mx.fast.metal_kernel(
            name="medmlx_group_norm_ndhwc_merge",
            input_names=["partials", "weight", "bias", "epsilon", "dims"],
            output_names=["affine"],
            source=_MERGE_GROUP_NDHWC,
        ),
    )


@lru_cache(maxsize=16)
def _scalar(value: float, mx: MlxRuntime) -> array:
    return mx.array([value], dtype=mx.float32)


def instance_norm_ndhwc_eligible(x: array) -> bool:
    """Whether NDHWC ``x`` matches the native instance-norm kernels (5-D, FP16/FP32)."""
    if x.ndim != 5 or any(int(dim) <= 0 for dim in x.shape):
        return False
    if str(x.dtype) not in ("mlx.core.float16", "mlx.core.float32"):
        return False
    spatial = int(x.shape[1]) * int(x.shape[2]) * int(x.shape[3])
    return spatial <= 2**24 or spatial % _CHUNK == 0


def _run_partials_ndhwc(x: array, mx: MlxRuntime) -> tuple[array, int, int, int, int]:
    batch, d, h, w, channels = (int(n) for n in x.shape)
    spatial = d * h * w
    chunks = -(-spatial // _CHUNK)
    cb = 32 if channels > 16 else (16 if channels > 8 else 8)
    vc = _THREADS // cb
    c_tiles = -(-channels // cb)
    partial_kernel = _kernels(mx)[0]
    partial_dims = mx.array([spatial, channels, chunks], dtype=mx.uint32)
    partials = partial_kernel(
        inputs=[x, partial_dims],
        template=[("T", x.dtype), ("CB", cb), ("VC", vc), ("CHUNK", _CHUNK)],
        grid=(c_tiles * cb, chunks * vc, batch),
        threadgroup=(cb, vc, 1),
        output_shapes=[(batch * channels * chunks * 2,)],
        output_dtypes=[mx.float32],
    )[0]
    return partials, batch, channels, spatial, chunks


def _affine_on_contiguous(
    x: array, *, eps: float, centered: bool = False, mx: MlxRuntime
) -> array:
    partials, batch, channels, spatial, chunks = _run_partials_ndhwc(x, mx)
    merge_kernel = _kernels(mx)[1]
    merge_tg = min(32, batch * channels)
    merge_grid = -(-(batch * channels) // merge_tg) * merge_tg
    merge_dims = mx.array([batch, channels, spatial, chunks], dtype=mx.uint32)
    return merge_kernel(
        inputs=[partials, _scalar(float(eps), mx), merge_dims],
        template=[("CHUNK", _CHUNK), ("CENTERED", centered)],
        grid=(merge_grid, 1, 1),
        threadgroup=(merge_tg, 1, 1),
        output_shapes=[(batch * channels * 2,)],
        output_dtypes=[mx.float32],
    )[0]


def instance_norm_affine_ndhwc(x: array, *, eps: float = 1e-5, mx: MlxRuntime) -> array:
    """Compute per-channel ``(scale, offset)`` FP32 affine ``(B * C * 2,)`` for NDHWC ``x``."""
    if not instance_norm_ndhwc_eligible(x):
        raise ValueError(f"Expected non-empty 5D FP16/FP32 NDHWC tensor; got {x.shape}, {x.dtype}")
    return _affine_on_contiguous(mx.contiguous(x), eps=eps, centered=False, mx=mx)


def group_norm_affine_ndhwc(
    x: array,
    weight: array,
    bias: array,
    *,
    groups: int,
    eps: float = 1e-5,
    mx: MlxRuntime,
) -> array:
    """Fold NDHWC group statistics and affine into ``(B * C * 2,)`` FP32 pairs."""
    if not instance_norm_ndhwc_eligible(x):
        raise ValueError(f"Expected non-empty 5D FP16/FP32 NDHWC tensor; got {x.shape}, {x.dtype}")
    channels = int(x.shape[-1])
    if groups <= 0 or channels % groups != 0:
        raise ValueError(f"groups {groups} must positively divide channels {channels}")
    spatial = int(x.shape[1]) * int(x.shape[2]) * int(x.shape[3])
    group_size = (channels // groups) * spatial
    if group_size > 2**24 and spatial % _CHUNK != 0:
        raise ValueError(
            f"group_norm_affine_ndhwc group size {group_size} exceeds 2^24 "
            f"without spatial % {_CHUNK} == 0"
        )
    if tuple(int(n) for n in weight.shape) != (channels,) or weight.dtype not in (
        mx.float16,
        mx.float32,
    ):
        raise ValueError(
            f"Expected float16/float32 weight of shape ({channels},); "
            f"got {weight.shape}, {weight.dtype}"
        )
    if tuple(int(n) for n in bias.shape) != (channels,) or bias.dtype not in (
        mx.float16,
        mx.float32,
    ):
        raise ValueError(
            f"Expected float16/float32 bias of shape ({channels},); got {bias.shape}, {bias.dtype}"
        )
    x_c = mx.contiguous(x)
    partials, batch, _, spatial, chunks = _run_partials_ndhwc(x_c, mx)
    group_merge_kernel = _kernels(mx)[4]
    total_groups = batch * groups
    merge_tg = min(32, total_groups)
    merge_dims = mx.array([batch, groups, channels, spatial, chunks], dtype=mx.uint32)
    return group_merge_kernel(
        inputs=[partials, weight, bias, _scalar(float(eps), mx), merge_dims],
        template=[("CHUNK", _CHUNK)],
        grid=(total_groups, 1, 1),
        threadgroup=(merge_tg, 1, 1),
        output_shapes=[(batch * channels * 2,)],
        output_dtypes=[mx.float32],
    )[0]


def instance_norm_ndhwc(
    x: array,
    *,
    eps: float = 1e-5,
    leaky_slope: float | None = None,
    out_dtype: Dtype | None = None,
    mx: MlxRuntime,
) -> array:
    """Normalize NDHWC ``x`` over spatial axes and optionally apply LeakyReLU in FP32."""
    if not instance_norm_ndhwc_eligible(x):
        raise ValueError(f"Expected non-empty 5D FP16/FP32 NDHWC tensor; got {x.shape}, {x.dtype}")
    x_c = mx.contiguous(x)
    affine = _affine_on_contiguous(x_c, eps=eps, centered=True, mx=mx)
    batch, d, h, w, channels = (int(n) for n in x_c.shape)
    spatial = d * h * w
    total = batch * spatial * channels
    target = x_c.dtype if out_dtype is None else out_dtype
    if target not in (mx.float16, mx.float32):
        raise ValueError(f"Expected float16 or float32 out_dtype; got {target}")
    grid_x = -(-total // _APPLY_THREADS) * _APPLY_THREADS
    apply_dims = mx.array([batch, spatial, channels], dtype=mx.uint32)
    return _kernels(mx)[2](
        inputs=[
            x_c,
            affine,
            _scalar(0.0 if leaky_slope is None else float(leaky_slope), mx),
            apply_dims,
        ],
        template=[("ACT", leaky_slope is not None), ("OT", target)],
        grid=(grid_x, 1, 1),
        threadgroup=(_APPLY_THREADS, 1, 1),
        output_shapes=[tuple(int(n) for n in x_c.shape)],
        output_dtypes=[target],
    )[0]


def dual_instance_norm_add_act_ndhwc(
    y: array,
    x: array,
    *,
    normalize_x: bool = True,
    eps: float = 1e-5,
    leaky_slope: float = 0.01,
    out_dtype: Dtype | None = None,
    mx: MlxRuntime,
) -> array:
    """Compute ``leaky_relu(in(y) + (in(x) if normalize_x else x))`` in one fused NDHWC pass."""
    if not instance_norm_ndhwc_eligible(y) or tuple(y.shape) != tuple(x.shape):
        raise ValueError(f"Mismatched or invalid NDHWC shapes: y={y.shape}, x={x.shape}")
    if x.dtype not in (mx.float16, mx.float32):
        raise ValueError(f"Expected FP16 or FP32 residual tensor; got {x.dtype}")
    target = mx.float32 if out_dtype is None else out_dtype
    if target not in (mx.float16, mx.float32):
        raise ValueError(f"Expected float16 or float32 out_dtype; got {target}")
    y_c = mx.contiguous(y)
    x_c = mx.contiguous(x)
    aff_y = _affine_on_contiguous(y_c, eps=eps, centered=True, mx=mx)
    aff_x = _affine_on_contiguous(x_c, eps=eps, centered=True, mx=mx) if normalize_x else aff_y
    batch, d, h, w, channels = (int(n) for n in y_c.shape)
    spatial = d * h * w
    total = batch * spatial * channels
    grid_x = -(-total // _APPLY_THREADS) * _APPLY_THREADS
    dims = mx.array([batch, spatial, channels], dtype=mx.uint32)
    return _kernels(mx)[3](
        inputs=[y_c, aff_y, x_c, aff_x, _scalar(float(leaky_slope), mx), dims],
        template=[("NORM_X", normalize_x), ("OT", target)],
        grid=(grid_x, 1, 1),
        threadgroup=(_APPLY_THREADS, 1, 1),
        output_shapes=[tuple(int(n) for n in y_c.shape)],
        output_dtypes=[target],
    )[0]


__all__ = [
    "dual_instance_norm_add_act_ndhwc",
    "group_norm_affine_ndhwc",
    "instance_norm_affine_ndhwc",
    "instance_norm_ndhwc",
    "instance_norm_ndhwc_eligible",
]
