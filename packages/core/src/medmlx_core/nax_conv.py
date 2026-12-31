"""Implicit-GEMM 3x3x3 convolution on the M5 GPU neural accelerators.

Unified from ``mlx-generate-ctmr`` and ``lesiondiffusion-mlx``. MLX 0.32's
``conv3d`` runs on legacy SIMD-group tiles rather than the M5 neural
accelerators (NAX) and zero-pads non-mod-16 channels. This module computes a
padding-1 3x3x3 convolution as a GEMM over a zero-padded flattened input using
Metal 4 ``mpp::tensor_ops::matmul2d``, supporting both ``ncdhw`` and ``ndhwc``
layouts.

A pack kernel builds the padded copy in one pass and can fuse a per-channel
affine (group/instance norm statistics) and SiLU, ReLU or LeakyReLU on the way,
avoiding an intermediate normalized tensor. Each simdgroup accumulates in FP32;
bias, optional per-batch bias, optional output scaling and an optional residual
are added in FP32 before the single store.

Float16 inputs use native FP16 matrix tiles with FP32 accumulation and round
to FP16 once on pack and once on store. Float32 inputs use exact split-FP16
mode: each value ``v`` splits into ``hi = half(v)`` and ``lo = half((v - hi) * 2^11)``,
accumulating ``hi x hi`` and ``(hi x lo + lo x hi) * 2^-11`` in FP32 (~2^-22
relative error, near FP32 without TF32 drift). Split-FP16 mode requires
``|v| < 65504`` (the FP16 range of ``hi``).
"""

from __future__ import annotations

import math
import os
import weakref
from collections.abc import Iterable
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from medmlx_core.runtime import supports_nax

if TYPE_CHECKING:
    from mlx.core import Dtype
    from mlx.core import array as Array

    from medmlx_core.typing import MetalKernel, MlxRuntime

type ConvLayout = Literal["ncdhw", "ndhwc"]
type PackActivation = Literal["none", "silu", "relu", "leaky_relu"]

DISABLE_ENV: Final = "MEDMLX_NAX_CONV"

NAX_MMA_HEADER: Final[str] = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef vec<float, 8> facc;
typedef vec<half, 8> hfrag;

// One 16x32x16 multiply-accumulate. Fragment element 4 i + j of a 16x16 tile
// is row fm + 8 i, column fn + j for the lane coordinates computed below; this
// is the register layout MLX's NAX GEMM feeds to the same descriptor.
METAL_FUNC void mma_16x32x16(thread facc& c0, thread facc& c1, thread const hfrag& a,
                             thread const hfrag& b0, thread const hfrag& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

// 32x16x16 for 16-column tiles (MPP needs a 32 among M, N, K): the left
// operand and destination stack two 16-row fragments of the layout above.
METAL_FUNC void mma_32x16x16(thread facc& c0, thread facc& c1, thread const hfrag& a0,
                             thread const hfrag& a1, thread const hfrag& b) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 16, 16, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  for (short i = 0; i < 8; i++) {
    ca[i] = a0[i]; ca[8 + i] = a1[i]; cb[i] = b[i]; cc[i] = c0[i]; cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

METAL_FUNC hfrag load_frag(const device half* p, uint ld) {
  hfrag f;
  for (short i = 0; i < 2; i++) {
    half4 v = *reinterpret_cast<const device half4*>(p + i * 8 * ld);
    f[i * 4 + 0] = v.x; f[i * 4 + 1] = v.y; f[i * 4 + 2] = v.z; f[i * 4 + 3] = v.w;
  }
  return f;
}
"""

_PACK_HEADER = r"""
// MLX may bind a one-element input in constant address space. Deduce the full
// pointer type so the pack kernel compiles for both constant and device inputs.
template <typename Pointer>
METAL_FUNC float trilinear_2x(Pointer x, ulong nc, uint oz, uint oy, uint ox,
                               uint ID, uint IH, uint IW) {
#pragma clang fp contract(off)
  const float fx = metal::max(0.f, float(ox) * .5f - .25f),
              fy = metal::max(0.f, float(oy) * .5f - .25f),
              fz = metal::max(0.f, float(oz) * .5f - .25f);
  const uint x0 = uint(fx), y0 = uint(fy), z0 = uint(fz);
  const uint x1 = metal::min(x0 + 1, IW - 1), y1 = metal::min(y0 + 1, IH - 1),
             z1 = metal::min(z0 + 1, ID - 1);
  const float ax = fx - x0, ay = fy - y0, az = fz - z0;
  const float bx = 1 - ax, by = 1 - ay, bz = 1 - az;
  const uint ys[2] = {y0, y1}, zs[2] = {z0, z1};
  float row[4];
  for (uint z = 0; z < 2; ++z) {
    for (uint y = 0; y < 2; ++y) {
      const ulong base = nc * (ID * IH * IW) + (zs[z] * IH + ys[y]) * IW;
      row[z * 2 + y] = metal::fma(bx, float(x[base + x0]), ax * float(x[base + x1]));
    }
  }
  const float plane0 = metal::fma(by, row[0], ay * row[1]);
  const float plane1 = metal::fma(by, row[2], ay * row[3]);
  return metal::fma(bz, plane0, az * plane1);
}

METAL_FUNC float apply_pack_activation(float y, uint act, float slope) {
  if (act == 1) return y / (1.0f + metal::precise::exp(-y));
  if (act == 2) return metal::isnan(y) ? y : metal::max(y, 0.0f);
  if (act == 3) return y >= 0.0f ? y : y * slope;
  return y;
}
"""

_PACK_NCDHW = r"""
const uint D0 = dims[0], DF = dims[1], H = dims[2], ROWS = dims[3];
const uint ID = dims[4], IH = dims[5], IW = dims[6];
const uint Q = W + 2;
const uint line = threadgroup_position_in_grid.x, c0 = threadgroup_position_in_grid.y * CB;
const uint b = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint d = line / (H + 2), h = line % (H + 2);
const int g = int(D0 + d) - 1;
const bool interior = g >= 0 && g < int(DF) && h >= 1 && h <= H;
constexpr uint LD = CB + 2;
constexpr uint XC = EXACT ? 2 * C : C;
threadgroup half tile[W * LD];
threadgroup half tile_lo[EXACT ? W * LD : 1];
if (interior) {
  const ulong base = ulong(b * CIN + c0) * (DF * H * W) + (ulong(g) * H + (h - 1)) * W;
  for (uint e = tid; e < CB * W; e += TG) {
    const uint c = e / W, ww = e % W;
    float y = 0.0f;
    if (c0 + c < CIN) {
      y = TRILINEAR ? trilinear_2x(x, ulong(b * CIN + c0 + c), uint(g), h - 1, ww, ID, IH, IW)
                    : float(x[base + ulong(c) * (DF * H * W) + ww]);
      if (AFFINE) {
        y = y * affine[(b * CIN + c0 + c) * 2] + affine[(b * CIN + c0 + c) * 2 + 1];
      }
      y = apply_pack_activation(y, ACT, slope[0]);
    }
    const half hi = half(y);
    tile[ww * LD + c] = hi;
    if (EXACT) tile_lo[ww * LD + c] = half((y - float(hi)) * 2048.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint e = tid; e < Q * (CB / 8); e += TG) {
  const uint j = e / (CB / 8), cv = (e % (CB / 8)) * 8;
  vec<half, 8> v = vec<half, 8>(0), v_lo = vec<half, 8>(0);
  if (interior && j >= 1 && j <= W) {
    for (short k = 0; k < 8; k++) v[k] = tile[(j - 1) * LD + cv + k];
    if (EXACT) {
      for (short k = 0; k < 8; k++) v_lo[k] = tile_lo[(j - 1) * LD + cv + k];
    }
  }
  device half* row = out + (ulong(b) * ROWS + line * Q + j) * XC + c0 + cv;
  *reinterpret_cast<device vec<half, 8>*>(row) = v;
  if (EXACT) *reinterpret_cast<device vec<half, 8>*>(row + C) = v_lo;
}
"""

_PACK_NDHWC = r"""
const uint D0 = dims[0], DF = dims[1], H = dims[2], W = dims[3], Q = dims[4], ROWS = dims[5];
const uint line = threadgroup_position_in_grid.x, c0 = threadgroup_position_in_grid.y * CB;
const uint b = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint d = line / (H + 2), h = line % (H + 2);
const int g = int(D0 + d) - 1;
const bool interior = g >= 0 && g < int(DF) && h >= 1 && h <= H;
constexpr uint XC = EXACT ? 2 * C : C;
const ulong in_line = (ulong(b * DF + uint(max(g, 0))) * H + (h > 0 ? h - 1 : 0)) * W * CIN;
const ulong out_line = (ulong(b) * ROWS + line * Q) * XC + c0;
for (uint e = tid; e < Q * (CB / 8); e += TG) {
  const uint j = e / (CB / 8), cv = (e % (CB / 8)) * 8;
  vec<half, 8> v = vec<half, 8>(0), v_lo = vec<half, 8>(0);
  if (interior && j >= 1 && j <= W) {
    const ulong in_pos = in_line + ulong(j - 1) * CIN + c0 + cv;
    for (short k = 0; k < 8; k++) {
      const uint ch = c0 + cv + k;
      float y = 0.0f;
      if (ch < CIN) {
        y = float(x[in_pos + k]);
        if (AFFINE) {
          y = y * affine[(b * CIN + ch) * 2] + affine[(b * CIN + ch) * 2 + 1];
        }
        y = apply_pack_activation(y, ACT, slope[0]);
      }
      const half hi = half(y);
      v[k] = hi;
      if (EXACT) v_lo[k] = half((y - float(hi)) * 2048.0f);
    }
  }
  device half* row = out + out_line + ulong(j) * XC + cv;
  *reinterpret_cast<device vec<half, 8>*>(row) = v;
  if (EXACT) *reinterpret_cast<device vec<half, 8>*>(row + C) = v_lo;
}
"""

_SOURCE = r"""
const uint D = dims[0], H = dims[1], W = dims[2], P = dims[3], Q = dims[4], ROWS = dims[5];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint z = threadgroup_position_in_grid.z;
const uint row0 = threadgroup_position_in_grid.y * (WM * 32) + (sg / WN) * 32;
// TN: simdgroup tile width, 32 columns, or 16 when O' is 16 or 48.
const uint col0 = threadgroup_position_in_grid.x * (WN * TN) + (sg % WN) * TN;
const uint S = D * H * W;
const uint split = z % SPLIT, zb = z / SPLIT;
const uint b = UP ? zb / 8 : zb, phase = UP ? zb % 8 : 0;
const uint pd = phase >> 2, ph = (phase >> 1) & 1, pw = phase & 1;

constexpr uint XC = EXACT ? 2 * C : C;
constexpr ulong WLO = ulong(K * K * K * C) * O;
const device half* xb = x + ulong(b) * ROWS * XC;
const device half* a[4];
for (short i = 0; i < 4; i++) {
  const uint v = min(row0 + fm + i * 8, S - 1);
  const uint row = (SD * (v / (H * W)) + pd) * P + (SH * ((v / W) % H) + ph) * Q
                   + SW * (v % W) + pw;
  a[i] = xb + ulong(row) * XC + fn;
}
const device half* a0 = a[0];
const device half* a1 = a[1];
const device half* a2 = a[2];
const device half* a3 = a[3];
const device half* wp = w + ulong(phase) * (EXACT ? 2 : 1) * WLO;
facc c00 = facc(0), c01 = facc(0), c10 = facc(0), c11 = facc(0);
facc l00 = facc(0), l01 = facc(0), l10 = facc(0), l11 = facc(0);
constexpr uint SPLIT_TAPS = K * K * K / SPLIT;
#define MMA(t00, t01, t10, t11, x0, x1, y0, y1) \
  if (TN == 32) {                                \
    mma_16x32x16(t00, t01, x0, y0, y1);          \
    mma_16x32x16(t10, t11, x1, y0, y1);          \
  } else {                                       \
    mma_32x16x16(t00, t10, x0, x1, y0);          \
  }
for (uint tap = split * SPLIT_TAPS; tap < (split + 1) * SPLIT_TAPS; tap++) {
  const uint offset = ((tap / (K * K)) * P + ((tap / K) % K) * Q + (tap % K)) * XC;
  const device half* bw = wp + ulong(tap * C + fm) * O + col0 + fn;
  for (uint k = 0; k < C; k += 16) {
    const hfrag fb0 = load_frag(bw + ulong(k) * O, O);
    const hfrag fb1 = TN == 32 ? load_frag(bw + ulong(k) * O + 16, O) : hfrag(0);
    const half4 v0 = *reinterpret_cast<const device half4*>(a0 + offset + k);
    const half4 v1 = *reinterpret_cast<const device half4*>(a1 + offset + k);
    const half4 v2 = *reinterpret_cast<const device half4*>(a2 + offset + k);
    const half4 v3 = *reinterpret_cast<const device half4*>(a3 + offset + k);
    const hfrag f0 = hfrag(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
    const hfrag f1 = hfrag(v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w);
    MMA(c00, c01, c10, c11, f0, f1, fb0, fb1);
    if (EXACT) {
      const hfrag lb0 = load_frag(bw + WLO + ulong(k) * O, O);
      const hfrag lb1 = TN == 32 ? load_frag(bw + WLO + ulong(k) * O + 16, O) : hfrag(0);
      const half4 u0 = *reinterpret_cast<const device half4*>(a0 + offset + C + k);
      const half4 u1 = *reinterpret_cast<const device half4*>(a1 + offset + C + k);
      const half4 u2 = *reinterpret_cast<const device half4*>(a2 + offset + C + k);
      const half4 u3 = *reinterpret_cast<const device half4*>(a3 + offset + C + k);
      const hfrag g0 = hfrag(u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w);
      const hfrag g1 = hfrag(u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w);
      MMA(l00, l01, l10, l11, f0, f1, lb0, lb1);
      MMA(l00, l01, l10, l11, g0, g1, fb0, fb1);
    }
  }
}

const uint SO = UP ? 8 * S : S;
const auto bias_b = bias + (BATCH_BIAS ? b * OUT : 0);
for (short i = 0; i < 4; i++) {
  const uint v = row0 + fm + i * 8;
  if (v >= S) continue;
  const uint o = UP ? ((2 * (v / (H * W)) + pd) * (2 * H) + 2 * ((v / W) % H) + ph) * (2 * W)
                          + 2 * (v % W) + pw
                    : v;
  const thread facc& lo = i < 2 ? c00 : c10;
  const thread facc& hi = i < 2 ? c01 : c11;
  const thread facc& lo_s = i < 2 ? l00 : l10;
  const thread facc& hi_s = i < 2 ? l01 : l11;
  const ulong index = CHANNELS_LAST
      ? (ulong(b) * SO + o) * OUT + col0 + fn
      : ulong(b * OUT + col0 + fn) * SO + o;
  const ulong plane = ulong(split) * uint(x_shape[0]) * OUT * SO;
  for (short j = 0; j < 4; j++) {
    for (short half_index = 0; half_index < TN / 16; half_index++) {
      const uint col = col0 + half_index * 16 + fn + j;
      if (OUT != O && col >= OUT) continue;
      const ulong stride_step = CHANNELS_LAST ? ulong(half_index * 16 + j)
                                            : ulong(half_index * 16 + j) * SO;
      const ulong at = index + stride_step;
      float sum = (half_index == 0 ? lo : hi)[(i % 2) * 4 + j];
      if (EXACT) sum += (half_index == 0 ? lo_s : hi_s)[(i % 2) * 4 + j] * (1.0f / 2048.0f);
      if (SPLIT > 1) {
        out[plane + at] = sum;
      } else {
        float val = sum + float(bias_b[col]);
        if (SCALED) val *= output_scale[0];
        if (RESIDUAL) val += float(res[at]);
        out[at] = OT(val);
      }
    }
  }
}
"""

_REDUCE = r"""
const uint SPATIAL = dims[0];
const ulong n_elems = ulong(partials_shape[1]) * partials_shape[2] * partials_shape[3]
                    * partials_shape[4] * partials_shape[5];
const ulong i = ulong(thread_position_in_grid.x) * 4;
if (i >= n_elems) return;
float4 sum;
if (CHANNELS_LAST) {
  const uint o = i % OUT, b = i / (SPATIAL * OUT);
  const ulong base = BATCH_BIAS ? ulong(b) * OUT + o : o;
  sum = float4(
      float(bias[base]),
      float(bias[base + 1]),
      float(bias[base + 2]),
      float(bias[base + 3]));
} else {
  const uint o = (i / SPATIAL) % OUT, b = i / (SPATIAL * OUT);
  sum = float4(float(bias[(BATCH_BIAS ? b * OUT : 0) + o]));
}
for (uint k = 0; k < SPLIT; k++) {
  sum += *reinterpret_cast<const device float4*>(partials + ulong(k) * n_elems + i);
}
if (SCALED) sum *= output_scale[0];
if (RESIDUAL) sum += float4(res[i], res[i + 1], res[i + 2], res[i + 3]);
*reinterpret_cast<device vec<OT, 4>*>(out + i) = vec<OT, 4>(sum);
"""

_SIMDGROUP_ROWS = 8
_SMALL_GRID_THREADGROUPS = 96
_SMALL_GRID_SIMDGROUP_ROWS = 4
_SPLIT_TARGET_THREADGROUPS = 192
_SPLIT_MIN_CHANNELS = 256
_PACK_THREADS = 256
# Threadgroup memory limit of every Apple GPU.
_THREADGROUP_BYTES = 32 * 1024
_SLAB_PACK_BYTES = 512 * 1024**2
_ACTIVATIONS: dict[PackActivation, int] = {"none": 0, "silu": 1, "relu": 2, "leaky_relu": 3}


def nax_available(mx: MlxRuntime, *, disable_env: str | None = None) -> bool:
    """Return whether this process should use the NAX 3D convolution.

    Requires an Apple GPU with neural accelerators (M5 family) and macOS 26.2
    or newer for Metal 4 tensor operations. Setting ``MEDMLX_NAX_CONV=0`` (or
    ``disable_env=0`` when given) disables it.
    """
    if os.environ.get(DISABLE_ENV, "1") == "0":
        return False
    if disable_env is not None and os.environ.get(disable_env, "1") == "0":
        return False
    return supports_nax(mx)


@lru_cache(maxsize=4)
def _nax_hardware(mx: MlxRuntime) -> bool:
    return supports_nax(mx)


def require_nax(mx: MlxRuntime, caller: str) -> None:
    """Raise ``RuntimeError`` unless the GPU can run the ``NAX_MMA_HEADER`` kernels.

    The header's fragment layout holds only on NAX hardware. Earlier GPUs still
    compile ``matmul2d`` but scramble the fragments and return wrong values.
    """
    if not _nax_hardware(mx):
        raise RuntimeError(
            f"{caller} requires an Apple GPU with neural accelerators (M5) on macOS 26.2 "
            "or newer; check nax_available() and use mx.conv3d on other GPUs"
        )


def nax_eligible(weight: Array, *, layout: ConvLayout = "ncdhw") -> bool:
    """Whether a rank-5 ``3x3x3`` weight fits the NAX convolution kernels."""
    if weight.ndim != 5:
        return False
    kernel = weight.shape[2:] if layout == "ncdhw" else weight.shape[1:4]
    return tuple(int(n) for n in kernel) == (3, 3, 3)


def nax_conv3d_beneficial(
    spatial: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    *,
    stride: int | tuple[int, int, int] = 1,
    fused: bool = False,
    dtype_bits: int = 32,
) -> bool:
    """Empirical M5 Max dispatch guard for plain runtime 3x3x3 convolutions.

    One-channel FP32 stems belong on ``small_channel_conv3d`` (5--8x faster than
    ``mx.conv3d`` and bit-identical). Multi-channel 2..4 stems and 32..384+
    channel stride-1 layers beat ``mx.conv3d`` on NAX (1.20x--2.22x in FP32,
    up to 5x in FP16). Non-fused strided convolutions stay on ``mx.conv3d``.
    """
    steps = (stride, stride, stride) if isinstance(stride, int) else stride
    if steps != (1, 1, 1):
        return fused
    if dtype_bits == 32 and in_channels == 1:
        return False
    voxels = math.prod(spatial)
    return not (
        not fused
        and dtype_bits == 16
        and voxels <= 4096
        and in_channels >= 320
        and out_channels >= 320
    )


def _to_torch_weight(weight: Array, layout: ConvLayout, mx: MlxRuntime) -> Array:
    if layout == "ncdhw":
        return weight
    if layout == "ndhwc":
        return mx.transpose(weight, (0, 4, 1, 2, 3))
    raise ValueError(f"Unsupported weight layout {layout!r}")


def _output_width(out_channels: int) -> int:
    if out_channels <= 16:
        return 16
    if out_channels == 48:
        return 48
    return out_channels + -out_channels % 32


def _pad_channels(weight: Array, mx: MlxRuntime) -> Array:
    """Pad convolution weights to the accelerator channel alignment."""
    out_channels, in_channels = int(weight.shape[0]), int(weight.shape[1])
    out_padding = _output_width(out_channels) - out_channels
    return mx.pad(
        weight,
        [(0, out_padding), (0, -in_channels % 16), (0, 0), (0, 0), (0, 0)],
    )


def _split_planes(taps: Array, mx: MlxRuntime) -> Array:
    """Stack FP32 ``(..., R, O)`` as FP16 ``(..., 2 R, O)``: hi rows, then 2^11-scaled lo rows."""
    hi = taps.astype(mx.float16)
    lo = ((taps - hi.astype(mx.float32)) * 2048.0).astype(mx.float16)
    return mx.concatenate([hi, lo], axis=-2)


def pack_weight(weight: Array, mx: MlxRuntime, *, layout: ConvLayout = "ncdhw") -> Array:
    """Reorder a ``3x3x3`` weight to contiguous ``(27 * C', O')`` taps.

    Accepts Torch ``(O, C, 3, 3, 3)`` (``layout="ncdhw"``) or MLX
    ``(O, 3, 3, 3, C)`` (``layout="ndhwc"``) weights. An FP16 weight packs to
    FP16; an FP32 weight packs for exact split-FP16 mode to ``(2 * 27 * C', O')``.
    """
    torch_weight = _to_torch_weight(weight, layout, mx)
    exact = torch_weight.dtype == mx.float32
    padded = _pad_channels(torch_weight, mx)
    out_channels, in_channels = int(padded.shape[0]), int(padded.shape[1])
    taps = mx.reshape(mx.transpose(padded, (2, 3, 4, 1, 0)), (27 * in_channels, out_channels))
    return mx.contiguous(_split_planes(taps, mx) if exact else taps.astype(mx.float16))


def pack_upsample_weight(
    weight: Array, mx: MlxRuntime, *, layout: ConvLayout = "ncdhw"
) -> Array:
    """Fold a ``3x3x3`` weight into eight 2x2x2 parity filters for fused upsampling."""
    torch_weight = _to_torch_weight(weight, layout, mx)
    exact = torch_weight.dtype == mx.float32
    padded = _pad_channels(torch_weight, mx)
    out_channels, in_channels = int(padded.shape[0]), int(padded.shape[1])

    def fold(taps: Array) -> Array:
        k0, k1, k2 = taps[0], taps[1], taps[2]
        return mx.stack([mx.stack([k0, k1 + k2]), mx.stack([k0 + k1, k2])])

    folded = mx.transpose(padded.astype(mx.float32), (2, 3, 4, 1, 0))
    folded = fold(folded)
    folded = fold(mx.transpose(folded, (2, 0, 1, 3, 4, 5)))
    folded = fold(mx.transpose(folded, (4, 0, 1, 2, 3, 5, 6)))
    folded = mx.transpose(folded, (4, 2, 0, 5, 3, 1, 6, 7))
    folded = mx.reshape(folded, (8, 8 * in_channels, out_channels))
    return mx.contiguous(_split_planes(folded, mx) if exact else folded.astype(mx.float16))


class PackedWeightCache:
    """Weakref-keyed cache of packed NAX convolution weights."""

    def __init__(self) -> None:
        self._entries: dict[
            tuple[int, ConvLayout, bool, object], tuple[weakref.ref[Array], Array]
        ] = {}

    def get(
        self,
        weight: Array,
        *,
        layout: ConvLayout = "ncdhw",
        upsample: bool = False,
        dtype: Dtype | None = None,
        mx: MlxRuntime,
    ) -> Array:
        """Return the cached packed weight for ``weight``, packing once on miss.

        When ``dtype`` is given, the cache keys and packs the converted weight
        under that dtype while keeping its weakref attached to ``weight``.
        """
        target_dtype = weight.dtype if dtype is None else dtype
        key = (id(weight), layout, upsample, target_dtype)
        hit = self._entries.get(key)
        if hit is not None and hit[0]() is weight:
            return hit[1]
        source = weight if weight.dtype == target_dtype else weight.astype(target_dtype)
        packed = (pack_upsample_weight if upsample else pack_weight)(source, mx, layout=layout)
        # The source can outlive a short-lived packing cache. Its callback must
        # not keep the cache (and every packed tensor) alive until cyclic GC.
        owner = weakref.ref(self)

        def evict(_: weakref.ref[Array]) -> None:
            cache = owner()
            if cache is not None:
                cache._entries.pop(key, None)

        self._entries[key] = (weakref.ref(weight, evict), packed)
        return packed

    def drop(self, weights: Iterable[Array]) -> None:
        """Evict cached packed copies for ``weights``."""
        ids = {id(weight) for weight in weights}
        for key in [k for k in self._entries if k[0] in ids]:
            del self._entries[key]


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> tuple[MetalKernel, MetalKernel, MetalKernel, MetalKernel]:
    """Compile and reuse the pack, NAX conv, and split-reduce Metal kernels."""
    return (
        mx.fast.metal_kernel(
            name="medmlx_nax_conv_pack_ncdhw",
            input_names=["x", "affine", "slope", "dims"],
            output_names=["out"],
            source=_PACK_NCDHW,
            header=_PACK_HEADER,
        ),
        mx.fast.metal_kernel(
            name="medmlx_nax_conv_pack_ndhwc",
            input_names=["x", "affine", "slope", "dims"],
            output_names=["out"],
            source=_PACK_NDHWC,
            header=_PACK_HEADER,
        ),
        mx.fast.metal_kernel(
            name="medmlx_nax_conv3x3x3",
            input_names=["x", "w", "bias", "res", "output_scale", "dims"],
            output_names=["out"],
            source=_SOURCE,
            header=NAX_MMA_HEADER,
        ),
        mx.fast.metal_kernel(
            name="medmlx_nax_conv_reduce",
            input_names=["partials", "bias", "res", "output_scale", "dims"],
            output_names=["out"],
            source=_REDUCE,
        ),
    )


@lru_cache(maxsize=4)
def _scalars(mx: MlxRuntime) -> tuple[Array, Array]:
    """Return cached scalar ``0.0f`` and ``1.0f`` arrays per MLX runtime."""
    return mx.zeros((1,), dtype=mx.float32), mx.ones((1,), dtype=mx.float32)


def _resolve_columns(width: int, tile_width: int, simdgroup_rows: int) -> int:
    n_tiles = width // tile_width
    for cols in (4, 3, 2, 1):
        if n_tiles % cols == 0 and simdgroup_rows * cols <= 32:
            return cols
    return 1


def _steps(stride: int | tuple[int, int, int], upsample: bool) -> tuple[int, int, int]:
    steps = (stride, stride, stride) if isinstance(stride, int) else tuple(int(s) for s in stride)
    if len(steps) != 3 or any(s <= 0 for s in steps):
        raise ValueError(f"Invalid stride {stride!r}")
    if upsample and steps != (1, 1, 1):
        raise ValueError("upsample=True requires stride=1")
    return steps[0], steps[1], steps[2]


class _PackedPlan(NamedTuple):
    grid: tuple[int, ...]
    tile_width: int
    simdgroup_rows: int
    columns: int
    split: int
    slab: int
    single_slab: bool


def _packed_plan(
    batch: int,
    depth: int,
    height: int,
    width: int,
    channels: int,
    *,
    exact: bool,
    steps: tuple[int, int, int],
    upsample: bool,
    channels_last: bool,
    out_channels: int,
    width_out: int,
    match_single: bool = False,
) -> _PackedPlan:
    """Use the same tap split for the packed kernel and the slab-size query."""
    q = width + 2
    grid = tuple((n - 1) // s + 1 for n, s in zip((depth, height, width), steps, strict=True))
    voxels = math.prod(grid)
    tile_width = 16 if width_out in (16, 48) else 32
    scale = 2 if upsample else 1

    # Splitting the taps changes FP32 addition order. For independent views,
    # plan the reduction as one sample but charge every sample to the slab.
    grid_batch = 1 if match_single else batch

    def threadgroup_count(simdgroup_rows: int, columns: int) -> int:
        tiles = -(-voxels // (simdgroup_rows * 32))
        return width_out // (tile_width * columns) * tiles * grid_batch * scale**3

    simdgroup_rows = _SIMDGROUP_ROWS
    columns = _resolve_columns(width_out, tile_width, simdgroup_rows)
    threadgroups = threadgroup_count(simdgroup_rows, columns)
    if threadgroups < _SMALL_GRID_THREADGROUPS:
        simdgroup_rows = _SMALL_GRID_SIMDGROUP_ROWS
        columns = _resolve_columns(width_out, tile_width, simdgroup_rows)
        threadgroups = threadgroup_count(simdgroup_rows, columns)
    can_split = (out_channels if channels_last else voxels) % 4 == 0
    split = 1
    if not upsample and channels >= _SPLIT_MIN_CHANNELS and can_split:
        while split < 9 and threadgroups * split < _SPLIT_TARGET_THREADGROUPS:
            split *= 3

    plane_bytes = max(1, batch) * (height + 2) * q * channels * (2 if exact else 1) * 2
    slab = max(1, _SLAB_PACK_BYTES // plane_bytes - 2)
    if split > 1 and not channels_last:
        step_d = 4 // math.gcd(4, grid[1] * grid[2])
        slab = max(step_d, (slab // step_d) * step_d)
    single = steps != (1, 1, 1) or upsample or depth <= slab
    # Four SIMD-group rows expose more parallel work on the large prediction
    # heads. Keep the tap split fixed and cap the multi-slab packing workspace.
    if (
        channels_last and exact and not upsample and steps == (1, 1, 1)
        and channels == out_channels == 256 and split == 1
    ):
        simdgroup_rows = 4
        if not single:
            slab = min(slab, 16)
    return _PackedPlan(grid, tile_width, simdgroup_rows, columns, split, slab, single)


def nax_single_slab(
    batch: int,
    depth: int,
    height: int,
    width: int,
    in_channels: int,
    *,
    exact: bool = True,
    stride: int | tuple[int, int, int] = 1,
    upsample: bool = False,
    channels_last: bool = False,
    out_channels: int | None = None,
) -> bool:
    """Whether the packed convolution fits in one slab without an internal evaluation."""
    channels = in_channels + -in_channels % 16
    return _packed_plan(
        batch, depth, height, width, channels,
        exact=exact, steps=_steps(stride, upsample), upsample=upsample, channels_last=channels_last,
        out_channels=channels if out_channels is None else out_channels,
        width_out=channels if out_channels is None else _output_width(out_channels),
    ).single_slab


def _max_ncdhw_width(exact: bool) -> int:
    """Widest ncdhw row whose staging copy fits in threadgroup memory.

    The pack kernel stages at least 8 channels plus a 2-channel bank pad, with
    separate hi and lo halves in FP32.
    """
    return _THREADGROUP_BYTES // ((8 + 2) * (4 if exact else 2))


def nax_conv3d_suitable(
    x: Array,
    weight: Array,
    *,
    layout: ConvLayout = "ncdhw",
    weight_layout: ConvLayout | None = None,
    stride: int | tuple[int, int, int] = 1,
    fused: bool = False,
    single_slab: bool = False,
    mx: MlxRuntime,
) -> bool:
    """Whether :func:`nax_conv3d` should replace ``mx.conv3d`` for this padding-1 layer.

    True when the GPU has NAX, ``weight`` is ``3x3x3``, ``x`` is FP16 or FP32 and
    :func:`nax_conv3d_beneficial` favors the grid. ``weight_layout`` defaults to
    ``layout``. ``fused`` means the kernel also applies an affine, activation or
    residual. Set ``single_slab`` inside ``mx.compile``, where the evaluations
    between slabs of a larger input are not allowed.
    """
    if (
        x.ndim != 5
        or x.dtype not in (mx.float16, mx.float32)
        or not nax_eligible(weight, layout=weight_layout or layout)
        or not nax_available(mx)
    ):
        return False
    channels_last = layout == "ndhwc"
    batch = int(x.shape[0])
    in_channels = int(x.shape[4 if channels_last else 1])
    first = 1 if channels_last else 2
    depth, height, width = (int(size) for size in x.shape[first : first + 3])
    out_channels = int(weight.shape[0])
    exact = x.dtype == mx.float32
    if not channels_last and width > _max_ncdhw_width(exact):
        return False
    return nax_conv3d_beneficial(
        (depth, height, width), in_channels, out_channels,
        stride=stride, fused=fused, dtype_bits=32 if exact else 16,
    ) and (
        not single_slab
        or nax_single_slab(
            batch, depth, height, width, in_channels,
            exact=exact, stride=stride, channels_last=channels_last, out_channels=out_channels,
        )
    )


def try_nax_conv3d(
    x: Array,
    weight: Array,
    bias: Array | None = None,
    *,
    cache: PackedWeightCache,
    layout: ConvLayout = "ncdhw",
    weight_layout: ConvLayout | None = None,
    affine: Array | None = None,
    activation: PackActivation = "none",
    leaky_slope: float = 0.01,
    stride: int | tuple[int, int, int] = 1,
    output_scale: float = 1.0,
    residual: Array | None = None,
    fused: bool = False,
    single_slab: bool = False,
    mx: MlxRuntime,
) -> Array | None:
    """Run :func:`nax_conv3d` if :func:`nax_conv3d_suitable` allows it, else return ``None``.

    On ``None`` the caller runs ``mx.conv3d`` and applies the affine, activation,
    scale and residual itself. ``weight`` is packed in ``x``'s dtype and kept in
    ``cache`` for as long as the caller keeps ``weight``.
    """
    if not nax_conv3d_suitable(
        x, weight, layout=layout, weight_layout=weight_layout,
        stride=stride, fused=fused, single_slab=single_slab, mx=mx,
    ):
        return None
    return nax_conv3d(
        x,
        cache.get(weight, layout=weight_layout or layout, dtype=x.dtype, mx=mx),
        mx.zeros((int(weight.shape[0]),), dtype=mx.float32) if bias is None else bias,
        layout=layout,
        affine=affine,
        activation=activation,
        leaky_slope=leaky_slope,
        stride=stride,
        output_scale=output_scale,
        residual=residual,
        mx=mx,
    )


def nax_conv3d(
    x: Array,
    packed: Array,
    bias: Array,
    *,
    layout: ConvLayout = "ncdhw",
    affine: Array | None = None,
    activation: PackActivation = "none",
    silu: bool = False,
    leaky_slope: float = 0.01,
    stride: int | tuple[int, int, int] = 1,
    upsample: bool = False,
    trilinear: bool = False,
    output_scale: float = 1.0,
    residual: Array | None = None,
    match_single: bool = False,
    mx: MlxRuntime,
) -> Array:
    """Padding-1 3x3x3 convolution on M5 NAX in ``ncdhw`` or ``ndhwc`` layout.

    Float16 ``x`` runs native FP16 matrix tiles with FP32 accumulation and
    returns float16. Float32 ``x`` runs split-FP16 exact mode (~2^-22 relative
    error) and returns float32; it needs packed values, after any fused affine
    and activation, below 65504 in magnitude, and a larger value turns every
    output it reaches into NaN. Set ``match_single`` to keep the single-sample
    tap partition when batching independent inputs. GPUs before M5 raise
    ``RuntimeError``; route them with :func:`nax_available`.
    """
    if silu:
        if activation != "none":
            raise ValueError("Pass either silu=True or activation=..., not both")
        activation = "silu"
    if activation not in _ACTIVATIONS:
        raise ValueError(f"Unsupported pack activation {activation!r}")
    if layout not in ("ncdhw", "ndhwc"):
        raise ValueError(f"Unsupported conv layout {layout!r}")
    channels_last = layout == "ndhwc"

    steps = _steps(stride, upsample)
    if x.ndim != 5:
        raise ValueError(f"nax_conv3d requires 5D input, got {x.shape}")
    if channels_last:
        batch, d, h, w, in_channels = (int(size) for size in x.shape)
    else:
        batch, in_channels, d, h, w = (int(size) for size in x.shape)
    if min(batch, in_channels, d, h, w) <= 0:
        raise ValueError(f"nax_conv3d requires positive input extents, got {x.shape}")

    source_dims = (d, h, w)
    if trilinear:
        if (
            channels_last
            or upsample
            or steps != (1, 1, 1)
            or affine is not None
            or activation != "none"
        ):
            raise ValueError("trilinear packing supports only plain stride-1 ncdhw convolutions")
        d, h, w = 2 * d, 2 * h, 2 * w

    exact = x.dtype == mx.float32
    if not exact and x.dtype != mx.float16:
        raise ValueError(f"nax_conv3d requires float16 or float32 input; got {x.dtype}")
    dtype = mx.float32 if exact else mx.float16
    if packed.dtype != mx.float16 or (
        (packed.ndim != 3 or int(packed.shape[0]) != 8) if upsample else packed.ndim != 2
    ):
        raise ValueError(
            f"nax_conv3d requires {'3D (8, ...)' if upsample else '2D'} float16 packed weights, "
            f"got shape {packed.shape} dtype {packed.dtype}"
        )
    taps = 8 if upsample else 27
    channels = in_channels + -in_channels % 16
    if int(packed.shape[-2]) != taps * channels * (2 if exact else 1):
        raise ValueError(
            f"packed weight rows {int(packed.shape[-2])} do not fit {in_channels} "
            f"{'float32' if exact else 'float16'} input channels"
        )
    if bias.ndim not in (1, 2) or bias.dtype not in (mx.float16, mx.float32):
        raise ValueError(
            f"nax_conv3d requires 1D/2D float16 or float32 bias, "
            f"got shape {bias.shape} dtype {bias.dtype}"
        )
    if bias.ndim == 2 and int(bias.shape[0]) != batch:
        raise ValueError(f"nax_conv3d batch bias rows {int(bias.shape[0])} != batch {batch}")
    width = int(packed.shape[-1])
    out_channels = int(bias.shape[-1])
    if out_channels <= 0 or out_channels > width:
        raise ValueError(f"Invalid bias channels {out_channels} for packed width {width}")
    if affine is not None and (
        affine.dtype not in (mx.float16, mx.float32)
        or int(affine.size) != 2 * batch * in_channels
    ):
        raise ValueError(
            f"nax_conv3d affine must have float16/float32 size {2 * batch * in_channels}, "
            f"got shape {affine.shape} dtype {affine.dtype}"
        )
    if not channels_last and w > _max_ncdhw_width(exact):
        raise ValueError(
            f"nax_conv3d ncdhw input width {w} exceeds {_max_ncdhw_width(exact)} "
            f"for {x.dtype}; use layout='ndhwc' or mx.conv3d"
        )
    require_nax(mx, "nax_conv3d")
    # Split fragments in registers, preserving the packed kernel's tap order.
    # The decoder can concatenate two branches. Four- and 24-channel inputs
    # use padded filters but keep their original input and output strides.
    if (
        channels_last and exact and steps == (1, 1, 1) and not upsample
        and output_scale == 1.0 and packed.ndim == 2 and packed.dtype == mx.float16
        and residual is None and bias.ndim == 1 and bias.dtype == mx.float32
        and 32768 <= d * h * w < 2**32
        # A 32-voxel tile can straddle two rows of a 16-aligned MRI grid.
        and (w % 32 == 0 or (
            w % 16 == 0 and affine is None and width == out_channels
            and (in_channels, width) in ((4, 32), (32, 32), (24, 48), (48, 48))
        ))
    ):
        from medmlx_core.nax_dual_conv import direct_conv3d

        if affine is None and activation == "none" and (
            (width == out_channels and width in (32, 48, 64) and in_channels in (width, 2 * width))
            or (in_channels == 4 and out_channels == width == 32)
            or (in_channels == 24 and (out_channels, width) in ((24, 32), (48, 48)))
        ):
            return direct_conv3d(x, packed, bias, mx)
        if (
            in_channels == width == out_channels and width in (32, 48)
            and affine is not None and activation == "leaky_relu"
            and affine.dtype == mx.float32 and affine.size == 2 * batch * in_channels
        ):
            slope = mx.array([leaky_slope], dtype=mx.float32)
            return direct_conv3d(x, packed, bias, mx, affine=(affine, slope))

    q, p = w + 2, (h + 2) * (w + 2)
    plan = _packed_plan(
        batch, d, h, w, channels,
        exact=exact, steps=steps, upsample=upsample, channels_last=channels_last,
        out_channels=out_channels, width_out=width, match_single=match_single,
    )
    grid = plan.grid
    pack_ncdhw, pack_ndhwc, conv_kernel, reduce_kernel = _kernels(mx)

    if channels_last:
        chunk = 32 if channels % 32 == 0 else 16
    else:
        chunk = 8
        while channels % (2 * chunk) == 0 and w * (2 * chunk + 2) * (4 if exact else 2) <= 16384:
            chunk *= 2

    scale = 2 if upsample else 1
    out_spatial = tuple(scale * n for n in grid)
    output_shape = (
        (batch, *out_spatial, out_channels)
        if channels_last
        else (batch, out_channels, *out_spatial)
    )
    if residual is not None and tuple(residual.shape) != output_shape:
        raise ValueError(f"residual shape {tuple(residual.shape)} != output {output_shape}")

    simdgroup_rows = plan.simdgroup_rows
    columns = plan.columns
    # Keep the tap split fixed. Changing it would change FP32 reduction
    # order. Smaller threadgroups expose more independent work on these grids.
    if (
        exact and channels_last and (batch == 1 or match_single) and not upsample
        and steps == (1, 1, 1) and in_channels == out_channels and d == h == w
    ):
        if d == 32 and in_channels == 128:
            simdgroup_rows = 2
        elif d == 4 and in_channels == 320:
            simdgroup_rows = 1
        elif (
            width == out_channels
            and (d, in_channels) in ((48, 128), (24, 256), (12, 320), (6, 320))
            and mx.device_info().get("architecture") == "applegpu_g17s"
        ):
            # Four SIMD groups per threadgroup on the 192-cube pyramid.
            # Leave the tap partition and the packing budget alone.
            simdgroup_rows = columns = 2

    zero_arr, one_arr = _scalars(mx)
    scaled = output_scale != 1.0
    slope_arr = (
        mx.array([leaky_slope], dtype=mx.float32) if activation == "leaky_relu" else zero_arr
    )
    scale_arr = mx.array([output_scale], dtype=mx.float32) if scaled else one_arr
    affine_in = affine if affine is not None else zero_arr
    act_code = _ACTIVATIONS[activation]
    pack_kernel = pack_ndhwc if channels_last else pack_ncdhw

    def convolve(start: int, depth: int, out_depth: int, part_residual: Array | None) -> Array:
        rows = (depth + 2) * p
        pack_template: list[tuple[str, Dtype | int | bool]] = [
            ("T", x.dtype),
            ("C", channels),
            ("CIN", in_channels),
            ("CB", chunk),
            ("TG", _PACK_THREADS),
            ("AFFINE", affine is not None),
            ("ACT", act_code),
            ("EXACT", exact),
        ]
        if channels_last:
            pack_dims = mx.array([start, d, h, w, q, rows], dtype=mx.uint32)
        else:
            pack_template.extend([("W", w), ("TRILINEAR", trilinear)])
            pack_dims = mx.array(
                [start, d, h, rows, source_dims[0], source_dims[1], source_dims[2]],
                dtype=mx.uint32,
            )
        flat = pack_kernel(
            inputs=[x, affine_in, slope_arr, pack_dims],
            template=pack_template,
            grid=(_PACK_THREADS * (depth + 2) * (h + 2), channels // chunk, batch),
            threadgroup=(_PACK_THREADS, 1, 1),
            output_shapes=[(batch, rows, channels * (2 if exact else 1))],
            output_dtypes=[mx.float16],
        )[0]
        part_grid = (out_depth, grid[1], grid[2])
        part_split = (
            plan.split if (channels_last or math.prod(part_grid) % 4 == 0) else 1
        )
        part_spatial = tuple(scale * n for n in part_grid)
        part_shape = (
            (batch, *part_spatial, out_channels)
            if channels_last
            else (batch, out_channels, *part_spatial)
        )
        tiles = -(-math.prod(part_grid) // (simdgroup_rows * 32))
        conv_dims = mx.array(
            [part_grid[0], part_grid[1], part_grid[2], p, q, rows],
            dtype=mx.uint32,
        )
        output = conv_kernel(
            inputs=[
                flat,
                packed,
                bias,
                part_residual if part_residual is not None else flat,
                scale_arr,
                conv_dims,
            ],
            template=[
                ("C", channels),
                ("O", width),
                ("OUT", out_channels),
                ("SD", steps[0]),
                ("SH", steps[1]),
                ("SW", steps[2]),
                ("K", 2 if upsample else 3),
                ("UP", upsample),
                ("CHANNELS_LAST", channels_last),
                ("SPLIT", part_split),
                ("BATCH_BIAS", bias.ndim == 2),
                ("RESIDUAL", part_residual is not None),
                ("SCALED", scaled),
                ("WM", simdgroup_rows),
                ("WN", columns),
                ("TN", plan.tile_width),
                ("EXACT", exact),
                ("OT", dtype),
            ],
            grid=(
                32 * simdgroup_rows * width // plan.tile_width,
                tiles,
                batch * scale**3 * part_split,
            ),
            threadgroup=(32 * simdgroup_rows * columns, 1, 1),
            output_shapes=[(part_split, *part_shape) if part_split > 1 else part_shape],
            output_dtypes=[mx.float32 if part_split > 1 else dtype],
        )[0]
        if part_split == 1:
            return output
        size = math.prod(part_shape)
        reduce_dims = mx.array([math.prod(part_grid)], dtype=mx.uint32)
        return reduce_kernel(
            inputs=[
                output,
                bias,
                part_residual if part_residual is not None else output,
                scale_arr,
                reduce_dims,
            ],
            template=[
                ("OUT", out_channels),
                ("CHANNELS_LAST", channels_last),
                ("SPLIT", part_split),
                ("BATCH_BIAS", bias.ndim == 2),
                ("RESIDUAL", part_residual is not None),
                ("SCALED", scaled),
                ("OT", dtype),
            ],
            grid=(size // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[part_shape],
            output_dtypes=[dtype],
        )[0]

    if plan.single_slab:
        return convolve(0, d, grid[0], residual)
    slab = plan.slab
    depth_axis = 1 if channels_last else 2
    output = mx.zeros(output_shape, dtype=dtype)
    for start in range(0, d, slab):
        depth = min(slab, d - start)
        if residual is None:
            part_residual = None
        elif channels_last:
            part_residual = residual[:, start : start + depth]
        else:
            part_residual = residual[:, :, start : start + depth]
        part = convolve(start, depth, depth, part_residual)
        output = mx.slice_update(output, part, mx.array([start]), axes=(depth_axis,))
        mx.eval(output)
        # ``mx.eval`` can return while the command buffer's completion handler still
        # refers to ``output``; an update encoded in that window copies the whole array.
        mx.synchronize()
    return output


def nax_group_norm_conv3d(
    x: Array,
    gn_weight: Array,
    gn_bias: Array,
    packed: Array,
    conv_bias: Array,
    *,
    groups: int,
    eps: float = 1e-5,
    layout: ConvLayout = "ncdhw",
    activation: PackActivation = "silu",
    leaky_slope: float = 0.01,
    stride: int | tuple[int, int, int] = 1,
    upsample: bool = False,
    output_scale: float = 1.0,
    residual: Array | None = None,
    match_single: bool = False,
    mx: MlxRuntime,
) -> Array:
    """Compute GroupNorm affine pairs and run fused ``nax_conv3d`` in one path."""
    from medmlx_core.group_norm import group_norm_affine, native_group_norm_eligible
    from medmlx_core.instance_norm import group_norm_affine_ndhwc, instance_norm_ndhwc_eligible

    if layout == "ncdhw":
        if not native_group_norm_eligible(x, groups):
            raise ValueError(
                f"nax_group_norm_conv3d ncdhw input {x.shape}/{x.dtype} not eligible "
                f"for groups={groups}"
            )
        x_c = mx.contiguous(x)
        affine = group_norm_affine(x_c, gn_weight, gn_bias, groups=groups, eps=eps, mx=mx)
    elif layout == "ndhwc":
        if not instance_norm_ndhwc_eligible(x):
            raise ValueError(
                f"nax_group_norm_conv3d ndhwc input {x.shape}/{x.dtype} not eligible"
            )
        x_c = mx.contiguous(x)
        affine = group_norm_affine_ndhwc(
            x_c, gn_weight, gn_bias, groups=groups, eps=eps, mx=mx
        )
    else:
        raise ValueError(f"Unsupported conv layout {layout!r}")
    return nax_conv3d(
        x_c,
        packed,
        conv_bias,
        layout=layout,
        affine=affine,
        activation=activation,
        leaky_slope=leaky_slope,
        stride=stride,
        upsample=upsample,
        output_scale=output_scale,
        residual=residual,
        match_single=match_single,
        mx=mx,
    )
