"""Flash attention for 32-wide heads, kept in the projection layout.

Hoisted from ``lesiondiffusion-mlx`` and ``mlx-generate-ctmr`` and parameterized
over sequence lengths via uniform ``dims`` buffers so varying ``(L, LK)`` never
recompiles Metal shaders.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.nax_conv import NAX_MMA_HEADER, nax_available

if TYPE_CHECKING:
    from mlx.core import array as Array

    from medmlx_core.typing import MetalKernel, MlxRuntime

_SIMDGROUPS = 4
_BLOCK = 32  # query rows per threadgroup and keys per staged block
_NAX_ROWS = 16  # query rows per simdgroup in the NAX kernel

_SOURCE = r"""
const uint L = dims[0], LK = dims[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const uint b = threadgroup_position_in_grid.y / H, h = threadgroup_position_in_grid.y % H;
const uint ld = H * 32;
const uint row0 = threadgroup_position_in_grid.x * (NSG * 8) + sg * 8;
const device float* Q = q + ulong(b) * L * ld + h * 32;
const device float* K = k + ulong(b) * LK * ld + h * 32;
const device float* V = v + ulong(b) * LK * ld + h * 32;

threadgroup float Ks[32 * 32];
threadgroup float Vs[32 * 32];
threadgroup float Ss[NSG][8 * 32];
threadgroup float Dg[NSG][64];

for (uint i = lane; i < 64; i += 32) Dg[sg][i] = 0.0f;
const float sc = scale[0] * M_LOG2E_F;
simdgroup_float8x8 qf[4];
simdgroup_float8x8 o[4];
for (short j = 0; j < 4; j++) {
  simdgroup_load(qf[j], Q + ulong(row0) * ld + j * 8, ld);
  qf[j].thread_elements()[0] *= sc;
  qf[j].thread_elements()[1] *= sc;
  o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}
const uint r = lane / 4, c0 = (lane % 4) * 8;
float m = -INFINITY, l = 0.0f;

for (uint kb = 0; kb < LK; kb += 32) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 32 * 8; i += NSG * 32) {
    const uint kr = i / 8, kc = (i % 8) * 4;
    *reinterpret_cast<threadgroup float4*>(Ks + kr * 32 + kc) =
        *reinterpret_cast<const device float4*>(K + ulong(kb + kr) * ld + kc);
    *reinterpret_cast<threadgroup float4*>(Vs + kr * 32 + kc) =
        *reinterpret_cast<const device float4*>(V + ulong(kb + kr) * ld + kc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short n = 0; n < 4; n++) {
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (short j = 0; j < 4; j++) {
      simdgroup_float8x8 kt;
      simdgroup_load(kt, Ks + n * 8 * 32 + j * 8, 32, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, qf[j], kt, s);
    }
    simdgroup_store(s, Ss[sg] + n * 8, 32);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* row = Ss[sg] + r * 32 + c0;
  float values[8];
  float local = -INFINITY;
  for (short j = 0; j < 8; j++) { values[j] = row[j]; local = max(local, values[j]); }
  local = max(local, simd_shuffle_xor(local, 1));
  local = max(local, simd_shuffle_xor(local, 2));
  const float m_new = max(m, local);
  const float alpha = metal::precise::exp2(m - m_new);
  float total = 0.0f;
  for (short j = 0; j < 8; j++) {
    const float p = metal::precise::exp2(values[j] - m_new);
    total += p;
    row[j] = p;
  }
  total += simd_shuffle_xor(total, 1);
  total += simd_shuffle_xor(total, 2);
  l = l * alpha + total;
  m = m_new;
  if ((lane % 4) == 0) Dg[sg][r * 9] = alpha;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 dg;
  simdgroup_load(dg, Dg[sg], 8);
  for (short d = 0; d < 4; d++) { simdgroup_float8x8 t; simdgroup_multiply(t, dg, o[d]); o[d] = t; }
  for (short kk = 0; kk < 4; kk++) {
    simdgroup_float8x8 pf;
    simdgroup_load(pf, Ss[sg] + kk * 8, 32);
    for (short d = 0; d < 4; d++) {
      simdgroup_float8x8 vf;
      simdgroup_load(vf, Vs + kk * 8 * 32 + d * 8, 32);
      simdgroup_multiply_accumulate(o[d], pf, vf, o[d]);
    }
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
if ((lane % 4) == 0) Dg[sg][r * 9] = 1.0f / l;
simdgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_float8x8 dg;
simdgroup_load(dg, Dg[sg], 8);
for (short d = 0; d < 4; d++) {
  simdgroup_float8x8 t;
  simdgroup_multiply(t, dg, o[d]);
  simdgroup_store(t, out + ulong(b) * L * ld + ulong(row0) * ld + h * 32 + d * 8, ld);
}
"""


_NAX_SOURCE = r"""
const uint L = dims[0], LK = dims[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint b = threadgroup_position_in_grid.y / H, h = threadgroup_position_in_grid.y % H;
constexpr uint LD = H * 32;
const uint row0 = threadgroup_position_in_grid.x * (NSG * 16) + sg * 16;
const ulong qbase = ulong(b) * L * LD + h * 32;
const ulong kbase = ulong(b) * LK * LD + h * 32;

hfrag qh0, qh1, ql0, ql1;
for (short i = 0; i < 2; i++) {
  const uint r = min(uint(row0 + fm + 8 * i), uint(L - 1));
  for (short j = 0; j < 4; j++) {
    const ulong at = qbase + ulong(r) * LD + fn + j;
    qh0[4 * i + j] = qh[at]; qh1[4 * i + j] = qh[at + 16];
    ql0[4 * i + j] = ql[at]; ql1[4 * i + j] = ql[at + 16];
  }
}
constexpr uint KP = 40;
threadgroup half Kh[32 * KP], Kl[32 * KP], Vh[32 * KP], Vl[32 * KP];
facc o0 = facc(0), o1 = facc(0), p0 = facc(0), p1 = facc(0);
float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

for (uint kb = 0; kb < LK; kb += 32) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 32 * 8; e += NSG * 32) {
    const uint kr = e / 8, kc = (e % 8) * 4;
    const ulong at = kbase + ulong(kb + kr) * LD + kc;
    const half4 k_h = *reinterpret_cast<const device half4*>(kh + at);
    const half4 k_l = *reinterpret_cast<const device half4*>(kl + at);
    for (short t = 0; t < 4; t++) {
      Kh[(kc + t) * KP + kr] = k_h[t];
      Kl[(kc + t) * KP + kr] = k_l[t];
    }
    *reinterpret_cast<threadgroup half4*>(Vh + kr * KP + kc) =
        *reinterpret_cast<const device half4*>(vh + at);
    *reinterpret_cast<threadgroup half4*>(Vl + kr * KP + kc) =
        *reinterpret_cast<const device half4*>(vl + at);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  facc s0 = facc(0), s1 = facc(0), t0 = facc(0), t1 = facc(0);
  for (short dc = 0; dc < 2; dc++) {
    hfrag bh0, bh1, bl0, bl1;
    for (short i = 0; i < 2; i++) {
      const uint d = dc * 16 + fm + 8 * i;
      const half4 x0 = *reinterpret_cast<threadgroup half4*>(Kh + d * KP + fn);
      const half4 x1 = *reinterpret_cast<threadgroup half4*>(Kh + d * KP + 16 + fn);
      const half4 y0 = *reinterpret_cast<threadgroup half4*>(Kl + d * KP + fn);
      const half4 y1 = *reinterpret_cast<threadgroup half4*>(Kl + d * KP + 16 + fn);
      for (short j = 0; j < 4; j++) {
        bh0[4 * i + j] = x0[j]; bh1[4 * i + j] = x1[j];
        bl0[4 * i + j] = y0[j]; bl1[4 * i + j] = y1[j];
      }
    }
    const thread hfrag& a_h = dc == 0 ? qh0 : qh1;
    const thread hfrag& a_l = dc == 0 ? ql0 : ql1;
    mma_16x32x16(s0, s1, a_h, bh0, bh1);
    mma_16x32x16(t0, t1, a_h, bl0, bl1);
    mma_16x32x16(t0, t1, a_l, bh0, bh1);
  }
  s0 += t0 * (1.0f / 2048.0f);
  s1 += t1 * (1.0f / 2048.0f);
  hfrag ph0, ph1, pl0, pl1;
  for (short i = 0; i < 2; i++) {
    float top = -INFINITY;
    for (short j = 0; j < 4; j++) top = max(top, max(s0[4 * i + j], s1[4 * i + j]));
    top = max(top, simd_shuffle_xor(top, 1));
    top = max(top, simd_shuffle_xor(top, 8));
    const float m_new = max(m[i], top);
    const float alpha = metal::precise::exp2(m[i] - m_new);
    float total = 0.0f;
    for (short j = 0; j < 4; j++) {
      const float e0 = metal::precise::exp2(s0[4 * i + j] - m_new);
      const float e1 = metal::precise::exp2(s1[4 * i + j] - m_new);
      total += e0 + e1;
      const half h0 = half(e0), h1 = half(e1);
      ph0[4 * i + j] = h0; ph1[4 * i + j] = h1;
      pl0[4 * i + j] = half((e0 - float(h0)) * 2048.0f);
      pl1[4 * i + j] = half((e1 - float(h1)) * 2048.0f);
    }
    total += simd_shuffle_xor(total, 1);
    total += simd_shuffle_xor(total, 8);
    l[i] = l[i] * alpha + total;
    m[i] = m_new;
    for (short j = 0; j < 4; j++) {
      o0[4 * i + j] *= alpha; o1[4 * i + j] *= alpha;
      p0[4 * i + j] *= alpha; p1[4 * i + j] *= alpha;
    }
  }
  for (short kc = 0; kc < 2; kc++) {
    hfrag vh0, vh1, vl0, vl1;
    for (short i = 0; i < 2; i++) {
      const uint kr = kc * 16 + fm + 8 * i;
      const half4 x0 = *reinterpret_cast<threadgroup half4*>(Vh + kr * KP + fn);
      const half4 x1 = *reinterpret_cast<threadgroup half4*>(Vh + kr * KP + 16 + fn);
      const half4 y0 = *reinterpret_cast<threadgroup half4*>(Vl + kr * KP + fn);
      const half4 y1 = *reinterpret_cast<threadgroup half4*>(Vl + kr * KP + 16 + fn);
      for (short j = 0; j < 4; j++) {
        vh0[4 * i + j] = x0[j]; vh1[4 * i + j] = x1[j];
        vl0[4 * i + j] = y0[j]; vl1[4 * i + j] = y1[j];
      }
    }
    const thread hfrag& a_h = kc == 0 ? ph0 : ph1;
    const thread hfrag& a_l = kc == 0 ? pl0 : pl1;
    mma_16x32x16(o0, o1, a_h, vh0, vh1);
    mma_16x32x16(p0, p1, a_h, vl0, vl1);
    mma_16x32x16(p0, p1, a_l, vh0, vh1);
  }
}
for (short i = 0; i < 2; i++) {
  const uint r = row0 + fm + 8 * i;
  if (r >= L) continue;
  const float inv = 1.0f / l[i];
  for (short j = 0; j < 4; j++) {
    const ulong at = qbase + ulong(r) * LD + fn + j;
    out[at] = (o0[4 * i + j] + p0[4 * i + j] * (1.0f / 2048.0f)) * inv;
    out[at + 16] = (o1[4 * i + j] + p1[4 * i + j] * (1.0f / 2048.0f)) * inv;
  }
}
"""


_HALF_SOURCE = r"""
const uint L = dims[0], LK = dims[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint b = threadgroup_position_in_grid.y / H, h = threadgroup_position_in_grid.y % H;
constexpr uint LD = H * 32;
const uint row0 = threadgroup_position_in_grid.x * (NSG * 16) + sg * 16;
const ulong qbase = ulong(b) * L * LD + h * 32;
const ulong kbase = ulong(b) * LK * LD + h * 32;
hfrag q0, q1;
for (short i = 0; i < 2; i++) {
  const uint r = min(uint(row0 + fm + 8 * i), uint(L - 1));
  for (short j = 0; j < 4; j++) {
    const ulong at = qbase + ulong(r) * LD + fn + j;
    q0[4 * i + j] = q[at]; q1[4 * i + j] = q[at + 16];
  }
}
constexpr uint KP = 40;
threadgroup half K[32 * KP], V[32 * KP];
facc o0 = facc(0), o1 = facc(0);
float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
for (uint kb = 0; kb < LK; kb += 32) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 32 * 8; e += NSG * 32) {
    const uint kr = e / 8, kc = (e % 8) * 4;
    const ulong at = kbase + ulong(kb + kr) * LD + kc;
    const half4 kv = *reinterpret_cast<const device half4*>(k + at);
    for (short t = 0; t < 4; t++) K[(kc + t) * KP + kr] = kv[t];
    *reinterpret_cast<threadgroup half4*>(V + kr * KP + kc) =
        *reinterpret_cast<const device half4*>(v + at);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  facc s0 = facc(0), s1 = facc(0);
  for (short dc = 0; dc < 2; dc++) {
    hfrag k0, k1;
    for (short i = 0; i < 2; i++) {
      const uint d = dc * 16 + fm + 8 * i;
      const half4 x0 = *reinterpret_cast<threadgroup half4*>(K + d * KP + fn);
      const half4 x1 = *reinterpret_cast<threadgroup half4*>(K + d * KP + 16 + fn);
      for (short j = 0; j < 4; j++) { k0[4*i+j] = x0[j]; k1[4*i+j] = x1[j]; }
    }
    const thread hfrag& a = dc == 0 ? q0 : q1;
    mma_16x32x16(s0, s1, a, k0, k1);
  }
  s0 *= scale[0] * M_LOG2E_F;
  s1 *= scale[0] * M_LOG2E_F;
  hfrag p0, p1;
  for (short i = 0; i < 2; i++) {
    float top = -INFINITY;
    for (short j = 0; j < 4; j++) top = max(top, max(s0[4*i+j], s1[4*i+j]));
    top = max(top, simd_shuffle_xor(top, 1));
    top = max(top, simd_shuffle_xor(top, 8));
    const float next = max(m[i], top);
    const float alpha = metal::precise::exp2(m[i] - next);
    float total = 0;
    for (short j = 0; j < 4; j++) {
      const float e0 = metal::precise::exp2(s0[4*i+j] - next);
      const float e1 = metal::precise::exp2(s1[4*i+j] - next);
      total += e0 + e1;
      p0[4*i+j] = half(e0); p1[4*i+j] = half(e1);
      o0[4*i+j] *= alpha; o1[4*i+j] *= alpha;
    }
    total += simd_shuffle_xor(total, 1);
    total += simd_shuffle_xor(total, 8);
    l[i] = l[i] * alpha + total; m[i] = next;
  }
  for (short kc = 0; kc < 2; kc++) {
    hfrag v0, v1;
    for (short i = 0; i < 2; i++) {
      const uint kr = kc * 16 + fm + 8 * i;
      const half4 x0 = *reinterpret_cast<threadgroup half4*>(V + kr * KP + fn);
      const half4 x1 = *reinterpret_cast<threadgroup half4*>(V + kr * KP + 16 + fn);
      for (short j = 0; j < 4; j++) { v0[4*i+j] = x0[j]; v1[4*i+j] = x1[j]; }
    }
    const thread hfrag& a = kc == 0 ? p0 : p1;
    mma_16x32x16(o0, o1, a, v0, v1);
  }
}
for (short i = 0; i < 2; i++) {
  const uint r = row0 + fm + 8 * i;
  if (r >= L) continue;
  for (short j = 0; j < 4; j++) {
    const ulong at = qbase + ulong(r) * LD + fn + j;
    out[at] = half(o0[4*i+j] / l[i]);
    out[at + 16] = half(o1[4*i+j] / l[i]);
  }
}
"""


def flash_eligible(
    q: Array,
    k: Array,
    heads: int,
    mx: MlxRuntime,
    *,
    disable_env: str | None = None,
    v: Array | None = None,
) -> bool:
    """Whether projections ``(B, L, heads * 32)`` fit the 32-wide flash-attention kernels."""
    if q.ndim != 3 or k.ndim != 3 or heads <= 0:
        return False
    if int(q.shape[0]) <= 0 or int(q.shape[0]) != int(k.shape[0]):
        return False
    if v is not None and (
        v.ndim != 3
        or v.dtype != q.dtype
        or tuple(int(size) for size in v.shape) != tuple(int(size) for size in k.shape)
    ):
        return False
    return (
        q.dtype == k.dtype
        and (
            q.dtype == mx.float32
            or (
                q.dtype == mx.float16
                and q.shape[1] == k.shape[1]
                and nax_available(mx, disable_env=disable_env)
            )
        )
        and int(q.shape[-1]) == heads * 32
        and int(k.shape[-1]) == heads * 32
        and int(q.shape[1]) > 0
        and int(k.shape[1]) > 0
        and int(q.shape[1]) % _BLOCK == 0
        and int(k.shape[1]) % _BLOCK == 0
    )


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> tuple[MetalKernel, MetalKernel, MetalKernel]:
    return (
        mx.fast.metal_kernel(
            name="medmlx_flash_attention_fp32_d32",
            input_names=["q", "k", "v", "scale", "dims"],
            output_names=["out"],
            source=_SOURCE,
        ),
        mx.fast.metal_kernel(
            name="medmlx_flash_attention_nax_split_d32",
            input_names=["qh", "ql", "kh", "kl", "vh", "vl", "dims"],
            output_names=["out"],
            source=_NAX_SOURCE,
            header=NAX_MMA_HEADER,
        ),
        mx.fast.metal_kernel(
            name="medmlx_flash_attention_nax_half_d32",
            input_names=["q", "k", "v", "scale", "dims"],
            output_names=["out"],
            source=_HALF_SOURCE,
            header=NAX_MMA_HEADER,
        ),
    )


def _split(x: Array, mx: MlxRuntime) -> tuple[Array, Array]:
    hi = x.astype(mx.float16)
    return hi, ((x - hi.astype(mx.float32)) * 2048.0).astype(mx.float16)


def flash_attention(
    q: Array,
    k: Array,
    v: Array,
    *,
    heads: int,
    scale: float,
    mx: MlxRuntime,
    disable_env: str | None = None,
) -> Array:
    """Multi-head attention for 32-wide heads in projection layout ``(B, L, heads * 32)``."""
    if heads <= 0:
        raise ValueError(f"flash_attention requires positive heads, got {heads}")
    if not math.isfinite(scale):
        raise ValueError(f"flash_attention requires finite scale, got {scale}")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"flash_attention requires 3D q/k/v, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (mx.float16, mx.float32):
        raise ValueError(
            f"flash_attention requires matching float16/float32 dtypes, "
            f"got {q.dtype}, {k.dtype}, {v.dtype}"
        )
    batch, length = int(q.shape[0]), int(q.shape[1])
    key_length = int(k.shape[1])
    if batch <= 0 or int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError(
            f"flash_attention batch mismatch across q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if int(v.shape[1]) != key_length or length <= 0 or key_length <= 0:
        raise ValueError(
            f"flash_attention requires positive sequence lengths with L_k == L_v, "
            f"got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if length % _BLOCK != 0 or key_length % _BLOCK != 0:
        raise ValueError(
            f"flash_attention requires sequence lengths divisible by {_BLOCK}, "
            f"got {length} and {key_length}"
        )
    width = heads * 32
    if int(q.shape[-1]) != width or int(k.shape[-1]) != width or int(v.shape[-1]) != width:
        raise ValueError(
            f"flash_attention requires trailing width heads*32={width}, "
            f"got {q.shape[-1]}, {k.shape[-1]}, {v.shape[-1]}"
        )
    if q.dtype == mx.float16:
        if length != key_length:
            raise ValueError(
                f"float16 flash_attention requires self-attention (L_q == L_k), "
                f"got {length} and {key_length}"
            )
        if not nax_available(mx, disable_env=disable_env):
            raise RuntimeError("float16 flash_attention requires NAX Metal hardware support")
    dims = mx.array([length, key_length], dtype=mx.uint32)
    simd_kernel, nax_split_kernel, nax_half_kernel = _kernels(mx)

    if q.dtype == mx.float16:
        groups = -(-length // (_NAX_ROWS * _SIMDGROUPS))
        return nax_half_kernel(
            inputs=[q, k, v, mx.array([scale], dtype=mx.float32), dims],
            template=[("H", heads), ("NSG", _SIMDGROUPS)],
            grid=(32 * _SIMDGROUPS * groups, batch * heads, 1),
            threadgroup=(32 * _SIMDGROUPS, 1, 1),
            output_shapes=[tuple(q.shape)],
            output_dtypes=[mx.float16],
        )[0]

    if nax_available(mx, disable_env=disable_env):
        (qh, ql), (kh, kl), (vh, vl) = (
            _split(q * (scale * math.log2(math.e)), mx),
            _split(k, mx),
            _split(v, mx),
        )
        groups = -(-length // (_NAX_ROWS * _SIMDGROUPS))
        return nax_split_kernel(
            inputs=[qh, ql, kh, kl, vh, vl, dims],
            template=[("H", heads), ("NSG", _SIMDGROUPS)],
            grid=(32 * _SIMDGROUPS * groups, batch * heads, 1),
            threadgroup=(32 * _SIMDGROUPS, 1, 1),
            output_shapes=[tuple(q.shape)],
            output_dtypes=[mx.float32],
        )[0]

    return simd_kernel(
        inputs=[q, k, v, mx.array([scale], dtype=mx.float32), dims],
        template=[("H", heads), ("NSG", _SIMDGROUPS)],
        grid=(32 * _SIMDGROUPS * (length // _BLOCK), batch * heads, 1),
        threadgroup=(32 * _SIMDGROUPS, 1, 1),
        output_shapes=[tuple(q.shape)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = ["flash_attention", "flash_eligible"]
