"""Dual-input NDHWC decoder convolution using M5 Metal matrix tiles."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.nax_conv import NAX_MMA_HEADER

if TYPE_CHECKING:
    from mlx.core import array

    from medmlx_core.typing import MetalKernel, MlxRuntime


_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint sg = simdgroup_index_in_threadgroup;
const uint row0 = (threadgroup_position_in_grid.y * SG + sg) * 32;
const uint col0 = threadgroup_position_in_grid.x * 32;
const uint batch = threadgroup_position_in_grid.z;
const uint D = left_shape[1], H = left_shape[2], W = left_shape[3], S = D * H * W;
// Low weight planes follow all 27 taps of the high weights.
const ulong wlo = ulong(27 * C) * O;
int3 coords[4];
for (short i = 0; i < 4; ++i) {
    uint v = min(row0 + fm + i * 8, S - 1);
    coords[i] = int3(v % W, (v / W) % H, v / (H * W));
}
// Independent accumulators preserve the rounding boundary of the two convolutions.
facc sums[4];
for (short part = 0; part < 2; ++part) {
    const device float* input = part == 0 ? left : right;
    const device half* weight = part == 0 ? left_weight : right_weight;
    facc c0 = facc(0), c1 = facc(0), c2 = facc(0), c3 = facc(0);
    facc l0 = facc(0), l1 = facc(0), l2 = facc(0), l3 = facc(0);
    for (uint tap = 0; tap < 27; ++tap) {
        int3 offset = int3(tap % 3, (tap / 3) % 3, tap / 9) - 1;
        ulong bases[4];
        bool valid[4];
        for (short i = 0; i < 4; ++i) {
            int3 p = coords[i] + offset;
            valid[i] = all(p >= 0) && all(p < int3(W, H, D));
            bases[i] = valid[i]
                ? (((ulong(batch) * D + uint(p.z)) * H + uint(p.y)) * W + uint(p.x)) * C + fn
                : 0;
        }
        const device half* bw = weight + (ulong(tap * C + fm) * O + col0 + fn);
        for (uint k = 0; k < C; k += 16) {
            hfrag high[2], low[2];
            for (short i = 0; i < 4; ++i) {
                const float4 val = valid[i]
                    ? *reinterpret_cast<const device float4*>(input + bases[i] + k) : float4(0);
                const half4 hi = half4(val);
                const half4 lo = EXACT ? half4((val - float4(hi)) * 2048.0f) : half4(0);
                for (short j = 0; j < 4; ++j) {
                    high[i / 2][(i % 2) * 4 + j] = hi[j];
                    if (EXACT) low[i / 2][(i % 2) * 4 + j] = lo[j];
                }
            }
            hfrag wh0 = load_frag(bw + ulong(k) * O, O);
            hfrag wh1 = load_frag(bw + ulong(k) * O + 16, O);
            mma_16x32x16(c0, c1, high[0], wh0, wh1);
            mma_16x32x16(c2, c3, high[1], wh0, wh1);
            if (EXACT) {
                hfrag wl0 = load_frag(bw + wlo + ulong(k) * O, O);
                hfrag wl1 = load_frag(bw + wlo + ulong(k) * O + 16, O);
                mma_16x32x16(l0, l1, high[0], wl0, wl1);
                mma_16x32x16(l2, l3, high[1], wl0, wl1);
                mma_16x32x16(l0, l1, low[0], wh0, wh1);
                mma_16x32x16(l2, l3, low[1], wh0, wh1);
            }
        }
    }
    facc result[4] = {c0, c1, c2, c3};
    if (EXACT) {
        result[0] += l0 * (1.0f / 2048);
        result[1] += l1 * (1.0f / 2048);
        result[2] += l2 * (1.0f / 2048);
        result[3] += l3 * (1.0f / 2048);
    }
    for (short a = 0; a < 4; ++a) {
        facc v = EXACT ? result[a] : facc(hfrag(result[a]));
        if (part == 0) sums[a] = v;
        else sums[a] += v;
    }
}
for (short i = 0; i < 4; ++i) {
    uint v = row0 + fm + i * 8;
    if (v >= S) continue;
    for (short half_tile = 0; half_tile < 2; ++half_tile) {
        ulong offset = (ulong(batch) * S + v) * O + col0 + 16 * half_tile + fn;
        for (short j = 0; j < 4; ++j)
            out[offset + j] = sums[(i / 2) * 2 + half_tile][(i % 2) * 4 + j];
    }
}
"""


@lru_cache(maxsize=4)
def _kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="medmlx_nax_dual_conv3d",
        input_names=["left", "right", "left_weight", "right_weight"],
        output_names=["out"],
        source=_SOURCE,
        header=NAX_MMA_HEADER,
    )


def nax_dual_conv3d(
    left: array, right: array, left_weight: array, right_weight: array, *,
    compute_fp16: bool, mx: MlxRuntime,
) -> array:
    """Sum two unbiased, unit-stride, padding-one convolutions on M5 NAX.

    Both FP32 inputs have the same NDHWC shape. Each filter is packed by
    `pack_weight` for its input and compute precision. Lanes load only the
    input fragments needed by their output tile, converting in registers.
    FP16 mode rounds each partial convolution to FP16 before adding in FP32.
    """
    if left.ndim != 5 or left.shape != right.shape or min(left.shape) < 1:
        raise ValueError("dual convolution requires matching nonempty NDHWC inputs")
    if left.dtype != mx.float32 or right.dtype != mx.float32:
        raise ValueError("dual convolution inputs must be float32")
    batch, depth, height, width, channels = left.shape
    rows = 27 * channels * (1 if compute_fp16 else 2)
    if (
        channels % 16 or left_weight.ndim != 2 or right_weight.shape != left_weight.shape
        or left_weight.shape[0] != rows or not left_weight.shape[1] or left_weight.shape[1] % 32
        or left_weight.dtype != mx.float16 or right_weight.dtype != mx.float16
    ):
        raise ValueError("dual convolution requires aligned packed 3x3x3 filters")
    outputs = left_weight.shape[1]
    simdgroups = 4
    rows_per_group = 32 * simdgroups
    tiles = (depth * height * width + rows_per_group - 1) // rows_per_group
    return _kernel(mx)(
        inputs=[left, right, left_weight, right_weight],
        template=[("C", channels), ("O", outputs), ("EXACT", not compute_fp16), ("SG", simdgroups)],
        grid=(outputs // 32 * rows_per_group, tiles, batch),
        threadgroup=(rows_per_group, 1, 1),
        output_shapes=[(batch, depth, height, width, outputs)],
        output_dtypes=[mx.float32],
    )[0]
