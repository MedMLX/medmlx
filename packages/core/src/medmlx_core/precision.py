"""Float32 convolution and normalization arithmetic shared by MLX engines."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx.core import array as Array

import numpy as np

from medmlx_core.typing import MetalKernel, MlxRuntime


@lru_cache(maxsize=4)
def _precision_kernels(mx: MlxRuntime) -> dict[str, MetalKernel]:
    kernels = {
        name: mx.fast.metal_kernel(
            name=f"medmlx_float32_packed_{name}",
            input_names=inputs,
            output_names=outputs,
            source=source,
            header="#include <metal_simdgroup_matrix>\n#pragma clang fp contract(off)\n",
        )
        for name, (inputs, outputs, source) in _SOURCES.items()
    }
    kernels["conv"] = mx.fast.metal_kernel(
        name="medmlx_float32_packed_conv",
        input_names=["X", "W", "BIAS"],
        output_names=["Y"],
        source=_CONV_SOURCE,
        header="#include <metal_simdgroup_matrix>\n#pragma clang fp contract(off)\n",
        # Safe math keeps bias + 0 from dropping to bias for a negative-zero bias.
        compile_options={"math_mode": "safe"},
    )
    return kernels

# Ordered FP32 convolution, derived from the Apache-2.0 register-blocked kernel in
# MedMLX/nnunet-mlx (src/nnunet_mlx/kernels/metal_fused_ordered_conv.py, 816e8e2).
# Rows are output positions (b, z, y, x; x fastest) and columns output channels.
# Each simdgroup owns TM x TN 8x8 fragments and gathers its A operands straight
# from the padded NCDHW input: row r and reduction index k = ch * KT + tap read
# X[rowbase(r) + offset(k)], with no im2col tile, threadgroup staging or barriers.
# Fragments stay in float2 registers using MLX's 8x8 lane layout. Every output
# keeps the arithmetic of the earlier K32-staged kernel. Start with bias + 0,
# then visit padded K8 chunks in order, skipping only identity updates.
_CONV_SOURCE = """
constexpr int KT = KZ * KY * KX;
constexpr int K = CI * KT;
constexpr int CS = DP * HP * XP;
constexpr int SPATIAL = D * H * S;
constexpr int ROWS = BATCH * SPATIAL;
constexpr int CHUNKS = ((K + 31) / 32) * 4;
constexpr int FULL_CHUNKS = K / 8;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint qid = lane / 4;
uint fm = (qid & 4) + ((lane / 2) % 4);
uint fn = (qid & 2) * 2 + (lane % 2) * 2;
uint row0 = threadgroup_position_in_grid.y * (WM * TM * 8) + sg * (TM * 8);
uint col0 = threadgroup_position_in_grid.z * (TN * 8);
uint rowbase[TM];
bool rowok[TM];
int3 origins[TM];
bool interior[TM];
uint valid_taps[TM];
#pragma unroll
for (int i = 0; i < TM; ++i) {
    uint row = row0 + i * 8 + fm;
    rowok[i] = row < ROWS;
    // Tail rows read a valid position; rows never mix in an MMA and are not stored.
    row = rowok[i] ? row : 0;
    uint ox = row % S, oy = (row / S) % H, oz = (row / (S * H)) % D;
    uint b = row / SPATIAL;
    int x = int(ox * SX) - PW;
    int y = int(oy * SY) - PH;
    int z = int(oz * SZ) - PD;
    rowbase[i] = ((b * CI * DP + uint(z)) * HP + uint(y)) * XP + uint(x);
    // Reuse the footprint of this output voxel across every input channel.
    // A bit per tap covers the common 3x3x3 case in one register.
    if constexpr (VIRTUAL_PADDING && KT <= 32) {
        uint mask = 0;
        #pragma unroll
        for (uint t = 0; t < KT; ++t) {
            int3 texel = int3(x, y, z) + int3(t % KX, (t / KX) % KY, t / (KX * KY));
            if (uint(texel.x) < uint(XP) && uint(texel.y) < uint(HP) && uint(texel.z) < uint(DP))
                mask |= 1u << t;
        }
        valid_taps[i] = mask;
    } else if constexpr (VIRTUAL_PADDING) {
        origins[i] = int3(x, y, z);
        interior[i] = x >= 0 && y >= 0 && z >= 0
            && x + KX <= XP && y + KY <= HP && z + KZ <= DP;
    }
}
float2 acc[TM][TN];
#pragma unroll
for (int j = 0; j < TN; ++j) {
    uint oc = col0 + j * 8 + fn;
    float2 init = float2(
        (FULL_OUTPUT || oc < CO) ? BIAS[oc] + 0.0f : 0.0f,
        (FULL_OUTPUT || oc + 1 < CO) ? BIAS[oc + 1] + 0.0f : 0.0f);
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i][j] = init;
}
auto offset_of = [](int k) -> uint {
    uint ch = uint(k) / KT, tap = uint(k) % KT;
    return ch * CS + (tap / (KY * KX)) * (HP * XP) + ((tap / KX) % KY) * XP + tap % KX;
};
auto sample = [&](int row, uint offset, uint tap) -> float {
    if constexpr (VIRTUAL_PADDING && KT <= 32) {
        if constexpr (CS == 0) return 0.0f;
        // Avoid divergent loads at the boundary. Padded taps read a safe
        // address and clear every bit, even if X[0] is NaN or negative zero.
        uint keep = (valid_taps[row] & (1u << tap)) ? ~0u : 0u;
        uint address = (rowbase[row] + offset) & keep;
        return as_type<float>(as_type<uint>(X[address]) & keep);
    } else if constexpr (VIRTUAL_PADDING) {
        if (!interior[row]) {
            int3 texel = origins[row] + int3(
                int(tap % KX), int((tap / KX) % KY), int(tap / (KY * KX))
            );
            if (uint(texel.x) >= uint(XP)
                || uint(texel.y) >= uint(HP)
                || uint(texel.z) >= uint(DP)) return 0.0f;
        }
    }
    return X[rowbase[row] + offset];
};
// Each lane advances its two reduction offsets by 8 through per-tap tables:
// moving from tap t to tap (t + 8) % KT adds the spatial delta plus channel wraps.
// Keep both tables aligned under Metal shader validation. Odd lengths can
// otherwise corrupt the tap offsets for 3x3x3 and 5x5x5 filters.
constexpr int TABLE_SIZE = (KT + 15) / 16 * 16;
threadgroup int delta_table[TABLE_SIZE];
threadgroup ushort next_table[TABLE_SIZE];
for (uint t = thread_position_in_threadgroup.x; t < uint(KT); t += 32 * WM) {
    auto tap_offset = [](uint tap) -> int {
        return int((tap / (KY * KX)) * (HP * XP) + ((tap / KX) % KY) * XP + tap % KX);
    };
    uint next = (t + 8) % KT;
    delta_table[t] = int(((t + 8) / KT) * CS) + tap_offset(next) - tap_offset(t);
    next_table[t] = ushort(next);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint offset0 = offset_of(fn), offset1 = offset_of(fn + 1);
uint tap0 = fn % KT, tap1 = (fn + 1) % KT;
for (int chunk = 0; chunk < CHUNKS; ++chunk) {
    int k0 = chunk * 8;
    float2 a[TM], w[TN];
    if (chunk < FULL_CHUNKS) {
        uint o0 = offset0, o1 = offset1;
        uint t0 = tap0, t1 = tap1;
        offset0 += delta_table[tap0];
        offset1 += delta_table[tap1];
        tap0 = next_table[tap0];
        tap1 = next_table[tap1];
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            a[i] = float2(sample(i, o0, t0), sample(i, o1, t1));
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            uint oc = col0 + j * 8 + fn;
            w[j] = float2(
                (FULL_OUTPUT || oc < CO) ? W[(k0 + fm) * CO + oc] : 0.0f,
                (FULL_OUTPUT || oc + 1 < CO) ? W[(k0 + fm) * CO + oc + 1] : 0.0f);
        }
    } else {
        // K tail: both operands are exact zeros past K, as in the staged kernel.
        int ka = k0 + fn, kb = ka + 1, kw = k0 + fm;
        uint o0 = offset_of(min(ka, K - 1)), o1 = offset_of(min(kb, K - 1));
        uint t0 = uint(min(ka, K - 1)) % KT, t1 = uint(min(kb, K - 1)) % KT;
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            a[i] = float2(ka < K ? sample(i, o0, t0) : 0.0f,
                          kb < K ? sample(i, o1, t1) : 0.0f);
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            uint oc = col0 + j * 8 + fn;
            w[j] = float2(
                (kw < K && (FULL_OUTPUT || oc < CO)) ? W[kw * CO + oc] : 0.0f,
                (kw < K && (FULL_OUTPUT || oc + 1 < CO)) ? W[kw * CO + oc + 1] : 0.0f);
        }
    }
    // ReLU often clears an entire input fragment. Skip this K8 step only
    // when every lane sees zeros, all weights are finite, and the addition
    // cannot turn an underflowed negative zero into positive zero.
    if constexpr (KT == 27 && CI >= 32) {
        uint2 bits = uint2(0);
        #pragma unroll
        for (short i = 0; i < TM; ++i) bits |= as_type<uint2>(a[i]);
        if (simd_all(((bits.x | bits.y) << 1) == 0)) {
            bool can_skip = true;
            #pragma unroll
            for (short j = 0; j < TN; ++j) can_skip &= all(isfinite(w[j]));
            #pragma unroll
            for (short i = 0; i < TM; ++i) {
                #pragma unroll
                for (short j = 0; j < TN; ++j)
                    can_skip &= all(as_type<uint2>(acc[i][j]) != uint2(0x80000000u));
            }
            if (simd_all(can_skip)) continue;
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            metal::simdgroup_float8x8 am, wm, cm;
            am.thread_elements()[0] = a[i].x;
            am.thread_elements()[1] = a[i].y;
            wm.thread_elements()[0] = w[j].x;
            wm.thread_elements()[1] = w[j].y;
            cm.thread_elements()[0] = acc[i][j].x;
            cm.thread_elements()[1] = acc[i][j].y;
            simdgroup_multiply_accumulate(cm, am, wm, cm);
            acc[i][j] = float2(cm.thread_elements()[0], cm.thread_elements()[1]);
        }
    }
}
// A decoder projection packs its eight D/H/W phases before channels.
// Address each lane value independently: odd channel counts can split a pair
// across two voxels. The depth index includes the batch offset.
auto address = [](uint row, uint oc) -> ulong {
    if constexpr (INTERLEAVE) {
        constexpr uint C = CO / 8;
        uint phase = oc / C;
        ulong z = (row / (S * H)) * 2 + (phase >> 2);
        uint y = (row / S % H) * 2 + ((phase >> 1) & 1);
        uint x = (row % S) * 2 + (phase & 1);
        return ((z * (2 * H) + y) * (2 * S) + x) * C + oc % C;
    }
    return (ulong(row / SPATIAL) * CO + oc) * SPATIAL + row % SPATIAL;
};
#pragma unroll
for (int i = 0; i < TM; ++i) {
    uint row = row0 + i * 8 + fm;
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        uint oc = col0 + j * 8 + fn;
        if (rowok[i] && (FULL_OUTPUT || oc < CO)) Y[address(row, oc)] = acc[i][j].x;
        if (rowok[i] && (FULL_OUTPUT || oc + 1 < CO)) Y[address(row, oc + 1)] = acc[i][j].y;
    }
}
"""


_SOURCES = {
    "tile": (
        ["X", "P"],
        ["M", "V"],
        """
        uint GROUPS=P[0], TILES=P[1], N=P[2];
        uint i=thread_position_in_grid.x;
        if (i>=GROUPS*TILES*4) return;
        uint g=i/(TILES*4), t=i/4%TILES, lane=i%4;
        float m=0, v=0;
        uint count=min(16u, uint(N/4)-min(uint(N/4), t*16));
        for (uint j=0; j<count; ++j) {
          float x=X[g*N+t*64+j*4+lane], delta=x-m;
          m=fma(1.0f/float(j+1), delta, m);
          v=fma(delta, x-m, v);
        }
        if (N % 512 == 0) {
          // Combine eight neighboring 64-element tiles in their original order.
          for (ushort step = 4; step <= 16; step *= 2) {
            float right_m = simd_shuffle_down(m, step);
            float right_v = simd_shuffle_down(v, step);
            float delta = right_m - m;
            float cd = 0.5f * delta;
            m += cd;
            v = fma(delta * float(4 * step), cd, v + right_v);
          }
          if (i % 32 >= 4) return;
          i = i / 32 * 4 + lane;
        }
        M[i]=m; V[i]=v;
        """,
    ),
    "merge": (
        ["M", "V", "P"],
        ["MO", "VO"],
        """
        uint GROUPS=P[0], TILES=P[1], PAIRS=P[2], COUNT=P[3], NV=P[4];
        uint i=thread_position_in_grid.x;
        if (i>=GROUPS*PAIRS*4) return;
        uint g=i/(PAIRS*4), t=i/4%PAIRS, lane=i%4;
        uint a=(g*TILES+2*t)*4+lane, b=a+4;
        uint left=min(uint(COUNT), uint(NV)-2*t*COUNT);
        uint right=min(uint(COUNT), uint(NV)-(2*t+1)*COUNT);
        float delta=M[b]-M[a], cd=float(right)/float(left+right)*delta;
        MO[i]=M[a]+cd;
        VO[i]=fma(delta*float(left), cd, V[a]+V[b]);
        """,
    ),
    "join": (
        ["M", "V", "MA", "VA", "RATIO", "P"],
        ["MO", "VO"],
        """
        uint GROUPS=P[0], COUNT=P[1];
        uint i=thread_position_in_grid.x;
        if (i>=GROUPS*4) return;
        // RATIO is ADD / (COUNT + ADD), rounded once to float32 on the host.
        float c=RATIO[0], delta=MA[i]-M[i];
        float cd=c*delta;
        MO[i]=M[i]+cd;
        VO[i]=fma(delta*float(COUNT), cd, V[i]+VA[i]);
        """,
    ),
    "finish": (
        ["X", "M", "V", "P"],
        ["MEAN", "VAR"],
        """
        uint GROUPS=P[0], N=P[1], NV=P[2];
        uint g=thread_position_in_grid.x;
        if (g>=GROUPS) return;
        float m=0, v=0;
        uint count=0;
        for (uint i=NV*4; i<N; ++i) {
          float x=X[g*N+i], delta=x-m;
          ++count; m+=delta/float(count); v=fma(delta, x-m, v);
        }
        for (uint lane=0; lane<4; ++lane) {
          float c=float(NV)/float(count+NV), delta=M[g*4+lane]-m;
          m=fma(c, delta, m);
          float dc=delta*delta*c;
          v+=fma(dc, float(count), V[g*4+lane]);
          count+=NV;
        }
        MEAN[g]=m; VAR[g]=v/float(N);
        """,
    ),
    "coeff": (
        ["M", "V", "W", "B", "EPS", "P"],
        ["S", "BIAS"],
        """
        uint BATCH=P[0], CHANNELS=P[1], GROUPS=P[2];
        uint i=thread_position_in_grid.x;
        if (i>=BATCH*CHANNELS) return;
        uint c=i%CHANNELS, g=i/(CHANNELS/GROUPS);
        // Retain the low part of the configured epsilon sum.
        float v=V[g], hi=v+EPS[0], t=hi-v;
        float lo=(v-(hi-t))+(EPS[0]-t)+EPS[1];
        // Correct the reciprocal root using its float32 FMA residual.
        float r=rsqrt(hi), q=hi*r, qe=fma(hi,r,-q);
        float error=fma(-q,r,1.0f)-qe*r-lo*r*r;
        r=fma(0.5f*r,error,r);
        float s=r*W[c]; S[i]=s; BIAS[i]=fma(-s,M[g],B[c]);
        """,
    ),
    "affine": (
        ["X", "S", "B", "P"],
        ["Y"],
        """
        uint SIZE=P[0], SPATIAL=P[1];
        uint i=thread_position_in_grid.x;
        if (i>=SIZE) return;
        uint c=i/SPATIAL;
        float v=fma(S[c],X[i],B[c]);
        // MLX maximum(v, +0) propagates NaNs and returns +0 on a tie.
        Y[i]=P[2] && v <= 0.0f ? 0.0f : v;
        """,
    ),
}


class Float32Operators:
    """Metal convolution and GroupNorm kernels with a fixed float32 accumulation order.

    MLX's standard convolutions and reductions do not expose their accumulation
    order. The convolution visits 8-wide chunks in ascending reduction order,
    omitting a simdgroup MMA only when its result is unchanged. Group
    statistics use four-lane Welford moments merged in a fixed tree. The
    constructor compiles the kernels, and arrays are float32 NCDHW. Inputs are
    not validated here, so callers must pass float32 arrays of matching shapes.
    """

    def __init__(self, mx: MlxRuntime, groups: int, eps: float) -> None:
        """Compile the kernels for one GroupNorm configuration.

        Args:
            mx: MLX module.
            groups: GroupNorm group count used by ``norm``; it must divide the
                channel count of the arrays passed to ``norm``.
            eps: Variance epsilon, stored as a float32 high part and a float32
                approximation of its remainder.
        """
        self.mx = mx
        self.groups = groups
        # Preserve the configured epsilon while keeping all tensor math float32.
        high = struct.unpack("f", struct.pack("f", eps))[0]
        self.eps = mx.array([high, eps - high], dtype=mx.float32)
        self.kernels = _precision_kernels(mx)
        self._zero_bias: dict[int, Array] = {}

    def _run(
        self, name: str, inputs: list[Array], shape: tuple[int, ...], *sizes: int, lanes: int = 1
    ) -> list[Array]:
        # Sizes are runtime uint32 values rather than template constants, so each
        # normalization kernel compiles once instead of once per shape and merge level.
        parameters = self.mx.array(np.array(sizes, dtype=np.uint32))
        return self.kernels[name](
            inputs=[*inputs, parameters],
            template=[],
            grid=(math.prod(shape) * lanes, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape] * len(_SOURCES[name][1]),
            output_dtypes=[self.mx.float32] * len(_SOURCES[name][1]),
        )

    def conv(
        self,
        values: Array,
        weight: Array,
        bias: Array | None,
        *,
        padding: int | Sequence[int],
        stride: int | Sequence[int],
        interleave_2x: bool = False,
    ) -> Array:
        """Convolve NCDHW ``values`` with a Torch ``[O, I, KD, KH, KW]`` weight.

        Args:
            values: Float32 ``(N, C, D, H, W)`` input.
            weight: Float32 weight with ``I == C``.
            bias: Optional float32 ``(O,)`` bias; None starts the sum from zero.
            padding: Zero padding, one int or a ``(D, H, W)`` sequence.
            stride: Stride, one int or a ``(D, H, W)`` sequence.
            interleave_2x: Write eight phase groups directly to the doubled NDHWC grid.

        Returns:
            Float32 ``(N, O, D', H', W')`` or, with interleaving,
            ``(N, 2D', 2H', 2W', O/8)``. Dilation and grouping are unsupported.
        """
        mx = self.mx
        pads = (int(padding),) * 3 if isinstance(padding, int) else tuple(int(p) for p in padding)
        steps = (int(stride),) * 3 if isinstance(stride, int) else tuple(int(s) for s in stride)
        if len(pads) != 3 or any(p < 0 for p in pads):
            raise ValueError(f"padding must be non-negative 3-axis ints; got {padding!r}")
        if len(steps) != 3 or any(s <= 0 for s in steps):
            raise ValueError(f"stride must be positive 3-axis ints; got {stride!r}")
        kernel = tuple(int(n) for n in weight.shape[2:])
        in_spatial = tuple(int(n) for n in values.shape[2:])
        spatial = tuple(
            (n + 2 * p - k) // s + 1
            for n, p, k, s in zip(in_spatial, pads, kernel, steps, strict=True)
        )
        batch, channels = map(int, values.shape[:2])
        out_channels = int(weight.shape[0])
        if bias is None:
            initial = self._zero_bias.get(out_channels)
            if initial is None:
                initial = mx.zeros((out_channels,), dtype=mx.float32)
                self._zero_bias[out_channels] = initial
        else:
            initial = bias
        transposed_weight = mx.transpose(weight, (1, 2, 3, 4, 0))
        positions = batch * math.prod(spatial)
        # 4x4 fragments per simdgroup fit in registers; small maps use 2x4 so
        # enough threadgroups stay resident. Tiling does not change arithmetic.
        row_fragments = 4 if positions > 512 else 2
        # A 48-channel full-resolution convolution splits exactly into two
        # 24-column blocks. The default 32-column block would leave the second
        # half of its second block empty; TN=3 was measured bit-identical and
        # about 23% faster on VISTA3D's 128^3 convolutions.
        column_fragments = (
            3 if out_channels == 48 and positions > 512 else min(4, (out_channels + 7) // 8)
        )
        simdgroups = 4 if positions > 512 else 2
        block_rows, block_columns = simdgroups * row_fragments * 8, column_fragments * 8
        constants = dict(
            INTERLEAVE=interleave_2x,
            FULL_OUTPUT=out_channels % block_columns == 0,
            TM=row_fragments,
            TN=column_fragments,
            WM=simdgroups,
            BATCH=batch,
            CI=channels,
            CO=out_channels,
            D=spatial[0],
            H=spatial[1],
            S=spatial[2],
            KZ=kernel[0],
            KY=kernel[1],
            KX=kernel[2],
            SZ=steps[0],
            SY=steps[1],
            SX=steps[2],
            VIRTUAL_PADDING=any(p > 0 for p in pads),
            PD=pads[0],
            PH=pads[1],
            PW=pads[2],
            DP=in_spatial[0],
            HP=in_spatial[1],
            XP=in_spatial[2],
        )
        if interleave_2x:
            if out_channels % 8:
                raise ValueError("2x interleaving requires eight equal phase groups")
            shape = (batch, *(size * 2 for size in spatial), out_channels // 8)
        else:
            shape = (batch, out_channels, *spatial)
        return self.kernels["conv"](
            inputs=[values, transposed_weight, initial],
            template=list(constants.items()),
            grid=(
                32 * simdgroups,
                (positions + block_rows - 1) // block_rows,
                (out_channels + block_columns - 1) // block_columns,
            ),
            threadgroup=(32 * simdgroups, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )[0]

    def _moments(self, values: Array) -> tuple[Array, Array]:
        if values.ndim != 5:
            raise ValueError(f"GroupNorm expects 5D NCDHW input, got {values.shape}")
        if self.groups < 1:
            raise ValueError(f"GroupNorm requires a positive group count, got {self.groups}")
        channels = int(values.shape[1])
        if channels <= 0 or channels % self.groups != 0:
            raise ValueError(
                f"GroupNorm groups {self.groups} must divide channels {channels}"
            )
        groups = int(values.shape[0]) * self.groups
        if groups < 1 or int(values.size) < 1:
            raise ValueError("GroupNorm requires non-empty input and positive group count")
        size = int(values.size) // groups
        vectors = size // 4
        tiles = max(1, (vectors + 15) // 16)
        # Each lane reduces 16 values. A full SIMD group can also complete
        # three equal-size merges before writing its four partial moments.
        lanes = 8 if size % 512 == 0 else 1
        mean, variance = self._run(
            "tile", [values], (groups, tiles // lanes, 4), groups, tiles, size, lanes=lanes,
        )
        count = 16 * lanes
        tiles //= lanes
        remainders: list[tuple[Array, Array, int]] = []
        # Keep the rightmost partial blocks in ascending order, as in MONAI's CPU reference.
        while tiles > 1:
            if tiles % 2:
                remainders.append(
                    (mean[:, -1, :], variance[:, -1, :], min(count, vectors - (tiles - 1) * count))
                )
            pairs = tiles // 2
            mean, variance = self._run(
                "merge",
                [mean, variance],
                (groups, pairs, 4),
                groups,
                tiles,
                pairs,
                count,
                vectors,
            )
            count *= 2
            tiles = pairs
        remainders.append((mean[:, 0, :], variance[:, 0, :], min(count, vectors)))
        mean, variance, count = remainders[0]
        for added_mean, added_variance, added_count in remainders[1:]:
            ratio = np.array([added_count], np.float32) / np.float32(count + added_count)
            mean, variance = self._run(
                "join",
                [mean, variance, added_mean, added_variance, self.mx.array(ratio)],
                (groups, 4),
                groups,
                count,
            )
            count += added_count
        mean, variance = self._run(
            "finish", [values, mean, variance], (groups,), groups, size, vectors
        )
        return mean, variance

    def norm(
        self, values: Array, weight: Array, bias: Array, *, relu: bool = False
    ) -> Array:
        """GroupNorm over ``self.groups`` channel groups of NCDHW ``values``.

        ``weight`` and ``bias`` are per-channel ``(C,)`` scale and shift. The result
        has the shape of ``values``. With ``relu``, apply the pointwise maximum
        with zero in the same pass as the affine transform.
        """
        mean, variance = self._moments(values)
        batch, channels = map(int, values.shape[:2])
        scale, offset = self._run(
            "coeff",
            [mean, variance, weight, bias, self.eps],
            (batch * channels,),
            batch,
            channels,
            self.groups,
        )
        return self._run(
            "affine",
            [values, scale, offset],
            tuple(values.shape),
            int(values.size),
            math.prod(values.shape[2:]),
            int(relu),
        )[0]
