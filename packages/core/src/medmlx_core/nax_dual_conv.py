"""Direct NDHWC convolutions for high-resolution stages using M5 Metal matrix tiles.

FP32 inputs use the split-FP16 mode of :mod:`medmlx_core.nax_conv` and share its
``|v| < 65504`` range. GPUs before M5 raise ``RuntimeError``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from medmlx_core.nax_conv import NAX_MMA_HEADER, require_nax

if TYPE_CHECKING:
    from mlx.core import array

    from medmlx_core.typing import MetalKernel, MlxRuntime


class NaxActivation(NamedTuple):
    """Per-sample means and scales, shared channel biases and scalar LeakyReLU."""

    mean: array
    scale: array
    bias: array
    offsets: array
    slope: array


# Each 16x16 depth-height block owns an extra row on every side.
# Compare the full x segment and its halo with the block center, including
# every channel. A mismatch in the first vector can reject a row early.
_MATCH = r"""
const uint lane = thread_index_in_simdgroup;
const uint group = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
// The halo and its reference row are local to one sample.
const uint bi = threadgroup_position_in_grid.z;
const uint mark = bi * ((D + 15) / 16) * (H / 16) * (W / 32) * 18 * 18 + group;
const uint stripe = group / (18 * 18);
const uint x = stripe % (W / 32) * 32;
const uint block = stripe / (W / 32);
const uint z0 = block / (H / 16) * 16, y0 = block % (H / 16) * 16;
const uint z = z0 + group / 18 % 18 - 1, y = y0 + group % 18 - 1;
if (z >= D || y >= H) {
    if (lane == 0) marks[mark] = 0;
    return;
}
const uint row = ((bi * D + z) * H + y) * W + x;
// The last depth block of a slab can be shorter than the center offset.
const uint center = ((bi * D + min(z0 + 8, uint(D - 1))) * H + y0 + 8) * W + x;
const uint start = x == 0 ? 0 : 1;
const uint length = 32 + start + uint(x + 32 < W);
const device uint4* a = reinterpret_cast<const device uint4*>(src + (row - start) * C);
const device uint4* b = reinterpret_cast<const device uint4*>(src + (center - start) * C);
bool hit = all(a[lane] == b[lane]);
if (simd_all(hit)) {
    for (uint k = lane + 32; k < length * (C / 4); k += 32) {
        hit = hit && all(a[k] == b[k]);
    }
}
const bool match = simd_all(hit);
if (lane == 0) marks[mark] = match;
"""

# Four NAX groups project the skip for each FP32 group downsampling the
# same input. The stride halves each spatial dimension and doubles features.
# MLX takes all 27 taps for each consecutive block of 16 input channels.
_STRIDE_HEADER = r"""
template <int W, int C, short M>
METAL_FUNC void project_rows(const device float* left, const device float* down_weight,
                             device float* down, uint start, uint oc, uint lane) {
    const uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    const uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    int base[4];
    uint edge[4];
    metal::simdgroup_float8x8 acc[M][4];
    #pragma clang loop unroll(full)
    for (short m = 0; m < M; ++m) {
        uint p = start + (m / 2) * W + (m % 2) * 8 + row;
        int z = p / (W * W), y = p / W % W, x = p % W;
        base[m] = (((2*z-1) * int(2*W) + 2*y-1) * int(2*W) + 2*x-1) * C + int(col);
        edge[m] = (x == 0) | ((y == 0) << 1) | ((z == 0) << 2);
        #pragma clang loop unroll(full)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = metal::simdgroup_float8x8(0.0f);
    }
    for (int block = 0; block < C; block += 16) {
        for (int t = 0; t < 27; ++t) {
            int dx = t % 3, dy = t / 3 % 3, dz = t / 9;
            int tap = ((dz * 2*W + dy) * 2*W + dx) * C;
            // The last center is two voxels from the end, so only lower edges pad.
            uint pad = (dx == 0) | ((dy == 0) << 1) | ((dz == 0) << 2);
            #pragma clang loop unroll(full)
            for (int k = 0; k < 16; k += 8) {
                metal::simdgroup_float8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (short m = 0; m < M; ++m) {
                    int pos = base[m] + tap + block + k;
                    float2 v = (edge[m] & pad) == 0
                        ? *reinterpret_cast<const device float2*>(left + pos) : float2(0);
                    a[m].thread_elements()[0] = v.x;
                    a[m].thread_elements()[1] = v.y;
                }
                #pragma clang loop unroll(full)
                for (short n = 0; n < 4; ++n) {
                    uint pos = (block * 27 + t * 16 + k + row) * 2*C + oc + n*8 + col;
                    float2 v = *reinterpret_cast<const device float2*>(down_weight + pos);
                    b[n].thread_elements()[0] = v.x;
                    b[n].thread_elements()[1] = v.y;
                }
                #pragma clang loop unroll(full)
                for (short m = 0; m < M; ++m)
                    #pragma clang loop unroll(full)
                    for (short n = 0; n < 4; ++n)
                        simdgroup_multiply_accumulate(acc[m][n], a[m], b[n], acc[m][n]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short m = 0; m < 4; ++m) {
        uint p = start + (m / 2) * W + (m % 2) * 8;
        #pragma clang loop unroll(full)
        for (short n = 0; n < 4; ++n)
            simdgroup_store(acc[m % M][n], down + p * 2*C + oc + 8*n, 2*C);
    }
}
"""

_DOWNSAMPLE = r"""
const uint group = thread_position_in_grid.x / 32;
if (group % 5 == 4) {
    constexpr int W = WIDTH / 2;
    const uint b = threadgroup_position_in_grid.z;
    // Keep the padding tests relative to the sample, including the first z plane.
    const device float* sample = left + b * WIDTH * WIDTH * WIDTH * C;
    device float* dst = down + b * W * W * W * (2 * C);
    const uint tile = (group / 5) / (2 * C / 32);
    const uint oc = (group / 5) % (2 * C / 32) * 32;
    const uint lane = thread_index_in_simdgroup;
    // Two rows of 16 strided outputs cover five input rows and three planes.
    const uint start = tile / (W / 16) * (2 * W) + tile % (W / 16) * 16;
    if (REUSE) {
        const uint z = 2 * (start / (W * W)), y = 2 * (start / W % W);
        const uint stripe = (((b * WIDTH + z) / 16) * (WIDTH / 16) + y / 16)
                          * (WIDTH / 32) + start % W / 16;
        const uint halo = stripe * 18 * 18 + (z % 16) * 18 + y % 16;
        const bool match = lane >= 15 || marks[halo + (lane / 5) * 18 + lane % 5];
        if (simd_all(match)) {
            project_rows<W, C, 2>(sample, down_weight, dst, start, oc, lane);
            return;
        }
    }
    project_rows<W, C, 4>(sample, down_weight, dst, start, oc, lane);
    return;
}
"""

_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint qid = lane >> 2;
const uint fm = (qid & 4) | ((lane >> 1) & 3);
const uint fn = ((qid & 2) | (lane & 1)) * 4;
const uint sg = simdgroup_index_in_threadgroup;
const uint linear = thread_position_in_grid.x / 32;
const uint piece = linear - linear / 5;
const uint output_row = (BRANCH ? piece / (O / 32) : threadgroup_position_in_grid.y * SG + sg) * 32;
constexpr uint tile_cols = O == 48 ? 48 : 32;
const uint col0 = (BRANCH ? piece % (O / 32) : threadgroup_position_in_grid.x) * tile_cols;
const uint batch = threadgroup_position_in_grid.z;
const uint D = MRI ? 128 : WIDTH ? WIDTH : left_shape[1];
const uint H = MRI ? 160 : WIDTH ? WIDTH : left_shape[2];
const uint W = MRI ? 112 : WIDTH ? WIDTH : left_shape[3], S = D * H * W;
// Only the packed filter rounds the input stride up to a 16-channel tile.
constexpr uint packed_channels = (C + 15) / 16 * 16;
const ulong wlo = ulong(27 * packed_channels) * O;
// Each SIMD group covers 32 consecutive output voxels. On aligned rows
// all four lane fragments share depth and height, even at the border.
if (output_row >= S) return;
const uint rows = TABLE ? H / 16 : H;
const uint z = output_row / (W * rows), y = output_row / W % rows, x0 = output_row % W;
// The table repeats the center row across all nine depth-height taps.
// The one-row border lets neighboring blocks use different center rows.
const uint blocks = (D + 15) / 16;
const uint row0 = TABLE ? (min(z * 16 + 8, D - 1) * H + y * 16 + 8) * W + x0 : output_row;
const uint index = ((batch * blocks + z / 16) * (H / 16) + y / 16) * W + x0;
bool hit = REUSE;
if (hit) {
    const uint halo = (index / 32) * 18 * 18 + (z % 16) * 18 + y % 16;
    uint bits = 1;
    for (short j = 0; j < 3; ++j)
        for (short i = 0; i < 3; ++i)
            bits &= uint(marks[halo + j * 18 + i]);
    hit = bits != 0;
}
int3 coords[4];
for (short i = 0; i < 4; ++i) {
    uint v = min(row0 + fm + i * 8, S - 1);
    coords[i] = int3(v % W, (v / W) % H, v / (H * W));
}
// Independent accumulators preserve the rounding boundary of the two convolutions.
facc sums[6];
for (short part = 0; part < PARTS; ++part) {
    // A decoder reuses only its skip contribution. Its upsampled
    // contribution has already accumulated in the original tap order.
    if (hit && part == PARTS - 1) {
        for (short i = 0; i < 4; ++i) {
            for (short a = 0; a < tile_cols / 16; ++a) {
                uint at = (index + fm + i * 8) * O + col0 + 16 * a + fn;
                // The last 16 channels of a 48-column tile occupy fragments 4 and 5.
                short tile = a == 2 ? 4 + i / 2 : (i / 2) * 2 + a;
                for (short j = 0; j < 4; ++j) {
                    float v = table[at + j];
                    if (PARTS == 1) sums[tile][(i % 2) * 4 + j] = v;
                    else sums[tile][(i % 2) * 4 + j] += v;
                }
            }
        }
        break;
    }
    const device float* input = part == 0 ? left : right;
    const device half* weight = part == 0 ? left_weight : right_weight;
    facc c0 = facc(0), c1 = facc(0), c2 = facc(0), c3 = facc(0);
    facc l0 = facc(0), l1 = facc(0), l2 = facc(0), l3 = facc(0);
    facc c4 = facc(0), c5 = facc(0), l4 = facc(0), l5 = facc(0);
    for (uint tap = 0; tap < 27; ++tap) {
        int3 offset = int3(tap % 3, (tap / 3) % 3, tap / 9) - 1;
        ulong bases[4];
        bool valid[4];
        if (MRI) {
            // A 32-voxel tile can cross rows, but its two 16-voxel halves
            // never do. Every tile is full and valid addresses fit in uint.
            const uint delta = offset.x + offset.y * W + offset.z * (H * W);
            const uint start = (batch * S + row0 + fm + delta) * C + fn;
            for (short i = 0; i < 4; i += 2) {
                int3 p = coords[i] + offset;
                bool inside = uint(p.y) < H && uint(p.z) < D;
                valid[i] = inside && p.x >= 0;
                valid[i + 1] = inside && uint(p.x + 8) < W;
                bases[i] = start + i * 8 * C;
                bases[i + 1] = start + (i + 1) * 8 * C;
            }
        } else if (ALIGNED) {
            int3 p = coords[0] + (TABLE ? int3(offset.x, 0, 0) : offset);
            bool inside = uint(p.y) < H && uint(p.z) < D;
            // All lanes see the same y and z. Preserve zero times nonfinite weights.
            if (WIDTH && !inside && finite_filter[0]) continue;
            // Only the two outer fragments can cross an x boundary.
            valid[0] = inside && p.x >= 0;
            valid[1] = valid[2] = inside;
            valid[3] = inside && uint(p.x + 24) < W;
            ulong base = ((ulong(batch) * D + p.z) * H + p.y) * W + p.x;
            for (short i = 0; i < 4; ++i) bases[i] = (base + i * 8) * C + fn;
        } else {
            // A tap shifts every fragment by the same flat offset. Clamp
            // inactive lanes just as for coords, including a partial last row.
            long delta = offset.x + long(offset.y) * W + long(offset.z) * H * W;
            ulong base = ulong(batch) * S + delta;
            for (short i = 0; i < 4; ++i) {
                int3 p = coords[i] + offset;
                valid[i] = all(p >= 0) && all(p < int3(W, H, D));
                bases[i] = (base + min(row0 + fm + i * 8, S - 1)) * C + fn;
            }
        }
        const device half* bw = weight + (ulong(tap * packed_channels + fm) * O + col0 + fn);
        for (uint k = 0; k < C; k += 16) {
            hfrag high[2], low[2];
#ifdef NORMALIZE_INPUT
            float4 offset = *reinterpret_cast<const device float4*>(offsets + fn + k);
            float4 mean = *reinterpret_cast<const device float4*>(means + batch * C + fn + k);
            float4 scale = *reinterpret_cast<const device float4*>(scales + batch * C + fn + k);
            float4 shift_value = *reinterpret_cast<const device float4*>(shifts + fn + k);
#elif defined(APPLY_AFFINE)
            auto ab = reinterpret_cast<const device float4*>(affine + (batch * C + fn + k) * 2);
            float4 scale = float4(ab[0].xz, ab[1].xz);
            float4 shift_value = float4(ab[0].yw, ab[1].yw);
#endif
            for (short i = 0; i < 4; ++i) {
                float4 val = valid[i] && k + fn < C
                    ? *reinterpret_cast<const device float4*>(input + bases[i] + k) : float4(0);
#ifdef NORMALIZE_INPUT
                // Padding remains zero even when the affine has a nonzero offset.
                float4 u = metal::fma((val + offset) - mean, scale, shift_value);
                val = valid[i] ? metal::max(u * slope[0], u) : float4(0);
#elif defined(APPLY_AFFINE)
                float4 y = val * scale + shift_value;
                val = valid[i] ? select(y * slope[0], y, y >= 0.f) : float4(0);
#endif
                const half4 hi = half4(val);
                const half4 lo = EXACT ? half4((val - float4(hi)) * 2048.0f) : half4(0);
                for (short j = 0; j < 4; ++j) {
                    high[i / 2][(i % 2) * 4 + j] = hi[j];
                    if (EXACT) low[i / 2][(i % 2) * 4 + j] = lo[j];
                }
            }
            hfrag wh0 = load_frag(bw + ulong(k) * O, O);
            // The 48-channel FP32 filter reuses both input fragments for its
            // trailing 16 columns instead of loading the entire input again.
            if (O == 48) {
                hfrag wh2 = load_frag(bw + ulong(k) * O + 32, O);
                hfrag wl2 = load_frag(bw + wlo + ulong(k) * O + 32, O);
                mma_32x16x16(c4, c5, high[0], high[1], wh2);
                mma_32x16x16(l4, l5, high[0], high[1], wl2);
                mma_32x16x16(l4, l5, low[0], low[1], wh2);
            }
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
    if (O == 48) {
        sums[4] = c4 + l4 * (1.0f / 2048);
        sums[5] = c5 + l5 * (1.0f / 2048);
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
    uint v = output_row + fm + i * 8;
    if (v >= S) continue;
    for (short half_tile = 0; half_tile < short(tile_cols / 16); ++half_tile) {
        if (OUT != O && col0 + 16 * half_tile + fn >= OUT) continue;
        // Reference tables store a single row per 16 by 16 block of rows.
        const uint stride = TABLE ? blocks * rows * W : S;
        ulong offset = (ulong(batch) * stride + v) * OUT + col0 + 16 * half_tile + fn;
        short tile_index = half_tile == 2 ? 4 + i / 2 : (i / 2) * 2 + half_tile;
        for (short j = 0; j < 4; ++j) {
            float value = sums[tile_index][(i % 2) * 4 + j];
            if (ADD_SKIP) value += right[offset + j];
            else if (PARTS == 1 && !TABLE && (!BRANCH || W == 32))
                value += bias[col0 + 16 * half_tile + fn + j];
            out[offset + j] = value;
        }
    }
}
"""


# The eight SIMD groups have written exactly 256 consecutive voxels.
# Keep each channel's additions in spatial order to match instance normalization.
_SUMS = r"""
threadgroup_barrier(mem_flags::mem_device);
if (sg == 0) {
    const uint c = col0 + lane;
    const ulong start = ulong(batch) * S + output_row;
    float offset = shift[c], sum = 0.0f;
    #pragma clang loop unroll_count(8)
    for (uint i = 0; i < 256; ++i)
        sum += out[(start + i) * O + c] + offset;
    raw[(start / 256) * O + c] = sum;
}
"""


@lru_cache(maxsize=4)
def _match_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="medmlx_match_conv_rows", input_names=["src"], output_names=["marks"], source=_MATCH,
    )


@lru_cache(maxsize=8)
def _kernel(
    mx: MlxRuntime, *, partials: bool = False, branch: bool = False, normalized: bool = False,
    affine: bool = False,
) -> MetalKernel:
    names = [
        "left", "right", "left_weight", "right_weight", "bias", "marks", "table", "finite_filter",
    ]
    if branch:
        return mx.fast.metal_kernel(
            name="medmlx_nax_skip_and_downsample", input_names=[*names, "down_weight"],
            output_names=["out", "down"], source=_DOWNSAMPLE + _SOURCE,
            header=NAX_MMA_HEADER + _STRIDE_HEADER,
        )
    name = "medmlx_nax_conv_sums" if partials else "medmlx_nax_dual_conv3d"
    if partials:
        names.append("shift")
    header = NAX_MMA_HEADER
    if normalized:
        names.extend(("means", "scales", "shifts", "offsets", "slope"))
        header += "\n#define NORMALIZE_INPUT 1\n"
        name += "_normalized"
    elif affine:
        names.extend(("affine", "slope"))
        header += "\n#define APPLY_AFFINE 1\n"
        name += "_affine"
    return mx.fast.metal_kernel(
        name=name, input_names=names,
        output_names=["out", "raw"] if partials else ["out"],
        source=_SOURCE + _SUMS if partials else _SOURCE,
        header=header,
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
    channels = left.shape[-1]
    rows = 27 * channels * (1 if compute_fp16 else 2)
    if (
        channels % 16 or left_weight.ndim != 2 or right_weight.shape != left_weight.shape
        or left_weight.shape[0] != rows or not left_weight.shape[1] or left_weight.shape[1] % 32
        or left_weight.dtype != mx.float16 or right_weight.dtype != mx.float16
    ):
        raise ValueError("dual convolution requires aligned packed 3x3x3 filters")
    return _direct(left, right, left_weight, right_weight, None, compute_fp16, mx)[0]


def direct_conv3d(
    x: array, packed: array, bias: array, mx: MlxRuntime, *,
    affine: tuple[array, array] | None = None,
) -> array:
    """Apply one prevalidated FP32 filter without materializing a padded input."""
    return _direct(x, x, packed, packed, bias, False, mx, affine=affine)[0]


def supports_nax_sums(shape: tuple[int, ...]) -> bool:
    """Require complete 256-voxel partitions so all SIMD groups reach the barrier."""
    if len(shape) != 5 or min(shape) < 1 or shape[-1] not in (32, 64):
        return False
    _, depth, height, width, _ = shape
    spatial = depth * height * width
    return spatial < 2**32 and spatial % 256 == 0


def nax_conv3d_with_sums(
    x: array, packed: array, shift: array, *, skip: tuple[array, array] | None = None,
    activation: NaxActivation | None = None, reuse_rows: bool = True, mx: MlxRuntime,
) -> tuple[array, array]:
    """Return unbiased NDHWC features and ordered sums of 256 biased voxels per channel.

    The optional skip supplies a second input and packed filter. As in the
    decoder, each convolution rounds independently before the two are added.
    A single input can instead supply the preceding normalization parameters.
    The kernel applies them before the split into high and low parts.
    Disable row matching for dense decoder inputs.
    """
    right, right_weight = (x, packed) if skip is None else skip
    if not supports_nax_sums(x.shape):
        raise ValueError("expected complete spatial partitions and 32 or 64 channels")
    batch, channels = x.shape[0], x.shape[-1]
    if (
        right.shape != x.shape
        or x.dtype != mx.float32 or right.dtype != mx.float32
        or packed.shape != (2 * 27 * channels, channels) or right_weight.shape != packed.shape
        or packed.dtype != mx.float16 or right_weight.dtype != mx.float16
        or shift.shape != (channels,) or shift.dtype != mx.float32
    ):
        raise ValueError("expected matching FP32 features, packed split filters and FP32 offsets")
    if activation is not None and (
        skip is not None or activation.mean.shape != (batch, channels)
        or activation.scale.shape != (batch, channels)
        or activation.bias.shape != (channels,) or activation.offsets.shape != (channels,)
        or activation.slope.shape != (1,) or any(v.dtype != mx.float32 for v in activation)
    ):
        raise ValueError("expected one input, per-sample FP32 statistics and one slope")
    bias = mx.zeros((channels,), dtype=mx.float32) if skip is None else None
    values, raw = _direct(
        x, right, packed, right_weight, bias, False, mx, shift=shift, activation=activation,
        reuse_rows=reuse_rows,
    )
    return values, raw


SKIP_SHAPES = tuple(
    (batch, width, width, width, channels)
    for batch in (1, 2, 4)
    for width, channels in ((128, 32), (64, 64), (32, 128))
)


def _check_skip(x: array, packed: array, mx: MlxRuntime) -> None:
    if x.shape not in SKIP_SHAPES or x.dtype != mx.float32:
        raise ValueError("expected FP32 skip volumes at a supported resolution")
    c = x.shape[-1]
    if packed.shape != (2 * 27 * c, c) or packed.dtype != mx.float16:
        raise ValueError("expected a packed split 3x3x3 filter for the skip volume")


def nax_skip_and_downsample(
    x: array, skip_weight: array, down_weight: array, *, mx: MlxRuntime,
) -> tuple[array, array]:
    """Compute the decoder skip and stride-two encoder convolution on separate SIMD groups."""
    _check_skip(x, skip_weight, mx)
    c = x.shape[-1]
    if down_weight.shape != (2 * c, 3, 3, 3, c) or down_weight.dtype != mx.float32:
        raise ValueError("expected a stride-two FP32 filter doubling the channel count")
    blocks = mx.reshape(down_weight, (2 * c, 27, c // 16, 16))
    weights = mx.contiguous(mx.transpose(blocks, (2, 1, 3, 0)))
    skip, down = _direct(
        x, x, skip_weight, skip_weight, mx.zeros((c,), dtype=mx.float32), False, mx,
        down_weight=weights,
    )
    return skip, down


def nax_add_projected_skip(
    x: array, packed: array, skip: array, *, mx: MlxRuntime, shift: array | None = None,
) -> tuple[array, array | None]:
    """Add an already convolved skip, optionally collecting ordered normalization sums."""
    _check_skip(x, packed, mx)
    if x.shape[-1] == 128 or skip.shape != x.shape or skip.dtype != mx.float32:
        raise ValueError("expected matching FP32 volumes with 32 or 64 channels")
    if shift is not None and (
        x.shape[-1] != 32 or shift.shape != (32,) or shift.dtype != mx.float32
    ):
        raise ValueError("ordered sums require 32 channels with FP32 offsets")
    result = _direct(x, skip, packed, packed, None, False, mx, shift=shift, add_skip=True)
    return result[0], result[1] if shift is not None else None


def _direct(
    left: array, right: array, left_weight: array, right_weight: array,
    bias: array | None, compute_fp16: bool, mx: MlxRuntime, *, shift: array | None = None,
    down_weight: array | None = None, add_skip: bool = False,
    activation: NaxActivation | None = None, reuse_rows: bool = True,
    affine: tuple[array, array] | None = None,
) -> list[array]:
    """Specialize at compile time so unused input slots never load data."""
    require_nax(mx, "medmlx_core.nax_dual_conv")
    batch, depth, height, width, channels = left.shape
    outputs = left_weight.shape[1]
    out_channels = outputs if bias is None else bias.shape[-1]
    aligned = width % 32 == 0
    mri = (
        (batch, depth, height, width) == (1, 128, 160, 112)
        and channels == outputs == 32 and not compute_fp16
    )
    simdgroups = 8 if shift is not None else (2 if aligned else 4)
    rows_per_group = 32 * simdgroups
    tiles = (depth * height * width + rows_per_group - 1) // rows_per_group
    # These two high-resolution stages have enough repeated background to
    # amortize a row comparison. Each block contributes one row to the table.
    high_res = (
        affine is None and not compute_fp16 and batch in (1, 2, 4)
        and depth == height == width
        and channels == outputs
        and (width, channels) in ((128, 32), (64, 64))
    )
    # A 24-channel slab includes a depth halo. Its partial last block gets
    # its own reference row, never one from the following sample.
    tiled = (
        ((shift is not None and depth % 16 == 0) or (channels == 24 and depth >= 16))
        and batch in (1, 2, 4) and aligned and height % 16 == 0
        and batch * depth * height * width * channels < 2**32
    )
    # On 96-cube CT windows the affine is constant across each sample.
    # Match before applying it and use the same affine in the reference pass.
    affine_window = (
        affine is not None and batch <= 4 and depth == height == width == 96
        and channels == outputs and channels in (32, 48)
    )
    reuse = (high_res or tiled or affine_window) and reuse_rows and not add_skip
    # Only single-filter cubes omit entire padding planes.
    cube = width if down_weight is not None or (high_res and (bias is not None or add_skip)) else 0
    finite = mx.reshape(mx.all(mx.isfinite(left_weight)), (1,)) if cube else right
    extra = list(activation or affine or ())
    marks = table = right
    tile_cols = 48 if outputs == 48 else 32
    if reuse:
        rows = ((depth + 15) // 16) * (height // 16)
        # Keep the qualified cube geometry. Other reference tables need no
        # 256-voxel reduction and may have just 49 rows of 128 voxels.
        table_groups = simdgroups if high_res else (2 if rows * width % 64 == 0 else 1)
        table_threads = 32 * table_groups
        nmarks = rows * (width // 32) * 18 * 18
        marks = _match_kernel(mx)(
            inputs=[right], template=[("D", depth), ("H", height), ("W", width), ("C", channels)],
            grid=(nmarks * 32, 1, batch), threadgroup=(128, 1, 1),
            output_shapes=[(batch, nmarks)], output_dtypes=[mx.uint32],
        )[0]
        table = _kernel(mx, normalized=activation is not None, affine=affine is not None)(
            inputs=[right, right, right_weight, right_weight, right, marks, right, right, *extra],
            template=[
                ("C", channels), ("O", outputs), ("EXACT", True), ("SG", table_groups),
                ("ALIGNED", True), ("PARTS", 1), ("TABLE", True), ("REUSE", False),
                ("MRI", False), ("BRANCH", False), ("WIDTH", 0),
                ("ADD_SKIP", False), ("OUT", outputs),
            ],
            grid=(outputs // tile_cols * table_threads, rows * width // table_threads, batch),
            threadgroup=(table_threads, 1, 1),
            output_shapes=[(batch, rows, width, outputs)], output_dtypes=[mx.float32],
        )[0]
    inputs = [
        left, right, left_weight, right_weight, left if bias is None else bias,
        marks, table, finite,
    ]
    shapes: list[tuple[int, ...]] = [(batch, depth, height, width, out_channels)]
    if shift is not None:
        inputs.append(shift)
        shapes.append((batch, tiles, outputs, 1))
    grid = (outputs // tile_cols * rows_per_group, tiles, batch)
    threads = rows_per_group
    if down_weight is not None:
        inputs.append(down_weight)
        shapes.append((batch, depth // 2, height // 2, width // 2, 2 * channels))
        groups = depth * height * width // 32 * (channels // 32)
        grid = (groups // 4 * 5 * 32, 1, batch)
        threads = 128
    return _kernel(
        mx, partials=shift is not None, branch=down_weight is not None,
        normalized=activation is not None, affine=affine is not None,
    )(
        inputs=[*inputs, *extra],
        template=[
            ("C", channels), ("O", outputs), ("EXACT", not compute_fp16),
            ("SG", simdgroups), ("ALIGNED", aligned),
            ("PARTS", 2 if bias is None and not add_skip else 1),
            ("TABLE", False), ("REUSE", reuse),
            ("MRI", mri),
            ("BRANCH", down_weight is not None), ("WIDTH", cube),
            ("ADD_SKIP", add_skip), ("OUT", out_channels),
        ],
        grid=grid, threadgroup=(threads, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
    )
