"""Slabbed Metal sampling of MONAI affine grids, with reference rounding at ties."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from medmlx_core.compensated import DOUBLE_FLOAT_METAL_HEADER
from medmlx_core.geometry import linspace_from_neg_one
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import (
    Coordinates,
    Float32Array,
    Float64Array,
    GridArithmetic,
    Mode,
    ResamplePlan,
    Shape3,
    SourceSoftmax,
    channel_argmax,
    resample_plan,
    resolve_sample_rounding,
)
from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array


@cache
def _runtime() -> MlxRuntime:
    return import_mlx()


_SAMPLE = """
uint i = thread_position_in_grid.x;
uint count = dims[0] * dims[1] * dims[2];
uint voxel = i % count;
uint pos[3] = {voxel / (dims[1] * dims[2]), (voxel / dims[2]) % dims[1], voxel % dims[2]};
int low[3];
float2 frac[3];
float grid_error = 0;
bool uncertain_grid = false;
for (int a = 0; a < 3; ++a) {
    uint k = dims[3 + a] + (SEPARABLE ? pos[a] : voxel);
    low[a] = as_type<int>(coords[4 * k]) - int(dims[6 + a]);
    float e = coords[4 * k + 3];
    grid_error += abs(e);
    uncertain_grid |= e < 0;
    frac[a] = float2(coords[4 * k + 1], coords[4 * k + 2]);
}
if (uncertain_grid) {
    out[i] = NAN;
    return;
}
size_t plane = size_t(src_shape[2]) * src_shape[3];
size_t stride = plane * src_shape[1];
if (NEAREST) {
    size_t k = size_t(low[0]) * plane + size_t(low[1]) * src_shape[3] + low[2];
    if (!LABELS) {
        out[i] = src[(i / count) * stride + k];
        return;
    }
    uint winner = 0, best = 0;
    bool had_nan = false;
    for (int c = 0; c < src_shape[0]; ++c) {
        uint bits = as_type<uint>(src[c * stride + k]);
        bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
        if ((bits & 0x7fffffffu) == 0)
            bits = 0;
        uint key = (bits >> 31) ? ~bits : bits ^ 0x80000000u;
        if (!had_nan && (c == 0 || nan || key > best)) {
            best = key;
            winner = c;
            had_nan = nan;
        }
    }
    out[i] = float(winner);
    return;
}
if (CONSENSUS) {
    // Separable grids are border-clipped. At the final index the high
    // corner has zero weight, so test the low corner again.
    float label = -1;
    bool agree = true;
    for (int j = 0; j < 8; ++j) {
        int z = min(low[0] + (j >> 2), src_shape[1] - 1);
        int y = min(low[1] + ((j >> 1) & 1), src_shape[2] - 1);
        int x = min(low[2] + (j & 1), src_shape[3] - 1);
        float v = choices[z * plane + y * src_shape[3] + x];
        if (j == 0) label = v;
        agree &= v == label;
    }
    if (agree && label >= 0) {
        out[i] = label;
        return;
    }
}
float2 weights[8];
size_t offsets[8];
float peaks[8], sums[8];
bool inside[8];
for (int j = 0; j < 8; ++j) {
    int z = j >> 2, y = (j >> 1) & 1, x = j & 1;
    inside[j] =
        low[0] + z >= 0 && low[0] + z < src_shape[1] && low[1] + y >= 0
        && low[1] + y < src_shape[2] && low[2] + x >= 0 && low[2] + x < src_shape[3];
    if (!inside[j])
        continue;
    offsets[j] =
        (size_t(low[0] + z) * src_shape[2] + low[1] + y) * src_shape[3] + low[2] + x;
    float2 one(1, 0);
    weights[j] = ds_mul(
        ds_mul(x ? frac[2] : ds_sub(one, frac[2]), y ? frac[1] : ds_sub(one, frac[1])),
        z ? frac[0] : ds_sub(one, frac[0]));
    if (SOFTMAX) {
        float peak = -INFINITY;
        for (int c = 0; c < src_shape[0]; ++c)
            peak = max(peak, src[c * stride + offsets[j]]);
        peaks[j] = peak;
        float sum = 0;
        for (int c = 0; c < src_shape[0]; ++c)
            sum += exp(src[c * stride + offsets[j]] - peak);
        sums[j] = sum;
    }
}
int begin = LABELS ? 0 : i / count;
int end = LABELS ? src_shape[0] : begin + 1;
float best = -INFINITY, runner = -INFINITY, best_err = 0, runner_hi = -INFINITY;
float runner_err = 0;
int winner = 0;
bool uncertain = false;
for (int c = begin; c < end; ++c) {
    float2 acc(0, 0);
    float bound = 0;
    bool ch_sub = false;
    for (int j = 0; j < 8; ++j) {
        if (!inside[j])
            continue;
        float v = src[c * stride + offsets[j]];
        if (SOFTMAX)
            v = exp(v - peaks[j]) / sums[j];
        bound = max(bound, abs(v));
        // Metal flushes subnormal operands; preserve them through the reference lane.
        uint bits = as_type<uint>(v) & 0x7fffffffu;
        bool is_sub = bits != 0 && bits < 0x00800000u;
        ch_sub |= is_sub;
        if (!LABELS || SOFTMAX)
            uncertain |= is_sub;
        acc = ds_add(acc, ds_mul(float2(v, 0), weights[j]));
    }
    float v = acc.x;
    uncertain |= !isfinite(v);
    if (!LABELS) {
        if (!SOFTMAX && (bound > 0 || ch_sub)) {
            // Each two-word product/sum has O(u^2) error (u=2^-24).
            // Include binary64 reference rounding and Metal's flush-to-zero range.
            float err = max(bound * (0x1p-40f + 2.1f * grid_error), 0x1p-119f);
            float direction = acc.y < 0 ? -INFINITY : INFINITY;
            float half_ulp = abs(nextafter(v, direction) - v) * 0.5f;
            uncertain |= half_ulp - abs(acc.y) <= err;
        }
        out[i] = uncertain ? NAN : v;
        return;
    }
    if (SOFTMAX) {
        if (v > best) {
            runner = best;
            best = v;
            winner = c;
        } else
            runner = max(runner, v);
    } else {
        float ch_err = 0.0f;
        if (bound > 0 || ch_sub) {
            float err = max(bound * (0x1p-40f + 2.1f * grid_error), 0x1p-119f);
            float ulp = abs(nextafter(v, v >= 0 ? INFINITY : -INFINITY) - v);
            ch_err = 2.0f * (ulp + abs(acc.y) + err);
        }
        if (c == begin || v > best) {
            if (c != begin) {
                float cand_hi = best + best_err;
                if (cand_hi > runner_hi) {
                    runner_hi = cand_hi;
                    runner_err = best_err;
                } else if (cand_hi == runner_hi) {
                    runner_err = max(runner_err, best_err);
                }
            }
            best = v;
            best_err = ch_err;
            winner = c;
        } else {
            float cand_hi = v + ch_err;
            if (cand_hi > runner_hi) {
                runner_hi = cand_hi;
                runner_err = ch_err;
            } else if (cand_hi == runner_hi) {
                runner_err = max(runner_err, ch_err);
            }
        }
    }
}
// exp and the sequential float32 channel sum can round differently on the CPU.
// Only decide on Metal when both probability intervals establish the same winner.
if (SOFTMAX)
    uncertain |= best - runner <= (16.f + 4.f * src_shape[0]) * 0x1p-23f + 4.f * grid_error;
else if (end - begin > 1 && !(best_err == 0.0f && runner_err == 0.0f && best == runner_hi))
    uncertain |= best - best_err <= runner_hi;
out[i] = uncertain ? NAN : float(winner);
"""


@cache
def _kernel() -> MetalKernel:
    return _runtime().fast.metal_kernel(
        name="medmlx_affine_sample",
        input_names=["src", "coords", "dims", "choices"],
        output_names=["out"],
        header=DOUBLE_FLOAT_METAL_HEADER,
        source=_SAMPLE,
    )


@cache
def _affine_kernel() -> MetalKernel:
    """Generate an oblique grid from three base axes and the normalized 3x4 affine."""
    return _runtime().fast.metal_kernel(
        name="medmlx_oblique_grid",
        input_names=["terms", "bounds", "params", "exact_axis"],
        output_names=["packed"],
        source="""
        uint i = thread_position_in_grid.x;
        uint n = params[0] * params[1] * params[2], axis = i / n, voxel = i % n;
        uint pos[3] = {voxel / (params[1] * params[2]) + params[3],
                       (voxel / params[2]) % params[1] + params[4], voxel % params[2] + params[5]};
        uint independent = params[12 + axis];
        if (independent < 3) {
            uint k = params[15 + axis] + pos[independent];
            for (int j = 0; j < 4; ++j)
                packed[4 * i + j] = exact_axis[4 * k + j];
            return;
        }
        int bits = params[18 + axis];
        if (!bits) {
            packed[4 * i + 3] = -1;
            packed[4 * i] = packed[4 * i + 1] = packed[4 * i + 2] = 0;
            return;
        }
        long q = 0;
        for (int j = 0; j < 3; ++j)
            q += terms[axis * terms_shape[1] + params[6 + j] + pos[j]];
        long unit = 1L << bits, limit = long(params[9 + axis] - 1) * unit, radius = bounds[axis];
        int lo = 0;
        float2 frac(0);
        float error = 0;
        if (q < -radius || q > limit + radius || limit == 0) {
            lo = q > 0 ? params[9 + axis] - 1 : 0;
        } else {
            q = clamp(q, 0L, limit);
            lo = int(q >> bits);
            long residual = q & (unit - 1);
            if (NEAREST) {
                if (abs(residual - unit / 2) <= radius)
                    error = -1;
                lo += int(residual > unit / 2 || (residual == unit / 2 && (lo & 1)));
            } else {
                float high = float(residual);
                frac = ldexp(float2(high, float(residual - long(high))), int2(-bits));
                error = ldexp(float(radius), -bits);
                if (radius > 0 && min(residual, unit - residual) <= radius)
                    error = -1;
            }
        }
        packed[4 * i] = as_type<float>(lo);
        packed[4 * i + 1] = frac.x;
        packed[4 * i + 2] = frac.y;
        packed[4 * i + 3] = error;
        """,
    )


class _ObliqueGrid:
    """Evaluate affine coordinates on Metal and identify ambiguous rounding boundaries."""

    def __init__(self, plan: ResamplePlan, nearest: bool) -> None:
        mx = _runtime()
        self.plan = plan
        self.nearest = nearest
        base = [linspace_from_neg_one(n) for n in plan.out_shape]
        self.offsets = [0, base[0].size, base[0].size + base[1].size]
        # Each affine row is a sum of three one-dimensional tables in voxel units.
        # Fixed-point addition preserves cancellation on Metal. The radius includes
        # binary64 rounding in these tables and in both recorded grid conventions.
        theta = plan.theta[::-1, [2, 1, 0, 3]]
        terms = np.zeros((3, sum(plan.out_shape)), dtype=np.int64)
        radii = np.zeros(3, dtype=np.int64)
        self.bits: list[int] = []
        for axis, row in enumerate(theta):
            size = plan.in_shape[axis]
            magnitude = float((np.abs(row).sum() + 2) * size)
            bits = min(52, 60 - math.frexp(magnitude)[1]) if math.isfinite(magnitude) else 0
            self.bits.append(max(0, bits))
            if bits <= 0:
                continue
            contributions = [(v * row[j]) * (size * 0.5) for j, v in enumerate(base)]
            contributions[0] += ((row[3] + 1) * size - 1) * 0.5
            terms[axis] = np.rint(np.ldexp(np.concatenate(contributions), bits)).astype(np.int64)
            radii[axis] = math.ceil(math.ldexp(magnitude, bits - 48)) + 2
        self.terms = mx.array(terms)
        self.radii = mx.array(radii)
        self.independent: list[int] = []
        self.exact_offsets: list[int] = []
        tables: list[Float32Array] = []
        offset = 0
        for axis, row in enumerate(theta):
            used = np.flatnonzero(row[:3])
            varying = int(used[0]) if used.size == 1 else 3
            self.independent.append(varying)
            self.exact_offsets.append(offset)
            if varying < 3:
                # Preserve one-axis half ties and integers even when other rows are oblique.
                positions = [np.zeros(1, dtype=np.int64) for _ in range(3)]
                positions[varying] = np.arange(plan.out_shape[varying], dtype=np.int64)
                vector = plan.source_indices(*positions)[axis]
                table = _pack(vector, nearest)
                tables.append(table)
                offset += vector.size
        self.exact = mx.array(np.concatenate(tables) if tables else np.zeros(1, np.float32))

    def coordinates(self, origin: Shape3, shape: Shape3) -> array:
        mx = _runtime()
        params = [
            *shape,
            *origin,
            *self.offsets,
            *self.plan.in_shape,
            *self.independent,
            *self.exact_offsets,
            *self.bits,
        ]
        count = math.prod(shape)
        packed = _affine_kernel()(
            inputs=[self.terms, self.radii, mx.array(params, dtype=mx.uint32), self.exact],
            template=[("NEAREST", self.nearest)],
            grid=(3 * count, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(3 * count, 4)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
        active_axes = [ax for ax, bits in enumerate(self.bits) if bits > 0]
        if active_axes and bool(
            mx.any(mx.reshape(packed, (3, count, 4))[mx.array(active_axes), :, 3] < 0).item()
        ):
            packed_np = np.array(packed, dtype=np.float32, copy=True)
            del packed
            bad_mask = (packed_np[:, 3] < 0).reshape(3, count)
            voxels = np.flatnonzero(bad_mask[active_axes].any(axis=0))
            if voxels.size > 0:
                hw = shape[1] * shape[2]
                exact = self.plan.source_indices(
                    voxels // hw + origin[0],
                    (voxels // shape[2]) % shape[1] + origin[1],
                    voxels % shape[2] + origin[2],
                )
                for ax in active_axes:
                    ax_sel = bad_mask[ax, voxels] & np.isfinite(exact[ax])
                    if ax_sel.any():
                        packed_np[ax * count + voxels[ax_sel]] = _pack(
                            exact[ax][ax_sel], self.nearest
                        )
                del exact
            del bad_mask, voxels
            return mx.array(packed_np)
        return packed


def _tiles(
    plan: ResamplePlan, origin: Shape3, shape: Shape3, channels: int, source_limit: int
) -> Iterator[tuple[Shape3, Shape3, tuple[slice, ...]]]:
    """Bound source residency even when the output depth axis spans the input width."""
    ends = [np.array([a, a + n - 1]) for a, n in zip(origin, shape, strict=True)]
    corners = plan.source_indices(
        ends[0][:, None, None], ends[1][None, :, None], ends[2][None, None, :]
    )
    # An affine reaches its extrema at corners. One extra voxel on each side covers
    # rounding near integers and the high interpolation corner.
    box = tuple(
        slice(max(0, int(c.min()) - 1), min(n, int(c.max()) + 3))
        for c, n in zip(corners, plan.in_shape, strict=True)
    )
    source_values = channels * math.prod(s.stop - s.start for s in box)
    axis = int(np.argmax(shape))
    if (source_values <= source_limit and math.prod(shape) <= 1 << 19) or shape[axis] == 1:
        yield origin, shape, box
        return
    n = shape[axis] // 2
    for offset, length in ((0, n), (n, shape[axis] - n)):
        pos = list(origin)
        size = list(shape)
        pos[axis] += offset
        size[axis] = length
        yield from _tiles(
            plan, (pos[0], pos[1], pos[2]), (size[0], size[1], size[2]), channels, source_limit
        )


def _pack(index: Float64Array, nearest: bool) -> Float32Array:
    """Split the fractional index after flooring the reference binary64 coordinate."""
    lower = np.floor(index)
    fraction = index - lower
    packed = np.empty((index.size, 4), dtype=np.float32)
    packed[:, 0] = (np.rint(index) if nearest else lower).astype(np.int32).view(np.float32)
    packed[:, 1] = fraction
    packed[:, 2] = fraction - packed[:, 1]
    packed[:, 3] = 0
    return packed


def sample_volume(
    data: Float32Array,
    plan: ResamplePlan,
    *,
    mode: Mode = "bilinear",
    argmax: bool = False,
    softmax: SourceSoftmax | None = None,
) -> Float32Array:
    """Return sampled CDHW values or first-maximum labels on the host.

    For fused restoration, supply the bundle's source softmax for ambiguous winners.
    Source planes are bounded by slab. For softmax labels, overlap two
    half-sized source slabs so the next upload can proceed during sampling.
    """
    if (
        data.dtype != np.float32
        or data.ndim != 4
        or data.shape[0] == 0
        or data.shape[1:] != plan.in_shape
    ):
        raise ValueError("Metal resampling requires float32 CDHW data matching the plan")
    if mode not in ("nearest", "bilinear") or (softmax and (not argmax or mode != "bilinear")):
        raise ValueError("Fused softmax requires trilinear label restoration")
    mx = _runtime()
    depth, height, width = plan.out_shape
    channels = 1 if argmax else data.shape[0]
    output = np.empty((channels, depth, height, width), dtype=np.float32)
    axes = plan.axis_indices() if plan.separable else None
    consensus = axes is not None and softmax is not None and data.shape[0] <= 128
    source_limit = (1 << 23) if consensus else (1 << 24)
    # Limit output work and the input range for typical monotone acquisition grids.
    step = max(
        1,
        min(
            depth,
            (1 << 21) // (channels * height * width),
            source_limit // (data.shape[0] * data.shape[2] * data.shape[3]),
        ),
    )
    nearest = mode == "nearest"
    grid = _ObliqueGrid(plan, nearest) if axes is None else None

    def blocks() -> Iterator[tuple[Shape3, Shape3, tuple[slice, ...]]]:
        if axes is None:
            yield from _tiles(plan, (0, 0, 0), plan.out_shape, data.shape[0], source_limit)
            return
        for start in range(0, depth, step):
            length = min(step, depth - start)
            z = axes[0][start : start + length]
            box = (
                slice(int(z.min()), min(int(z.max()) + 2, data.shape[1])),
                slice(0, data.shape[2]),
                slice(0, data.shape[3]),
            )
            shape = (length, height, width)
            n_values = (box[0].stop - box[0].start) * math.prod(data.shape[2:]) * data.shape[0]
            if n_values > source_limit:
                yield from _tiles(plan, (start, 0, 0), shape, data.shape[0], source_limit)
            else:
                yield (start, 0, 0), shape, box

    def finish(
        result: array, origin: Shape3, slices: tuple[slice, ...], coords: Coordinates | None,
    ) -> None:
        # The Metal view is read-only. Repair ambiguous lanes in the final writable slab.
        slab = output[:, *slices]
        slab[...] = np.asarray(result)
        if not nearest or grid is not None:
            with np.errstate(invalid="ignore", over="ignore"):
                resolve_sample_rounding(slab, data, plan, coords, origin, mode, argmax, softmax)

    pending: tuple[array, Shape3, tuple[slice, ...], Coordinates | None] | None = None
    for origin, size, box in blocks():
        slices = tuple(slice(a, a + n) for a, n in zip(origin, size, strict=True))
        coords: Coordinates | None = None
        if grid is not None:
            packed = grid.coordinates(origin, size)
            count = math.prod(size)
            offsets = [0, count, 2 * count]
        else:
            assert axes is not None
            coords = (axes[0][slices[0]], axes[1][slices[1]], axes[2][slices[2]])
            packed = mx.array(_pack(np.concatenate(coords), nearest))
            offsets = [0, coords[0].size, coords[0].size + coords[1].size]
        # Share the packed host slab on unified memory. Passing the strided
        # view directly can map the full gap between successive channels.
        source = mx.asarray(np.ascontiguousarray(data[:, *box]))
        choices = _source_labels(source, corners=True) if consensus else source
        dims = [*size, *offsets, *(s.start for s in box)]
        shape = (channels, *size)
        result = _kernel()(
            inputs=[source, packed, mx.array(dims, dtype=mx.uint32), choices],
            template=[
                ("SEPARABLE", axes is not None),
                ("NEAREST", nearest),
                ("LABELS", argmax),
                ("SOFTMAX", softmax is not None),
                ("CONSENSUS", consensus),
            ],
            grid=(math.prod(shape), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
        if consensus:
            mx.async_eval(result)
            if pending is not None:
                finish(*pending)
            pending = (result, origin, slices, coords)
        else:
            finish(result, origin, slices, coords)
        del result, source, packed, choices
    if pending is not None:
        finish(*pending)
    return output


@cache
def _identity_kernel() -> MetalKernel:
    return _runtime().fast.metal_kernel(
        name="medmlx_identity_softmax_labels",
        input_names=["src"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        size_t stride = size_t(src_shape[1]) * src_shape[2] * src_shape[3];
        float best = -INFINITY, runner = -INFINITY;
        int winner = 0;
        bool finite = true;
        for (int c = 0; c < src_shape[0]; ++c) {
            float v = src[c * stride + i];
            finite &= isfinite(v);
            if (v > best) {
                runner = best;
                best = v;
                winner = c;
            } else
                runner = max(runner, v);
        }
        // Division by the shared denominator can create a rounded tie. Resolve
        // close logits with the bundle exponential and its original channel order.
        // For at most 128 classes a logit lead above 1/8 guarantees a
        // probability lead of at least (1 - exp(-1/8)) / 128. A convex
        // combination preserves this lead if all corners have the same winner.
        float margin = CORNERS ? 0.125f : 0x1p-18f;
        out[i] = finite && best - runner > margin ? float(winner) : NAN;
        """,
    )


def _source_labels(source: array, *, corners: bool) -> array:
    mx = _runtime()
    spatial = source.shape[1:]
    return _identity_kernel()(
        inputs=[source],
        template=[("CORNERS", corners)],
        grid=(math.prod(spatial), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[spatial],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]


def _identity_labels(data: Float32Array, softmax: SourceSoftmax) -> Float32Array:
    mx = _runtime()
    channels, depth, height, width = data.shape
    result = np.empty((1, depth, height, width), np.float32)
    step = max(1, (1 << 24) // (channels * height * width))
    for start in range(0, depth, step):
        source = np.ascontiguousarray(data[:, start : start + step])
        labels = _source_labels(mx.asarray(source), corners=False)
        slab = result[0, start : start + step]
        slab[...] = np.asarray(labels)
        del labels
        bad = np.flatnonzero(np.isnan(slab))
        chunk = max(1, (1 << 17) // channels)
        for first in range(0, bad.size, chunk):
            ids = bad[first : first + chunk]
            values = source.reshape(channels, -1)[:, ids]
            slab.reshape(-1)[ids] = softmax(values, ids + start * height * width).argmax(axis=0)
        del source
    return result


def bundle_resample(
    data: Float32Array,
    src_affine: Float64Array,
    dst_affine: Float64Array,
    shape: Sequence[int],
    *,
    arithmetic: GridArithmetic,
    argmax: bool = False,
    softmax: SourceSoftmax | None = None,
) -> tuple[Float32Array, Float64Array]:
    """Sample using the bundle's recorded grid, reduction and float32 tie semantics."""
    if softmax is not None and not argmax:
        raise ValueError("Source softmax requires label restoration")
    plan = resample_plan(src_affine, dst_affine, data.shape[1:], shape, arithmetic=arithmetic)
    if plan is None:
        if softmax is None:
            return (channel_argmax(data) if argmax else data.astype(np.float32)), src_affine.copy()
        return _identity_labels(data, softmax), src_affine.copy()
    return sample_volume(data, plan, argmax=argmax, softmax=softmax), plan.affine


@cache
def _nearest_kernel() -> MetalKernel:
    return _runtime().fast.metal_kernel(
        name="medmlx_separable_nearest",
        input_names=["src", "z", "y", "x"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        uint col = x[i % x_shape[0]];
        uint row = y[(i / x_shape[0]) % y_shape[0]];
        uint plane = z[i / (size_t(x_shape[0]) * y_shape[0])];
        out[i] = src[(size_t(plane) * src_shape[1] + row) * src_shape[2] + col];
        """,
    )


def nearest_labels(
    labels: npt.NDArray[np.uint8],
    indices: Sequence[npt.NDArray[np.intp]],
) -> npt.NDArray[np.uint8]:
    """Gather an order-zero uint8 label grid using caller-rounded indices in storage order."""
    # The output is uint8, so a wider label dtype would wrap silently on assignment.
    if labels.dtype != np.uint8:
        raise ValueError(f"Nearest labels must have uint8 dtype; got {labels.dtype}")
    mx = _runtime()
    z, y, x = indices
    out = np.empty((z.size, y.size, x.size), dtype=np.uint8)
    if not out.size:
        return out
    if labels.ndim != 3 or any(
        v.ndim != 1 or v.min() < 0 or v.max() >= n
        for v, n in zip(indices, labels.shape, strict=True)
    ):
        raise ValueError("Nearest label indices must address the three source axes")
    rows, columns = (mx.array(v.astype(np.uint32)) for v in (y, x))
    source_planes = max(1, (1 << 24) // math.prod(labels.shape[1:]))
    step = max(1, min(source_planes, (1 << 24) // (y.size * x.size)))
    for start in range(0, z.size, step):
        slab = out[start : start + step]
        planes = z[start : start + step]
        lo, hi = int(planes.min()), int(planes.max()) + 1
        if hi - lo <= source_planes:
            source = labels[lo:hi]
            local = planes - lo
        else:
            # A large downsample or permuted selection may span most of the source.
            selected, local = np.unique(planes, return_inverse=True)
            source = labels[selected]
        device_source = mx.array(np.ascontiguousarray(source))
        sampled = _nearest_kernel()(
            inputs=[
                device_source,
                mx.array(local.astype(np.uint32)),
                rows,
                columns,
            ],
            grid=(slab.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[slab.shape],
            output_dtypes=[device_source.dtype],
            stream=mx.gpu,
        )[0]
        slab[...] = np.asarray(sampled)
        del sampled, device_source
    return out


@cache
def _covered_kernel() -> MetalKernel:
    return _runtime().fast.metal_kernel(
        name="medmlx_covered_plane_labels",
        input_names=["lower", "upper", "corners", "weights", "ids"],
        output_names=["labels"],
        source="""
        #pragma clang fp contract(off)
            uint i = thread_position_in_grid.x;
            size_t n = weights_shape[1];
            float w[8], denominator = 0;
            uint offsets[4];
            for (int k = 0; k < 4; ++k)
                offsets[k] = corners[k * n + i];
            bool uncertain = false;
            for (int k = 0; k < 8; ++k) {
                w[k] = weights[k * n + i];
                uint bits = as_type<uint>(w[k]) & 0x7fffffffu;
                uncertain |= bits != 0 && bits < 0x00800000u;
                denominator += w[k];
            }
            float best = -INFINITY, best_sum = 0, label = 0;
            for (int c = 0; c < ids_shape[0]; ++c) {
                size_t base = size_t(c) * lower_shape[1];
                float score = 0;
                for (int k = 0; k < 8; ++k) {
                    float value = k < 4 ? lower[base + offsets[k]] : upper[base + offsets[k - 4]];
                    // Preserve the separate float32 multiplication and addition of NumPy.
                    float term = value * w[k];
                    uint bits = as_type<uint>(value) & 0x7fffffffu;
                    uncertain |= (bits != 0 && bits < 0x00800000u) ||
                                 (value != 0 && w[k] != 0 && abs(term) < 0x1p-126f);
                    float added = score + term;
                    uncertain |= abs(added) < 0x1p-126f && score != -term;
                    score = added;
                }
                float v = precise::divide(score, denominator);
                uncertain |= !isfinite(v) || (score != 0 && abs(v) < 0x1p-126f);
                // The stored float32 quotients decide ties. Recheck distinct
                // numerators when the quotients are only a few ulps apart.
                uncertain |= isfinite(best) && score != best_sum &&
                             abs(v - best) <= max(abs(best),abs(v)) * 0x1p-20f;
                if (v > best) {
                    best = v;
                    best_sum = score;
                    label = ids[c];
                }
            }
            labels[i] = uncertain ? NAN : (best > 0 ? label : 0);
        """,
    )


class CoveredScorePair:
    """Two resident class-by-pixel planes for interpolation over covered corners."""

    def __init__(self, lower: Float32Array, upper: Float32Array, ids: Float32Array) -> None:
        if (
            lower.ndim != 2
            or upper.shape != lower.shape
            or ids.shape != (lower.shape[0],)
            or not lower.size
        ):
            raise ValueError("Score planes must be matching nonempty (classes, pixels) arrays")
        if lower.dtype != np.float32 or upper.dtype != np.float32 or ids.dtype != np.float32:
            raise ValueError("Score planes and class ids must have float32 dtype")
        mx = _runtime()
        self.lower = mx.array(lower)
        self.upper = mx.array(upper)
        self.ids = mx.array(ids)

    def labels(self, corners: npt.NDArray[np.uint32], weights: Float32Array) -> Float32Array:
        """First positive winner of the renormalized eight-corner float32 sum.

        Corners index four pixels in each plane. A zero weight excludes an uncovered
        neighbor. NaN marks a lane requiring host evaluation at the float32 range limits.
        """
        mx = _runtime()
        if (
            weights.ndim != 2
            or weights.shape[0] != 8
            or corners.shape != (4, weights.shape[1])
            or weights.dtype != np.float32
            or corners.dtype != np.uint32
            or int(corners.min(initial=0)) < 0
            or int(corners.max(initial=0)) >= self.lower.shape[1]
        ):
            raise ValueError(
                "Expected uint32 four-corner indices in range and float32 eight-corner weights"
            )
        size = weights.shape[1]
        if not size:
            return np.empty(0, dtype=np.float32)
        result = _covered_kernel()(
            inputs=[self.lower, self.upper, mx.array(corners), mx.array(weights), self.ids],
            grid=(size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(size,)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
        return np.array(result, dtype=np.float32)
