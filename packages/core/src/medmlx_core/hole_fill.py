"""Shared Metal 8-connected small-component selection and hole filling."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, cast

from medmlx_core.typing import IndexedUpdates, MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array as Array


_JOIN_HEADER = r"""
inline void medmlx_join_tiles(device atomic_uint* links, uint a, uint b) {
    // Zero marks a root. Complemented parent links let atomic_fetch_max keep the
    // smaller root index while resolving any displaced edge down the chain.
    while (a != b) {
        uint hi = max(a, b), lo = min(a, b);
        uint prior = atomic_fetch_max_explicit(links + hi, ~lo, memory_order_relaxed);
        if (!prior) break;
        a = ~prior;
        b = lo;
    }
}
"""

_JOIN_SOURCE = r"""
uint w = active_shape[2], h = active_shape[1];
uint bx = thread_position_in_grid.x, by = thread_position_in_grid.y;
uint z = thread_position_in_grid.z;
uint x = bx * 2, y = by * 2;
uint i = (z * h + y) * w + x;
bool tl = active[i];
bool tr = x + 1 < w && active[i + 1];
bool bl = y + 1 < h && active[i + w];
bool br = x + 1 < w && y + 1 < h && active[i + w + 1];
uint n = uint(tl) + uint(tr) + uint(bl) + uint(br);
if (!n) return;
uint bw = (w + 1) / 2;
uint t = (z * ((h + 1) / 2) + by) * bw + bx;
atomic_store_explicit(pop + t, n, memory_order_relaxed);

bool u0 = y && active[i - w];
bool u1 = y && x + 1 < w && active[i - w + 1];
if ((tl || tr) && (u0 || u1)) medmlx_join_tiles(links, t, t - bw);
if (tl && x && y && !u0 && active[i - w - 1]) medmlx_join_tiles(links, t, t - bw - 1);
if (tr && y && x + 2 < w && !u1 && active[i - w + 2]) medmlx_join_tiles(links, t, t - bw + 1);
if (x && (tl || bl)) {
    bool l0 = active[i - 1], l1 = y + 1 < h && active[i + w - 1];
    if ((l0 || l1) && !(l0 && u0 && (tl || tr))) medmlx_join_tiles(links, t, t - 1);
}
"""

_WALK_SOURCE = r"""
uint i = thread_position_in_grid.x;
uint p = i;
if (STEPS > 0) {
    for (int k = 0; k < STEPS; ++k) {
        uint edge = links[p];
        if (!edge) break;
        p = ~edge;
    }
    out[i] = p == i ? 0u : ~p;
} else {
    while (links[p] != 0) p = ~links[p];
    out[i] = p;
}
"""


@lru_cache(maxsize=4)
def _kernels(mx: MlxRuntime) -> tuple[MetalKernel, MetalKernel]:
    return (
        mx.fast.metal_kernel(
            name="medmlx_tile_components",
            input_names=["active"],
            output_names=["links", "pop"],
            atomic_outputs=True,
            header=_JOIN_HEADER,
            source=_JOIN_SOURCE,
        ),
        mx.fast.metal_kernel(
            name="medmlx_tile_roots",
            input_names=["links"],
            output_names=["out"],
            source=_WALK_SOURCE,
        ),
    )


def small_components(active: Array, max_area: int, *, mx: MlxRuntime) -> Array:
    """Select active pixels belonging to 8-connected regions of at most ``max_area`` pixels."""
    if active.dtype != mx.bool_ or active.ndim < 2:
        raise ValueError("Area filtering requires Boolean masks with shape (..., H, W)")
    if type(max_area) is not int or max_area < 0:
        raise ValueError(f"max_area must be a non-negative integer, got {max_area!r}")
    if not active.size:
        return active
    if int(active.size) >= 2**31:
        raise ValueError("Area filtering requires fewer than 2^31 pixels per batch")
    height, width = int(active.shape[-2]), int(active.shape[-1])
    planes = mx.reshape(active, (-1, height, width))
    rows, cols = (height + 1) // 2, (width + 1) // 2
    size = int(planes.shape[0]) * rows * cols
    join_tiles, walk_links = _kernels(mx)
    with mx.stream(mx.gpu):
        links, population = join_tiles(
            inputs=[planes],
            output_shapes=[(size,), (size,)],
            output_dtypes=[mx.uint32, mx.uint32],
            init_value=0,
            grid=(cols, rows, int(planes.shape[0])),
            threadgroup=(min(32, cols), min(8, rows), 1),
        )
        tg = (min(256, size), 1, 1)
        for steps in (8, 0):
            links = walk_links(
                inputs=[links],
                output_shapes=[(size,)],
                output_dtypes=[mx.uint32],
                template=[("STEPS", steps)],
                grid=(size, 1, 1),
                threadgroup=tg,
            )[0]
        indexed = cast(IndexedUpdates, mx.zeros((size,), dtype=mx.uint32).at)
        counts = indexed[links].add(population)
        tiles = mx.reshape(counts[links] <= max_area, (-1, rows, cols))
        selected = mx.repeat(mx.repeat(tiles, 2, axis=1), 2, axis=2)
        shape = tuple(int(s) for s in active.shape)
        return active & mx.reshape(selected[:, :height, :width], shape)


def fill_small_holes_fp32(
    scores: Array,
    max_area: int,
    *,
    fill_value: float = 0.1,
    mx: MlxRuntime,
) -> Array:
    """Fill 8-connected background components (``score <= 0``) up to ``max_area`` pixels.

    Uses IEEE 754 bit patterns so negative subnormals and signed zero are classified
    as background (matching host FP32 ``<= 0``) while positive subnormals and NaNs
    remain unchanged, and avoids fixed per-thread BFS stack limits via 2x2-tile
    union-find.
    """
    if scores.dtype != mx.float32 or scores.ndim < 2:
        raise ValueError("Metal hole filling requires FP32 scores with shape (..., H, W)")
    if type(max_area) is not int or max_area < 1:
        raise ValueError("Metal hole filling requires a positive integer max_area")
    if not math.isfinite(fill_value):
        raise ValueError(f"fill_value must be finite, got {fill_value!r}")
    if not 0 < int(scores.size) <= 2**31 - 1:
        raise ValueError("Metal hole filling requires a nonempty grid under 2^31 elements")
    with mx.stream(mx.gpu):
        contiguous = mx.contiguous(scores)
        bits = contiguous.view(mx.uint32)
        mag = bits & mx.array(0x7FFFFFFF, dtype=mx.uint32)
        background = (mag == 0) | (
            ((bits >> 31) != 0) & (mag <= mx.array(0x7F800000, dtype=mx.uint32))
        )
        small = small_components(background, max_area, mx=mx)
        return mx.where(small, mx.array(fill_value, dtype=mx.float32), contiguous)


__all__ = ["fill_small_holes_fp32", "small_components"]
