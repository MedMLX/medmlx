"""Ordered FP32 Metal slab blending, Metal label reduction, and async host export."""

from __future__ import annotations

import os
from collections.abc import Buffer, Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import Literal, Self, cast

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from medmlx_core.typing import IndexedUpdates, MetalKernel, MlxRuntime
from medmlx_core.volume_workspace import FloatArray, SlabSink, VolumeWorkspace

INVALID_LABEL = 65535
_FP32_COUNT_LIMIT = 1 << 24
_CHUNK_ADD_WORKERS = min(8, os.cpu_count() or 1)
_PARALLEL_CHUNK_BYTES = 1 << 20

_RUNTIME = cast(MlxRuntime, mx)
_eval = _RUNTIME.eval
_async_eval = _RUNTIME.async_eval

_REDUCE_LABEL_SOURCE = r"""
uint voxel = thread_position_in_grid.x;
ulong d_size = ulong(scores_shape[CHANNEL_AXIS == 0 ? 1 : 0]);
ulong c_size = ulong(scores_shape[CHANNEL_AXIS == 0 ? 0 : 1]);
ulong h_size = ulong(scores_shape[2]);
ulong w_size = ulong(scores_shape[3]);
ulong hw = h_size * w_size;
ulong voxels = d_size * hw;
if (ulong(voxel) >= voxels) return;

float cnt = counts[voxel];
if (!(cnt > 0.0f) || !metal::isfinite(cnt)) {
    labels[voxel] = uint16_t(65535);
    return;
}

ulong d_idx = ulong(voxel) / hw;
ulong hw_idx = ulong(voxel) % hw;
ulong base = (CHANNEL_AXIS == 0) ? (d_idx * hw + hw_idx) : (d_idx * c_size * hw + hw_idx);
ulong c_stride = (CHANNEL_AXIS == 0) ? (d_size * hw) : hw;

float best_val = 0.0f;
ulong best_c = 0;
for (ulong c = 0; c < c_size; ++c) {
    float val = scores[base + c * c_stride] / cnt;
    if (!metal::isfinite(val)) {
        labels[voxel] = uint16_t(65535);
        return;
    }
    if (c == 0 || val > best_val) {
        best_val = val;
        best_c = c;
    }
}
if (POSITIVE_ONLY && !(best_val > 0.0f)) {
    labels[voxel] = uint16_t(0);
} else {
    labels[voxel] = class_ids[best_c];
}
"""


_REDUCE_LABEL_CHUNK_SOURCE = r"""
uint voxel = thread_position_in_grid.x;
ulong d_size = ulong(scores_shape[CHANNEL_AXIS == 0 ? 1 : 0]);
ulong c_size = ulong(scores_shape[CHANNEL_AXIS == 0 ? 0 : 1]);
ulong h_size = ulong(scores_shape[2]);
ulong w_size = ulong(scores_shape[3]);
ulong hw = h_size * w_size;
ulong voxels = d_size * hw;
if (ulong(voxel) >= voxels) return;

float best_val = 0.0f;
uint16_t best_label = uint16_t(0);
if (!FIRST_CHUNK) {
    best_label = prev_labels[voxel];
    if (best_label == uint16_t(65535)) {
        out_vals[voxel] = 0.0f;
        out_labels[voxel] = uint16_t(65535);
        return;
    }
    best_val = prev_vals[voxel];
}

float cnt = counts[voxel];
if (!(cnt > 0.0f) || !metal::isfinite(cnt)) {
    out_vals[voxel] = 0.0f;
    out_labels[voxel] = uint16_t(65535);
    return;
}

ulong d_idx = ulong(voxel) / hw;
ulong hw_idx = ulong(voxel) % hw;
ulong base = (CHANNEL_AXIS == 0) ? (d_idx * hw + hw_idx) : (d_idx * c_size * hw + hw_idx);
ulong c_stride = (CHANNEL_AXIS == 0) ? (d_size * hw) : hw;

for (ulong c = 0; c < c_size; ++c) {
    float val = scores[base + c * c_stride] / cnt;
    if (!metal::isfinite(val)) {
        out_vals[voxel] = 0.0f;
        out_labels[voxel] = uint16_t(65535);
        return;
    }
    if ((FIRST_CHUNK && c == 0) || val > best_val) {
        best_val = val;
        best_label = class_ids[c];
    }
}
if (FINAL_CHUNK && POSITIVE_ONLY && !(best_val > 0.0f)) {
    best_label = uint16_t(0);
}
out_vals[voxel] = best_val;
out_labels[voxel] = best_label;
"""


@lru_cache(maxsize=1)
def _label_reduction_kernel() -> MetalKernel:
    return _RUNTIME.fast.metal_kernel(
        name="medmlx_reduce_label_slab",
        input_names=["scores", "counts", "class_ids"],
        output_names=["labels"],
        source=_REDUCE_LABEL_SOURCE,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _label_reduction_chunk_kernel() -> MetalKernel:
    return _RUNTIME.fast.metal_kernel(
        name="medmlx_reduce_label_slab_chunk",
        input_names=["scores", "counts", "class_ids", "prev_vals", "prev_labels"],
        output_names=["out_vals", "out_labels"],
        source=_REDUCE_LABEL_CHUNK_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def _prepare_label_reduction_inputs(
    scores: mx.array,
    counts: mx.array,
    class_ids: mx.array,
    channel_axis: Literal[0, 1],
) -> tuple[mx.array, int, int, int, int]:
    if scores.ndim != 4 or scores.dtype != mx.float32:
        raise ValueError("reduce_label_slab requires a 4D float32 scores array")
    if channel_axis not in (0, 1):
        raise ValueError("channel_axis must be 0 or 1")
    if counts.dtype != mx.float32:
        raise ValueError("reduce_label_slab requires float32 counts")
    if class_ids.ndim != 1 or class_ids.dtype != mx.uint16:
        raise ValueError("class_ids must be a 1D uint16 array")

    depth = int(scores.shape[1] if channel_axis == 0 else scores.shape[0])
    channels = int(scores.shape[0] if channel_axis == 0 else scores.shape[1])
    height, width = int(scores.shape[2]), int(scores.shape[3])
    if depth < 1 or channels < 1 or height < 1 or width < 1:
        raise ValueError("reduce_label_slab requires non-empty slab dimensions")
    if int(class_ids.shape[0]) != channels:
        raise ValueError("class_ids length must match the scores channel count")

    counts_3d = (
        mx.squeeze(counts, axis=1) if counts.ndim == 4 and int(counts.shape[1]) == 1 else counts
    )
    if counts_3d.shape != (depth, height, width):
        counts_3d = mx.broadcast_to(counts_3d, (depth, height, width))
    voxels = depth * height * width
    grid_x = ((voxels + 255) // 256) * 256
    return counts_3d, depth, height, width, grid_x


def reduce_label_slab(
    scores: mx.array,
    counts: mx.array,
    class_ids: mx.array,
    *,
    positive_only: bool = False,
    channel_axis: Literal[0, 1] = 1,
) -> mx.array:
    """Divide a 4D FP32 score slab by counts and reduce argmax/threshold to uint16 labels on Metal.

    Args:
        scores: Float32 4D array shaped ``(D, C, H, W)`` (``channel_axis=1``) or
            ``(C, D, H, W)`` (``channel_axis=0``).
        counts: Float32 coverage counts shaped ``(D, H, W)`` or broadcastable to it
            (including ``(D, 1, H, W)``).
        class_ids: 1D uint16 label IDs of length ``C``.
        positive_only: When ``True``, voxels whose maximum normalized score is ``<= 0``
            map to ``0`` (background) rather than ``class_ids[best_c]``.
        channel_axis: Channel axis in ``scores`` (``0`` or ``1``).

    Returns:
        Uint16 Metal array shaped ``(D, H, W)``; any non-finite normalized score or
        non-positive/non-finite count yields :data:`INVALID_LABEL` (``65535``).
    """
    counts_3d, depth, height, width, grid_x = _prepare_label_reduction_inputs(
        scores, counts, class_ids, channel_axis
    )
    return _label_reduction_kernel()(
        inputs=[scores, counts_3d, class_ids],
        template=[("CHANNEL_AXIS", channel_axis), ("POSITIVE_ONLY", positive_only)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(depth, height, width)],
        output_dtypes=[mx.uint16],
    )[0]


def _reduce_label_slab_chunk(
    scores: mx.array,
    counts: mx.array,
    class_ids: mx.array,
    *,
    best_vals: mx.array | None,
    best_labels: mx.array | None,
    is_final: bool,
    positive_only: bool = False,
    channel_axis: Literal[0, 1] = 0,
) -> tuple[mx.array, mx.array]:
    """Advance a running Metal argmax across one channel chunk, preserving exact ties and guards."""
    counts_3d, depth, height, width, grid_x = _prepare_label_reduction_inputs(
        scores, counts, class_ids, channel_axis
    )
    is_first = best_vals is None
    if (best_vals is None) != (best_labels is None):
        raise ValueError("best_vals and best_labels must be provided together")
    if is_first:
        prev_vals = mx.zeros((1,), dtype=mx.float32)
        prev_labels = mx.zeros((1,), dtype=mx.uint16)
    else:
        assert best_vals is not None and best_labels is not None
        prev_vals = best_vals
        prev_labels = best_labels
    out_vals, out_labels = _label_reduction_chunk_kernel()(
        inputs=[scores, counts_3d, class_ids, prev_vals, prev_labels],
        template=[
            ("CHANNEL_AXIS", channel_axis),
            ("POSITIVE_ONLY", positive_only),
            ("FIRST_CHUNK", is_first),
            ("FINAL_CHUNK", is_final),
        ],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(depth, height, width), (depth, height, width)],
        output_dtypes=[mx.float32, mx.uint16],
    )
    return out_vals, out_labels


def _axis_coverage(windows: tuple[slice, ...], size: int) -> NDArray[np.intp]:
    starts = np.fromiter((window.start for window in windows), dtype=np.intp, count=len(windows))
    stops = starts + (windows[0].stop - windows[0].start)
    change = np.zeros(size + 1, dtype=np.intp)
    np.add.at(change, starts, 1)
    np.add.at(change, stops, -1)
    return np.cumsum(change[:-1])


class MlxSlabAccumulator:
    """Retain one ROI-depth of scores (and weights when non-unit) in patch order.

    Only finalized, cropped planes cross the host boundary. When ``unit_axes`` is
    supplied, separable coverage counts are computed analytically per drained slab
    without storing or shifting a full-depth count slab on Metal. When ``copier``
    is supplied, evaluated slabs are copied into ``sink`` on the single worker
    thread while Metal advances to later windows. With ``label_ids``, the
    ``mlx_sink`` receives reduced uint16 label planes from a 3D score grid.

    When ``channel_chunk_size`` (or ``workspace``) is supplied, the score ring
    lives in a file-backed :class:`~medmlx_core.volume_workspace.VolumeWorkspace`
    instead of a monolithic Metal buffer and only ``channel_chunk_size`` channels
    are materialized on Metal at a time during weighting and label reduction.
    Pass ``apply_importance=True`` to :meth:`add` or :meth:`add_batch` to apply
    ``importance`` per chunk without allocating a full-channel weighted window.
    """

    def __init__(
        self,
        image_shape: Sequence[int],
        roi: Sequence[int],
        crop: Sequence[slice],
        channels: int,
        importance: mx.array,
        sink: SlabSink | None = None,
        *,
        mlx_sink: Callable[[int, int, mx.array], None] | None = None,
        label_ids: mx.array | None = None,
        unit_axes: tuple[tuple[slice, ...], ...] | None = None,
        copier: ThreadPoolExecutor | None = None,
        channel_chunk_size: int | None = None,
        workspace: VolumeWorkspace | None = None,
    ) -> None:
        if (sink is None) == (mlx_sink is None):
            raise ValueError("MlxSlabAccumulator requires exactly one of sink or mlx_sink")
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if channel_chunk_size is not None and (
            type(channel_chunk_size) is not int or channel_chunk_size < 1
        ):
            raise ValueError("channel_chunk_size must be a positive integer")
        if label_ids is not None and (
            mlx_sink is None or len(image_shape) != 3
            or label_ids.shape != (channels,) or label_ids.dtype != mx.uint16
        ):
            raise ValueError("3D labels require an mlx_sink and one uint16 ID per channel")
        self.shape, self.crop = tuple(image_shape), tuple(crop)
        self.channels = channels
        self.depth = roi[0]
        self.importance, self.sink = importance, sink
        self._mlx_sink = mlx_sink
        self._label_ids = label_ids
        self._copier = copier
        self._pending_copy: Future[None] | None = None
        self._axis0_counts: mx.array | None = None
        self._rest_counts: mx.array | None = None
        self.counts: mx.array | None
        if unit_axes is not None:
            factors = [
                _axis_coverage(windows, size)
                for windows, size in zip(unit_axes, self.shape, strict=True)
            ]
            a0 = np.minimum(factors[0], _FP32_COUNT_LIMIT).astype(np.int64, copy=False)
            self._axis0_counts = mx.array(a0, dtype=mx.int64)
            if len(factors) == 2:
                rest = np.minimum(factors[1][self.crop[1]], _FP32_COUNT_LIMIT).astype(
                    np.int64, copy=False
                )
                self._rest_counts = mx.array(rest[None, :], dtype=mx.int64)
            elif len(factors) == 3:
                rest = np.multiply.outer(factors[1][self.crop[1]], factors[2][self.crop[2]])
                rest = np.minimum(rest, _FP32_COUNT_LIMIT).astype(np.int64, copy=False)
                self._rest_counts = mx.array(rest[None, :, :], dtype=mx.int64)
            self.counts = None
        else:
            self.counts = mx.zeros((self.depth, *self.shape[1:]), dtype=mx.float32)

        self._owned_workspace: VolumeWorkspace | None = None
        self._host_scores: NDArray[np.float32] | None = None
        self._add_pool: ThreadPoolExecutor | None = None
        self._finished = False
        self._closed = False
        self.channel_chunk_size: int | None = None
        self.scores: mx.array | None
        if channel_chunk_size is not None or workspace is not None:
            self.channel_chunk_size = (
                min(channel_chunk_size, channels) if channel_chunk_size is not None else channels
            )
            if workspace is None:
                owned = VolumeWorkspace()
                owned.__enter__()
                self._owned_workspace = owned
                backing = owned
            else:
                backing = workspace
            try:
                self._host_scores = cast(
                    NDArray[np.float32],
                    backing.empty((channels, self.depth, *self.shape[1:]), dtype=np.float32),
                )
            except BaseException:
                self.close()
                raise
            self.scores = None
        else:
            self.scores = mx.zeros((channels, self.depth, *self.shape[1:]), dtype=mx.float32)
        self.image: int = 0
        self.start = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release any owned channel-chunk workspace and worker threads."""
        if self._closed:
            return
        self._closed = True
        pool = self._add_pool
        self._add_pool = None
        if pool is not None:
            pool.shutdown(wait=True)
        self._host_scores = None
        owned = self._owned_workspace
        self._owned_workspace = None
        if owned is not None:
            owned.__exit__(None, None, None)

    def _get_add_pool(self) -> ThreadPoolExecutor:
        if self._add_pool is None:
            self._add_pool = ThreadPoolExecutor(max_workers=_CHUNK_ADD_WORKERS)
        return self._add_pool

    def _add_host_chunk(
        self, channel_start: int, selected: tuple[slice, ...], values: NDArray[np.float32]
    ) -> None:
        assert self._host_scores is not None
        ring = self._host_scores
        count = values.shape[0]
        if count > 1 and values.nbytes >= _PARALLEL_CHUNK_BYTES:
            def _add_one(offset: int) -> None:
                ring[(channel_start + offset, *selected)] += values[offset]

            list(self._get_add_pool().map(_add_one, range(count)))
        else:
            ring[(slice(channel_start, channel_start + count), *selected)] += values

    def _zero_host_ring(self, physical: slice | None = None) -> None:
        assert self._host_scores is not None
        ring = self._host_scores
        target_bytes = (
            ring.nbytes
            if physical is None
            else ring.nbytes * (physical.stop - physical.start) // self.depth
        )
        if self.channels > 1 and target_bytes >= _PARALLEL_CHUNK_BYTES:
            def _zero_one(ch: int) -> None:
                if physical is None:
                    ring[ch] = 0.0
                else:
                    ring[ch, physical] = 0.0

            list(self._get_add_pool().map(_zero_one, range(self.channels)))
        elif physical is None:
            ring[...] = 0.0
        else:
            ring[:, physical] = 0.0

    def _export_slab(self, image: int, first: int, values: mx.array) -> None:
        assert self.sink is not None
        self.sink(image, first, cast(FloatArray, np.asarray(values)))

    def drain_copies(self) -> None:
        """Wait for any pending background host export and surface any exception."""
        if self._pending_copy is not None:
            pending = self._pending_copy
            self._pending_copy = None
            pending.result()

    def _count_slice(self, lower: int, upper: int, selected: tuple[slice, ...]) -> mx.array:
        if self.counts is not None:
            return self.counts[selected]
        assert self._axis0_counts is not None
        c0 = self._axis0_counts[lower:upper]
        if self._rest_counts is None:
            return c0.astype(mx.float32)
        c0_reshaped = mx.reshape(c0, (upper - lower, *([1] * (len(self.shape) - 1))))
        return mx.minimum(c0_reshaped * self._rest_counts, _FP32_COUNT_LIMIT).astype(mx.float32)

    def _spans(self, start: int, stop: int) -> Iterator[tuple[slice, slice]]:
        """Pair global depth intervals with contiguous physical spans in the ring."""
        while start < stop:
            offset = start % self.depth
            end = min(stop, start + self.depth - offset)
            yield slice(start, end), slice(offset, offset + end - start)
            start = end

    def _drain_chunked(self, stop: int, *, clear: bool) -> None:
        assert self._host_scores is not None
        assert self.channel_chunk_size is not None
        lower = max(self.start, self.crop[0].start)
        upper = min(stop, self.crop[0].stop)
        chunk_size = self.channel_chunk_size
        crop_spatial = tuple(
            stop_i - start_i
            for s, size in zip(self.crop[1:], self.shape[1:], strict=True)
            for start_i, stop_i, _ in (s.indices(size),)
        )
        for logical, physical in self._spans(lower, upper):
            selected = (physical, *self.crop[1:])
            counts = self._count_slice(logical.start, logical.stop, selected)
            first = logical.start - self.crop[0].start
            if self._label_ids is not None:
                best_vals: mx.array | None = None
                best_labels: mx.array | None = None
                for c0 in range(0, self.channels, chunk_size):
                    c1 = min(c0 + chunk_size, self.channels)
                    chunk_np = np.ascontiguousarray(self._host_scores[(slice(c0, c1), *selected)])
                    chunk_mx = _RUNTIME.array(chunk_np, mx.float32)
                    del chunk_np
                    best_vals, best_labels = _reduce_label_slab_chunk(
                        chunk_mx,
                        counts,
                        self._label_ids[c0:c1],
                        best_vals=best_vals,
                        best_labels=best_labels,
                        is_final=c1 == self.channels,
                        channel_axis=0,
                    )
                    _eval(best_vals, best_labels)
                    del chunk_mx
                assert best_labels is not None
                del best_vals, counts
                assert self._mlx_sink is not None
                self._mlx_sink(self.image, first, best_labels)
            elif self._mlx_sink is not None:
                parts: list[mx.array] = []
                for c0 in range(0, self.channels, chunk_size):
                    c1 = min(c0 + chunk_size, self.channels)
                    chunk_np = np.ascontiguousarray(self._host_scores[(slice(c0, c1), *selected)])
                    part = _RUNTIME.array(chunk_np, mx.float32) / counts
                    del chunk_np
                    _eval(part)
                    parts.append(part)
                del counts
                values = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                del parts
                self._mlx_sink(self.image, first, values)
            else:
                assert self.sink is not None
                slab_depth = int(logical.stop - logical.start)
                out_slab = np.empty((self.channels, slab_depth, *crop_spatial), dtype=np.float32)
                for c0 in range(0, self.channels, chunk_size):
                    c1 = min(c0 + chunk_size, self.channels)
                    chunk_np = np.ascontiguousarray(self._host_scores[(slice(c0, c1), *selected)])
                    part = _RUNTIME.array(chunk_np, mx.float32) / counts
                    del chunk_np
                    _eval(part)
                    out_slab[c0:c1] = np.asarray(memoryview(cast(Buffer, part)))
                    del part
                del counts
                if self._copier is not None:
                    self.drain_copies()
                    self._pending_copy = self._copier.submit(self.sink, self.image, first, out_slab)
                else:
                    self.sink(self.image, first, out_slab)
        if clear:
            if stop - self.start >= self.depth:
                self._zero_host_ring(None)
                if self.counts is not None:
                    self.counts = mx.zeros(self.counts.shape, dtype=mx.float32)
            else:
                for _, physical in self._spans(self.start, stop):
                    self._zero_host_ring(physical)
                    if self.counts is not None:
                        self.counts[physical] = 0
        self.start = stop

    def _drain(self, stop: int, *, clear: bool = True) -> None:
        if stop < self.start:
            raise ValueError(f"Slab stop {stop} precedes current start {self.start}")
        if stop == self.start:
            return
        if self._host_scores is not None:
            self._drain_chunked(stop, clear=clear)
            return
        assert self.scores is not None
        lower = max(self.start, self.crop[0].start)
        upper = min(stop, self.crop[0].stop)
        for logical, physical in self._spans(lower, upper):
            selected = (physical, *self.crop[1:])
            scores = self.scores[(slice(None), *selected)]
            counts = self._count_slice(logical.start, logical.stop, selected)
            values = (
                scores / counts if self._label_ids is None
                else reduce_label_slab(scores, counts, self._label_ids, channel_axis=0)
            )
            del scores, counts
            first = logical.start - self.crop[0].start
            if self._mlx_sink is not None:
                self._mlx_sink(self.image, first, values)
                continue
            _eval(values)
            if self._copier is not None:
                self.drain_copies()
                self._pending_copy = self._copier.submit(
                    self._export_slab, self.image, first, values
                )
            else:
                self._export_slab(self.image, first, values)
        if clear:
            if stop - self.start >= self.depth:
                self.scores = mx.zeros(self.scores.shape, dtype=mx.float32)
                if self.counts is not None:
                    self.counts = mx.zeros(self.counts.shape, dtype=mx.float32)
            else:
                # Carried planes stay in their original slots until finalized.
                for _, physical in self._spans(self.start, stop):
                    self.scores[:, physical] = 0
                    if self.counts is not None:
                        self.counts[physical] = 0
        self.start = stop

    def _accumulate_window(
        self,
        image: int,
        window: Sequence[slice],
        weighted: mx.array,
        *,
        apply_importance: bool = False,
    ) -> None:
        if self._closed or self._finished:
            raise RuntimeError("MlxSlabAccumulator is finished")
        if image != self.image:
            self._drain(self.shape[0])
            self.image, self.start = image, 0
        self._drain(window[0].start)
        if self._host_scores is not None:
            assert self.channel_chunk_size is not None
            chunk_size = self.channel_chunk_size
            for logical, physical in self._spans(self.start, window[0].stop):
                tile = slice(logical.start - self.start, logical.stop - self.start)
                selected = (physical, *window[1:])
                w_tile = (
                    None
                    if not apply_importance
                    else (self.importance if self.importance.ndim == 0 else self.importance[tile])
                )
                for c0 in range(0, self.channels, chunk_size):
                    c1 = min(c0 + chunk_size, self.channels)
                    chunk = weighted[c0:c1, tile]
                    if w_tile is not None:
                        chunk = chunk * w_tile
                    if chunk.dtype != mx.float32:
                        chunk = chunk.astype(mx.float32)
                    _eval(chunk)
                    np_chunk = cast(
                        NDArray[np.float32], np.asarray(memoryview(cast(Buffer, chunk)))
                    )
                    self._add_host_chunk(c0, selected, np_chunk)
                    del np_chunk, chunk
                if self.counts is not None:
                    self.counts = cast(IndexedUpdates, self.counts.at)[selected].add(
                        self.importance[tile]
                    )
            return
        assert self.scores is not None
        for logical, physical in self._spans(self.start, window[0].stop):
            tile = slice(logical.start - self.start, logical.stop - self.start)
            selected = (physical, *window[1:])
            patch_tile = weighted[:, tile]
            if apply_importance:
                w_tile = self.importance if self.importance.ndim == 0 else self.importance[tile]
                patch_tile = patch_tile * w_tile
            self.scores = cast(IndexedUpdates, self.scores.at)[(slice(None), *selected)].add(
                patch_tile
            )
            if self.counts is not None:
                self.counts = cast(IndexedUpdates, self.counts.at)[selected].add(
                    self.importance[tile]
                )

    def add(
        self,
        image: int,
        window: Sequence[slice],
        weighted: mx.array,
        *,
        apply_importance: bool = False,
    ) -> None:
        """Blend one window synchronously; callers supply ordered patches.

        Pass ``apply_importance=True`` when ``weighted`` contains unweighted
        predictions so ``importance`` is applied per channel chunk.
        """
        self._accumulate_window(image, window, weighted, apply_importance=apply_importance)
        if self.scores is not None:
            if self.counts is not None:
                _eval(self.scores, self.counts)
            else:
                _eval(self.scores)
        elif self.counts is not None:
            _eval(self.counts)

    def add_batch(
        self,
        coordinates: Sequence[Sequence[slice]],
        weighted: mx.array,
        *,
        apply_importance: bool = False,
    ) -> None:
        """Blend a batch of ordered windows and schedule async Metal evaluation."""
        for coord, patch in zip(coordinates, weighted, strict=True):
            self._accumulate_window(
                int(coord[0].start), coord[2:], patch, apply_importance=apply_importance
            )
        if self.scores is not None:
            if self.counts is not None:
                _async_eval(self.scores, self.counts)
            else:
                _async_eval(self.scores)
        elif self.counts is not None:
            _async_eval(self.counts)

    def finish(self) -> None:
        """Export the final image's remaining planes, wait for copies, and close storage."""
        if self._finished:
            self.close()
            return
        primary_error: BaseException | None = None
        try:
            self._drain(self.shape[0], clear=False)
            self._finished = True
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                self.drain_copies()
            except Exception:
                if primary_error is None:
                    raise
            finally:
                self.close()
