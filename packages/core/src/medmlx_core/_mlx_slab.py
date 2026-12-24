"""Ordered FP32 Metal slab blending, Metal label reduction, and async host export."""

from __future__ import annotations

import os
from collections.abc import Buffer, Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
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
ulong voxel = thread_position_in_grid.x;
ulong c_size = ulong(scores_shape[0]);
ulong voxels = ulong(scores_shape[1]) * ulong(scores_shape[2]) * ulong(scores_shape[3]);
if (voxel >= voxels) return;

float best_val = FIRST_CHUNK ? 0.0f : prev_vals[voxel];
uint16_t best_label = FIRST_CHUNK ? uint16_t(0) : prev_labels[voxel];
float cnt = counts[voxel];
bool valid = best_label != uint16_t(65535) && cnt > 0.0f && metal::isfinite(cnt);
for (ulong c = 0; valid && c < c_size; ++c) {
    float val = scores[voxel + c * voxels] / cnt;
    valid = metal::isfinite(val);
    if ((FIRST_CHUNK && c == 0) || val > best_val) {
        best_val = val;
        best_label = class_ids[c];
    }
}
out_vals[voxel] = valid ? best_val : 0.0f;
out_labels[voxel] = valid ? best_label : uint16_t(65535);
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
) -> tuple[mx.array, tuple[int, int, int]]:
    """Return ``(D, H, W)`` counts and the dispatch grid after checking the inputs."""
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
    return counts_3d, ((counts_3d.size + 255) // 256 * 256, 1, 1)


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
    counts_3d, grid = _prepare_label_reduction_inputs(scores, counts, class_ids, channel_axis)
    return _label_reduction_kernel()(
        inputs=[scores, counts_3d, class_ids],
        template=[("CHANNEL_AXIS", channel_axis), ("POSITIVE_ONLY", positive_only)],
        grid=grid,
        threadgroup=(256, 1, 1),
        output_shapes=[counts_3d.shape],
        output_dtypes=[mx.uint16],
    )[0]


def _reduce_label_slab_chunk(
    scores: mx.array, counts: mx.array, class_ids: mx.array,
    best: tuple[mx.array, mx.array] | None,
) -> tuple[mx.array, mx.array]:
    """Advance running ``(values, labels)`` across one ``(C, D, H, W)`` channel chunk."""
    counts_3d, grid = _prepare_label_reduction_inputs(scores, counts, class_ids, 0)
    previous = best or (mx.zeros((1,), dtype=mx.float32), mx.zeros((1,), dtype=mx.uint16))
    values, labels = _label_reduction_chunk_kernel()(
        inputs=[scores, counts_3d, class_ids, *previous],
        template=[("FIRST_CHUNK", best is None)],
        grid=grid,
        threadgroup=(256, 1, 1),
        output_shapes=[counts_3d.shape, counts_3d.shape],
        output_dtypes=[mx.float32, mx.uint16],
    )
    return values, labels


def axis_coverage(windows: tuple[slice, ...], size: int) -> NDArray[np.intp]:
    """Count the windows covering each voxel along one axis."""
    starts = np.fromiter((window.start for window in windows), dtype=np.intp, count=len(windows))
    stops = starts + (windows[0].stop - windows[0].start)
    change = np.zeros(size + 1, dtype=np.intp)
    np.add.at(change, starts, 1)
    np.add.at(change, stops, -1)
    return np.cumsum(change[:-1])


class _HostRing:
    """File-backed score ring; large updates run one channel per thread."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._workspace = VolumeWorkspace()
        self._workspace.__enter__()
        try:
            self.scores = cast(
                NDArray[np.float32], self._workspace.empty(shape, dtype=np.float32)
            )
        except BaseException:
            self._workspace.__exit__(None, None, None)
            raise
        self._pool = ThreadPoolExecutor(max_workers=_CHUNK_ADD_WORKERS)

    def _each_channel(self, work: Callable[[int], None], channels: int, nbytes: int) -> None:
        if nbytes >= _PARALLEL_CHUNK_BYTES:
            list(self._pool.map(work, range(channels)))
        else:
            for channel in range(channels):
                work(channel)

    def add(self, first: int, selected: tuple[slice, ...], values: NDArray[np.float32]) -> None:
        def add_channel(offset: int) -> None:
            self.scores[(first + offset, *selected)] += values[offset]

        self._each_channel(add_channel, values.shape[0], values.nbytes)

    def clear(self, planes: slice) -> None:
        def clear_channel(channel: int) -> None:
            self.scores[channel, planes] = 0.0

        self._each_channel(clear_channel, len(self.scores), self.scores[:, planes].nbytes)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._workspace.__exit__(None, None, None)


class MlxSlabAccumulator:
    """Retain one ROI-depth of scores (and weights when non-unit) in patch order.

    Only finalized, cropped planes cross the host boundary. When ``unit_axes`` is
    supplied, separable coverage counts are computed analytically per drained slab
    without storing or shifting a full-depth count slab on Metal. When ``copier``
    is supplied, evaluated slabs are copied into ``sink`` on the single worker
    thread while Metal advances to later windows. With ``label_ids``, the
    ``mlx_sink`` receives reduced uint16 label planes from a 3D score grid.

    When ``channel_chunk_size`` is supplied with ``label_ids``, the score ring
    lives in a temporary file-backed array instead of a monolithic Metal buffer
    and only ``channel_chunk_size`` channels are materialized on Metal at a time
    during weighting and label reduction. Pass ``apply_importance=True`` to
    :meth:`add` or :meth:`add_batch` to apply ``importance`` per chunk without
    allocating a full-channel weighted window.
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
    ) -> None:
        if (sink is None) == (mlx_sink is None):
            raise ValueError("MlxSlabAccumulator requires exactly one of sink or mlx_sink")
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if channel_chunk_size is not None and (
            type(channel_chunk_size) is not int or channel_chunk_size < 1
        ):
            raise ValueError("channel_chunk_size must be a positive integer")
        if channel_chunk_size is not None and label_ids is None:
            raise ValueError("channel_chunk_size requires label_ids")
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
        self._finished = False
        self._closed = False
        self._unit_counts: tuple[mx.array, mx.array] | None = None
        self.counts: mx.array | None = None
        if unit_axes is not None:
            planes, *factors = [
                axis_coverage(windows, size)
                for windows, size in zip(unit_axes, self.shape, strict=True)
            ]
            rest = np.ones(1, dtype=np.intp)
            for factor, kept in zip(factors, self.crop[1:], strict=True):
                rest = np.multiply.outer(rest, factor[kept])
            self._unit_counts = (
                mx.array(planes.reshape(-1, *[1] * len(factors)), dtype=mx.int64),
                mx.array(np.minimum(rest, _FP32_COUNT_LIMIT), dtype=mx.int64),
            )
        else:
            self.counts = mx.zeros((self.depth, *self.shape[1:]), dtype=mx.float32)

        ring_shape = (channels, self.depth, *self.shape[1:])
        self.channel_chunk_size: int | None = None
        self._ring: _HostRing | None = None
        self.scores: mx.array | None = None
        if channel_chunk_size is None:
            self.scores = mx.zeros(ring_shape, dtype=mx.float32)
        else:
            self.channel_chunk_size = min(channel_chunk_size, channels)
            self._ring = _HostRing(ring_shape)
        self.image: int = 0
        self.start = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release any owned channel-chunk workspace and worker threads."""
        self._closed = True
        if self._ring is not None:
            self._ring.close()
            self._ring = None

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
        assert self._unit_counts is not None
        planes, rest = self._unit_counts
        return mx.minimum(planes[lower:upper] * rest, _FP32_COUNT_LIMIT).astype(mx.float32)

    def _spans(self, start: int, stop: int) -> Iterator[tuple[slice, slice]]:
        """Pair global depth intervals with contiguous physical spans in the ring."""
        while start < stop:
            offset = start % self.depth
            end = min(stop, start + self.depth - offset)
            yield slice(start, end), slice(offset, offset + end - start)
            start = end

    def _channel_chunks(self) -> Iterator[slice]:
        assert self.channel_chunk_size is not None
        for first in range(0, self.channels, self.channel_chunk_size):
            yield slice(first, min(first + self.channel_chunk_size, self.channels))

    def _reduce_ring(
        self, ring: _HostRing, selected: tuple[slice, ...], counts: mx.array
    ) -> mx.array:
        """Reduce the host ring to labels one channel chunk at a time."""
        assert self._label_ids is not None
        best: tuple[mx.array, mx.array] | None = None
        for chunk in self._channel_chunks():
            scores = _RUNTIME.array(
                np.ascontiguousarray(ring.scores[(chunk, *selected)]), mx.float32
            )
            best = _reduce_label_slab_chunk(scores, counts, self._label_ids[chunk], best)
            _eval(*best)
            del scores
        assert best is not None
        return best[1]

    def _drain(self, stop: int, *, clear: bool = True) -> None:
        if stop < self.start:
            raise ValueError(f"Slab stop {stop} precedes current start {self.start}")
        if stop == self.start:
            return
        lower = max(self.start, self.crop[0].start)
        upper = min(stop, self.crop[0].stop)
        for logical, physical in self._spans(lower, upper):
            selected = (physical, *self.crop[1:])
            counts = self._count_slice(logical.start, logical.stop, selected)
            if self._ring is not None:
                values = self._reduce_ring(self._ring, selected, counts)
            else:
                assert self.scores is not None
                scores = self.scores[(slice(None), *selected)]
                values = (
                    scores / counts if self._label_ids is None
                    else reduce_label_slab(scores, counts, self._label_ids, channel_axis=0)
                )
                del scores
            del counts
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
            self._clear(stop)
        self.start = stop

    def _clear(self, stop: int) -> None:
        """Zero the ring planes finalized before ``stop``."""
        whole = stop - self.start >= self.depth
        if whole:
            if self.scores is not None:
                self.scores = mx.zeros(self.scores.shape, dtype=mx.float32)
            if self.counts is not None:
                self.counts = mx.zeros(self.counts.shape, dtype=mx.float32)
        # Carried planes stay in their original slots until finalized.
        for _, physical in self._spans(self.start, min(stop, self.start + self.depth)):
            if self._ring is not None:
                self._ring.clear(physical)
            if self.scores is not None and not whole:
                self.scores[:, physical] = 0
            if self.counts is not None and not whole:
                self.counts[physical] = 0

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
        for logical, physical in self._spans(self.start, window[0].stop):
            tile = slice(logical.start - self.start, logical.stop - self.start)
            selected = (physical, *window[1:])
            weights = self.importance if self.importance.ndim == 0 else self.importance[tile]
            if self._ring is not None:
                for channels in self._channel_chunks():
                    chunk = weighted[channels, tile]
                    if apply_importance:
                        chunk = chunk * weights
                    chunk = chunk.astype(mx.float32)
                    _eval(chunk)
                    self._ring.add(
                        channels.start, selected, np.asarray(memoryview(cast(Buffer, chunk)))
                    )
                    del chunk
            else:
                assert self.scores is not None
                patch = weighted[:, tile]
                if apply_importance:
                    patch = patch * weights
                self.scores = cast(IndexedUpdates, self.scores.at)[(slice(None), *selected)].add(
                    patch
                )
            if self.counts is not None:
                self.counts = cast(IndexedUpdates, self.counts.at)[selected].add(weights)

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
        _eval(self.scores, self.counts)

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
        _async_eval(self.scores, self.counts)

    def finish(self) -> None:
        """Export the final image's remaining planes, wait for copies, and close storage."""
        if self._finished:
            self.close()
            return
        try:
            self._drain(self.shape[0], clear=False)
            self._finished = True
            self.drain_copies()
        except BaseException:
            with suppress(Exception):
                self.drain_copies()
            raise
        finally:
            self.close()
