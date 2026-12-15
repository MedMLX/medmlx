# Copyright (c) MONAI Consortium
# Portions derived from MONAI, licensed under the Apache License, Version 2.0.
# See the project-root THIRD_PARTY_NOTICES.md for attribution and full license terms.

"""MONAI 1.6.0 window placement with host or FP32 Metal slab stitching.

Only NumPy and MLX are required. Inputs and outputs are channel first with a
batch dimension. Stitching uses the input dtype and MONAI's sequential patch
order. The default predictor receives MLX arrays; NumPy predictors
receive host arrays. Both paths require an available MLX Metal runtime.
"""

from __future__ import annotations

from collections.abc import Buffer, Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, nullcontext
from itertools import islice, product
from math import prod
from typing import Literal, NamedTuple, cast, overload

import mlx.core as mx
import numpy as np
from numpy.typing import DTypeLike, NDArray

from medmlx_core._mlx_slab import INVALID_LABEL, MlxSlabAccumulator, reduce_label_slab
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import HostArray, MlxRuntime
from medmlx_core.volume_workspace import SlabAccumulator, SlabSink, VolumeWorkspace

type FloatArray = NDArray[np.floating]

__all__ = [
    "INVALID_LABEL",
    "MlxSlabAccumulator",
    "compute_importance_map",
    "dense_patch_slices",
    "reduce_label_slab",
    "sliding_window_inference",
    "sliding_window_labels",
]


def _tuple_rep[T: int | float | None](value: T | Sequence[T], dimensions: int) -> tuple[T, ...]:
    if np.isscalar(value) or value is None:
        return (cast(T, value),) * dimensions
    result = tuple(cast(Sequence[T], value))
    if len(result) != dimensions:
        raise ValueError(f"Expected {dimensions} values, got {len(result)}")
    return result


def _get_scan_interval(
    image_size: Sequence[int],
    roi_size: Sequence[int],
    num_spatial_dims: int,
    overlap: Sequence[float],
) -> tuple[int, ...]:
    """Use integer strides, with a minimum of one voxel, as MONAI does."""
    if len(image_size) != num_spatial_dims or len(roi_size) != num_spatial_dims:
        raise ValueError("image_size and roi_size must match num_spatial_dims")
    return tuple(
        int(roi) if roi == size else max(int(roi * (1 - amount)), 1)
        for size, roi, amount in zip(image_size, roi_size, overlap, strict=True)
    )


def _patch_axes[T](
    image_size: Sequence[int],
    patch_size: Sequence[int],
    scan_interval: Sequence[int],
    make_window: Callable[[int, int], T],
) -> tuple[tuple[T, ...], ...]:
    """Store each axis independently, in the order used for the Cartesian grid."""
    axes: list[tuple[T, ...]] = []
    for size, requested, step in zip(image_size, patch_size, scan_interval, strict=True):
        roi = min(size, requested) if requested else size
        if size < 1 or roi < 1 or step < 0:
            raise ValueError("Image/patch sizes must be positive and strides nonnegative")
        edge = size - roi
        count = (edge + step - 1) // step + 1 if step else 1
        starts = (min(index * step, edge) for index in range(count))
        axes.append(tuple(make_window(start, start + roi) for start in starts))
    return tuple(axes)


@overload
def dense_patch_slices(
    image_size: Sequence[int],
    patch_size: Sequence[int],
    scan_interval: Sequence[int],
    return_slice: Literal[True] = True,
) -> list[tuple[slice, ...]]: ...
@overload
def dense_patch_slices(
    image_size: Sequence[int],
    patch_size: Sequence[int],
    scan_interval: Sequence[int],
    return_slice: Literal[False],
) -> list[tuple[tuple[int, int], ...]]: ...
@overload
def dense_patch_slices(
    image_size: Sequence[int],
    patch_size: Sequence[int],
    scan_interval: Sequence[int],
    return_slice: bool,
) -> list[tuple[slice, ...]] | list[tuple[tuple[int, int], ...]]: ...
def dense_patch_slices(
    image_size: Sequence[int],
    patch_size: Sequence[int],
    scan_interval: Sequence[int],
    return_slice: bool = True,
) -> list[tuple[slice, ...]] | list[tuple[tuple[int, int], ...]]:
    """Enumerate row-major windows, shifting the last to the edge on axes with positive strides.

    A zero stride emits one window starting at zero. Use a stride between one and
    the clipped patch size on every axis where multiple windows must cover the image.
    """
    if return_slice:
        return list(product(*_patch_axes(image_size, patch_size, scan_interval, slice)))
    bounds = _patch_axes(image_size, patch_size, scan_interval, lambda start, end: (start, end))
    return list(product(*bounds))


@overload
def compute_importance_map(
    patch_size: Sequence[int],
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    dtype: type[np.float32] = np.float32,
) -> NDArray[np.float32]: ...
@overload
def compute_importance_map[T: np.generic](
    patch_size: Sequence[int],
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    *,
    dtype: type[T] | np.dtype[T],
) -> NDArray[T]: ...
@overload
def compute_importance_map[T: np.generic](
    patch_size: Sequence[int],
    mode: str,
    sigma_scale: Sequence[float] | float,
    dtype: type[T] | np.dtype[T],
) -> NDArray[T]: ...
@overload
def compute_importance_map(
    patch_size: Sequence[int],
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    dtype: DTypeLike = np.float32,
) -> HostArray: ...
def compute_importance_map(
    patch_size: Sequence[int],
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    dtype: DTypeLike = np.float32,
) -> HostArray:
    """Return constant or Gaussian window weights cast to ``dtype``.

    The default ``constant`` mode produces ones. In ``gaussian`` mode the
    separable FP32 map is centered at (size - 1) / 2, without peak
    normalization, and clamped to at least 1e-3. NumPy and Torch exp kernels
    can differ by an FP32 rounding unit. Supply a finite positive ``sigma_scale``;
    the helper does not validate it and zero or nonfinite scales can yield NaNs.
    """
    patch = tuple(patch_size)
    if not patch or any(size < 1 for size in patch):
        raise ValueError("patch_size must contain positive sizes")
    if mode == "constant":
        return np.ones(patch, dtype=np.float32).astype(dtype, copy=False)
    if mode != "gaussian":
        raise ValueError(f"Unsupported mode: {mode}; expected constant or gaussian")
    importance = np.ones((), dtype=np.float32)
    for size, scale in zip(patch, _tuple_rep(sigma_scale, len(patch)), strict=True):
        sigma = size * scale
        x = np.arange(size, dtype=np.float32) - np.float32((size - 1) / 2)
        importance = importance[..., None] * np.exp(x**2 / np.float32(-2 * sigma**2))
    minimum = max(float(importance.min()), 1e-3)
    np.maximum(importance, np.float32(minimum), out=importance)
    return importance.astype(dtype, copy=False)


def _window_batches(
    axes: tuple[tuple[slice, ...], ...], images: int, batch_size: int,
) -> Iterator[list[list[slice]]]:
    """Batch MONAI coordinates across image boundaries in patch order."""
    coordinates = (
        [slice(image, image + 1), slice(None), *window]
        for image in range(images) for window in product(*axes)
    )
    limit = min(batch_size, images * prod(map(len, axes)))
    while batch := list(islice(coordinates, limit)):
        yield batch


def _unit_counts(
    axes: tuple[tuple[slice, ...], ...], image_size: tuple[int, ...], dtype: np.dtype[np.floating],
) -> FloatArray:
    """Multiply per-axis coverage counts for unit weights, with sequential sum rounding."""
    factors: list[NDArray[np.intp]] = []
    for windows, size in zip(axes, image_size, strict=True):
        starts = np.fromiter(
            (window.start for window in windows), dtype=np.intp, count=len(windows),
        )
        stops = starts + (windows[0].stop - windows[0].start)
        # Starts within one axis are unique. A stop may coincide with another start.
        change = np.zeros(size + 1, dtype=np.intp)
        change[starts] = 1
        change[stops] -= 1
        factors.append(np.cumsum(change[:-1]))

    # Adding ones in the accumulation dtype stalls at the first integer where
    # rounding to nearest even rounds n + 1 back to n (2048 for float16).
    limit = 1 << (np.finfo(dtype).nmant + 1)
    counts = np.empty(image_size, dtype=dtype)
    plane = factors[-1]
    for factor in reversed(factors[1:-1]):
        plane = np.multiply.outer(factor, plane)
    if len(factors) == 1:
        np.minimum(plane, limit, out=counts)
    else:
        scratch = np.empty_like(plane)
        for count, output in zip(factors[0], counts, strict=True):
            np.multiply(count, plane, out=scratch)
            np.minimum(scratch, limit, out=output)
    return counts.reshape(1, 1, *image_size)


def _slab_sink(output: FloatArray) -> SlabSink:
    """Write finalized planes into their image's cropped output."""
    def store(image: int, first: int, values: FloatArray) -> None:
        output[image, :, first : first + values.shape[1]] = values

    return store


def _pad_input(
    inputs: FloatArray | mx.array, roi_size: Sequence[int], padding_mode: str, cval: float
) -> tuple[FloatArray | mx.array, tuple[slice, ...]]:
    padding = [(0, 0), (0, 0)]
    crop: list[slice] = []
    for size, roi in zip(inputs.shape[2:], roi_size, strict=True):
        extra = max(roi - size, 0)
        before = extra // 2
        padding.append((before, extra - before))
        crop.append(slice(before, before + size))
    if not any(before or after for before, after in padding):
        return inputs, tuple(crop)
    modes: dict[str, Literal["constant", "reflect", "edge", "wrap"]] = {
        "constant": "constant",
        "reflect": "reflect",
        "replicate": "edge",
        "circular": "wrap",
    }
    if padding_mode not in modes:
        raise ValueError(f"Unsupported padding_mode: {padding_mode}")
    if padding_mode != "constant" and cval != 0:
        raise ValueError(f"Padding mode {padding_mode} does not accept a nonzero cval")
    for size, (before, after) in zip(inputs.shape[2:], padding[2:], strict=True):
        if padding_mode == "reflect" and max(before, after) >= size:
            raise ValueError("Reflect padding must be smaller than the input dimension")
        if padding_mode == "circular" and max(before, after) > size:
            raise ValueError("Circular padding cannot wrap more than once")
    if isinstance(inputs, mx.array):
        if padding_mode != "circular":
            mode = modes[padding_mode]
            assert mode != "wrap"
            padded = mx.pad(inputs, padding, mode=mode, constant_values=cval, stream=mx.gpu)
            return padded, tuple(crop)
        padded = inputs
        for axis, (before, after) in enumerate(padding):
            if before or after:
                parts: list[mx.array] = []
                if before:
                    idx = [slice(None)] * padded.ndim
                    idx[axis] = slice(-before, None)
                    parts.append(padded[tuple(idx)])
                parts.append(padded)
                if after:
                    idx = [slice(None)] * padded.ndim
                    idx[axis] = slice(0, after)
                    parts.append(padded[tuple(idx)])
                padded = mx.concatenate(parts, axis=axis, stream=mx.gpu)
        return padded, tuple(crop)
    if padding_mode == "constant":
        padded = np.pad(inputs, padding, mode="constant", constant_values=cval)
    else:
        padded = np.pad(inputs, padding, mode=modes[padding_mode])
    return padded, tuple(crop)


def _positive_batch_size(value: object) -> int:
    if not isinstance(value, int) or value < 1:
        raise ValueError("sw_batch_size must be a positive integer")
    return value


class _WindowGrid(NamedTuple):
    padded: FloatArray | mx.array
    crop: tuple[slice, ...]
    roi: tuple[int, ...]
    axes: tuple[tuple[slice, ...], ...]
    batches: Iterator[list[list[slice]]]
    single_view: bool


def _window_grid(
    source: FloatArray | mx.array, roi_size: Sequence[int | None] | int,
    sw_batch_size: int, overlap: Sequence[float] | float, padding_mode: str,
    cval: float, preserve_window_strides: bool,
) -> _WindowGrid:
    """Plan one pass through the padded image in MONAI window order."""
    spatial = source.shape[2:]
    sw_batch_size = _positive_batch_size(sw_batch_size)
    roi = tuple(
        int(value) if value is not None and value > 0 else size
        for value, size in zip(_tuple_rep(roi_size, len(spatial)), spatial, strict=True)
    )
    amounts = _tuple_rep(overlap, len(spatial))
    if any(not 0 <= amount < 1 for amount in amounts):
        raise ValueError(f"overlap must be >= 0 and < 1, got {amounts}")
    single_view = preserve_window_strides and sw_batch_size == 1
    padded, crop = _pad_input(source, roi, padding_mode, cval)
    if single_view and padded is not source and isinstance(padded, np.ndarray):
        # Torch padding is contiguous even when the original input is not.
        padded = np.ascontiguousarray(padded)
    image_size = padded.shape[2:]
    intervals = _get_scan_interval(image_size, roi, len(spatial), amounts)
    axes = _patch_axes(image_size, roi, intervals, slice)
    batches = _window_batches(axes, source.shape[0], sw_batch_size)
    return _WindowGrid(padded, crop, roi, axes, batches, single_view)


def sliding_window_inference(
    inputs: HostArray | mx.array,
    roi_size: Sequence[int | None] | int,
    sw_batch_size: int,
    predictor: Callable[..., object],
    overlap: Sequence[float] | float = 0.25,
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    padding_mode: str = "constant",
    cval: float = 0.0,
    sw_device: mx.Device | mx.DeviceType | str | None = None,
    device: str | None = None,
    progress: bool = False,
    roi_weight_map: FloatArray | mx.array | None = None,
    process_fn: Callable[..., object] | None = None,
    buffer_steps: int | None = None,
    buffer_dim: int = -1,
    with_coord: bool = False,
    *args: object,
    predictor_input: Literal["mlx", "numpy"] = "mlx",
    preserve_window_strides: bool = False,
    workspace: VolumeWorkspace | None = None,
    overlap_prediction: bool = False,
    accumulation: Literal["numpy", "mlx"] = "numpy",
    check_finite: bool = False,
    **kwargs: object,
) -> FloatArray:
    """Predict and blend 1D/2D/3D windows, returning host NumPy logits.

    By default the predictor receives MLX ``(N, C, *roi_size)`` arrays and must
    return one MLX array at the same spatial resolution (output channels may differ).
    Output dtype follows the input, including when predictor dtype differs.
    ``predictor_input='numpy'`` explicitly passes/receives host NumPy windows,
    allowing float64 stitching around a predictor that exports paired Metal words.

    ``sw_device`` is None, 'gpu', mx.gpu or an MLX GPU device; both predictor modes require Metal.
    ``device`` is None or 'cpu' for the returned host storage; ``accumulation``
    selects where blending runs. Active buffering, process_fn, progress bars,
    multiple outputs, and scaled outputs are unsupported.
    None/nonpositive ROI components use the corresponding input size.

    Args:
        inputs: ``(N, C, *spatial)`` array with 1 to 3 spatial axes, float16 or
            float32 (also float64 with ``predictor_input='numpy'``).
        roi_size: Window size per spatial axis, or one int for all axes.
        sw_batch_size: Maximum number of windows per predictor call, counted
            across images.
        predictor: Called as ``predictor(windows, *args, **kwargs)``, or
            ``predictor(windows, coordinates, *args, **kwargs)`` with ``with_coord``.
        overlap: Fractional window overlap in ``[0, 1)``, per axis or shared.
        mode: Window weighting, ``'constant'`` or ``'gaussian'``.
        sigma_scale: Gaussian sigma as a fraction of the window size.
        padding_mode: Padding for images smaller than the ROI: ``'constant'``,
            ``'reflect'``, ``'replicate'`` or ``'circular'``.
        cval: Fill value for ``'constant'`` padding; other modes require 0 when
            padding is needed. Padding arguments are unused when no padding is needed.
        buffer_steps, buffer_dim, process_fn, progress: MONAI's buffering,
            post-processing and progress options, kept for signature
            compatibility. ``buffer_dim`` is ignored because buffering is
            unsupported; a positive ``buffer_steps``, a ``process_fn`` or
            ``progress=True`` raises.
        with_coord: Also pass each batch's window coordinates to ``predictor``,
            as MONAI's list of batch, channel and spatial slice lists.
        roi_weight_map: Window weights replacing the ``mode`` map, shaped
            ``roi_size`` or ``(1, 1, *roi_size)``. Values are not checked for
            finiteness or positivity; zero accumulated weights or nonfinite
            values can produce nonfinite output.
        preserve_window_strides: With ``sw_batch_size=1``, pass a slice of the
            padded input instead of copying it. Padding materializes contiguous
            storage; unpadded inputs retain their strides. NumPy predictors must
            not modify these borrowed views. Larger batches still concatenate.
        workspace: Open temporary volume workspace. When supplied, blend in a
            first-axis ROI-depth ring and return file-backed cropped logits,
            valid only while the workspace remains open. Patch order, rounding
            and predictor batching are identical to the dense path.
        overlap_prediction: Opt in to pipelining the next Metal prediction while
            stitching or exporting the previous evaluated batch, keeping window
            order and rounding exact. With ``accumulation='numpy'``, host stitching
            reads a zero-copy ``memoryview`` of the previous MLX output on a worker
            thread. With ``accumulation='mlx'``, keeps one batch queued on Metal
            ahead of slab completion and exports completed slabs asynchronously.
            Requires an MLX predictor; predictors must leave outputs immutable
            after returning, including when the next call starts.
        accumulation: ``'mlx'`` keeps the padded input, patches, weights (for
            non-unit weighting) and an ROI-depth FP32 score slab on Metal,
            exporting completed slabs into host or workspace output. Requires
            FP32 inputs and predictions and ``predictor_input='mlx'``. The
            default NumPy route retains float64 host blending support. MLX
            inputs stay on device across all padding modes.
            NumPy input and weights may share storage with MLX during inference.
        check_finite: When ``True``, check on-device (or on host for NumPy
            predictors) that all predictor outputs are finite and raise
            ``ValueError`` if any non-finite value occurs.
        *args, **kwargs: Passed through to ``predictor``.

    Returns:
        Host array ``(N, C_out, *spatial)`` of window predictions averaged with
        the importance weights, cropped back to the unpadded input size.

    Raises:
        ValueError: An argument or the predictor output has an invalid shape or value.
        TypeError: ``inputs`` has an unsupported dtype, or the predictor returns
            the wrong array type.
        NotImplementedError: ``buffer_steps`` is positive, or ``process_fn`` or
            ``progress`` is used.
        MissingDependencyError: Metal is unavailable.
    """
    if device not in (None, "cpu"):
        raise ValueError("device must be None or 'cpu' for NumPy stitching")
    if buffer_steps is not None and buffer_steps > 0:
        raise NotImplementedError("Positive buffer_steps is not supported")
    if process_fn is not None or progress:
        raise NotImplementedError("process_fn and progress bars are not supported")
    if (
        sw_device is not None
        and sw_device != "gpu"
        and sw_device != mx.gpu
        and (not isinstance(sw_device, mx.Device) or sw_device.type != mx.gpu)
    ):
        raise ValueError("sw_device must be None, 'gpu', or an MLX GPU device")
    if isinstance(sw_device, str):
        sw_device = mx.gpu
    source: mx.array | HostArray = (
        inputs if accumulation == "mlx" and isinstance(inputs, mx.array) else np.asarray(inputs)
    )
    spatial = source.shape[2:]
    if not 1 <= len(spatial) <= 3 or any(size < 1 for size in source.shape):
        raise ValueError("inputs must be a nonempty (N, C, *spatial) 1D/2D/3D array")
    if predictor_input not in {"mlx", "numpy"}:
        raise ValueError("predictor_input must be 'mlx' or 'numpy'")
    if overlap_prediction and predictor_input != "mlx":
        raise ValueError("overlap_prediction requires an MLX predictor")
    if accumulation not in {"numpy", "mlx"}:
        raise ValueError("accumulation must be 'numpy' or 'mlx'")
    fp32 = mx.float32 if isinstance(source, mx.array) else np.float32
    if accumulation == "mlx" and (predictor_input != "mlx" or source.dtype != fp32):
        raise ValueError("MLX accumulation requires FP32 MLX prediction")
    input_dtype = np.dtype(np.float32) if isinstance(source, mx.array) else source.dtype
    allowed_dtypes = (np.dtype(np.float16), np.dtype(np.float32))
    if predictor_input == "numpy":
        allowed_dtypes = (*allowed_dtypes, np.dtype(np.float64))
    if input_dtype not in allowed_dtypes:
        raise TypeError(
            "inputs must have float16 or float32 dtype; NumPy predictors also admit float64"
        )
    dtype = cast(np.dtype[np.floating], input_dtype)
    runtime = import_mlx()
    grid = _window_grid(
        cast(FloatArray | mx.array, source), roi_size, sw_batch_size, overlap,
        padding_mode, cval, preserve_window_strides,
    )
    padded, crop, roi, axes, batches, single_view = grid
    image_size = padded.shape[2:]
    unit_weights = roi_weight_map is None and mode == "constant"
    if unit_weights:
        importance = np.broadcast_to(np.ones((), dtype=dtype), roi)
    elif roi_weight_map is None:
        importance = compute_importance_map(roi, mode, sigma_scale, dtype)
    else:
        importance = np.asarray(roi_weight_map, dtype=dtype)
    if importance.shape not in (roi, (1, 1, *roi)):
        raise ValueError("roi_weight_map must have shape roi_size or (1, 1, *roi_size)")
    importance = importance.reshape(1, 1, *roi)
    make_array = runtime.array

    def call_predictor(batch: mx.array | HostArray, coordinates: list[list[slice]]) -> object:
        if with_coord:
            return predictor(batch, coordinates, *args, **kwargs)
        return predictor(batch, *args, **kwargs)

    if accumulation == "mlx":
        def scores_output(
            channels: int, weights: mx.array, copier: ThreadPoolExecutor | None,
        ) -> tuple[FloatArray, MlxSlabAccumulator]:
            shape = (source.shape[0], channels, *spatial)
            scores: FloatArray = (
                np.empty(shape, dtype=np.float32) if workspace is None
                else workspace.empty(shape, np.float32)
            )
            return scores, MlxSlabAccumulator(
                image_size, roi, crop, channels, weights, _slab_sink(scores),
                unit_axes=axes if unit_weights else None, copier=copier,
            )

        with mx.stream(sw_device if sw_device is not None else mx.default_device()):
            return _mlx_sliding_window(
                grid, None if unit_weights else importance, call_predictor, scores_output,
                overlap_prediction, check_finite,
            )
    assert isinstance(padded, np.ndarray)
    host = cast(FloatArray, source)
    # The windows cover the padded image. Equal total volumes imply that
    # every voxel receives exactly one contribution.
    unit_tiles = unit_weights and prod(map(len, axes)) * prod(roi) == prod(image_size)
    # Coordinate callbacks may change the placement of their patches.
    write_once = unit_tiles and workspace is None and not with_coord
    stitch_size = spatial if write_once else image_size
    output = None
    counts = None
    accumulator: SlabAccumulator | None = None
    if workspace is None and not unit_tiles:
        if unit_weights:
            counts = _unit_counts(axes, image_size, host.dtype)
        else:
            counts = np.zeros((1, 1, *image_size), dtype=host.dtype)
            for window in product(*axes):
                counts[(slice(None), slice(None), *window)] += importance

    all_finite: mx.array | None = None

    def launch(coordinates: list[list[slice]]) -> tuple[mx.array | HostArray, mx.array | None]:
        # Preserve the existing layout unless a stride-sensitive predictor opts in.
        patches = (
            padded[tuple(coordinates[0])]
            if single_view
            else np.concatenate([padded[tuple(coord)] for coord in coordinates], axis=0)
        )
        batch_finite: mx.array | None = None
        with mx.stream(sw_device if sw_device is not None else mx.default_device()):
            batch = patches if predictor_input == "numpy" else make_array(patches)
            prediction = call_predictor(batch, coordinates)
            if predictor_input == "mlx":
                if not isinstance(prediction, mx.array):
                    raise TypeError("predictor must return one MLX array")
                if check_finite:
                    batch_finite = mx.all(mx.isfinite(prediction))
                if overlap_prediction:
                    if batch_finite is not None:
                        runtime.async_eval(prediction, batch_finite)
                    else:
                        runtime.async_eval(prediction)
            elif not isinstance(prediction, np.ndarray):
                raise TypeError("NumPy predictor must return one NumPy array")
        return cast(mx.array | HostArray, prediction), batch_finite

    def as_host_array(
        prediction: mx.array | HostArray, batch_finite: mx.array | None,
    ) -> tuple[FloatArray, bool]:
        nonlocal all_finite
        if isinstance(prediction, mx.array):
            if batch_finite is not None:
                all_finite = batch_finite if all_finite is None else (all_finite & batch_finite)
                runtime.eval(prediction, batch_finite)
            else:
                runtime.eval(prediction)
            if overlap_prediction:
                # Read-only zero-copy view over evaluated Metal storage; caller keeps
                # ``prediction`` alive until the stitch worker finishes.
                return cast(FloatArray, np.asarray(memoryview(cast("Buffer", prediction)))), True
            return cast(FloatArray, np.array(prediction, copy=None)), True
        if check_finite and not bool(np.isfinite(prediction).all()):
            return cast(FloatArray, prediction), False
        return cast(FloatArray, prediction), True

    def stitch_batch(
        coordinates: list[list[slice]],
        predicted: FloatArray,
        mul_scratch: FloatArray | None,
        owner: mx.array | HostArray | None,
    ) -> FloatArray | None:
        nonlocal output, accumulator
        try:
            if (
                predicted.ndim != host.ndim
                or predicted.shape[0] != len(coordinates)
                or predicted.shape[2:] != roi
                or predicted.shape[1] < 1
            ):
                raise ValueError(
                    "predictor output must match the window batch and ROI spatial shape"
                )
            if output is None:
                if workspace is None:
                    allocate = np.empty if write_once else np.zeros
                    output = allocate(
                        (host.shape[0], predicted.shape[1], *stitch_size), dtype=host.dtype
                    )
                else:
                    output = workspace.empty(
                        (host.shape[0], predicted.shape[1], *spatial), dtype=host.dtype
                    )
                    accumulator = SlabAccumulator(
                        image_size, roi, crop, predicted.shape[1], host.dtype,
                        importance[0, 0], _slab_sink(output),
                    )
            elif predicted.shape[1] != output.shape[1]:
                raise ValueError("predictor output channels must stay constant across windows")
            # Unit weights leave floats unchanged. Other weights round to the
            # predictor dtype before addition, including NumPy's casting checks.
            if not (unit_weights and predicted.dtype.kind == "f"):
                if overlap_prediction:
                    if (
                        mul_scratch is None
                        or mul_scratch.shape != predicted.shape
                        or mul_scratch.dtype != predicted.dtype
                    ):
                        mul_scratch = np.empty_like(predicted)
                    predicted = np.multiply(predicted, importance, out=mul_scratch)
                else:
                    predicted = np.multiply(predicted, importance, out=np.empty_like(predicted))
            for coord, patch in zip(coordinates, predicted, strict=True):
                if write_once:
                    # A padded axis spans exactly one ROI. Store just its valid
                    # region, retaining the accumulator's zero-add and cast.
                    np.add(
                        host.dtype.type(0), patch[(slice(None), *crop)], out=output[tuple(coord)]
                    )
                elif accumulator is None:
                    output[tuple(coord)] += patch
                else:
                    accumulator.add(coord[0].start, coord[2:], patch)
            return mul_scratch
        finally:
            del predicted, owner

    if overlap_prediction:
        pending_pred: tuple[list[list[slice]], mx.array | HostArray, mx.array | None] | None = None
        stitch_future: Future[FloatArray | None] | None = None
        mul_scratch: FloatArray | None = None
        primary_error: BaseException | None = None
        with ThreadPoolExecutor(max_workers=1) as stitcher:
            try:
                for coordinates in batches:
                    completed: (
                        tuple[list[list[slice]], FloatArray, mx.array | HostArray] | None
                    ) = None
                    if pending_pred is not None:
                        prior_coords, prior_tensor, prior_finite = pending_pred
                        prior_host, finite_ok = as_host_array(prior_tensor, prior_finite)
                        pending_pred = None
                        if not finite_ok:
                            raise ValueError("predictor produced non-finite outputs")
                        if stitch_future is not None:
                            mul_scratch = stitch_future.result()
                            stitch_future = None
                        completed = (prior_coords, prior_host, prior_tensor)
                        del prior_tensor, prior_finite
                    pred_tensor, pred_finite = launch(coordinates)
                    pending_pred = (coordinates, pred_tensor, pred_finite)
                    if completed is not None:
                        comp_coords, comp_host, comp_owner = completed
                        stitch_future = stitcher.submit(
                            stitch_batch, comp_coords, comp_host, mul_scratch, comp_owner
                        )
                        del completed, comp_host, comp_owner
                if pending_pred is not None:
                    last_coords, last_tensor, last_finite = pending_pred
                    pending_pred = None
                    last_host, finite_ok = as_host_array(last_tensor, last_finite)
                    if not finite_ok:
                        raise ValueError("predictor produced non-finite outputs")
                    if stitch_future is not None:
                        mul_scratch = stitch_future.result()
                        stitch_future = None
                    mul_scratch = stitch_batch(last_coords, last_host, mul_scratch, last_tensor)
                    del last_tensor, last_finite
                if stitch_future is not None:
                    stitch_future.result()
                    stitch_future = None
            except BaseException as exc:
                primary_error = exc
                raise
            finally:
                try:
                    if pending_pred is not None and isinstance(pending_pred[1], mx.array):
                        runtime.eval(pending_pred[1])
                    if stitch_future is not None:
                        stitch_future.result()
                except Exception:
                    if primary_error is None:
                        raise
    else:
        def predictions() -> Generator[tuple[list[list[slice]], FloatArray]]:
            for coordinates in batches:
                pred_tensor, pred_finite = launch(coordinates)
                predicted_host, finite_ok = as_host_array(pred_tensor, pred_finite)
                if not finite_ok:
                    raise ValueError("predictor produced non-finite outputs")
                yield coordinates, predicted_host

        with closing(predictions()) as results:
            for coordinates, predicted in results:
                stitch_batch(coordinates, predicted, None, None)
                del predicted

    if check_finite and all_finite is not None and not bool(all_finite.item()):
        raise ValueError("predictor produced non-finite outputs")
    if output is None:
        raise RuntimeError("sliding_window_inference produced no output")
    if accumulator is not None:
        accumulator.finish()
        return output
    if counts is not None:
        output /= counts
    return output if write_once else output[(slice(None), slice(None), *crop)]


def sliding_window_labels(
    inputs: HostArray | mx.array,
    roi_size: Sequence[int | None] | int,
    sw_batch_size: int,
    predictor: Callable[[mx.array], mx.array],
    *,
    overlap: Sequence[float] | float = 0.25,
    mode: str = "constant",
    sigma_scale: Sequence[float] | float = 0.125,
    padding_mode: str = "constant",
    cval: float = 0.0,
    preserve_window_strides: bool = False,
    channel_chunk_size: int | None = None,
) -> NDArray[np.uint16]:
    """Return class indices on the input grid, reducing completed FP32 slabs on Metal.

    The predictor accepts float32 ``(N, C, D, H, W)`` patches and returns same-grid
    float32 logits with one channel per class. Window placement and weighting
    follow :func:`sliding_window_inference` with MLX accumulation. Each voxel
    takes the first channel attaining the maximum normalized score. Only the
    uint16 ``(N, D, H, W)`` labels cross to host memory. Pass
    ``channel_chunk_size`` to bound Metal accumulation and label-reduction
    memory to a channel subset at a time via a temporary workspace ring.

    Use the score API for models requiring probability resampling, thresholding
    or ensembling before class selection.

    Raises:
        ValueError: Invalid volume or windows, more than 65,535 classes,
            nonfinite predictions or invalid normalized scores.
        TypeError: The predictor did not return an MLX float32 array.
    """
    if inputs.ndim != 5 or any(size < 1 for size in inputs.shape):
        raise ValueError("label inference requires nonempty (N, C, D, H, W) inputs")
    if inputs.dtype != (mx.float32 if isinstance(inputs, mx.array) else np.float32):
        raise ValueError("label inference requires float32 inputs")
    import_mlx()
    grid = _window_grid(
        cast(FloatArray | mx.array, inputs), roi_size, sw_batch_size, overlap,
        padding_mode, cval, preserve_window_strides,
    )
    importance = None if mode == "constant" else compute_importance_map(
        grid.roi, mode, sigma_scale, np.float32,
    ).reshape(1, 1, *grid.roi)

    def labels_output(
        channels: int, weights: mx.array, _copier: ThreadPoolExecutor | None,
    ) -> tuple[NDArray[np.uint16], MlxSlabAccumulator]:
        if channels > INVALID_LABEL:
            raise ValueError("label inference supports at most 65535 classes")
        labels = np.empty((inputs.shape[0], *inputs.shape[2:]), dtype=np.uint16)

        def store(image: int, first: int, slab: mx.array) -> None:
            values = np.asarray(slab, dtype=np.uint16)
            if np.any(values == INVALID_LABEL):
                raise ValueError("invalid count or non-finite score during label reduction")
            labels[image, first : first + values.shape[0]] = values

        return labels, MlxSlabAccumulator(
            grid.padded.shape[2:], grid.roi, grid.crop, channels, weights,
            mlx_sink=store, label_ids=mx.arange(channels, dtype=mx.uint16),
            unit_axes=grid.axes if importance is None else None,
            channel_chunk_size=channel_chunk_size,
        )

    with mx.stream(mx.gpu):
        return _mlx_sliding_window(
            grid, importance, lambda batch, _: predictor(batch), labels_output,
            overlap_prediction=False, check_finite=True,
        )


def _mlx_sliding_window[T](
    grid: _WindowGrid,
    importance: HostArray | None,
    predict: Callable[[mx.array, list[list[slice]]], object],
    allocate: Callable[[int, mx.array, ThreadPoolExecutor | None], tuple[T, MlxSlabAccumulator]],
    overlap_prediction: bool,
    check_finite: bool,
) -> T:
    """Use device patches and ordered FP32 slabs after shared argument validation."""
    padded, roi = grid.padded, grid.roi
    runtime = cast(MlxRuntime, mx)
    device_input = runtime.asarray(padded)
    # Reuse the standard NumPy importance map to preserve Gaussian exp rounding.
    weights = (
        mx.array(1, dtype=mx.float32) if importance is None else runtime.asarray(importance[0, 0])
    )
    output: T | None = None
    accumulator: MlxSlabAccumulator | None = None
    all_finite: mx.array | None = None
    pending: tuple[list[list[slice]], mx.array, mx.array | None] | None = None
    channels = 0
    pool_ctx = ThreadPoolExecutor(max_workers=1) if overlap_prediction else nullcontext(None)
    with pool_ctx as copier:
        primary_error: BaseException | None = None
        try:
            for coordinates in grid.batches:
                patches = [device_input[tuple(coord)] for coord in coordinates]
                batch = patches[0] if grid.single_view else mx.concatenate(patches, axis=0)
                prediction = predict(batch, coordinates)
                if not isinstance(prediction, mx.array):
                    raise TypeError("predictor must return one MLX array")
                if prediction.dtype != mx.float32:
                    raise TypeError("MLX accumulation requires float32 predictor output")
                if (
                    prediction.ndim != padded.ndim
                    or prediction.shape[0] != len(coordinates)
                    or prediction.shape[2:] != roi
                    or prediction.shape[1] < 1
                ):
                    raise ValueError(
                        "predictor output must match the window batch and ROI spatial shape"
                    )
                if accumulator is None:
                    channels = prediction.shape[1]
                    output, accumulator = allocate(channels, weights, copier)
                elif prediction.shape[1] != channels:
                    raise ValueError("predictor output channels must stay constant across windows")
                batch_finite: mx.array | None = None
                if check_finite:
                    batch_finite = mx.all(mx.isfinite(prediction))
                    all_finite = (
                        batch_finite if all_finite is None else (all_finite & batch_finite)
                    )
                apply_per_chunk = (
                    importance is not None and accumulator.channel_chunk_size is not None
                )
                weighted = (
                    prediction if importance is None or apply_per_chunk else prediction * weights
                )
                del prediction
                if overlap_prediction:
                    if batch_finite is not None:
                        runtime.async_eval(weighted, batch_finite)
                    else:
                        runtime.async_eval(weighted)
                    if pending is not None:
                        prior_coords, prior_weighted, prior_finite = pending
                        pending = None
                        if prior_finite is not None:
                            runtime.eval(prior_weighted, prior_finite)
                        else:
                            runtime.eval(prior_weighted)
                        accumulator.add_batch(
                            prior_coords, prior_weighted, apply_importance=apply_per_chunk
                        )
                        del prior_coords, prior_weighted, prior_finite
                    pending = (coordinates, weighted, batch_finite)
                else:
                    if batch_finite is not None:
                        runtime.eval(weighted, batch_finite)
                    else:
                        runtime.eval(weighted)
                    accumulator.add_batch(
                        coordinates, weighted, apply_importance=apply_per_chunk
                    )
                del weighted
            if pending is not None:
                last_coords, last_weighted, last_finite = pending
                pending = None
                if last_finite is not None:
                    runtime.eval(last_weighted, last_finite)
                else:
                    runtime.eval(last_weighted)
                if accumulator is None:
                    raise RuntimeError("MLX sliding window accumulator was not initialized")
                apply_per_chunk = (
                    importance is not None and accumulator.channel_chunk_size is not None
                )
                accumulator.add_batch(
                    last_coords, last_weighted, apply_importance=apply_per_chunk
                )
                del last_coords, last_weighted, last_finite
            if output is None or accumulator is None:
                raise RuntimeError("MLX sliding window produced no output")
            accumulator.finish()
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                if pending is not None:
                    if pending[2] is not None:
                        runtime.eval(pending[1], pending[2])
                    else:
                        runtime.eval(pending[1])
                if accumulator is not None:
                    accumulator.drain_copies()
            except Exception:
                if primary_error is None:
                    raise
            finally:
                if accumulator is not None:
                    accumulator.close()
    if check_finite and all_finite is not None and not bool(all_finite.item()):
        raise ValueError("predictor produced non-finite outputs")
    return output
