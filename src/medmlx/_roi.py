"""Shared operations on label masks, intensity samples and physical coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from importlib import import_module
from typing import Protocol, cast

import numpy as np
from medmlx_core.postprocess import binary_mask_slices
from numpy.typing import NDArray

from medmlx.payloads import RoiIntensityStats

type Points = NDArray[np.float64]


class Ndimage(Protocol):
    """SciPy operations used for measurement, scoring and scan alignment."""

    def binary_erosion(self, input: NDArray[np.bool_]) -> NDArray[np.bool_]: ...

    def find_objects(
        self, input: NDArray[np.generic], max_label: int = 0,
    ) -> list[tuple[slice, ...] | None]: ...

    def label(
        self, input: NDArray[np.bool_], structure: NDArray[np.bool_],
    ) -> tuple[NDArray[np.int32], int]: ...

    def map_coordinates(
        self, input: NDArray[np.float32], coordinates: Points, *, order: int, mode: str,
        output: type[np.float64],
    ) -> Points: ...


class _Tree(Protocol):
    def query(
        self, x: Points, *, distance_upper_bound: float = ..., workers: int = ...,
    ) -> tuple[Points, NDArray[np.int64]]: ...


def ndimage_module() -> Ndimage:
    try:
        return cast(Ndimage, import_module("scipy.ndimage"))
    except ImportError as error:
        raise ImportError("Mask measurement requires SciPy. Install medmlx[all]") from error


def spatial_tree(points: Points) -> _Tree:
    """Index physical coordinates for nearest-neighbor queries."""
    return cast(_Tree, import_module("scipy.spatial").cKDTree(points))


def label_boxes(
    data: NDArray[np.generic], values: Sequence[int],
) -> dict[int, tuple[slice, slice, slice]]:
    """Bound each present label without allocating a table for sparse, high-valued IDs."""
    if not values:
        return {}
    boxes: list[tuple[slice, ...] | None] | None = None
    highest = max(values)
    lowest = min(values)
    if lowest > 0 and highest <= np.iinfo(np.uint16).max:
        with suppress(ImportError):
            ndimage = ndimage_module()
            ids = data if data.dtype.kind in "iu" else data.astype(np.uint16)
            boxes = ndimage.find_objects(ids, max_label=highest)

    result: dict[int, tuple[slice, slice, slice]] = {}
    for value in values:
        box = (
            boxes[value - 1]
            if boxes is not None and 0 < value <= len(boxes)
            else binary_mask_slices(data == value)
        )
        if box is not None and len(box) == 3:
            result[value] = (box[0], box[1], box[2])
    return result


def finite_samples(samples: NDArray[np.generic]) -> NDArray[np.float64]:
    """Select finite ROI intensities for reductions in double precision."""
    return samples[np.isfinite(samples)].astype(np.float64, copy=False)


def intensity_stats(finite: NDArray[np.float64]) -> RoiIntensityStats:
    """Summarize a nonempty sample before report-specific rounding."""
    p5, p25, median, p75, p95 = (
        float(v) for v in np.percentile(finite, (5, 25, 50, 75, 95))
    )
    return {
        "mean": float(finite.mean()), "median": median, "std": float(finite.std()),
        "iqr": p75 - p25, "p5": p5, "p95": p95,
    }
