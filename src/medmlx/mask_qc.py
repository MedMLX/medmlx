"""Measure discrete NIfTI labels without changing the underlying mask."""

from __future__ import annotations

from importlib import import_module
from typing import Protocol, cast

import numpy as np
from medmlx_core.postprocess import binary_mask_slices
from numpy.typing import NDArray

from medmlx.payloads import QCLabel


class _Ndimage(Protocol):
    def find_objects(
        self, input: NDArray[np.generic], max_label: int,
    ) -> list[tuple[slice, ...] | None]: ...

    def label(
        self, input: NDArray[np.bool_], structure: NDArray[np.bool_],
    ) -> tuple[NDArray[np.int32], int]: ...


def measure_labels(
    data: NDArray[np.generic], counts: list[tuple[int, int]], voxel_ml: float,
) -> list[QCLabel]:
    """Count 26-connected components per label in its tight native grid box.

    The box is half-open. A component touching a face is a coverage warning,
    since a saved mask cannot show what lies outside its field of view.
    """
    try:
        ndimage = cast(_Ndimage, import_module("scipy.ndimage"))
    except ImportError as error:
        raise ImportError("Mask QC requires SciPy. Install medmlx[all]") from error
    foreground = [(value, count) for value, count in counts if value]
    if not foreground:
        return []
    # find_objects allocates one entry per possible ID. Sparse external labels
    # can be far larger than the number of voxels or the number of structures.
    highest = foreground[-1][0]
    boxes = None
    if foreground[0][0] > 0 and highest <= np.iinfo(np.uint16).max:
        ids = data if data.dtype.kind in "iu" else data.astype(np.uint16)
        boxes = ndimage.find_objects(ids, max_label=highest)
    structure = np.ones((3, 3, 3), dtype=np.bool_)
    labels: list[QCLabel] = []
    for value, count in foreground:
        box = boxes[value - 1] if boxes is not None else binary_mask_slices(data == value)
        if box is None:
            raise ValueError(f"Label {value} changed during measurement")
        regions, number = ndimage.label(data[box] == value, structure=structure)
        largest = count if number == 1 else int(np.bincount(regions.ravel())[1:].max())
        del regions
        faces: list[str] = []
        for axis, interval, size in zip("ijk", box, data.shape, strict=True):
            if interval.start == 0:
                faces.append(axis + "-")
            if interval.stop == size:
                faces.append(axis + "+")
        labels.append({
            "value": value, "name": None, "voxels": count, "volume_ml": count * voxel_ml,
            "components": int(number), "largest_component_voxels": largest,
            "bbox_ijk": [[s.start, s.stop] for s in box], "boundary_faces": faces, "flags": [],
        })
    return labels
