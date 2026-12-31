"""Measure discrete NIfTI labels without changing the underlying mask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from medmlx._roi import label_boxes, ndimage_module
from medmlx.payloads import QCLabel


def measure_labels(
    data: NDArray[np.generic], counts: list[tuple[int, int]], voxel_ml: float,
) -> list[QCLabel]:
    """Count 26-connected components per label in its tight native grid box.

    The box is half-open. A component touching a face is a coverage warning,
    since a saved mask cannot show what lies outside its field of view.
    """
    ndimage = ndimage_module()
    foreground = [(value, count) for value, count in counts if value]
    boxes = label_boxes(data, [value for value, _ in foreground])
    structure = np.ones((3, 3, 3), dtype=np.bool_)
    labels: list[QCLabel] = []
    for value, count in foreground:
        box = boxes.get(value)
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
