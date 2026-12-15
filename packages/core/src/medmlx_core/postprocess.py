"""CPU volume post-processing helpers shared across MedMLX segmentation runtimes."""

from __future__ import annotations

from importlib import import_module
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from medmlx_core.errors import MissingDependencyError


class _Ndimage(Protocol):
    def generate_binary_structure(self, rank: int, connectivity: int) -> NDArray[np.bool_]: ...
    def label(
        self, input_: NDArray[np.bool_], structure: NDArray[np.bool_] | None = None
    ) -> tuple[NDArray[np.intp], int]: ...


def binary_mask_slices(mask: NDArray[np.bool_]) -> tuple[slice, ...] | None:
    """Return the tight, half-open foreground box in array-axis order, or None if empty."""
    if mask.size == 0:
        return None
    if mask.ndim == 0:
        return () if bool(mask) else None
    box = [slice(None)] * mask.ndim
    # Reduce over contiguous planes first, then scan only the surviving box.
    # NIfTI volumes often arrive in Fortran order, while network outputs use C order.
    for axis in sorted(range(mask.ndim), key=lambda i: abs(mask.strides[i]), reverse=True):
        other_axes = tuple(i for i in range(mask.ndim) if i != axis)
        occupied = cast(NDArray[np.bool_], mask[tuple(box)].any(axis=other_axes))
        if not occupied.any():
            return None
        first = int(occupied.argmax())
        stop = occupied.size - int(occupied[::-1].argmax())
        box[axis] = slice(first, stop)
    return tuple(box)


def keep_largest_component(
    binary_image: NDArray[np.bool_],
    *,
    connectivity: int | None = None,
    keep_ties: bool = True,
) -> NDArray[np.bool_]:
    """Keep the largest connected component(s) of a foreground mask.

    Matches ``acvl_utils.morphology.morphology_helper.remove_all_but_largest_component``
    with full connectivity (``connectivity=None`` -> ``rank``) and optional tie
    retention (``keep_ties=True``), cropping to the foreground bounding box first.
    An all-background mask returns an all-``False`` boolean array of the same shape.
    """
    mask = np.asarray(binary_image, dtype=np.bool_)
    slices = binary_mask_slices(mask)
    if slices is None:
        return np.zeros_like(mask, dtype=np.bool_)
    if mask.ndim == 0:
        return mask.copy()

    try:
        ndimage = cast(_Ndimage, import_module("scipy.ndimage"))
    except ModuleNotFoundError as error:
        raise MissingDependencyError(
            "keep_largest_component requires scipy",
            extra="postprocess",
            hint="Install medmlx-core[postprocess].",
        ) from error
    rank = mask.ndim
    structure = ndimage.generate_binary_structure(
        rank, rank if connectivity is None else connectivity
    )
    labels, count = ndimage.label(mask[slices], structure=structure)
    if count == 1:
        retained = labels != 0
    else:
        sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
        sizes[0] = 0
        if keep_ties:
            keep = sizes == sizes.max()
            keep[0] = False
            retained = keep[labels]
        else:
            retained = labels == int(np.argmax(sizes))
    if retained.shape == mask.shape:
        return retained
    output = np.zeros_like(mask)
    output[slices] = retained
    return output


__all__ = ["binary_mask_slices", "keep_largest_component"]
