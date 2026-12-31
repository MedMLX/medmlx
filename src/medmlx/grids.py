"""Header-only geometry checks. Compare grids within one coordinate convention at a time."""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from medmlx_core.geometry import Float64Array, same_grid

from medmlx.outputs import readable_nifti
from medmlx.payloads import ImageGrid

if TYPE_CHECKING:
    from pydicom.dataset import Dataset


class _NiftiHeader(Protocol):
    def get_data_shape(self) -> tuple[int, ...]: ...
    def get_sform(self, coded: Literal[True]) -> tuple[Float64Array | None, int]: ...
    def get_qform(self, coded: Literal[True]) -> tuple[Float64Array | None, int]: ...
    def get_xyzt_units(self) -> tuple[str | None, str | None]: ...

_GRID_ATOL_MM = 1e-5
# Two files of one grid can store it with different rounding. Voxels are compared one to one,
# so accept corners that differ by less than this fraction of the smallest voxel size.
_GRID_TOLERANCE = 0.05
# Voxel volumes may differ by header rounding. More would change a reported volume.
_VOLUME_TOLERANCE = 1e-3


def _vector(header: Dataset, name: str, size: int) -> Float64Array:
    values = np.asarray(header.get(name, ()), dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid {name}")
    return values


class SliceStack:
    """Accumulate only plane geometry in the slice order used for conversion."""

    def __init__(self) -> None:
        self.positions: list[Float64Array] = []
        self.plane: tuple[int, int] = (0, 0)
        self.frame = ""
        self.axes = np.eye(4, dtype=np.float64)

    def add(self, header: Dataset) -> None:
        plane = int(header.get("Columns", 0)), int(header.get("Rows", 0))
        spacing = _vector(header, "PixelSpacing", 2)
        direction = _vector(header, "ImageOrientationPatient", 6).reshape(2, 3)
        position = _vector(header, "ImagePositionPatient", 3)
        frame = str(header.get("FrameOfReferenceUID", "") or "")
        if min(plane) < 1 or np.any(spacing <= 0):
            raise ValueError("Invalid image dimensions or pixel spacing")
        if not np.allclose(direction @ direction.T, np.eye(2), atol=1e-5, rtol=0):
            raise ValueError("Non-orthonormal DICOM orientation")
        # DICOM gives row spacing first. The first voxel index advances across columns.
        axes = direction.T * spacing[::-1]
        if self.positions:
            if (self.plane != plane or self.frame != frame
                    or not np.allclose(self.axes[:3, :2], axes, atol=_GRID_ATOL_MM, rtol=0)):
                raise ValueError("Dimensions, orientation, spacing or reference frame vary")
        else:
            self.plane, self.frame = plane, frame
            self.axes[:3, :2] = axes
            self.axes[:3, 3] = position
        self.positions.append(position)

    def grid(self) -> ImageGrid:
        count = len(self.positions)
        if count < 2:
            raise ValueError("A volume needs at least two positioned slices")
        step = (self.positions[-1] - self.positions[0]) / (count - 1)
        normal = np.cross(self.axes[:3, 0], self.axes[:3, 1])
        normal /= np.linalg.norm(normal)
        distance = float(normal @ step)
        if not np.isfinite(distance) or abs(distance) < _GRID_ATOL_MM:
            raise ValueError("Repeated slice locations")
        self.axes[:3, 2] = normal * distance
        expected = self.positions[0] + np.arange(count)[:, None] * self.axes[:3, 2]
        if np.any(np.linalg.norm(np.stack(self.positions) - expected, axis=1) > 0.001):
            raise ValueError("Nonuniform or displaced DICOM slices")
        grid: ImageGrid = {"shape": [*self.plane, count], "affine_mm": self.axes.tolist()}
        if self.frame:
            grid["frame_uid"] = self.frame
        return grid


def require_matching_affines(
    shape: tuple[int, ...], a: Float64Array, b: Float64Array,
) -> None:
    """Check equally shaped volumes for header rounding without tolerating misregistration."""
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.linalg.det(b[:3, :3]) == 0:
        raise ValueError("Invalid voxel-to-world transform")
    # Use the outer voxel edges, so that a single slice still has a thickness to compare.
    corners = np.array(np.meshgrid(*((-0.5, size - 0.5) for size in shape))).reshape(3, -1)
    shift = (a - b)[:3, :3] @ corners + (a - b)[:3, 3:]
    distance = float(np.linalg.norm(shift, axis=0).max())
    limit = _GRID_TOLERANCE * float(np.linalg.norm(b[:3, :3], axis=0).min())
    if distance > limit:
        raise ValueError(
            f"Mask and reference grids differ by up to {distance:.3g} mm. Resample one of them "
            "to the other's grid with nearest-neighbor interpolation"
        )
    # A thin mask can fit that limit with a different slice thickness.
    ratio = abs(float(np.linalg.det(a[:3, :3]) / np.linalg.det(b[:3, :3])))
    if abs(ratio - 1.0) > _VOLUME_TOLERANCE:
        raise ValueError(
            f"Mask and reference voxel volumes differ by {100.0 * abs(ratio - 1.0):.2g}%"
        )


def header_grid(header: _NiftiHeader, *, displacement: bool = False) -> ImageGrid:
    """Extract a coded spatial grid for a 3D volume or an ITK displacement field."""
    shape = header.get_data_shape()
    if displacement:
        if shape[3:] != (1, 3):
            raise ValueError("Expected a displacement field with shape (X, Y, Z, 1, 3)")
        shape = shape[:3]
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("Expected a 3D volume")
    affine, _ = header.get_sform(coded=True)
    if affine is None:
        affine, _ = header.get_qform(coded=True)
    if affine is None:
        raise ValueError("No coded NIfTI sform or qform")
    scale = {"unknown": 1.0, "meter": 1000.0, "mm": 1.0, "micron": 0.001}
    unit = header.get_xyzt_units()[0]
    if unit not in scale:
        raise ValueError("Unknown NIfTI spatial units")
    affine[:3] *= scale[unit]
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError("Invalid voxel-to-world transform")
    return {"shape": [int(d) for d in shape], "affine_mm": affine.tolist()}


def nifti_grid(path: Path, *, displacement: bool = False) -> ImageGrid:
    """Use the coded sform or qform without loading voxels, extensions or sidecar files."""
    import nibabel as nib

    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        block = stream.read(540)
    if len(block) >= 348 and block[344:348] == b"n+1\0":
        header = nib.Nifti1Header(block[:348], check=False)
    elif len(block) == 540 and block[4:8] == b"n+2\0":
        header = nib.Nifti2Header(block, check=False)
    else:
        raise ValueError("Expected a single-file NIfTI header")
    return header_grid(header, displacement=displacement)


def require_same(grids: Mapping[str, ImageGrid]) -> None:
    """Require the same physical grid without resampling or claiming registration."""
    reference, first = next(iter(grids.items()))
    frames = {g["frame_uid"] for g in grids.values() if "frame_uid" in g}
    if len(frames) > 1:
        raise ValueError("Different DICOM frames of reference")
    a = np.asarray(first["affine_mm"], dtype=np.float64)
    for name, grid in grids.items():
        if name == reference:
            continue
        b = np.asarray(grid["affine_mm"], dtype=np.float64)
        if same_grid(first["shape"], a, grid["shape"], b, atol_mm=_GRID_ATOL_MM):
            continue
        differences: list[str] = []
        if first["shape"] != grid["shape"]:
            differences.append(f"dimensions {first['shape']} vs {grid['shape']}")
        if not np.allclose(a[:3, 3], b[:3, 3], atol=_GRID_ATOL_MM, rtol=0):
            shift = np.linalg.norm(a[:3, 3] - b[:3, 3])
            differences.append(f"origins differ by {shift:g} mm")
        if not np.allclose(a[:3, :3], b[:3, :3], atol=_GRID_ATOL_MM, rtol=0):
            left = np.linalg.norm(a[:3, :3], axis=0)
            right = np.linalg.norm(b[:3, :3], axis=0)
            if not np.allclose(left, right, atol=_GRID_ATOL_MM, rtol=0):
                differences.append(f"spacing {left} vs {right} mm")
            else:
                differences.append("voxel axes differ in orientation")
        raise ValueError(f"Grid mismatch between {reference} and {name}: {', '.join(differences)}")


def check_paths(
    paths: Mapping[str, Path], *, known: Mapping[str, ImageGrid] | None = None,
) -> None:
    """Compare NIfTI channels with each other and any preflight DICOM grids in RAS mm."""
    grids = dict(known or {})
    for channel, path in paths.items():
        try:
            with readable_nifti("damaged NIfTI file"):
                grids[channel] = nifti_grid(path)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot verify grid for {channel}: {error}") from error
    require_same(grids)
