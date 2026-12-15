"""Convert DICOM inputs and summarize or preview NIfTI volumes and PNG masks.

These helpers let an agent go from a DICOM folder to a model input, and from a
model's output mask to label volumes and a picture. Summaries and previews need
nibabel and Pillow, and DICOM conversion uses SimpleITK and pydicom.
Install ``medmlx[all]`` for all helpers or ``medmlx[dicom]`` for conversion.

Nothing here interprets findings. Volumes are voxel counts times the affine's
voxel volume, and previews are display renderings of one slice.

Medical parsing admits at most 1 GiB of source and decoded data, 4096 DICOM
files, 256 series, and 1 GiB converted outputs. Preview PNGs are capped at
16 MiB. Inputs outside that supported envelope are rejected before full decode.
"""

from __future__ import annotations

import io
import json
import math
import os
import stat
import textwrap
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

from medmlx.payloads import (
    ConvertedSeries,
    DicomHeader,
    DicomSeries,
    OutputNamesFrom,
    OutputSummary,
    QCGeometry,
    QCMetrics,
)

if TYPE_CHECKING:
    import nibabel
    import numpy as np
    import SimpleITK
    from numpy.typing import NDArray
    from PIL import Image

# Integer masks with more distinct values than this are treated as images.
_MAX_LABELS = 512
_MASK_KINDS = {"binary_mask", "label_map"}
# Bound temporary arrays used to classify and count labels on strided volumes.
_SUMMARY_BLOCK_VOXELS = 262_144
_PREVIEW_SIZE = 512
_CT_WINDOW = (-160.0, 240.0)
_MIB = 1024 * 1024
# Admission policy for medical data parsed on behalf of API and MCP callers.
_MAX_INPUT_BYTES = 1024 * _MIB
_MAX_DECODED_BYTES = 1024 * _MIB
MAX_OUTPUT_BYTES = 1024 * _MIB
_MAX_SPATIAL_AXIS = 16_384
_MAX_NIFTI_AXES = 7
_MAX_DICOM_FILES = 4096
_MAX_DICOM_SERIES = 256
_MAX_LEGEND_CHARACTERS = 32_768
_MAX_LEGEND_LINES = 512
MAX_PREVIEW_BYTES = 16 * _MIB
# Distinct, muted colors that read on a gray scan; label n uses entry n % len.
_PALETTE = (
    (230, 97, 92), (93, 165, 218), (250, 164, 58), (96, 189, 104), (241, 124, 176),
    (178, 145, 47), (178, 118, 178), (222, 207, 63), (77, 201, 201), (241, 88, 84),
    (140, 140, 220), (160, 200, 120),
)
_MISSING = "{name} is required; install medmlx[{extra}]"
# DICOM objects that are not images: segmentations, structure sets, reports, plans.
_NOT_IMAGES = frozenset(
    {"SEG", "RTSTRUCT", "RTPLAN", "RTDOSE", "RTRECORD", "SR", "PR", "KO", "REG"},
)


def _resolve(path: str | Path, root: str | Path | None) -> Path:
    """Resolve ``path`` against ``root``, expanding ``~`` in both as readiness does."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute() and root is not None:
        candidate = Path(root).expanduser() / candidate
    return candidate.resolve()


def _nifti(path: Path) -> nibabel.Nifti1Image:
    """Open a spatial NIfTI, promoting 2D images to one slice before reorientation."""
    try:
        import nibabel as nib
        from nibabel.filebasedimages import ImageFileError
    except ImportError as error:
        raise ImportError(_MISSING.format(name="nibabel", extra="all")) from error
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size > _MAX_INPUT_BYTES:
        raise ValueError(
            f"{path} is {size} bytes; NIfTI inputs are limited to {_MAX_INPUT_BYTES} bytes"
        )
    try:
        image = nib.load(path)
    except ImageFileError as error:
        # nibabel cannot identify the file type, as for a PNG or .npy mask.
        raise ValueError(f"{path} is not a NIfTI image") from error
    if not isinstance(image, nib.Nifti1Image):
        raise ValueError(f"{path} is not a NIfTI image")
    if len(image.shape) < 2:
        raise ValueError(f"Expected at least a 2D NIfTI volume; got {len(image.shape)}D")
    if len(image.shape) > _MAX_NIFTI_AXES:
        raise ValueError(
            f"Expected at most {_MAX_NIFTI_AXES} NIfTI axes; got {len(image.shape)}"
        )
    spatial_shape = tuple(int(size) for size in image.shape[:3])
    if len(image.shape) == 2:
        spatial_shape += (1,)
    if any(size <= 0 or size > _MAX_SPATIAL_AXIS for size in spatial_shape):
        raise ValueError(
            f"NIfTI spatial axes are limited to {_MAX_SPATIAL_AXIS}; got {spatial_shape}"
        )
    voxels = math.prod(spatial_shape)
    # Scaling an integer proxy may promote it to float64. This conservative
    # estimate also covers orientation copies before a full array is requested.
    itemsize = max(8, int(image.get_data_dtype().itemsize))
    decoded_bytes = voxels * itemsize
    if decoded_bytes > _MAX_DECODED_BYTES:
        raise ValueError(
            f"{path} would decode {voxels} voxels into at least {decoded_bytes} bytes; "
            f"NIfTI decoded data is limited to {_MAX_DECODED_BYTES} bytes"
        )
    zooms = image.header.get_zooms()[:3]
    if not all(math.isfinite(size) and size > 0 for size in zooms):
        raise ValueError(f"{path} has invalid spatial zooms {zooms}")
    if len(image.shape) == 2:
        import numpy as np

        return type(image)(np.asanyarray(image.dataobj)[:, :, None], image.affine, image.header)
    return image


def _frame_indices(frame: int, axes: tuple[int, ...]) -> tuple[int, ...]:
    """Index nonspatial axes in NIfTI storage order (fourth axis varies fastest)."""
    import numpy as np

    count = math.prod(axes)
    if not 0 <= frame < count:
        raise ValueError(f"Requested frame {frame} outside the available {count} frame(s)")
    return tuple(int(i) for i in np.unravel_index(frame, axes, order="F"))


def _canonical_frame(path: Path, frame: int) -> tuple[nibabel.Nifti1Image, tuple[int, ...]]:
    """Select one frame on disk before reorientation, retaining the nonspatial shape."""
    import nibabel as nib

    image = _nifti(path)
    axes = image.shape[3:]
    indices = _frame_indices(frame, axes)
    if indices:
        selected = (slice(None),) * 3 + indices
        image = type(image)(image.dataobj[selected], image.affine, image.header)
    return nib.as_closest_canonical(image), axes


def _millimetres_per_unit(image: nibabel.Nifti1Image) -> float:
    """Convert declared spatial units; retain the existing mm assumption when unspecified."""
    return {"meter": 1000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}[
        image.header.get_xyzt_units()[0]
    ]


def _label_counts(data: NDArray[np.generic]) -> list[tuple[int, int]] | None:
    """Return sorted counts for at most 512 integral values, or None for an image."""
    import numpy as np

    kind = data.dtype.kind
    if kind not in "buif" or (kind == "f" and not data.size):
        return None
    # Walk in storage order, including reversed and noncontiguous canonical views.
    blocks = np.nditer(data, flags=["external_loop", "buffered", "zerosize_ok"],
                       order="K", buffersize=_SUMMARY_BLOCK_VOXELS)
    if kind == "u" and data.itemsize <= 2:
        # bincount widens to intp. Only one block needs that copy at a time.
        histogram = np.zeros(1 << (8 * data.itemsize), dtype=np.intp)
        for block in blocks:
            counts = np.bincount(block)
            histogram[:counts.size] += counts
        values = np.flatnonzero(histogram)
        if values.size > _MAX_LABELS:
            return None
        return [(int(value), int(histogram[value])) for value in values]

    totals: Counter[int] = Counter()
    for block in blocks:
        if kind == "f" and (
            not np.isfinite(block).all() or not np.array_equal(block, np.rint(block))
        ):
            return None
        values, counts = np.unique(block, return_counts=True)
        if values.size > _MAX_LABELS:
            return None
        for value, count in zip(values.tolist(), counts.tolist(), strict=True):
            totals[int(value)] += count
        if len(totals) > _MAX_LABELS:
            return None
    return sorted(totals.items())


def _qc_image(path: Path) -> tuple[nibabel.Nifti1Image, QCGeometry]:
    """Require an explicit physical transform for the original 3D source or mask."""
    import numpy as np
    from nibabel.orientations import aff2axcodes

    from medmlx.grids import header_grid

    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Mask QC requires single-file 3D NIfTI inputs")
    image = _nifti(path)
    grid = header_grid(image.header)
    affine = np.asarray(grid["affine_mm"], dtype=np.float64)
    return image, {
        **grid, "orientation": "".join(code or "?" for code in aff2axcodes(affine)),
        "spacing_mm": np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        "qform_code": int(image.get_qform(coded=True)[1]),
        "sform_code": int(image.get_sform(coded=True)[1]),
    }


def measure_mask(image_path: Path, mask_path: Path) -> QCMetrics:
    """Measure only matched 3D label maps, without resampling or interpreting intensities."""
    import numpy as np
    from nibabel.spatialimages import HeaderDataError

    from medmlx.grids import require_same
    from medmlx.mask_qc import measure_labels

    try:
        _, source = _qc_image(image_path)
        mask, grid = _qc_image(mask_path)
        require_same({"image": source, "mask": grid})
        data = np.asanyarray(mask.dataobj)
    except (HeaderDataError, EOFError, KeyError) as error:
        raise ValueError(f"Unreadable NIfTI input: {error}") from error
    counts = _label_counts(data)
    if counts is None or any(value < 0 for value, _ in counts):
        raise ValueError(f"Mask requires at most {_MAX_LABELS} nonnegative integral values")
    affine = np.asarray(grid["affine_mm"], dtype=np.float64)
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    if not math.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError("Invalid mask voxel volume")
    return {
        "image_grid": source, "mask_grid": grid,
        "labels": measure_labels(data, counts, voxel_ml),
    }


def summarize_output(
    path: str | Path, *, labels: Mapping[int, str] | None = None, root: str | Path | None = None,
    artifact_kind: str | None = None, frame: int = 0,
) -> OutputSummary:
    """Summarize NIfTI intensities, NIfTI mask volumes or PNG mask pixel counts.

    A declared artifact kind selects the interpretation. Without one, integer-valued
    volumes with at most 512 distinct values are treated as label
    masks; every nonzero label is reported with its voxel count and volume in
    millilitres from the affine's voxel volume. ``labels`` supplies names, such as
    a model's declared label map. Other volumes report their value range.
    Declared spatial units are converted to millimetres; unspecified units are
    treated as millimetres.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: Unsupported file format, mask values or image dimensions.
        ImportError: The required image reader is missing.
    """
    import numpy as np

    file = _resolve(path, root)
    if file.suffix.lower() == ".png":
        _frame_indices(frame, ())
        with _open_raster(file, mask=True) as image_mask:
            return _pixel_summary(file, image_mask, labels, artifact_kind)
    image, axes = _canonical_frame(file, frame)
    return _summarize(file, image, np.asanyarray(image.dataobj), labels, artifact_kind, axes, frame)


def _summarize(
    file: Path, image: nibabel.Nifti1Image, data: NDArray[np.generic],
    labels: Mapping[int, str] | None, artifact_kind: str | None, axes: tuple[int, ...], frame: int,
) -> OutputSummary:
    """Measure the canonical volume used for both the report and the preview."""
    import numpy as np
    from nibabel.affines import voxel_sizes

    scale = _millimetres_per_unit(image)
    affine = image.affine
    if affine is None:
        raise ValueError(f"{file} has no spatial affine")
    # The selected sform can describe a different grid from the header's pixdim.
    zooms = [float(size) * scale for size in voxel_sizes(affine)]
    # Multiplying axis lengths overstates voxel volume when the affine has shear.
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) * scale**3 / 1000.0
    if not math.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError(f"{file} has an invalid affine voxel volume")
    summary: OutputSummary = {
        "path": file.as_posix(), "shape": [*data.shape, *axes],
        "spacing_mm": zooms, "dtype": str(data.dtype), "kind": "image",
        "labels": [], "value_range": None, "names_from": None,
    }
    if axes:
        summary["frame"] = frame
    counts = _label_counts(data) if artifact_kind is None or artifact_kind in _MASK_KINDS else None
    if artifact_kind in _MASK_KINDS and (counts is None or any(value < 0 for value, _ in counts)):
        raise ValueError(f"Mask requires at most {_MAX_LABELS} nonnegative integral values")
    if counts is not None:
        names = labels or {}
        summary["kind"] = "labels"
        summary["labels"] = [
            {"value": value, "name": names.get(value), "voxels": count,
             "volume_ml": round(count * voxel_ml, 3)}
            for value, count in counts if value != 0
        ]
    elif data.size:
        # Conversion of real extrema to float preserves their order. Other dtypes
        # retain the float64 conversion used for NIfTI image intensity ranges.
        values = data if data.dtype.kind in "buif" else data.astype(np.float64)
        low = float(np.fmin.reduce(values, axis=None))
        high = float(np.fmax.reduce(values, axis=None))
        if math.isfinite(low) and math.isfinite(high):
            summary["value_range"] = [low, high]
    return summary


def _display(plane: NDArray[np.generic]) -> NDArray[np.generic]:
    """Show an RAS axial plane radiologically: anterior up, patient right on the left."""
    return plane[::-1, ::-1].T


def _most_foreground_slice(data: NDArray[np.generic]) -> int:
    """Count foreground per axial slice in storage order, one plane at a time."""
    import numpy as np

    counts = np.zeros(data.shape[2], dtype=np.intp)
    axis = int(np.argmax(np.abs(data.strides)))
    for index, plane in enumerate(np.moveaxis(data, axis, 0)):
        if axis == 2:
            counts[index] = np.count_nonzero(plane)
        else:
            counts += np.count_nonzero(plane, axis=0)
    return int(np.argmax(counts))


def _scan_plane(
    path: Path, output: nibabel.Nifti1Image, output_shape: tuple[int, ...], z: int, frame: int,
) -> NDArray[np.generic]:
    """Check the physical grid and read the native slice for the requested axial plane."""
    import numpy as np
    from medmlx_core.geometry import same_grid
    from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation

    scan = _nifti(path)
    affine = scan.affine
    if affine is None or output.affine is None:
        raise ValueError("Output affine differs from scan affine; overlay grids must match")
    orientation = io_orientation(affine)
    axis_order = np.argsort(orientation[:, 0])
    shape = tuple(scan.shape[int(axis)] for axis in axis_order)
    if shape != output_shape:
        raise ValueError(f"Output grid {list(output_shape)} differs from scan grid {list(shape)}")
    canonical_affine = affine @ inv_ornt_aff(orientation, scan.shape[:3])
    output_mm = output.affine.copy()
    output_mm[:3] *= _millimetres_per_unit(output)
    canonical_affine[:3] *= _millimetres_per_unit(scan)
    if not same_grid(output_shape, output_mm, shape, canonical_affine, atol_mm=1e-5):
        raise ValueError("Output affine differs from scan affine; overlay grids must match")

    axis = int(axis_order[2])
    native_z = z if orientation[axis, 1] > 0 else scan.shape[axis] - 1 - z
    # A static source image may underlie every frame of a mask.
    indices = _frame_indices(frame, scan.shape[3:]) if len(scan.shape) > 3 else ()
    selection: list[slice | int] = [slice(None), slice(None), slice(None), *indices]
    selection[axis] = slice(native_z, native_z + 1)
    return apply_orientation(scan.dataobj[tuple(selection)], orientation)[:, :, 0]


def preview_output(
    path: str | Path, *, image_path: str | Path | None = None, root: str | Path | None = None,
    labels: Mapping[int, str] | None = None, names_from: OutputNamesFrom = None,
    artifact_kind: str | None = None, frame: int = 0,
) -> bytes:
    """Render one axial NIfTI slice or one PNG mask, optionally over its source image.

    Volumes are reoriented to RAS and shown radiologically: patient right on the
    image left, anterior at the top. For a label mask the slice with the most
    labeled voxels is shown, colored by label; otherwise the middle slice. A
    scan whose values reach below -500 is shown in a soft-tissue CT window
    (-160 to 240 HU); other scans use their 1st to 99th percentiles.
    Overlays require matching shapes and canonical affines within 1e-5 mm; images
    on different physical grids must be registered or resampled first.
    Named labels appear in a legend. PNG text fields contain ``labels`` as JSON
    and ``names_from`` as ``outputs``, ``declaration`` or ``null``.

    Raises:
        FileNotFoundError: A path does not exist.
        ValueError: Unsupported format, image size or mismatched overlay grids.
        ImportError: nibabel or Pillow is not installed.
    """
    png, _ = preview_with_summary(
        path, image_path=image_path, root=root, labels=labels, names_from=names_from,
        artifact_kind=artifact_kind, frame=frame,
    )
    return png


def _qc_slice(data: NDArray[np.generic], label: int, boundary: bool) -> int:
    """Select a flagged structure in canonical space, showing an edge when requested."""
    if label == 0:
        return data.shape[2] // 2
    selected = data == label
    if boundary:
        # Keep the six outer faces only. The original mask is never modified.
        selected[1:-1, 1:-1, 1:-1] = False
    if not selected.any():
        raise ValueError("Flagged label or boundary changed after measurement")
    return _most_foreground_slice(selected)


def _qc_panel(
    source: Image.Image, overlay: Image.Image, selected: NDArray[np.bool_],
    size: tuple[int, int], summary: OutputSummary, focus: int, index: int,
) -> Image.Image:
    """Show a clean reference and the selected label with the same orientation and window."""
    from medmlx_core.postprocess import binary_mask_slices
    from PIL import Image, ImageDraw, ImageFont

    side, heading, gap = _PREVIEW_SIZE, 36, 12
    width, height = size
    offset = ((side - width) // 2, heading + (side - height) // 2)
    box = binary_mask_slices(selected)
    canvas = Image.new("RGB", (2 * side + gap if box else side, heading + side))
    canvas.paste(source.resize(size, Image.Resampling.BILINEAR), offset)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    title = f"Source   /   Axial slice {index + 1} of {summary['shape'][2]}"
    if box is None:
        title += "   /   Empty mask"
    draw.text((12, heading // 2), title, font=font, anchor="lm", fill="white")
    if box is None:
        return canvas

    rows, cols = box
    # Crop from native pixels, keeping the physical aspect and the entire label.
    zoom = min(8, width, height, int(0.75 * min(
        source.width / (cols.stop - cols.start), source.height / (rows.stop - rows.start),
    )))
    detail = ""
    if zoom >= 2:
        w, h = source.width / zoom, source.height / zoom
        x = max(0.0, min(source.width - w, (cols.start + cols.stop - w) / 2))
        y = max(0.0, min(source.height - h, (rows.start + rows.stop - h) / 2))
        view = (x, y, x + w, y + h)
        overlay = overlay.resize(size, Image.Resampling.BILINEAR, box=view)
        sx, sy = width / source.width, height / source.height
        left, top = offset[0] + x * sx, offset[1] + y * sy
        draw.rectangle((left, top, left + w * sx - 1, top + h * sy - 1),
                       outline="white", width=1)
        detail = f"   /   {zoom}x detail"
    else:
        overlay = overlay.resize(size, Image.Resampling.BILINEAR)
    canvas.paste(overlay, (side + gap + offset[0], offset[1]))
    row = next((item for item in summary["labels"] if item["value"] == focus), None)
    if row is None:
        raise ValueError(f"Focus label {focus} is not present in mask summary")
    name = " ".join((row["name"] or "").split())
    prefix = f"Label {focus}"
    suffix = f"   /   {row['volume_ml']} mL{detail}"
    caption = f"{prefix}   {name}{suffix}" if name else prefix + suffix
    if len(caption) > 90 or draw.textlength(caption, font=font) > side - 24:
        caption = prefix + suffix
    draw.text((side + gap + 12, heading // 2), caption, font=font, anchor="lm", fill="white")
    return canvas


def preview_with_summary(
    path: str | Path, *, image_path: str | Path | None, root: str | Path | None,
    labels: Mapping[int, str] | None, names_from: OutputNamesFrom,
    artifact_kind: str | None = None, frame: int = 0,
    focus_label: int | None = None, boundary: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Render a PNG and return the summary used to choose its slice, colors and legend."""
    import numpy as np

    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError(_MISSING.format(name="Pillow", extra="all")) from error
    output = _resolve(path, root)
    if output.suffix.lower() == ".png":
        _frame_indices(frame, ())
        background = None if image_path is None else _resolve(image_path, root)
        return _pixel_preview(output, background, labels, artifact_kind, names_from)
    volume, axes = _canonical_frame(output, frame)
    data = np.asanyarray(volume.dataobj)
    summary = _summarize(output, volume, data, labels, artifact_kind, axes, frame)
    summary["names_from"] = names_from
    mask = summary["kind"] == "labels"
    if focus_label is not None:
        if focus_label == 0 and summary["labels"]:
            raise ValueError("Focus label 0 requires an empty mask")
        index = _qc_slice(data, focus_label, boundary)
        summary["axial_index"] = index
    else:
        index = _most_foreground_slice(data) if mask else data.shape[2] // 2
    label_plane = _display(data[:, :, index]) if mask else None
    if image_path is not None:
        if artifact_kind is not None and not mask:
            raise ValueError("An overlay requires a mask output")
        scan = _scan_plane(_resolve(image_path, root), volume, data.shape, index, frame)
        plane = _display(scan).astype(np.float64)
    elif label_plane is not None:
        plane = np.zeros(label_plane.shape)
    else:
        plane = _display(data[:, :, index]).astype(np.float64)
    finite = plane[np.isfinite(plane)]
    if image_path is not None and finite.size and float(finite.min()) < -500:
        low, high = _CT_WINDOW
    elif finite.size:
        low, high = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
    else:
        low, high = 0.0, 1.0
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1)
    np.nan_to_num(gray, copy=False)
    gray *= 255
    rgb = np.empty((*gray.shape, 3), dtype=np.uint8)
    rgb[:] = gray[:, :, None]
    selected = None
    if label_plane is not None:
        if focus_label == 0:
            selected = np.zeros(label_plane.shape, dtype=bool)
        elif focus_label is not None:
            selected = label_plane == focus_label
        else:
            selected = label_plane != 0
        # Reduce in the label's own dtype so even values above int64 match the legend.
        indices = np.remainder(label_plane[selected], len(_PALETTE)).astype(np.intp)
        colors = (0.55 * np.asarray(_PALETTE))[indices]
        colors += 0.45 * gray[selected, None]
        rgb[selected] = colors
    picture = Image.fromarray(rgb)
    # Keep the physical aspect: columns follow x spacing, rows follow y spacing.
    x_mm, y_mm = summary["spacing_mm"][:2]
    width, height = picture.width * x_mm, picture.height * y_mm
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise ValueError(f"{output} has invalid spatial zooms ({x_mm}, {y_mm})")
    scale = _PREVIEW_SIZE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    sharp = label_plane is not None and image_path is None
    if focus_label is not None and selected is not None:
        picture = _qc_panel(Image.fromarray(gray.astype(np.uint8)), picture, selected, size,
                            summary, focus_label, index)
    else:
        mode = Image.Resampling.NEAREST if sharp else Image.Resampling.BILINEAR
        picture = picture.resize(size, mode)
    return _encode_preview(picture, summary), summary


def _encode_preview(picture: Image.Image, summary: OutputSummary) -> bytes:
    """Add the label legend and embed the same label counts returned by the summary."""
    from PIL import Image, ImageDraw, PngImagePlugin

    legend_characters = sum(len(row["name"] or "") for row in summary["labels"])
    if legend_characters > _MAX_LEGEND_CHARACTERS:
        raise ValueError(
            f"Preview legends are limited to {_MAX_LEGEND_CHARACTERS} characters"
        )
    legend = [
        (row["value"], line)
        for row in summary["labels"] if row["name"] is not None
        for line in textwrap.wrap(f"{row['value']}: {row['name']}", width=60)
    ]
    if len(legend) > _MAX_LEGEND_LINES:
        raise ValueError(f"Preview legends are limited to {_MAX_LEGEND_LINES} wrapped lines")
    if legend and "axial_index" not in summary:
        canvas = Image.new("RGB", (max(picture.width, 400), picture.height + 18 * len(legend) + 8))
        canvas.paste(picture, ((canvas.width - picture.width) // 2, 0))
        draw = ImageDraw.Draw(canvas)
        for index, (value, line) in enumerate(legend):
            top = picture.height + 4 + index * 18
            draw.rectangle((4, top, 14, top + 10), fill=_PALETTE[value % len(_PALETTE)])
            draw.text((20, top), line, fill="white")
        picture = canvas
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("labels", json.dumps(summary["labels"]))
    metadata.add_text("names_from", summary["names_from"] or "null")
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", pnginfo=metadata)
    png = buffer.getvalue()
    if len(png) > MAX_PREVIEW_BYTES:
        raise ValueError(
            f"Preview is {len(png)} bytes; PNG output is limited to {MAX_PREVIEW_BYTES} bytes"
        )
    return png


@contextmanager
def _open_raster(path: Path, *, mask: bool) -> Generator[Image.Image]:
    """Admit a single PNG mask or PNG/JPEG source frame before decoding pixels."""
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size > _MAX_INPUT_BYTES:
        raise ValueError(f"Raster exceeds the input size limit: {path}")
    with Image.open(path, formats=("PNG",) if mask else ("PNG", "JPEG")) as picture:
        if (max(picture.size) > _MAX_SPATIAL_AXIS
                or picture.width * picture.height * 4 > _MAX_DECODED_BYTES
                or getattr(picture, "n_frames", 1) != 1):
            raise ValueError(f"Expected a single frame within the raster size limits: {path}")
        if mask and picture.mode not in ("1", "L", "P", "I;16"):
            raise ValueError("Expected a single-channel integer PNG mask")
        yield picture


def _pixel_summary(
    path: Path, image: Image.Image, labels: Mapping[int, str] | None, artifact_kind: str | None,
) -> OutputSummary:
    """Count stored PNG label values on the source pixel grid without assuming calibration."""
    import numpy as np

    if artifact_kind is not None and artifact_kind not in _MASK_KINDS:
        raise ValueError("PNG summaries require a mask artifact")
    data = np.asarray(image)
    counts = _label_counts(data)
    if counts is None:
        raise ValueError(f"Expected a PNG mask with at most {_MAX_LABELS} distinct labels")
    names = labels or {}
    return {
        "path": str(path), "shape": list(data.shape), "spacing_mm": [], "dtype": str(data.dtype),
        "kind": "labels", "value_range": None, "names_from": None,
        "labels": [
            {"value": value, "name": names.get(value), "pixels": count,
             "voxels": None, "volume_ml": None} for value, count in counts if value != 0
        ],
    }


def _pixel_preview(
    path: Path, background: Path | None, labels: Mapping[int, str] | None,
    artifact_kind: str | None, names_from: OutputNamesFrom,
) -> tuple[bytes, OutputSummary]:
    """Overlay PNG labels in raster row/column order, retaining RGB background colors."""
    import numpy as np
    from PIL import Image

    with _open_raster(path, mask=True) as mask:
        summary = _pixel_summary(path, mask, labels, artifact_kind)
        summary["names_from"] = names_from
        width, height = mask.size
        scale = _PREVIEW_SIZE / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        plane = np.asarray(mask.resize(size, Image.Resampling.NEAREST))
    if background is None:
        rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    else:
        with _open_raster(background, mask=False) as source:
            if source.size != (width, height):
                raise ValueError("PNG mask and background must have the same pixel dimensions")
            if source.mode in ("I", "I;16"):
                # Converting a 16-bit radiograph directly to RGB clips every value above 255.
                resized = source.resize(size, Image.Resampling.BILINEAR)
                gray = np.asarray(resized, dtype=np.float64)
                low, high = np.percentile(gray, (1, 99))
                display = np.clip((gray - low) / max(high - low, 1), 0, 1) * 255
                rgb = np.repeat(display.astype(np.uint8)[:, :, None], 3, axis=2)
            else:
                rgb = np.array(source.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    selected = plane != 0
    indices = np.remainder(plane[selected], len(_PALETTE)).astype(np.intp)
    rgb[selected] = 0.55 * np.asarray(_PALETTE)[indices] + 0.45 * rgb[selected]
    return _encode_preview(Image.fromarray(rgb), summary), summary


def _series_reader() -> SimpleITK.ImageSeriesReader:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise ImportError(_MISSING.format(name="SimpleITK", extra="dicom")) from error
    return sitk.ImageSeriesReader()


def _series_info(uid: str, files: tuple[str, ...]) -> DicomHeader:
    """Read the first file's header once for the requested series metadata."""
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(files[0])
    reader.ReadImageInformation()

    def tag(key: str) -> str | None:
        return (reader.GetMetaData(key).strip() or None) if reader.HasMetaDataKey(key) else None

    return {"series_uid": uid, "modality": tag("0008|0060"),
            "description": tag("0008|103e"), "files": len(files)}


def _admit_dicom_directory(folder: Path) -> None:
    """Bound a nonrecursive DICOM scan before GDCM inspects directory entries."""
    entries = 0
    total_bytes = 0
    with os.scandir(folder) as listing:
        for entry in listing:
            entries += 1
            if entries > _MAX_DICOM_FILES:
                raise ValueError(
                    f"DICOM folders are limited to {_MAX_DICOM_FILES} directory entries"
                )
            if entry.is_dir(follow_symlinks=False):
                continue
            details = entry.stat(follow_symlinks=True)
            if not stat.S_ISREG(details.st_mode):
                raise ValueError(f"DICOM folder contains a non-regular file: {entry.path}")
            total_bytes += details.st_size
            if total_bytes > _MAX_INPUT_BYTES:
                raise ValueError(
                    f"DICOM folder inputs are limited to {_MAX_INPUT_BYTES} aggregate bytes"
                )


def _admit_dicom_files(files: tuple[str, ...]) -> None:
    """Validate the bounded regular-file list returned by GDCM for one series."""
    if not files:
        raise ValueError("DICOM series contains no files")
    if len(files) > _MAX_DICOM_FILES:
        raise ValueError(f"DICOM series are limited to {_MAX_DICOM_FILES} files")
    total_bytes = 0
    for name in files:
        details = Path(name).stat()
        if not stat.S_ISREG(details.st_mode):
            raise ValueError(f"DICOM series contains a non-regular file: {name}")
        total_bytes += details.st_size
        if total_bytes > _MAX_INPUT_BYTES:
            raise ValueError(
                f"DICOM series inputs are limited to {_MAX_INPUT_BYTES} aggregate bytes"
            )


def _dicom_integer(
    reader: SimpleITK.ImageFileReader, key: str, label: str, *, default: int | None = None,
) -> int:
    """Read one positive integer needed to bound a DICOM file's decoded pixels."""
    if not reader.HasMetaDataKey(key):
        if default is not None:
            return default
        raise ValueError(f"DICOM image has no {label} ({key})")
    try:
        value = int(reader.GetMetaData(key).strip())
    except ValueError as error:
        raise ValueError(f"DICOM image has invalid {label} ({key})") from error
    if value <= 0:
        raise ValueError(f"DICOM image has invalid {label} ({key})")
    return value


def _slice_position(values: Sequence[str | float]) -> tuple[float, float, float]:
    """Read a finite DICOM Image Position (Patient) in LPS millimeters."""
    if len(values) != 3:
        raise ValueError("DICOM slice position requires three coordinates")
    position = float(values[0]), float(values[1]), float(values[2])
    if not all(math.isfinite(value) for value in position):
        raise ValueError("DICOM slice position must be finite")
    return position


def _dicom_positions(
    reader: SimpleITK.ImageFileReader, name: str, frames: int,
) -> list[tuple[float, float, float]]:
    """Read source slice origins without decoding pixels or inferring missing positions."""
    if frames == 1:
        if not reader.HasMetaDataKey("0020|0032"):
            raise ValueError("Cannot verify DICOM slice spacing without Image Position (Patient)")
        return [_slice_position(reader.GetMetaData("0020|0032").split("\\"))]

    from pydicom.dataset import Dataset
    from pydicom.filereader import dcmread

    header = dcmread(
        name, specific_tags=["PerFrameFunctionalGroupsSequence"], stop_before_pixels=True,
    )
    groups = cast(Sequence[Dataset], header.get("PerFrameFunctionalGroupsSequence", ()))
    if len(groups) != frames:
        raise ValueError("Cannot verify DICOM slice spacing without per-frame positions")
    positions: list[tuple[float, float, float]] = []
    for group in groups:
        planes = cast(Sequence[Dataset], group.get("PlanePositionSequence", ()))
        if len(planes) != 1:
            raise ValueError("Cannot verify DICOM slice spacing without a frame plane position")
        origin = cast(Sequence[float], planes[0].get("ImagePositionPatient", ()))
        positions.append(_slice_position(origin))
    return positions


def _admit_dicom_decode(files: tuple[str, ...]) -> list[tuple[float, float, float]]:
    """Bound decoded pixels and collect ordered slice positions before reading the series."""
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    decoded_bytes = 0
    positions: list[tuple[float, float, float]] = []
    for name in files:
        reader.SetFileName(name)
        reader.ReadImageInformation()
        rows = _dicom_integer(reader, "0028|0010", "rows")
        columns = _dicom_integer(reader, "0028|0011", "columns")
        frames = _dicom_integer(reader, "0028|0008", "number of frames", default=1)
        samples = _dicom_integer(reader, "0028|0002", "samples per pixel", default=1)
        bits = _dicom_integer(reader, "0028|0100", "bits allocated")
        if rows > _MAX_SPATIAL_AXIS or columns > _MAX_SPATIAL_AXIS:
            raise ValueError(
                f"DICOM spatial axes are limited to {_MAX_SPATIAL_AXIS}; got {rows}x{columns}"
            )
        decoded_bytes += rows * columns * frames * samples * ((bits + 7) // 8)
        if decoded_bytes > _MAX_DECODED_BYTES:
            raise ValueError(
                f"DICOM series would decode at least {decoded_bytes} bytes; decoded data is "
                f"limited to {_MAX_DECODED_BYTES} bytes"
            )
        if len(files) > 1 or frames > 1:
            positions.extend(_dicom_positions(reader, name, frames))
    return positions


def _check_slice_positions(
    image: SimpleITK.Image, positions: list[tuple[float, float, float]],
) -> None:
    """Compare source LPS positions with the actual regular grid before publishing it."""
    if not positions:  # One single-frame instance has no interslice spacing.
        return
    size = image.GetSize()
    if len(size) not in (3, 4) or math.prod(size[2:]) != len(positions):
        raise ValueError("DICOM slice count differs from the output grid")
    for ordinal, origin in enumerate(positions):
        # ITK stacks 2D instances along z and 3D instances along a fourth axis.
        volume, z = divmod(ordinal, size[2])
        index = (0, 0, z, volume) if len(size) == 4 else (0, 0, z)
        predicted = image.TransformIndexToPhysicalPoint(index)[:3]
        shift = math.dist(origin, predicted)
        # Allow decimal rounding in patient coordinates (one micron).
        if not math.isfinite(shift) or shift > 0.001:
            raise ValueError(
                f"DICOM slice position differs from the output grid by {shift:g} mm "
                f"at index {index}; conversion requires uniform slice spacing"
            )


def list_dicom_series(
    directory: str | Path, *, root: str | Path | None = None,
) -> list[DicomSeries]:
    """List series in one folder with acquisition metadata for model discovery.

    Each row includes the original modality, a normalized image_input when usable,
    and review notes for conflicting, unsupported or incomplete headers. No pixel
    data is decoded. Pass these rows to list_models(dicom_series=...).

    Raises:
        NotADirectoryError: ``directory`` is not a folder.
        ValueError: The folder exceeds the medical-data policy.
        ImportError: SimpleITK is not installed.
    """
    from medmlx.dicom_inputs import inspect_series

    folder = _resolve(directory, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    _admit_dicom_directory(folder)
    reader = _series_reader()
    series = reader.GetGDCMSeriesIDs(str(folder))
    if len(series) > _MAX_DICOM_SERIES:
        raise ValueError(f"DICOM folders are limited to {_MAX_DICOM_SERIES} series")
    result: list[DicomSeries] = []
    for uid in sorted(series):
        files = reader.GetGDCMSeriesFileNames(str(folder), uid)
        _admit_dicom_files(files)
        result.append(inspect_series(_series_info(uid, files), files, len(result) + 1))
    return result


def convert_dicom(
    directory: str | Path, output_path: str | Path, *, series_uid: str | None = None,
    root: str | Path | None = None, expected_series: DicomSeries | None = None,
) -> ConvertedSeries:
    """Write one DICOM series as NIfTI, keeping its geometry and rescaled values (HU for CT).

    With one series in the folder ``series_uid`` may be omitted. The output name
    must end in ``.nii.gz`` or ``.nii``; a completed temporary file is published
    without replacing an existing file, including one created during conversion.
    For stacks, each source slice must have a patient position within 0.001 mm
    of its output grid point. Multiframe instances need per-frame positions.
    Pass the discovery row as ``expected_series`` to recheck the selected
    acquisition and grid against the exact file list sent to the decoder.

    Raises:
        NotADirectoryError: ``directory`` is not a folder.
        ValueError: No series, several series without ``series_uid``, an unknown
            UID, a series that is not an image (such as SEG or RTSTRUCT), or a
            non-NIfTI output name, or medical data outside the supported policy.
        FileExistsError: ``output_path`` already exists.
        ImportError: SimpleITK is not installed.
    """
    folder = _resolve(directory, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    _admit_dicom_directory(folder)
    target = _resolve(output_path, root)
    if not target.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("output_path must end in .nii or .nii.gz")
    if target.exists():
        raise FileExistsError(target)
    reader = _series_reader()
    series = reader.GetGDCMSeriesIDs(str(folder))
    if len(series) > _MAX_DICOM_SERIES:
        raise ValueError(f"DICOM folders are limited to {_MAX_DICOM_SERIES} series")
    if not series:
        raise ValueError(f"No DICOM series in {folder}")
    if series_uid is None:
        if len(series) > 1:
            raise ValueError(f"{len(series)} series in {folder}; choose one series_uid: "
                             + ", ".join(sorted(series)))
        series_uid = next(iter(series))
    if series_uid not in series:
        raise ValueError(f"Unknown series_uid {series_uid}")
    import SimpleITK as sitk

    files = reader.GetGDCMSeriesFileNames(str(folder), series_uid)
    _admit_dicom_files(files)
    info = _series_info(series_uid, files)
    if expected_series is not None:
        from medmlx.dicom_inputs import inspect_series

        current = inspect_series(info, files, sorted(series).index(series_uid) + 1)
        if current != expected_series:
            raise ValueError(f"Series {series_uid} changed after discovery")
    modality = info["modality"]
    if modality in _NOT_IMAGES:
        raise ValueError(f"Series {series_uid} is a {modality} object, not an image; "
                         "choose an image series from list_dicom_series")
    positions = _admit_dicom_decode(files)
    reader.SetFileNames(files)
    image = reader.Execute()
    _check_slice_positions(image, positions)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".medmlx-dicom-", dir=target.parent) as staging:
        temporary = Path(staging) / target.name
        sitk.WriteImage(image, str(temporary))
        size = temporary.stat().st_size
        if size > MAX_OUTPUT_BYTES:
            raise ValueError(
                f"Converted NIfTI is {size} bytes; outputs are limited to "
                f"{MAX_OUTPUT_BYTES} bytes"
            )
        os.link(temporary, target)
    return {
        "output_path": target.as_posix(), "series_uid": series_uid,
        "modality": modality, "description": info["description"],
        "shape": [int(size) for size in image.GetSize()],
        "spacing_mm": [float(size) for size in image.GetSpacing()],
    }


__all__ = ["convert_dicom", "list_dicom_series", "preview_output", "summarize_output"]
