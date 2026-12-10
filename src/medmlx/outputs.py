"""Read model inputs and outputs for clients: DICOM conversion, NIfTI summaries, previews.

These helpers let an agent go from a DICOM folder to a model input, and from a
model's output mask to label volumes and a picture. Summaries and previews need
nibabel and Pillow, and DICOM conversion needs SimpleITK; all three come with
``medmlx[all]``, and SimpleITK alone with ``medmlx[dicom]``. They are imported
only when a helper is called.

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
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from medmlx.payloads import (
    ConvertedSeries,
    DicomSeries,
    OutputNamesFrom,
    OutputSummary,
)

if TYPE_CHECKING:
    import nibabel
    import numpy as np
    import SimpleITK
    from numpy.typing import NDArray

# Integer masks with more distinct values than this are treated as images.
_MAX_LABELS = 512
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
    if any(size < 0 or size > _MAX_SPATIAL_AXIS for size in spatial_shape):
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


def _canonical_frame(image: nibabel.Nifti1Image) -> nibabel.Nifti1Image:
    """Read the first spatial frame, reoriented to RAS."""
    import nibabel as nib

    if len(image.shape) > 3:
        # Reorienting a proxy can decode its entire array. Select the displayed
        # frame on disk before reorienting, keeping spatial metadata and units.
        first = (slice(None),) * 3 + (0,) * (len(image.shape) - 3)
        image = type(image)(image.dataobj[first], image.affine, image.header)
    return nib.as_closest_canonical(image)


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


def summarize_output(
    path: str | Path, *, labels: Mapping[int, str] | None = None, root: str | Path | None = None,
) -> OutputSummary:
    """Summarize a NIfTI output: label voxel counts and volumes, or an image's value range.

    Integer-valued volumes with at most 512 distinct values are treated as label
    masks; every nonzero label is reported with its voxel count and volume in
    millilitres from the affine's voxel volume. ``labels`` supplies names, such as
    a model's declared label map. Other volumes report their value range.
    Declared spatial units are converted to millimetres; unspecified units are
    treated as millimetres.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is not NIfTI or exceeds the medical-data policy.
        ImportError: nibabel is not installed.
    """
    import numpy as np

    file = _resolve(path, root)
    image = _canonical_frame(_nifti(file))
    return _summarize(file, image, np.asanyarray(image.dataobj), labels)


def _summarize(
    file: Path, image: nibabel.Nifti1Image, data: NDArray[np.generic],
    labels: Mapping[int, str] | None,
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
        "path": file.as_posix(), "shape": [int(size) for size in data.shape],
        "spacing_mm": zooms, "dtype": str(data.dtype), "kind": "image",
        "labels": [], "value_range": None, "names_from": None,
    }
    counts = _label_counts(data)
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
    path: Path, output: nibabel.Nifti1Image, output_shape: tuple[int, ...], z: int,
) -> NDArray[np.generic]:
    """Check the physical grid and read the native slice for the requested axial plane."""
    import numpy as np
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
    if not np.allclose(output.affine[:3] * _millimetres_per_unit(output),
                       canonical_affine[:3] * _millimetres_per_unit(scan), rtol=0, atol=1e-5):
        raise ValueError("Output affine differs from scan affine; overlay grids must match")

    axis = int(axis_order[2])
    native_z = z if orientation[axis, 1] > 0 else scan.shape[axis] - 1 - z
    selection: list[slice | int] = [slice(None)] * 3 + [0] * (len(scan.shape) - 3)
    selection[axis] = slice(native_z, native_z + 1)
    return apply_orientation(scan.dataobj[tuple(selection)], orientation)[:, :, 0]


def preview_output(
    path: str | Path, *, image_path: str | Path | None = None, root: str | Path | None = None,
    labels: Mapping[int, str] | None = None, names_from: OutputNamesFrom = None,
) -> bytes:
    """Render one axial slice of a NIfTI output as a PNG, over its scan when given.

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
        ValueError: A file is not NIfTI, exceeds policy, or the grids differ.
        ImportError: nibabel or Pillow is not installed.
    """
    png, _ = preview_with_summary(
        path, image_path=image_path, root=root, labels=labels, names_from=names_from,
    )
    return png


def preview_with_summary(
    path: str | Path, *, image_path: str | Path | None, root: str | Path | None,
    labels: Mapping[int, str] | None, names_from: OutputNamesFrom,
) -> tuple[bytes, OutputSummary]:
    """Render a PNG and return the summary used to choose its slice, colors and legend."""
    import numpy as np

    try:
        from PIL import Image, ImageDraw, PngImagePlugin
    except ImportError as error:
        raise ImportError(_MISSING.format(name="Pillow", extra="all")) from error
    output = _resolve(path, root)
    volume = _canonical_frame(_nifti(output))
    data = np.asanyarray(volume.dataobj)
    summary = _summarize(output, volume, data, labels)
    summary["names_from"] = names_from
    mask = summary["kind"] == "labels"
    index = _most_foreground_slice(data) if mask else data.shape[2] // 2
    label_plane = _display(data[:, :, index]) if mask else None
    if image_path is not None:
        scan = _scan_plane(_resolve(image_path, root), volume, data.shape, index)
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
    if label_plane is not None:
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
    picture = picture.resize(size, Image.Resampling.NEAREST if sharp else Image.Resampling.BILINEAR)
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
    if legend:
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
    metadata.add_text("names_from", names_from or "null")
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", pnginfo=metadata)
    png = buffer.getvalue()
    if len(png) > MAX_PREVIEW_BYTES:
        raise ValueError(
            f"Preview is {len(png)} bytes; PNG output is limited to {MAX_PREVIEW_BYTES} bytes"
        )
    return png, summary


def _series_reader() -> SimpleITK.ImageSeriesReader:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise ImportError(_MISSING.format(name="SimpleITK", extra="dicom")) from error
    return sitk.ImageSeriesReader()


def _series_info(uid: str, files: tuple[str, ...]) -> DicomSeries:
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


def _admit_dicom_decode(files: tuple[str, ...]) -> None:
    """Bound decoded DICOM pixels from headers before ImageSeriesReader.Execute()."""
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    decoded_bytes = 0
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


def list_dicom_series(
    directory: str | Path, *, root: str | Path | None = None,
) -> list[DicomSeries]:
    """List the DICOM series in a folder (not its subfolders), with modality and description.

    Raises:
        NotADirectoryError: ``directory`` is not a folder.
        ValueError: The folder exceeds the medical-data policy.
        ImportError: SimpleITK is not installed.
    """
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
        result.append(_series_info(uid, files))
    return result


def convert_dicom(
    directory: str | Path, output_path: str | Path, *, series_uid: str | None = None,
    root: str | Path | None = None,
) -> ConvertedSeries:
    """Write one DICOM series as NIfTI, keeping its geometry and rescaled values (HU for CT).

    With one series in the folder ``series_uid`` may be omitted. The output name
    must end in ``.nii.gz`` or ``.nii``; a completed temporary file is published
    without replacing an existing file, including one created during conversion.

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
    modality = info["modality"]
    if modality in _NOT_IMAGES:
        raise ValueError(f"Series {series_uid} is a {modality} object, not an image; "
                         "choose an image series from list_dicom_series")
    _admit_dicom_decode(files)
    reader.SetFileNames(files)
    image = reader.Execute()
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
