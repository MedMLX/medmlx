"""NIfTI admission and writing: what a model runtime sees at the public boundary.

Fixture files are built byte by byte, so header fields reach the reader exactly as
a scanner or converter would write them.
"""

from __future__ import annotations

import gzip
import multiprocessing
import os
import signal
import struct
import zlib
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("nibabel")

import nibabel as nib

from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import NiftiHeader, read_volume, save_nifti, write_like, write_volume


class _NibabelIO(Protocol):
    def load(self, filename: Path) -> nib.Nifti1Image: ...
    def save(self, img: nib.Nifti1Image, filename: Path) -> None: ...


_NIB = cast(_NibabelIO, nib)

# NIfTI-1 datatype code and bits per voxel.
_DATATYPES: dict[type[np.generic], tuple[int, int]] = {
    np.uint8: (2, 8),
    np.int16: (4, 16),
    np.float32: (16, 32),
    np.float64: (64, 64),
    np.complex64: (32, 64),
}
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
# Header fields that place voxels in world space, as (offset, struct format).
_GEOMETRY = {
    "pixdim": (76, "<8f"),
    "xyzt_units": (123, "<b"),
    "qform_code": (252, "<h"),
    "quaternion": (256, "<3f"),
    "qoffset": (268, "<3f"),
    "sform_code": (254, "<h"),
    "srow": (280, "<12f"),
}


def write_nifti(
    path: Path,
    data: NDArray[np.generic],
    *,
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    unit: int = 2,
    srow: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    sform_code: int = 1,
    qform_code: int = 0,
    qoffset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    slope: float = 1.0,
    intercept: float = 0.0,
    dim: tuple[int, ...] | None = None,
) -> None:
    shape = dim if dim is not None else data.shape
    code, bits = _DATATYPES[data.dtype.type]
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, len(shape), *shape, *([1] * (7 - len(shape))))
    struct.pack_into("<hh", header, 70, code, bits)
    struct.pack_into("<8f", header, 76, 1.0, *zooms, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<fff", header, 108, 352.0, slope, intercept)
    struct.pack_into("<b", header, 123, unit)
    struct.pack_into("<hh", header, 252, qform_code, sform_code)
    struct.pack_into("<3f", header, 256, 0.0, 0.0, 0.0)
    struct.pack_into("<3f", header, 268, *qoffset)
    struct.pack_into("<12f", header, 280, *srow)
    header[344:348] = b"n+1\0"
    path.write_bytes(bytes(header) + bytes(4) + data.tobytes(order="F"))


def test_compressed_volume_respects_the_decoded_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    file = tmp_path / "ct.nii.gz"
    write_nifti(file, stored)
    file.write_bytes(gzip.compress(file.read_bytes()))
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "100")
    with pytest.raises(InvalidInputError, match=r"decoded volume .* MEDMLX_MAX_VOLUME_BYTES"):
        read_volume(file)
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "unlimited")
    np.testing.assert_array_equal(read_volume(file, dtype=None).data, stored)


def raw_geometry(path: Path) -> dict[str, tuple[float, ...]]:
    blob = path.read_bytes()
    return {
        name: struct.unpack_from(fmt, blob, offset) for name, (offset, fmt) in _GEOMETRY.items()
    }


def raw_datatype(path: Path) -> int:
    return int(struct.unpack_from("<h", path.read_bytes(), 70)[0])


@pytest.mark.parametrize(("version", "compressed"), [(1, False), (1, True), (2, False), (2, True)])
def test_zero_offset_starts_after_single_file_header(
    tmp_path: Path, version: int, compressed: bool,
) -> None:
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 4) + 14
    file = tmp_path / "image.nii"
    if version == 1:
        write_nifti(file, values)
        position, field, minimum = 108, "<f", 352
    else:
        _NIB.save(nib.Nifti2Image(values, np.eye(4)), file)
        position, field, minimum = 168, "<q", 544
    raw = bytearray(file.read_bytes())
    struct.pack_into(field, raw, position, 0)
    if compressed:
        file = tmp_path / "image.nii.gz"
    file.write_bytes(gzip.compress(raw) if compressed else raw)
    volume = read_volume(file, dtype=None)
    np.testing.assert_array_equal(volume.data, values, strict=True)
    assert volume.header.get_data_offset() == minimum


@pytest.mark.parametrize("compressed", [False, True])
def test_extended_header_round_trip_keeps_comment_and_voxel_boundary(
    tmp_path: Path, compressed: bool,
) -> None:
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 4) + 14
    source = tmp_path / "image.nii"
    write_nifti(source, values)
    raw = bytearray(source.read_bytes())
    # An ecode 6 comment occupies exactly one 16-byte extension record.
    extension = struct.pack("<ii8s", 16, 6, b"comment")
    raw[348] = 1
    raw[352:352] = extension
    struct.pack_into("<f", raw, 108, 368)
    if compressed:
        source = tmp_path / "image.nii.gz"
    source.write_bytes(gzip.compress(raw) if compressed else raw)
    volume = read_volume(source, dtype=None)
    assert volume.header.get_data_offset() == 368
    np.testing.assert_array_equal(volume.data, values, strict=True)

    output = tmp_path / "labels.nii"
    mask = np.asarray(values > 24, dtype=np.uint8)
    write_like(output, mask, volume, dtype=np.uint8)
    assert output.read_bytes()[352:368] == extension
    np.testing.assert_array_equal(np.asarray(_NIB.load(output).dataobj), mask, strict=True)


@pytest.mark.parametrize(("offset", "extended"), [(352.5, 0), (100, 0), (0, 1), (352, 1)])
def test_read_rejects_invalid_voxel_offset(
    tmp_path: Path, offset: float, extended: int,
) -> None:
    file = tmp_path / "image.nii"
    write_nifti(file, np.arange(24, dtype=np.int16).reshape(2, 3, 4))
    raw = bytearray(file.read_bytes())
    struct.pack_into("<f", raw, 108, offset)
    raw[348] = extended
    file.write_bytes(raw)
    with pytest.raises(InvalidInputError, match=r"^scan .*offset"):
        read_volume(file, role="scan")


@pytest.mark.parametrize("damage", ["truncated", "checksum"])
@pytest.mark.parametrize("members", ["single", "split", "after_voxels"])
def test_read_rejects_damaged_gzip_after_the_last_voxel(
    tmp_path: Path, damage: str, members: str,
) -> None:
    source = tmp_path / "source.nii"
    write_nifti(source, np.arange(32 * 64 * 8, dtype=np.int16).reshape(32, 64, 8))
    raw = source.read_bytes()
    midpoint = {"single": 0, "split": len(raw) // 2, "after_voxels": len(raw)}[members]
    prefix = gzip.compress(raw[:midpoint]) if midpoint else b""
    member = bytearray(gzip.compress(raw[midpoint:]))
    if damage == "truncated":
        del member[-1]
    else:
        member[-8] ^= 1
    path = tmp_path / "damaged.nii.gz"
    path.write_bytes(prefix + member)
    with pytest.raises(InvalidInputError):
        read_volume(path)


@pytest.mark.parametrize("singleton_gzip", [False, True])
def test_read_applies_scaling_and_reports_the_header_geometry(
    tmp_path: Path, singleton_gzip: bool,
) -> None:
    stored = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    file = tmp_path / "ct.nii"
    write_nifti(
        file,
        stored,
        zooms=(2.0, 3.0, 4.0),
        srow=(2.0, 0.0, 0.0, 10.0, 0.0, 3.0, 0.0, 20.0, 0.0, 0.0, 4.0, 30.0),
        slope=2.0,
        intercept=-10.0,
        dim=(*stored.shape, 1) if singleton_gzip else stored.shape,
    )
    if singleton_gzip:
        compressed = tmp_path / "ct.nii.gz"
        compressed.write_bytes(gzip.compress(file.read_bytes()))
        file = compressed
    volume = read_volume(file, allow_singleton_channel=singleton_gzip)

    assert volume.data.dtype == np.float32
    assert volume.data.flags.c_contiguous
    np.testing.assert_array_equal(volume.data, stored.astype(np.float32) * 2.0 - 10.0)
    np.testing.assert_allclose(
        volume.affine, [[2, 0, 0, 10], [0, 3, 0, 20], [0, 0, 4, 30], [0, 0, 0, 1]]
    )
    assert volume.affine.dtype == np.float64
    assert volume.zooms == (2.0, 3.0, 4.0)
    assert (volume.sform_code, volume.qform_code) == (1, 0)
    np.testing.assert_allclose(volume.sform, volume.affine)
    assert volume.path == file
    native = read_volume(file, dtype=None, allow_singleton_channel=singleton_gzip)
    assert native.data.dtype == np.float64
    np.testing.assert_array_equal(native.data, stored.astype(np.float64) * 2.0 - 10.0)


@pytest.mark.parametrize(("unit", "millimeters"), [(0, 1.0), (2, 1.0), (1, 1000.0), (3, 0.001)])
def test_read_converts_spatial_units_to_millimeters(
    tmp_path: Path, unit: int, millimeters: float
) -> None:
    file = tmp_path / "volume.nii"
    write_nifti(
        file,
        np.zeros((2, 3, 4), np.float32),
        zooms=(1.0, 2.0, 3.0),
        unit=unit,
        srow=(1.0, 0.0, 0.0, 5.0, 0.0, 2.0, 0.0, 6.0, 0.0, 0.0, 3.0, 7.0),
    )

    volume = read_volume(file)

    expected = np.array([[1, 0, 0, 5], [0, 2, 0, 6], [0, 0, 3, 7], [0, 0, 0, 1 / millimeters]])
    np.testing.assert_allclose(volume.affine, expected * millimeters)
    np.testing.assert_allclose(volume.sform, expected * millimeters)
    np.testing.assert_allclose(volume.zooms, np.array([1.0, 2.0, 3.0]) * millimeters)


def test_read_keeps_the_stored_dtype_without_a_dtype(tmp_path: Path) -> None:
    file = tmp_path / "labels.nii"
    labels = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    write_nifti(file, labels)

    volume = read_volume(file, dtype=None)

    assert volume.data.dtype == np.int16
    np.testing.assert_array_equal(volume.data, labels)


def test_read_float64_admits_values_beyond_float32(tmp_path: Path) -> None:
    file = tmp_path / "wide.nii"
    wide = np.full((2, 2, 2), 1e300)
    write_nifti(file, wide)

    volume = read_volume(file, dtype=np.float64)

    assert volume.data.dtype == np.float64
    np.testing.assert_array_equal(volume.data, wide)


def _nan_volume() -> NDArray[np.generic]:
    voxels = np.zeros((2, 2, 2), np.float32)
    voxels[0, 0, 0] = np.nan
    return voxels


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "not-nifti",
        "four-dimensional",
        "nan-voxels",
        "beyond-float32",
        "complex",
        "singular-affine",
        "non-finite-affine",
        "unit-code",
        "non-finite-zoom",
    ],
)
def test_read_rejects_inputs_a_model_cannot_use(tmp_path: Path, case: str) -> None:
    file = tmp_path / "input.nii"
    data = np.zeros((2, 2, 2), np.float32)
    if case == "not-nifti":
        file.write_text("not a NIfTI file" * 40)
    elif case == "four-dimensional":
        write_nifti(file, np.zeros((2, 2, 2, 2), np.float32), dim=(2, 2, 2, 2))
    elif case == "nan-voxels":
        write_nifti(file, _nan_volume())
    elif case == "beyond-float32":
        write_nifti(file, np.full((2, 2, 2), 1e300))
    elif case == "complex":
        write_nifti(file, data.astype(np.complex64))
    elif case == "singular-affine":
        write_nifti(file, data, srow=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0))
    elif case == "non-finite-affine":
        write_nifti(file, data, srow=(float("nan"), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0))
    elif case == "unit-code":
        write_nifti(file, data, unit=4)
    elif case == "non-finite-zoom":
        write_nifti(file, data, zooms=(1.0, float("nan"), 1.0))

    with pytest.raises(InvalidInputError) as raised:
        read_volume(file, role="mask_path")

    assert str(raised.value).startswith("mask_path")


@pytest.mark.parametrize("active", [True, False])
def test_meter_translation_on_active_and_unused_grids(tmp_path: Path, active: bool) -> None:
    path = tmp_path / "scan.nii"
    _NIB.save(nib.Nifti2Image(np.ones((2, 2, 2)), np.eye(4)), path)
    # NIfTI-2 stores xyzt_units at 500, the srow_x offset at 424 and qoffset_x at 376.
    with path.open("r+b") as stream:
        stream.seek(500)
        stream.write(struct.pack("<i", 1))
        stream.seek(424 if active else 376)
        stream.write(struct.pack("<d", 1e308))
    if active:
        with pytest.raises(InvalidInputError, match=r"scan.*millimeter"):
            read_volume(path, role="scan")
    else:
        with pytest.warns(RuntimeWarning, match="overflow"):
            volume = read_volume(path, role="scan")
        assert volume.qform_code == 0
        np.testing.assert_array_equal(volume.affine, np.diag([1000.0, 1000.0, 1000.0, 1.0]))


def test_invalid_quaternion_matters_only_for_a_coded_qform(tmp_path: Path) -> None:
    path = tmp_path / "scan.nii"
    write_nifti(path, np.ones((2, 2, 2), dtype=np.int16), unit=1)
    with path.open("r+b") as stream:
        stream.seek(256)
        stream.write(struct.pack("<3f", 1.0, 1.0, 1.0))
    volume = read_volume(path)
    assert volume.qform_code == 0
    np.testing.assert_array_equal(volume.affine, np.diag([1000.0, 1000.0, 1000.0, 1.0]))
    np.testing.assert_array_equal(volume.qform, volume.affine)
    with path.open("r+b") as stream:
        stream.seek(252)
        stream.write(struct.pack("<h", 1))
    with pytest.raises(InvalidInputError, match="invalid geometry"):
        read_volume(path)


def test_invertible_grid_can_have_unequal_axis_scales(tmp_path: Path) -> None:
    path = tmp_path / "thin.nii"
    affine = np.diag([1e-16, 1.0, 1.0, 1.0])
    write_volume(path, np.ones((2, 2, 2)), affine, dtype=np.uint8)
    np.testing.assert_allclose(read_volume(path).affine, affine, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (-1, np.uint8), (256, np.uint8), (1.75, np.uint8), (np.nan, np.uint16),
        (1e45, np.float32), (np.inf, np.float64), (float(2**63), np.int64),
        (2**63 + 1, np.int64), (1 + 2j, np.float32),
    ],
)
def test_unsafe_voxels_are_rejected_before_writing(
    tmp_path: Path, value: int | float | complex, dtype: type[np.generic],
) -> None:
    path = tmp_path / "output.nii"
    write_nifti(path, np.zeros((2, 3, 4), dtype=np.int16))
    reference = read_volume(path)
    before = path.read_bytes()
    data = np.full(reference.data.shape, value)
    with pytest.raises(InvalidInputError, match="Output"):
        write_volume(path, data, np.eye(4), dtype=dtype)
    with pytest.raises(InvalidInputError, match="Output"):
        write_like(path, data, reference, dtype=dtype)
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["last-row", "singular", "overflow", "empty"])
def test_write_rejects_grid_that_cannot_round_trip(tmp_path: Path, case: str) -> None:
    affine = np.eye(4)
    data = np.ones((2, 2, 2), dtype=np.uint8)
    if case == "last-row":
        affine[3, 1] = 1.0
    elif case == "singular":
        affine[0, 0] = 0.0
    elif case == "overflow":
        affine[1, 3] = 1e60
    else:
        data = data[:, :0]
    with pytest.raises(InvalidInputError, match="Output"):
        write_volume(tmp_path / "invalid.nii", data, affine, dtype=np.uint8)


def test_integer_output_preserves_exact_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "labels.nii"
    labels = np.array([0.0, 1.0, 255.0]).reshape(1, 1, 3)
    write_volume(path, labels, np.eye(4), dtype=np.uint8)
    np.testing.assert_array_equal(read_volume(path, dtype=None).data, labels)
    large = np.array([2**63 + 1, 2**64 - 1], dtype=np.uint64).reshape(1, 1, 2)
    write_volume(path, large, np.eye(4), dtype=np.uint64)
    np.testing.assert_array_equal(read_volume(path, dtype=None).data, large, strict=True)


def test_write_volume_reads_back_with_the_same_voxels_and_millimeter_grid(
    tmp_path: Path,
) -> None:
    labels = (np.arange(24, dtype=np.int16).reshape(2, 3, 4) % 5).astype(np.uint8)
    affine = np.array(
        [[0.7, 0.0, 0.0, -50.0], [0.0, 0.8, 0.0, 12.0], [0.0, 0.0, 2.5, 3.0], [0, 0, 0, 1]]
    )
    file = tmp_path / "mask.nii"

    write_volume(file, labels, affine, dtype=np.uint8)
    volume = read_volume(file, dtype=None)

    assert volume.data.dtype == np.uint8
    np.testing.assert_array_equal(volume.data, labels)
    np.testing.assert_allclose(volume.affine, affine, atol=1e-5)
    assert (volume.sform_code, volume.qform_code) == (1, 1)
    assert int(raw_geometry(file)["xyzt_units"][0]) & 0x07 == 2
    assert raw_datatype(file) == _DATATYPES[np.uint8][0]


def test_write_volume_preserves_shear_without_an_inconsistent_qform(tmp_path: Path) -> None:
    affine = np.diag([0.7, 0.8, 2.5, 1.0])
    affine[0, 2] = 0.25
    file = tmp_path / "sheared.nii.gz"
    labels = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)

    write_volume(file, labels, affine, dtype=np.uint8)
    volume = read_volume(file, dtype=None)

    assert (volume.sform_code, volume.qform_code) == (1, 0)
    np.testing.assert_allclose(volume.affine, affine, atol=1e-6)
    np.testing.assert_array_equal(volume.data, labels)


def test_write_large_mask_preserves_voxel_order_across_strips(tmp_path: Path) -> None:
    """Exercise a partial final strip and multiple compression chunks on an asymmetric grid."""
    labels = np.arange(257 * 256 * 65, dtype=np.float32).reshape(257, 256, 65)
    labels %= 13
    target = tmp_path / "labels.nii.gz"
    write_volume(target, labels, np.eye(4), dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(_NIB.load(target).dataobj), labels)


def test_write_like_keeps_the_reference_header_and_units(tmp_path: Path) -> None:
    reference_file = tmp_path / "reference.nii"
    write_nifti(
        reference_file,
        np.zeros((3, 4, 5), np.int16),
        zooms=(0.0007, 0.0008, 0.0025),
        unit=1,
        srow=(0.0007, 0.0, 0.0, -0.05, 0.0, 0.0008, 0.0, 0.012, 0.0, 0.0, 0.0025, 0.003),
        sform_code=2,
        qform_code=1,
        qoffset=(-0.049, 0.0121, 0.0031),
    )
    with reference_file.open("r+b") as stream:  # descrip, a field outside the geometry
        stream.seek(148)
        stream.write(b"reference scan")
    reference = read_volume(reference_file, dtype=None)
    mask = (np.arange(60).reshape(3, 4, 5) % 3).astype(np.uint8)
    file = tmp_path / "mask.nii"

    write_like(file, mask, reference, dtype=np.uint8)

    assert raw_geometry(file) == raw_geometry(reference_file)
    assert file.read_bytes()[148:228] == reference_file.read_bytes()[148:228]
    assert raw_datatype(file) == _DATATYPES[np.uint8][0]
    written = read_volume(file, dtype=None)
    np.testing.assert_array_equal(written.data, mask)
    np.testing.assert_array_equal(written.affine, reference.affine)
    np.testing.assert_array_equal(written.qform, reference.qform)
    assert (written.sform_code, written.qform_code) == (2, 1)

    with pytest.raises(InvalidInputError):
        write_like(tmp_path / "bad.nii", mask[:2], reference, dtype=np.uint8)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("suffix", [".nii.gz", ".nii"])
@pytest.mark.parametrize("payload", ["small", "empty_tail", "multi_chunk"])
@pytest.mark.parametrize("as_str", [False, True])
def test_save_nifti_matches_nibabel_bit_for_bit_across_formats_and_sizes(
    tmp_path: Path, version: int, suffix: str, payload: str, as_str: bool
) -> None:
    if payload == "small":
        data: NDArray[np.generic] = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    elif payload == "empty_tail":
        # Exact 1 MiB (chunk size) total stream size so finish() flushes an empty final block.
        shape = (10919, 16, 6) if version == 1 else (1213, 27, 32)
        data = (
            (np.arange(int(np.prod(shape)), dtype=np.uint32) % 251)
            .astype(np.uint8)
            .reshape(shape)
        )
    else:
        # >8 MiB so 8 parallel deflate workers hit bounded backpressure across >4 MiB chunks.
        data = np.random.default_rng(0).normal(-200.0, 400.0, size=(128, 128, 144)).astype(
            np.float32
        )

    affine = np.diag([0.75, 0.85, 2.5, 1.0])
    affine[:3, 3] = [-12.5, 34.0, -50.0]
    image = nib.Nifti1Image(data, affine) if version == 1 else nib.Nifti2Image(data, affine)
    cast(NiftiHeader, image.header).set_xyzt_units("mm")

    ref_path = tmp_path / f"ref{suffix}"
    out_path = tmp_path / f"out{suffix}"
    _NIB.save(image, ref_path)
    save_nifti(image, str(out_path) if as_str else out_path)

    raw_out = out_path.read_bytes()
    raw_ref = ref_path.read_bytes()
    if suffix == ".nii.gz":
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        decompressed = decoder.decompress(raw_out)
        assert decoder.eof and not decoder.unused_data
        assert decompressed == gzip.decompress(raw_ref)
        assert gzip.decompress(raw_out) == decompressed
    else:
        assert raw_out == raw_ref

    via_nib = _NIB.load(out_path)
    assert type(via_nib) is (nib.Nifti1Image if version == 1 else nib.Nifti2Image)
    np.testing.assert_array_equal(np.asarray(via_nib.dataobj), data)
    via_core = read_volume(out_path, dtype=None)
    np.testing.assert_array_equal(via_core.data, data)
    np.testing.assert_allclose(via_core.affine, affine, atol=1e-5)


def _write_in_fork(path: Path) -> None:
    signal.alarm(10)
    save_nifti(nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.uint8), np.eye(4)), path)


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_forked_writer_after_parent_compression(tmp_path: Path) -> None:
    data = np.ones((3, 4, 5), dtype=np.uint8)
    save_nifti(nib.Nifti1Image(data, np.eye(4)), tmp_path / "parent.nii.gz")
    target = tmp_path / "child.nii.gz"
    child = multiprocessing.get_context("fork").Process(target=_write_in_fork, args=(target,))
    child.start()
    child.join()
    assert child.exitcode == 0
    np.testing.assert_array_equal(np.asarray(_NIB.load(target).dataobj), data)


def test_save_nifti_falls_back_for_file_backed_proxy(tmp_path: Path) -> None:
    data = np.arange(240, dtype=np.int16).reshape(4, 6, 10)
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    src = tmp_path / "proxy_src.nii.gz"
    dst = tmp_path / "proxy_dst.nii.gz"
    _NIB.save(nib.Nifti1Image(data, affine), src)

    proxy_image = _NIB.load(src)
    assert not isinstance(proxy_image.dataobj, np.ndarray)
    save_nifti(proxy_image, dst)
    save_nifti(proxy_image, src)

    for path in (dst, src):
        loaded = read_volume(path, dtype=None)
        np.testing.assert_array_equal(loaded.data, data)
        np.testing.assert_allclose(loaded.affine, affine)


def test_write_volume_and_write_like_produce_single_gzip_member(tmp_path: Path) -> None:
    labels = (np.arange(60, dtype=np.int16).reshape(3, 4, 5) % 4).astype(np.uint8)
    affine = np.diag([0.8, 0.8, 2.0, 1.0])
    vol_path = tmp_path / "volume.nii.gz"
    write_volume(vol_path, labels, affine, dtype=np.uint8)

    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    _ = decoder.decompress(vol_path.read_bytes())
    assert decoder.eof and not decoder.unused_data
    ref = read_volume(vol_path, dtype=None)
    np.testing.assert_array_equal(ref.data, labels)

    like_path = tmp_path / "like.nii.gz"
    write_like(like_path, labels * 2, ref, dtype=np.uint8)
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    _ = decoder.decompress(like_path.read_bytes())
    assert decoder.eof and not decoder.unused_data
    np.testing.assert_array_equal(read_volume(like_path, dtype=None).data, labels * 2)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_read_volume_rejects_short_voxel_payload(
    tmp_path: Path, native: bool, compressed: bool,
) -> None:
    file = tmp_path / ("incomplete.nii.gz" if compressed else "incomplete.nii")
    write_nifti(file, np.zeros((257, 257, 33), dtype=np.int16))
    partial = file.read_bytes()[:-1]
    file.write_bytes(gzip.compress(partial, compresslevel=1) if compressed else partial)
    with pytest.raises(InvalidInputError, match=r"^scan"):
        read_volume(file, role="scan", dtype=None if native else np.float32)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("slab_bytes", [96, 512])
def test_fractional_scaling_across_slabs_matches_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compressed: bool, slab_bytes: int,
) -> None:
    monkeypatch.setattr("medmlx_core.volumes._READ_SLAB_BYTES", slab_bytes)
    monkeypatch.setattr("medmlx_core.volumes._READ_CHUNK_BYTES", 17)
    stored = np.arange(-175, 175, dtype=np.int16).reshape(5, 7, 10)
    path = tmp_path / ("scaled.nii.gz" if compressed else "scaled.nii")
    write_nifti(path, stored, slope=-0.1, intercept=3.125)
    if compressed:
        path.write_bytes(gzip.compress(path.read_bytes()))
    decoded = np.asarray(_NIB.load(path).dataobj)
    native = read_volume(path, dtype=None).data
    assert native.flags.f_contiguous and native.flags.writeable
    np.testing.assert_array_equal(native, decoded, strict=True)
    for dtype in (np.float32, np.float64):
        converted = read_volume(path, dtype=dtype).data
        assert converted.flags.c_contiguous and converted.flags.writeable
        np.testing.assert_array_equal(converted, decoded.astype(dtype), strict=True)


def test_read_large_ct_preserves_scaled_voxels_across_strips(tmp_path: Path) -> None:
    """Read multiple slabs with a partial final strip into a writable C-order volume."""
    file = tmp_path / "ct.nii"
    stored = np.arange(257 * 256 * 17, dtype=np.int16).reshape(257, 256, 17)
    write_nifti(file, stored, slope=0.5, intercept=-1024.0)
    data = read_volume(file).data
    assert data.flags.c_contiguous and data.flags.writeable
    np.testing.assert_array_equal(data, stored.astype(np.float32) * 0.5 - 1024.0, strict=True)


def test_read_rejects_nonfinite_voxel_before_last_slab(tmp_path: Path) -> None:
    file = tmp_path / "invalid.nii"
    data = np.zeros((256, 256, 35), dtype=np.float32)
    data[1, 2, 18] = np.nan
    write_nifti(file, data)
    with pytest.raises(InvalidInputError, match="non-finite"):
        read_volume(file)


def test_read_volume_handles_large_single_and_multimember_nii_gz(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    data = rng.integers(-1024, 3072, size=(256, 256, 48), dtype=np.int16)
    affine = np.diag([0.8, 0.8, 1.5, 1.0])
    single = tmp_path / "single.nii.gz"
    save_nifti(nib.Nifti1Image(data, affine), single)
    loaded = read_volume(single)
    assert loaded.data.dtype == np.float32
    assert loaded.data.flags.c_contiguous and loaded.data.flags.writeable
    np.testing.assert_array_equal(loaded.data, data.astype(np.float32))

    # The member boundary splits a plane. Both containers must yield the same voxels.
    raw = gzip.decompress(single.read_bytes())
    mid = len(raw) // 2
    multi = tmp_path / "multi.nii.gz"
    multi.write_bytes(
        gzip.compress(raw[:mid], compresslevel=1) + gzip.compress(raw[mid:], compresslevel=1)
    )
    loaded_multi = read_volume(multi)
    assert loaded_multi.data.flags.c_contiguous and loaded_multi.data.flags.writeable
    np.testing.assert_array_equal(loaded_multi.data, data.astype(np.float32))


@pytest.mark.parametrize("compressed", [False, True])
def test_read_volume_opens_nifti_file_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compressed: bool,
) -> None:
    stored = np.arange(32 * 32 * 16, dtype=np.int16).reshape(32, 32, 16)
    file = tmp_path / "scan.nii"
    write_nifti(file, stored, slope=0.5, intercept=-100.0)
    if compressed:
        gz = tmp_path / "scan.nii.gz"
        gz.write_bytes(gzip.compress(file.read_bytes(), compresslevel=1))
        file = gz

    opens = 0
    real_gzip_open = gzip.open
    real_path_open = Path.open

    def counting_gzip_open(filename: str | Path, mode: str = "rb") -> object:
        nonlocal opens
        if Path(filename) == file:
            opens += 1
        return real_gzip_open(filename, mode)

    def counting_path_open(self: Path, mode: str = "r") -> object:
        nonlocal opens
        if self == file:
            opens += 1
        return real_path_open(self, mode)

    def forbid_nib_load(*_args: object, **_kwargs: object) -> object:
        pytest.fail("read_volume must parse and stream directly without nibabel.load")

    monkeypatch.setattr(nib, "load", forbid_nib_load)
    if compressed:
        monkeypatch.setattr(gzip, "open", counting_gzip_open)
    else:
        monkeypatch.setattr(Path, "open", counting_path_open)

    loaded = read_volume(file)
    assert opens == 1
    np.testing.assert_array_equal(loaded.data, stored.astype(np.float32) * 0.5 - 100.0)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permission checks")
@pytest.mark.parametrize("compressed", [False, True])
def test_read_volume_maps_unreadable_open_error_to_invalid_input(
    tmp_path: Path, compressed: bool,
) -> None:
    file = tmp_path / "unreadable.nii"
    write_nifti(file, np.zeros((2, 2, 2), dtype=np.float32))
    if compressed:
        gz = tmp_path / "unreadable.nii.gz"
        gz.write_bytes(gzip.compress(file.read_bytes(), compresslevel=1))
        file = gz
    file.chmod(0o000)
    try:
        with pytest.raises(InvalidInputError, match=r"^scan is not a readable NIfTI file"):
            read_volume(file, role="scan")
    finally:
        file.chmod(0o600)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((128, 128, 260), np.float32), ((128, 128, 130, 4), np.int16)],
    ids=["3d-gt16MiB", "4d-gt16MiB"],
)
def test_save_nifti_slabbed_c_to_f_matches_nibabel_bit_for_bit(
    tmp_path: Path,
    version: int,
    suffix: str,
    shape: tuple[int, ...],
    dtype: type[np.generic],
) -> None:
    data = (np.arange(int(np.prod(shape)), dtype=np.int64) % 97).astype(dtype).reshape(shape)
    assert data.flags.c_contiguous and not data.flags.f_contiguous
    assert data.nbytes >= 16 << 20
    affine = np.diag([0.75, 0.85, 2.0, 1.0])
    affine[:3, 3] = [-10.0, 20.0, -30.0]
    image_cls = nib.Nifti1Image if version == 1 else nib.Nifti2Image
    ref_image = image_cls(data, affine)
    out_image = image_cls(data, affine)
    cast(NiftiHeader, ref_image.header).set_xyzt_units("mm")
    cast(NiftiHeader, out_image.header).set_xyzt_units("mm")

    ref_path = tmp_path / f"ref{suffix}"
    out_path = tmp_path / f"out{suffix}"
    _NIB.save(ref_image, ref_path)
    save_nifti(out_image, out_path)

    raw_ref = ref_path.read_bytes()
    raw_out = out_path.read_bytes()
    if suffix == ".nii.gz":
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        decompressed = decoder.decompress(raw_out)
        assert decoder.eof and not decoder.unused_data
        assert decompressed == gzip.decompress(raw_ref)
    else:
        assert raw_out == raw_ref
    np.testing.assert_array_equal(np.asarray(_NIB.load(out_path).dataobj), data)


def test_save_nifti_streams_c_order_volumes_above_128mib_without_cap(tmp_path: Path) -> None:
    """Slabbed streaming handles >128 MiB C-order volumes without materializing a full F copy."""
    shape = (512, 512, 520)  # 136.3 MiB uint8 (> 128 MiB former reorder cap)
    data = np.empty(shape, dtype=np.uint8)
    data[:] = (np.arange(shape[2], dtype=np.uint8) % 23)[None, None, :]
    data[17, 29, :] ^= 0x5A
    assert data.flags.c_contiguous and data.nbytes > 128 << 20

    affine = np.diag([0.5, 0.5, 1.0, 1.0])
    ref_path = tmp_path / "ref_large.nii"
    out_path = tmp_path / "out_large.nii"
    _NIB.save(nib.Nifti1Image(data, affine), ref_path)
    save_nifti(nib.Nifti1Image(data, affine), out_path)

    assert out_path.stat().st_size == ref_path.stat().st_size
    assert out_path.read_bytes() == ref_path.read_bytes()


def test_nifti_size_budget_admits_scaled_ct_and_documented_float32_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    # A 1 GiB budget, as on a 2 GiB host, checks the per-dtype peak arithmetic.
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "1GiB")

    # Over-512-slice scaled int16 CT passes when streamed as float32, not implicit float64.
    scaled_ct = tmp_path / "scaled_ct.nii.gz"
    write_nifti(
        scaled_ct, np.empty((0,), dtype=np.int16), dim=(512, 512, 600),
        slope=1.0, intercept=-1024.0,
    )
    scaled_ct.write_bytes(gzip.compress(scaled_ct.read_bytes() + rng.bytes(160_000)))
    with pytest.raises(InvalidInputError, match="decoded volume"):
        read_volume(scaled_ct, role="scan", dtype=None)
    with pytest.raises(InvalidInputError, match="voxels cannot be read"):
        read_volume(scaled_ct, role="scan", dtype=np.float32)

    # A 512 x 512 x 1024 float32 .nii.gz fills the budget exactly and passes admission.
    doc_max = tmp_path / "doc_max.nii.gz"
    write_nifti(doc_max, np.empty((0,), dtype=np.float32), dim=(512, 512, 1024))
    doc_max.write_bytes(gzip.compress(doc_max.read_bytes() + rng.bytes(530_000)))
    with pytest.raises(InvalidInputError, match="voxels cannot be read"):
        read_volume(doc_max, role="scan", dtype=np.float32)

    above_max = tmp_path / "above_max.nii.gz"
    write_nifti(above_max, np.empty((0,), dtype=np.float32), dim=(512, 512, 1025))
    above_max.write_bytes(gzip.compress(above_max.read_bytes() + rng.bytes(530_000)))
    with pytest.raises(InvalidInputError, match="decoded volume"):
        read_volume(above_max, role="scan", dtype=np.float32)

    over_bytes = tmp_path / "over_bytes.nii.gz"
    write_nifti(over_bytes, np.empty((0,), dtype=np.float64), dim=(512, 512, 513))
    over_bytes.write_bytes(gzip.compress(over_bytes.read_bytes() + rng.bytes(530_000)))
    with pytest.raises(InvalidInputError, match="decoded volume"):
        read_volume(over_bytes, role="scan", dtype=np.float32)
    # Without a budget override those headers are admitted on any host with 4 GiB.
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "8G")
    with pytest.raises(InvalidInputError, match="voxels cannot be read"):
        read_volume(above_max, role="scan", dtype=np.float32)
    with pytest.raises(InvalidInputError, match="voxels cannot be read"):
        read_volume(over_bytes, role="scan", dtype=np.float32)

    # End-to-end scaled int16 gzipped read as float32 applies scaling accurately.
    raw = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    scaled_path = tmp_path / "scaled.nii.gz"
    header = nib.Nifti1Image(raw, np.eye(4))
    cast(NiftiHeader, header.header).set_slope_inter(2.0, -10.0)
    cast(NiftiHeader, header.header).set_xyzt_units("mm")
    _NIB.save(header, scaled_path)
    loaded = read_volume(scaled_path, dtype=np.float32)
    assert loaded.data.dtype == np.float32
    np.testing.assert_allclose(loaded.data, raw.astype(np.float32) * 2.0 - 10.0)


def test_nifti_large_scaled_decode_extension_and_gzip_tail_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracemalloc

    # Stream-write a full 512 x 512 x 513 scaled int16 .nii.gz and decode end-to-end as float32.
    hdr_stub = tmp_path / "hdr_stub.nii"
    write_nifti(
        hdr_stub, np.empty((0,), dtype=np.int16), dim=(512, 512, 513),
        slope=2.0, intercept=-1024.0,
    )
    hdr_bytes = hdr_stub.read_bytes()
    hdr_stub.unlink()

    full_scaled = tmp_path / "full_scaled_513.nii.gz"
    zero_slice = bytes(512 * 512 * 2)
    first_slice = bytearray(zero_slice)
    struct.pack_into("<h", first_slice, 0, 10)
    last_slice = bytearray(zero_slice)
    struct.pack_into("<h", last_slice, (512 * 512 - 1) * 2, -24)
    with gzip.open(full_scaled, "wb", compresslevel=1) as stream:
        stream.write(hdr_bytes)
        stream.write(first_slice)
        for _ in range(511):
            stream.write(zero_slice)
        stream.write(last_slice)

    tracemalloc.start()
    try:
        loaded = read_volume(full_scaled, role="scan", dtype=np.float32)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert loaded.data.shape == (512, 512, 513)
    assert loaded.data.dtype == np.float32
    assert loaded.data[0, 0, 0] == pytest.approx(-1004.0)
    assert loaded.data[511, 511, 512] == pytest.approx(-1072.0)
    assert peak_bytes < (768 << 20)
    del loaded
    full_scaled.unlink()

    # Exact payload limit with nonzero extension header, +1 trailing byte, and bad gzip CRC.
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "4096")
    monkeypatch.setattr("medmlx_core.volumes._MAX_NIFTI_HEADER_BYTES", 1024)
    ext_stub = tmp_path / "ext_stub.nii"
    arr = np.arange(16 * 16 * 4, dtype=np.float32).reshape(16, 16, 4)
    write_nifti(ext_stub, arr)
    raw_blob = bytearray(ext_stub.read_bytes())
    ext_stub.unlink()
    struct.pack_into("<f", raw_blob, 108, 896.0)
    ext_region = b"EXT\x01" * 136  # 544 nonzero extension bytes (352 + 544 = 896)
    valid_blob = bytes(raw_blob[:352]) + ext_region + arr.tobytes(order="F")

    ext_ok = tmp_path / "ext_ok.nii.gz"
    ext_ok.write_bytes(gzip.compress(valid_blob))
    decoded_ext = read_volume(ext_ok, dtype=np.float32)
    np.testing.assert_array_equal(decoded_ext.data, arr)

    plus_one = tmp_path / "plus_one.nii.gz"
    plus_one.write_bytes(gzip.compress(valid_blob + b"\x00"))
    with pytest.raises(InvalidInputError):
        read_volume(plus_one, dtype=np.float32)

    corrupt_crc = tmp_path / "corrupt_crc.nii.gz"
    gz_bytes = bytearray(gzip.compress(valid_blob))
    gz_bytes[-6] ^= 0xFF
    corrupt_crc.write_bytes(bytes(gz_bytes))
    with pytest.raises(InvalidInputError):
        read_volume(corrupt_crc, dtype=np.float32)
