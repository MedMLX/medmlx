"""End-to-end DICOM SEG export contracts: geometry, coding, CLI, API, and MCP."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import anyio
import highdicom as hd
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from pydicom.dataelem import RawDataElement
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.filereader import dcmread
from pydicom.tag import Tag
from pydicom.uid import (
    CTImageStorage,
    EnhancedCTImageStorage,
    ExplicitVRLittleEndian,
    generate_uid,
)

import medmlx
from medmlx import api, cli, output_runner, outputs
from medmlx.payloads import ExportedDicomSeg, JobPayload
from medmlx.server import build_server
from tests.conftest import add_distribution, tool_json

_LABELLED = '''
LABELLED = {"id": "labelled", "label": "Labelled", "task": "segmentation",
            "run": "fakemlx:labelled.run",
            "requires_weights": False, "labels": {"1": "liver", "2": "spleen"},
            "example_arguments": {"seconds": 0}}

def segment_outputs(*, seconds=0, outputs=None, artifacts=None, mask_path=None, label_name=None):
    if mask_path is not None:
        return {
            "outputs": {"mask": mask_path},
            "artifacts": {
                "mask": {
                    "kind": "label_map",
                    "coordinate_space": "image_voxel",
                    "labels": [{"value": 1, "name": label_name or "aorta"}],
                },
            },
        }
    return {} if outputs is None else {"outputs": outputs, "artifacts": artifacts or {}}

import types
labelled = types.SimpleNamespace(run=segment_outputs)
'''


@pytest.fixture
def labelled_site(model_site: Path) -> Path:
    add_distribution(model_site, "labelled-mlx", "[medmlx.models]\nlabelled = fakemlx:LABELLED\n")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _LABELLED)
    return model_site


def _read_seg(path: Path) -> hd.seg.Segmentation:
    return hd.seg.Segmentation.from_dataset(dcmread(path))


def _write_ct_stack(
    folder: Path,
    *,
    num_slices: int = 4,
    rows: int = 10,
    cols: int = 12,
    row_spacing: float = 0.8,
    col_spacing: float = 1.2,
    slice_spacing: float = 2.5,
    angle_deg: float = 0.0,
    include_for_uid: bool = True,
    include_thickness: bool = True,
    series_number: int = 4,
    series_uid: str | None = None,
    study_uid: str | None = None,
    prefix: str = "slice",
) -> tuple[str, str, str, list[str]]:
    """Write a synthetic classic CT series with exact controllable oblique geometry."""
    folder.mkdir(parents=True, exist_ok=True)
    resolved_study = study_uid or str(generate_uid())
    resolved_series = series_uid or str(generate_uid())
    resolved_for = str(generate_uid())
    theta = math.radians(angle_deg)
    row_cos = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
    col_cos = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
    normal = np.cross(row_cos, col_cos)
    origin = np.array([-15.0, 22.0, -40.0], dtype=np.float64)
    sop_uids: list[str] = []

    for idx in range(num_slices):
        sop_uid = generate_uid()
        sop_uids.append(str(sop_uid))
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = sop_uid
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.StudyInstanceUID = resolved_study
        ds.SeriesInstanceUID = resolved_series
        if include_for_uid:
            ds.FrameOfReferenceUID = resolved_for
        ds.Modality = "CT"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.SeriesDescription = "Test CT"
        ds.SeriesNumber = series_number
        ds.InstanceNumber = idx + 1
        ds.Rows = rows
        ds.Columns = cols
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleIntercept = 0
        ds.RescaleSlope = 1
        ds.PixelSpacing = [row_spacing, col_spacing]
        ds.ImageOrientationPatient = [*row_cos.tolist(), *col_cos.tolist()]
        pos = origin + idx * slice_spacing * normal
        ds.ImagePositionPatient = pos.tolist()
        if include_thickness:
            ds.SliceThickness = slice_spacing
        ds.PixelData = np.full((rows, cols), idx * 10, dtype=np.int16).tobytes()
        ds.save_as(folder / f"{prefix}-{idx:03d}.dcm", enforce_file_format=True)

    return resolved_study, resolved_series, resolved_for, sop_uids


def _write_enhanced_ct(folder: Path, *, num_frames: int = 4) -> tuple[str, str, str, str]:
    """Write a single enhanced multi-frame CT DICOM instance."""
    folder.mkdir(parents=True, exist_ok=True)
    study_uid = str(generate_uid())
    series_uid = str(generate_uid())
    for_uid = str(generate_uid())
    sop_uid = generate_uid()
    rows, cols = 8, 10

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = EnhancedCTImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = EnhancedCTImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = for_uid
    ds.Modality = "CT"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.SeriesNumber = 7
    ds.InstanceNumber = 1
    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = num_frames
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"

    shared = Dataset()
    pm = Dataset()
    pm.PixelSpacing = [0.75, 1.25]
    pm.SliceThickness = 2.0
    shared.PixelMeasuresSequence = [pm]
    po = Dataset()
    po.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    shared.PlaneOrientationSequence = [po]
    ds.SharedFunctionalGroupsSequence = [shared]

    per_frame: list[Dataset] = []
    for idx in range(num_frames):
        fg = Dataset()
        pp = Dataset()
        pp.ImagePositionPatient = [-5.0, 10.0, float(idx * 2.0)]
        fg.PlanePositionSequence = [pp]
        per_frame.append(fg)
    ds.PerFrameFunctionalGroupsSequence = per_frame
    ds.PixelData = np.zeros((num_frames, rows, cols), dtype=np.int16).tobytes()
    ds.save_as(folder / "enhanced.dcm", enforce_file_format=True)
    return study_uid, series_uid, for_uid, str(sop_uid)


def test_export_roundtrip_oblique_reoriented_sparse_meter_and_float(tmp_path: Path) -> None:
    """Oblique, canonical-RAS reoriented, meter-unit, and float masks match pixel-for-pixel."""
    dicom_dir = tmp_path / "dicom"
    study_uid, series_uid, for_uid, sop_uids = _write_ct_stack(
        dicom_dir, num_slices=4, rows=10, cols=12,
        row_spacing=0.8, col_spacing=1.2, slice_spacing=2.5, angle_deg=20.0,
    )
    ct_path = tmp_path / "ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, ct_path)
    ct_img = nib.load(ct_path)
    assert isinstance(ct_img, nib.Nifti1Image)
    assert ct_img.affine is not None

    # Build sparse labels in DICOM (slice, row, col) layout, then store in convert_dicom (c, r, k).
    expected_zyx = np.zeros((4, 10, 12), dtype=np.uint8)
    expected_zyx[0, 1:4, 2:5] = 2     # 9 voxels
    expected_zyx[1:3, 4:7, 6:10] = 5  # 24 voxels
    expected_zyx[2, 2:4, 1:3] = 24    # 4 voxels
    expected_zyx[3, 7:9, 9:11] = 99   # 4 voxels
    mask_xyz = np.transpose(expected_zyx, (2, 1, 0))
    labels = {2: "kidney_left", 5: "liver", 24: "liver_tumor", 99: "custom_roi"}

    native_mask = tmp_path / "mask_native.nii.gz"
    nib.save(nib.Nifti1Image(mask_xyz, ct_img.affine), native_mask)

    # Reorient to canonical RAS (flips X and Y axes and shifts origin).
    canonical_img = nib.as_closest_canonical(nib.Nifti1Image(mask_xyz, ct_img.affine))
    canonical_mask = tmp_path / "mask_canonical.nii.gz"
    nib.save(canonical_img, canonical_mask)

    # Meter-unit header (affine scaled by 1e-3).
    meter_affine = ct_img.affine.copy()
    meter_affine[:3] *= 1e-3
    meter_img = nib.Nifti1Image(mask_xyz, meter_affine)
    meter_img.header.set_xyzt_units("meter")
    meter_img.set_sform(meter_affine, code=1)
    meter_img.set_qform(meter_affine, code=1)
    meter_mask = tmp_path / "mask_meter.nii.gz"
    nib.save(meter_img, meter_mask)

    voxel_ml = 0.8 * 1.2 * 2.5 / 1000.0
    for variant, path in (
        ("native", native_mask),
        ("canonical", canonical_mask),
        ("meter", meter_mask),
    ):
        seg_path = tmp_path / f"seg_{variant}.dcm"
        report = medmlx.export_dicom_seg(
            path, dicom_dir, seg_path, labels=labels, series_description="Abdomen SEG",
        )
        assert report["output_path"] == seg_path.resolve().as_posix()
        assert report["source_series_uid"] == series_uid
        assert report["study_uid"] == study_uid
        assert report["frame_of_reference_uid"] == for_uid
        assert report["series_description"] == "Abdomen SEG"
        assert report["modality"] == "SEG"
        assert report["segmentation_type"] == "BINARY"
        assert report["algorithm_type"] == "MANUAL"
        assert report["shape_zyx"] == [4, 10, 12]
        assert report["referenced_instances"] == 4
        assert report["source_frames"] == 4
        assert report["seg_frames"] == 5
        assert report["names_from"] is None

        segs = report["segments"]
        assert [(s["segment_number"], s["source_label"], s["name"], s["voxels"]) for s in segs] == [
            (1, 2, "kidney_left", 9),
            (2, 5, "liver", 24),
            (3, 24, "liver_tumor", 4),
            (4, 99, "custom_roi", 4),
        ]
        assert segs[0]["category_meaning"] == "Organ"
        assert segs[0]["type_meaning"] == "Kidney"
        assert segs[0]["laterality"] == "Left"
        assert segs[1]["type_meaning"] == "Liver"
        assert segs[1]["laterality"] is None
        assert segs[2]["category_meaning"] == "Morphologically Abnormal Structure"
        assert segs[2]["type_meaning"] == "Tumor"
        assert segs[3]["type_meaning"] == "Anatomical Structure"
        assert segs[1]["volume_ml"] == round(24 * voxel_ml, 3)

        loaded = _read_seg(seg_path)
        assert loaded.Modality == "SEG"
        assert loaded.FrameOfReferenceUID == for_uid
        assert loaded.StudyInstanceUID == study_uid
        assert loaded.SeriesDescription == "Abdomen SEG"
        assert int(loaded.SeriesNumber) == 1004
        assert int(loaded.BitsAllocated) == 1
        assert loaded.SegmentSequence[0].SegmentAlgorithmType == "MANUAL"
        assert "SegmentAlgorithmName" not in loaded.SegmentSequence[0]
        roundtrip = loaded.get_pixels_by_source_instance(sop_uids, segment_numbers=[1, 2, 3, 4])
        for seg_idx, orig_label in enumerate((2, 5, 24, 99)):
            np.testing.assert_array_equal(
                roundtrip[:, :, :, seg_idx], (expected_zyx == orig_label).astype(np.uint8),
            )

    # Integral float32 NIfTI mask (exercises the non-LUT remap fallback path).
    float_mask = tmp_path / "mask_float.nii.gz"
    float_img = nib.Nifti1Image(np.where(mask_xyz == 5, 5.0, 0.0).astype(np.float32), ct_img.affine)
    nib.save(float_img, float_mask)
    float_seg = tmp_path / "seg_float.dcm"
    float_report = medmlx.export_dicom_seg(float_mask, dicom_dir, float_seg, labels={5: "liver"})
    assert len(float_report["segments"]) == 1 and float_report["segments"][0]["voxels"] == 24
    loaded_float = _read_seg(float_seg)
    rt_float = loaded_float.get_pixels_by_source_instance(sop_uids, segment_numbers=[1])[:, :, :, 0]
    np.testing.assert_array_equal(rt_float, (expected_zyx == 5).astype(np.uint8))


def test_export_enhanced_multiframe_single_slice_and_missing_thickness(tmp_path: Path) -> None:
    """Support enhanced multi-frame, single-slice, and missing-SliceThickness DICOMs."""
    # 1. Enhanced multi-frame CT
    enh_dir = tmp_path / "enhanced"
    study_uid, series_uid, for_uid, sop_uid = _write_enhanced_ct(enh_dir, num_frames=4)
    enh_nii = tmp_path / "enh.nii.gz"
    medmlx.convert_dicom(enh_dir, enh_nii)
    enh_img = nib.load(enh_nii)
    assert isinstance(enh_img, nib.Nifti1Image) and enh_img.affine is not None
    expected_zyx = np.zeros((4, 8, 10), dtype=np.uint8)
    expected_zyx[0, 1:3, 2:5] = 1
    expected_zyx[3, 4:7, 6:9] = 1
    enh_mask = tmp_path / "enh_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(expected_zyx, (2, 1, 0)), enh_img.affine), enh_mask)
    enh_seg = tmp_path / "enh_seg.dcm"
    report = medmlx.export_dicom_seg(enh_mask, enh_dir, enh_seg, labels={1: "spleen"})
    assert report["source_series_uid"] == series_uid
    assert report["study_uid"] == study_uid
    assert report["frame_of_reference_uid"] == for_uid
    assert report["referenced_instances"] == 1
    assert report["source_frames"] == 4
    assert report["seg_frames"] == 2
    loaded = _read_seg(enh_seg)
    rt = loaded.get_pixels_by_source_frame(sop_uid, [1, 2, 3, 4], segment_numbers=[1])[:, :, :, 0]
    np.testing.assert_array_equal(rt, expected_zyx)

    # 2. Single-slice DICOM (SimpleITK convert_dicom sets z-spacing=1.0 even when thickness=2.5)
    single_dir = tmp_path / "single"
    _, _, _, single_sops = _write_ct_stack(
        single_dir, num_slices=1, rows=6, cols=8, slice_spacing=2.5,
    )
    single_nii = tmp_path / "single.nii.gz"
    medmlx.convert_dicom(single_dir, single_nii)
    single_img = nib.load(single_nii)
    assert isinstance(single_img, nib.Nifti1Image) and single_img.affine is not None
    single_zyx = np.zeros((1, 6, 8), dtype=np.uint8)
    single_zyx[0, 2:5, 3:7] = 1
    single_mask = tmp_path / "single_mask.nii.gz"
    nib.save(
        nib.Nifti1Image(np.transpose(single_zyx, (2, 1, 0)), single_img.affine),
        single_mask,
    )
    single_seg = tmp_path / "single_seg.dcm"
    medmlx.export_dicom_seg(single_mask, single_dir, single_seg, labels={1: "prostate"})
    loaded_single = _read_seg(single_seg)
    rt_single = loaded_single.get_pixels_by_source_instance(
        single_sops, segment_numbers=[1],
    )[:, :, :, 0]
    np.testing.assert_array_equal(rt_single, single_zyx)

    # 3. Multi-slice DICOM without SliceThickness tag on disk
    no_thick_dir = tmp_path / "no_thick"
    _, _, _, nt_sops = _write_ct_stack(no_thick_dir, num_slices=3, include_thickness=False)
    nt_nii = tmp_path / "nt.nii.gz"
    medmlx.convert_dicom(no_thick_dir, nt_nii)
    nt_img = nib.load(nt_nii)
    assert isinstance(nt_img, nib.Nifti1Image) and nt_img.affine is not None
    nt_zyx = np.zeros((3, 10, 12), dtype=np.uint8)
    nt_zyx[1, 3:6, 4:8] = 1
    nt_mask = tmp_path / "nt_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(nt_zyx, (2, 1, 0)), nt_img.affine), nt_mask)
    nt_seg = tmp_path / "nt_seg.dcm"
    medmlx.export_dicom_seg(nt_mask, no_thick_dir, nt_seg)
    loaded_nt = _read_seg(nt_seg)
    rt_nt = loaded_nt.get_pixels_by_source_instance(nt_sops, segment_numbers=[1])[:, :, :, 0]
    np.testing.assert_array_equal(rt_nt, nt_zyx)


def test_export_rejects_invalid_inputs_and_preserves_existing_file(tmp_path: Path) -> None:
    """Reject empty masks, misaligned grids, bad outputs, missing UIDs, and multi-series dirs."""
    dicom_dir = tmp_path / "dicom"
    _, series_a, _, _ = _write_ct_stack(dicom_dir, num_slices=3, rows=8, cols=10)
    ct_path = tmp_path / "ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, ct_path)
    ct_img = nib.load(ct_path)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None

    valid_data = np.zeros((10, 8, 3), dtype=np.uint8)
    valid_data[2:5, 2:5, 1] = 1
    valid_mask = tmp_path / "valid.nii.gz"
    nib.save(nib.Nifti1Image(valid_data, ct_img.affine), valid_mask)

    # Empty mask
    empty_mask = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((10, 8, 3), dtype=np.uint8), ct_img.affine), empty_mask)
    with pytest.raises(ValueError, match="no foreground"):
        medmlx.export_dicom_seg(empty_mask, dicom_dir, tmp_path / "empty.dcm")

    # Shifted origin mismatch (must never resample)
    shifted_aff = ct_img.affine.copy()
    shifted_aff[0, 3] += 2.0
    shifted_mask = tmp_path / "shifted.nii.gz"
    nib.save(nib.Nifti1Image(valid_data, shifted_aff), shifted_mask)
    shifted_target = tmp_path / "shifted.dcm"
    with pytest.raises(ValueError, match=r"origin|align|grid"):
        medmlx.export_dicom_seg(shifted_mask, dicom_dir, shifted_target)
    assert not shifted_target.exists()

    # Mismatched dimensions
    wrong_shape = tmp_path / "wrong_shape.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((6, 8, 3), dtype=np.uint8), ct_img.affine), wrong_shape)
    with pytest.raises(ValueError, match="shape"):
        medmlx.export_dicom_seg(wrong_shape, dicom_dir, tmp_path / "shape.dcm")

    # Non-.dcm destination and non-overwrite guarantee
    with pytest.raises(ValueError, match=r"\.dcm"):
        medmlx.export_dicom_seg(valid_mask, dicom_dir, tmp_path / "bad.nii.gz")
    existing = tmp_path / "existing.dcm"
    existing.write_bytes(b"keep-me")
    with pytest.raises(FileExistsError):
        medmlx.export_dicom_seg(valid_mask, dicom_dir, existing)
    assert existing.read_bytes() == b"keep-me"

    # Missing FrameOfReferenceUID
    no_for_dir = tmp_path / "no_for"
    _write_ct_stack(no_for_dir, num_slices=3, rows=8, cols=10, include_for_uid=False)
    with pytest.raises(ValueError, match="FrameOfReferenceUID"):
        medmlx.export_dicom_seg(valid_mask, no_for_dir, tmp_path / "no_for.dcm")

    # Second series in same folder requires explicit series_uid
    _, series_b, _, _ = _write_ct_stack(
        dicom_dir, num_slices=3, rows=8, cols=10, series_number=5, prefix="other",
    )
    assert series_a != series_b
    with pytest.raises(ValueError, match="series_uid"):
        medmlx.export_dicom_seg(valid_mask, dicom_dir, tmp_path / "ambiguous.dcm")
    picked = medmlx.export_dicom_seg(
        valid_mask, dicom_dir, tmp_path / "picked.dcm", series_uid=series_a,
    )
    assert picked["source_series_uid"] == series_a

    # SimpleITK-written non-image SEG alone in a folder is refused as source
    seg_only = tmp_path / "seg_only"
    seg_only.mkdir()
    (seg_only / "seg.dcm").write_bytes((tmp_path / "picked.dcm").read_bytes())
    with pytest.raises(ValueError, match="not an image"):
        medmlx.export_dicom_seg(valid_mask, seg_only, tmp_path / "from_seg.dcm")


def test_export_via_run_result_and_cli(
    tmp_path: Path, labelled_site: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """RunResult.export_dicom_seg uses run artifacts; CLI uses declared model labels."""
    del labelled_site
    dicom_dir = tmp_path / "dicom"
    _write_ct_stack(dicom_dir, num_slices=3, rows=8, cols=10)
    ct_path = tmp_path / "ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, ct_path)
    ct_img = nib.load(ct_path)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None

    mask_data = np.zeros((10, 8, 3), dtype=np.uint8)
    mask_data[1:4, 2:5, 1] = 1
    mask_data[6:9, 3:6, 2] = 2
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mask_data, ct_img.affine), mask_path)

    result = medmlx.run(
        "labelled",
        root=tmp_path,
        outputs={"ct": "ct.nii.gz", "mask": "mask.nii.gz"},
        artifacts={
            "ct": {"kind": "synthetic_image", "coordinate_space": "image_physical", "units": "HU"},
            "mask": {
                "kind": "label_map",
                "coordinate_space": "image_voxel",
                "labels": [
                    {"value": 1, "name": "liver"},
                    {"value": 2, "name": "spleen"},
                ],
            },
        },
    )
    exported = result.export_dicom_seg("mask", "dicom", "out/run_seg.dcm")
    assert exported["names_from"] == "outputs"
    assert [s["name"] for s in exported["segments"]] == ["liver", "spleen"]
    loaded = _read_seg(tmp_path / "out/run_seg.dcm")
    assert loaded.ManufacturerModelName == "labelled"

    with pytest.raises(ValueError, match="mask artifact"):
        result.export_dicom_seg("ct", "dicom", "out/not_mask.dcm")

    code = cli.main([
        "export-dicom-seg",
        "mask.nii.gz",
        "dicom",
        "out/cli_seg.dcm",
        "--model-id",
        "labelled",
        "--series-description",
        "CLI Export",
        "--root",
        str(tmp_path),
    ])
    assert code == 0
    payload = cast(ExportedDicomSeg, json.loads(capsys.readouterr().out))
    assert payload["names_from"] == "declaration"
    assert payload["series_description"] == "CLI Export"
    assert (tmp_path / "out/cli_seg.dcm").is_file()


def test_export_uses_cohort_segmenter_only_for_an_unambiguous_mask(
    tmp_path: Path, labelled_site: Path,
) -> None:
    """A workflow can report different segmenters per case, even for a reused path."""
    add_distribution(labelled_site, "router-mlx", "[medmlx.models]\nrouter = fakemlx:ROUTER\n")
    with (labelled_site / "fakemlx" / "__init__.py").open("a") as module:
        module.write("""
ROUTER = {"id": "router", "label": "Router", "task": "workflow",
          "run": "fakemlx:route", "cohort": "fakemlx:load_router", "requires_weights": False}

def route(*, mask_path, segmenter):
    return {**segment_outputs(mask_path=mask_path), "details": {"model_id": segmenter}}

def load_router():
    return types.SimpleNamespace(route=route, close=lambda: None)
""")
    _write_ct_stack(tmp_path / "ct", num_slices=3, rows=8, cols=10)
    medmlx.convert_dicom(tmp_path / "ct", tmp_path / "ct.nii.gz")
    source = nib.load(tmp_path / "ct.nii.gz")
    assert isinstance(source, nib.Nifti1Image)
    for name in ("unique", "shared"):
        nib.save(nib.Nifti1Image(np.ones((10, 8, 3), dtype=np.uint8), source.affine),
                 tmp_path / f"{name}.nii.gz")

    async def run() -> None:
        async with Client(build_server(tmp_path)) as client:
            started = tool_json(await client.call_tool("run_cohort", {
                "model_id": "router", "preparation": {}, "cases": [
                    {"mask_path": "unique.nii.gz", "segmenter": "labelled"},
                    {"mask_path": "shared.nii.gz", "segmenter": "one"},
                    {"mask_path": "./shared.nii.gz", "segmenter": "two"},
                ],
            }), JobPayload)
            finished = tool_json(await client.call_tool("get_job", {
                "job_id": started["job_id"], "wait_seconds": 10,
            }), JobPayload)
            assert finished["state"] == "completed", str(finished)
            request = {"job_id": started["job_id"], "dicom_dir": "ct"}
            unique = await client.call_tool("export_dicom_seg", {
                **request, "mask_path": "unique.nii.gz", "output_path": "unique.dcm",
            })
            assert not unique.is_error, unique.content
            assert _read_seg(tmp_path / "unique.dcm").ManufacturerModelName == "labelled"
            shared = await client.call_tool("export_dicom_seg", {
                **request, "mask_path": "shared.nii.gz", "output_path": "shared.dcm",
            })
            assert shared.is_error and "multiple cases" in str(shared.content)
            assert not (tmp_path / "shared.dcm").exists()

    anyio.run(run)


def test_mcp_export_dicom_seg_restricted_and_job_provenance(
    tmp_path: Path, labelled_site: Path,
) -> None:
    """MCP export runs in the supervised worker, enforces --restrict-root, and reads job labels."""
    del labelled_site
    root = tmp_path / "workspace"
    root.mkdir()
    dicom_dir = root / "dicom"
    _, series_uid, _, sop_uids = _write_ct_stack(dicom_dir, num_slices=3, rows=8, cols=10)
    ct_path = root / "ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, ct_path)
    ct_img = nib.load(ct_path)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None

    expected_zyx = np.zeros((3, 8, 10), dtype=np.uint8)
    expected_zyx[1, 2:5, 3:7] = 1
    mask_path = root / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(expected_zyx, (2, 1, 0)), ct_img.affine), mask_path)
    outside = tmp_path / "outside.dcm"

    async def run() -> None:
        async with Client(build_server(root, restrict_paths=True)) as client:
            started = tool_json(await client.call_tool("run_model", {
                "model_id": "labelled",
                "arguments": {"mask_path": "mask.nii.gz", "label_name": "aorta"},
            }), JobPayload)
            finished = tool_json(await client.call_tool("get_job", {
                "job_id": started["job_id"], "wait_seconds": 10,
            }), JobPayload)
            assert finished["state"] == "completed"

            # Valid restricted export using job_id provenance
            exported = tool_json(await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": "seg/aorta.dcm",
                "job_id": started["job_id"],
            }), ExportedDicomSeg)
            assert exported["output_path"] == (root / "seg/aorta.dcm").resolve().as_posix()
            assert exported["source_series_uid"] == series_uid
            assert exported["names_from"] == "outputs"
            assert exported["segments"][0]["name"] == "aorta"
            assert exported["segments"][0]["type_meaning"] == "Aorta"

            # A blank override must not erase the job's producer.
            blank = await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz", "dicom_dir": "dicom",
                "output_path": "seg/blank.dcm", "job_id": started["job_id"], "model_id": " ",
            })
            assert blank.is_error and "model_id" in str(blank.content)

            # A copied mask is a standalone file even when a job ID is given.
            (root / "copied_mask.nii.gz").write_bytes(mask_path.read_bytes())
            standalone = tool_json(await client.call_tool("export_dicom_seg", {
                "mask_path": "copied_mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": "seg/standalone.dcm",
                "job_id": started["job_id"],
            }), ExportedDicomSeg)
            assert standalone["algorithm_type"] == "MANUAL"
            assert standalone["names_from"] is None
            assert _read_seg(root / "seg/standalone.dcm").ManufacturerModelName != "labelled"

            # Existing destination is refused without overwriting
            existing_err = await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": "seg/aorta.dcm",
            })
            assert existing_err.is_error
            assert "filesystem_error" in str(existing_err.content)

            # Out-of-root destination is rejected
            outside_err = await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": str(outside),
            })
            assert outside_err.is_error
            assert "path_outside_root" in str(outside_err.content)

            # Bad extension is rejected before creating parent directory
            bad_ext = await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": "never_created/bad.nii.gz",
            })
            assert bad_ext.is_error
            assert "invalid_arguments" in str(bad_ext.content)

            # Unknown job_id maps to unknown_job
            bad_job = await client.call_tool("export_dicom_seg", {
                "mask_path": "mask.nii.gz",
                "dicom_dir": "dicom",
                "output_path": "seg/unknown.dcm",
                "job_id": "missing-job-id",
            })
            assert bad_job.is_error
            assert "unknown_job" in str(bad_job.content)

    anyio.run(run)
    assert not outside.exists()
    assert not (root / "never_created").exists()
    loaded = _read_seg(root / "seg/aorta.dcm")
    rt = loaded.get_pixels_by_source_instance(sop_uids, segment_numbers=[1])[:, :, :, 0]
    np.testing.assert_array_equal(rt, expected_zyx)


def test_review_regressions_geometry_coding_provenance_and_safety(
    tmp_path: Path, labelled_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify edge cases covering geometry, enhanced DICOMs, coding, provenance, and symlinks."""
    del labelled_site

    # 1. Single-slice volume uses DICOM SliceThickness, not arbitrary NIfTI through-plane spacing.
    s1_dir = tmp_path / "single_slab"
    _write_ct_stack(
        s1_dir, num_slices=1, rows=10, cols=10,
        row_spacing=1.0, col_spacing=1.0, slice_spacing=2.0,
    )
    s1_aff = np.diag([-1.0, -1.0, 100.0, 1.0])
    s1_aff[:3, 3] = [15.0, -22.0, -40.0]
    s1_mask = tmp_path / "single_slab.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((10, 10, 1), dtype=np.uint8), s1_aff), s1_mask)
    s1_report = medmlx.export_dicom_seg(s1_mask, s1_dir, tmp_path / "single_slab.dcm")
    assert s1_report["segments"][0]["volume_ml"] == 0.2

    # 2. Enhanced DICOM mixing TemporalPositionIndex is rejected.
    multi_phase = tmp_path / "multi_phase"
    _write_enhanced_ct(multi_phase, num_frames=4)
    mp_file = multi_phase / "enhanced.dcm"
    mp_ds = dcmread(mp_file)
    for idx, fg in enumerate(cast(list[Dataset], mp_ds.PerFrameFunctionalGroupsSequence)):
        fc = Dataset()
        fc.TemporalPositionIndex = (idx % 2) + 1
        fg.FrameContentSequence = [fc]
    mp_ds.save_as(mp_file, enforce_file_format=True)
    mp_aff = np.diag([-1.25, -0.75, 2.0, 1.0])
    mp_aff[:3, 3] = [5.0, -10.0, 0.0]
    mp_mask = tmp_path / "mp_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((10, 8, 4), dtype=np.uint8), mp_aff), mp_mask)
    with pytest.raises(ValueError, match="nonspatial"):
        medmlx.export_dicom_seg(mp_mask, multi_phase, tmp_path / "mp.dcm")

    # 3. Per-slice spacing drift exceeding 0.01 mm at the far corner is rejected.
    drift_dir = tmp_path / "corner_drift"
    _write_ct_stack(
        drift_dir, num_slices=2, rows=2, cols=2048,
        row_spacing=1.0, col_spacing=1.0, slice_spacing=2.0,
    )
    slice1 = drift_dir / "slice-001.dcm"
    ds1 = dcmread(slice1)
    ds1.PixelSpacing = [1.0, 1.000009]
    ds1.save_as(slice1, enforce_file_format=True)
    drift_aff = np.diag([-1.0, -1.0, 2.0, 1.0])
    drift_aff[:3, 3] = [15.0, -22.0, -40.0]
    drift_mask = tmp_path / "drift.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2048, 2, 2), dtype=np.uint8), drift_aff), drift_mask)
    with pytest.raises(ValueError, match="corner"):
        medmlx.export_dicom_seg(drift_mask, drift_dir, tmp_path / "drift.dcm")

    # 4. Pre-allocation packed SEG budget rejects oversized multi-label payloads upfront.
    small_dir = tmp_path / "budget"
    _write_ct_stack(small_dir, num_slices=3, rows=8, cols=10)
    small_ct = tmp_path / "budget_ct.nii.gz"
    medmlx.convert_dicom(small_dir, small_ct)
    small_img = nib.load(small_ct)
    assert isinstance(small_img, nib.Nifti1Image) and small_img.affine is not None
    small_data = np.zeros((10, 8, 3), dtype=np.uint8)
    small_data[1:4, 1:4, :] = 1
    small_mask = tmp_path / "budget_mask.nii.gz"
    nib.save(nib.Nifti1Image(small_data, small_img.affine), small_mask)
    with monkeypatch.context() as patch:
        patch.setattr(outputs, "output_byte_limit", lambda: 8)
        with pytest.raises(ValueError, match="bit-packed"):
            medmlx.export_dicom_seg(small_mask, small_dir, tmp_path / "too_big.dcm")

    # 5. Table-driven SNOMED CT anatomical coding checks through real DICOM SEG export.
    expected_codes = [
        (1, "rectum", "Rectum", None),
        (2, "large_bowel", "Large intestine", None),
        (3, "small_bowel", "Small intestine", None),
        (4, "pelvis", "Pelvis", None),
        (5, "spine", "Spine", None),
        (6, "adrenal_gland_left", "Adrenal gland", "Left"),
        (7, "left_ventricular_myocardium", "Cardiac muscle", None),
        (8, "left_ventricle", "Left ventricle", None),
        (9, "portal_vein_and_splenic_vein", "Vein", None),
    ]
    code_data = np.zeros((10, 8, 3), dtype=np.uint8)
    for label_val, _, _, _ in expected_codes:
        code_data[label_val - 1, 0, 0] = label_val
    code_mask = tmp_path / "codes_mask.nii.gz"
    nib.save(nib.Nifti1Image(code_data, small_img.affine), code_mask)
    code_rep = medmlx.export_dicom_seg(
        code_mask, small_dir, tmp_path / "codes.dcm",
        labels={val: name for val, name, _, _ in expected_codes},
    )
    for seg_row, (_, name, want_type, want_lat) in zip(
        code_rep["segments"], expected_codes, strict=True,
    ):
        assert seg_row["type_meaning"] == want_type, name
        assert seg_row["laterality"] == want_lat, name

    # 6. Provenance: explicit SEMIAUTOMATIC and MANUAL overrides with model_id.
    semi = medmlx.export_dicom_seg(
        small_mask, small_dir, tmp_path / "semi.dcm",
        model_id="labelled", algorithm_type="SEMIAUTOMATIC",
    )
    assert semi["algorithm_type"] == "SEMIAUTOMATIC"
    assert _read_seg(tmp_path / "semi.dcm").SegmentSequence[0].SegmentAlgorithmType == (
        "SEMIAUTOMATIC"
    )
    manual_with_model = medmlx.export_dicom_seg(
        small_mask, small_dir, tmp_path / "manual_model.dcm",
        model_id="labelled", algorithm_type="MANUAL",
    )
    assert manual_with_model["algorithm_type"] == "MANUAL"
    loaded_manual = _read_seg(tmp_path / "manual_model.dcm")
    assert loaded_manual.SegmentSequence[0].SegmentAlgorithmType == "MANUAL"
    assert "SegmentAlgorithmName" not in loaded_manual.SegmentSequence[0]

    # 7. Enhanced single-frame DICOM (no top-level PixelSpacing/IOP/IPP).
    enh1_dir = tmp_path / "enh_single"
    _, _, _, enh1_sop = _write_enhanced_ct(enh1_dir, num_frames=1)
    enh1_aff = np.diag([-1.25, -0.75, 2.0, 1.0])
    enh1_aff[:3, 3] = [5.0, -10.0, 0.0]
    enh1_zyx = np.zeros((1, 8, 10), dtype=np.uint8)
    enh1_zyx[0, 2:5, 3:6] = 1
    enh1_mask = tmp_path / "enh1_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(enh1_zyx, (2, 1, 0)), enh1_aff), enh1_mask)
    enh1_rep = medmlx.export_dicom_seg(enh1_mask, enh1_dir, tmp_path / "enh1.dcm")
    assert enh1_rep["referenced_instances"] == 1 and enh1_rep["source_frames"] == 1
    rt1 = _read_seg(tmp_path / "enh1.dcm").get_pixels_by_source_frame(
        enh1_sop, [1], segment_numbers=[1],
    )[:, :, :, 0]
    np.testing.assert_array_equal(rt1, enh1_zyx)

    # 8. Shuffled enhanced frame order [0, 4, 2] round-trips to exact source frame numbers.
    shuf_dir = tmp_path / "shuffled"
    _, _, _, shuf_sop = _write_enhanced_ct(shuf_dir, num_frames=3)
    shuf_file = shuf_dir / "enhanced.dcm"
    shuf_ds = dcmread(shuf_file)
    for z, fg in zip(
        (0.0, 4.0, 2.0), cast(list[Dataset], shuf_ds.PerFrameFunctionalGroupsSequence), strict=True,
    ):
        cast(list[Dataset], fg.PlanePositionSequence)[0].ImagePositionPatient = [-5.0, 10.0, z]
    shuf_ds.save_as(shuf_file, enforce_file_format=True)
    sorted_zyx = np.zeros((3, 8, 10), dtype=np.uint8)
    sorted_zyx[0, 1, 1] = 1  # z=0 -> frame 1
    sorted_zyx[1, 3, 4] = 1  # z=2 -> frame 3
    sorted_zyx[2, 6, 7] = 1  # z=4 -> frame 2
    shuf_mask = tmp_path / "shuf_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(sorted_zyx, (2, 1, 0)), mp_aff), shuf_mask)
    medmlx.export_dicom_seg(shuf_mask, shuf_dir, tmp_path / "shuf.dcm")
    rt_shuf = _read_seg(tmp_path / "shuf.dcm").get_pixels_by_source_frame(
        shuf_sop, [1, 2, 3], segment_numbers=[1],
    )[:, :, :, 0]
    np.testing.assert_array_equal(rt_shuf[0], sorted_zyx[0])
    np.testing.assert_array_equal(rt_shuf[1], sorted_zyx[2])
    np.testing.assert_array_equal(rt_shuf[2], sorted_zyx[1])

    # 9. Partial SliceThickness reuses declared thickness; conflicting thickness is rejected.
    part_dir = tmp_path / "partial_thick"
    _write_ct_stack(part_dir, num_slices=2, rows=6, cols=6, slice_spacing=5.0)
    p0 = dcmread(part_dir / "slice-000.dcm")
    p0.SliceThickness = 2.0
    p0.save_as(part_dir / "slice-000.dcm", enforce_file_format=True)
    p1 = dcmread(part_dir / "slice-001.dcm")
    del p1.SliceThickness
    p1.save_as(part_dir / "slice-001.dcm", enforce_file_format=True)
    p_ct = tmp_path / "part_ct.nii.gz"
    medmlx.convert_dicom(part_dir, p_ct)
    p_img = nib.load(p_ct)
    assert isinstance(p_img, nib.Nifti1Image) and p_img.affine is not None
    p_mask = tmp_path / "part_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 2), dtype=np.uint8), p_img.affine), p_mask)
    medmlx.export_dicom_seg(p_mask, part_dir, tmp_path / "part.dcm")
    loaded_part = _read_seg(tmp_path / "part.dcm")
    sfg_pm = cast(
        list[Dataset],
        loaded_part.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence,
    )[0]
    assert float(sfg_pm.SliceThickness) == 2.0
    p1.SliceThickness = 4.0
    p1.save_as(part_dir / "slice-001.dcm", enforce_file_format=True)
    with pytest.raises(ValueError, match="SliceThickness varies"):
        medmlx.export_dicom_seg(p_mask, part_dir, tmp_path / "conflict_thick.dcm")

    # 10. Repeated adjacent slice positions [0, 0, 0.001] are rejected.
    dup_dir = tmp_path / "dup_z"
    _write_ct_stack(dup_dir, num_slices=3, rows=6, cols=6, slice_spacing=1.0)
    for idx, z in enumerate((0.0, 0.0, 0.001)):
        f = dup_dir / f"slice-{idx:03d}.dcm"
        d = dcmread(f)
        d.ImagePositionPatient = [-15.0, 22.0, z]
        d.save_as(f, enforce_file_format=True)
    with pytest.raises(ValueError, match="repeated"):
        medmlx.export_dicom_seg(small_mask, dup_dir, tmp_path / "dup_z.dcm")

    # 12. Failed worker request leaves no stray parent directories behind.
    empty_small = tmp_path / "empty_small.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((10, 8, 3), dtype=np.uint8), small_img.affine), empty_small)
    with pytest.raises(ValueError, match="no foreground"):
        output_runner.export_dicom_seg(
            empty_small, small_dir, tmp_path / "no_stray/nested/seg.dcm",
        )
    assert not (tmp_path / "no_stray").exists()

    # 13. Dangling output symlink raises FileExistsError and does not create link target.
    real_target = tmp_path / "redirected.dcm"
    dangling = tmp_path / "dangling.dcm"
    dangling.symlink_to(real_target)
    with pytest.raises(FileExistsError):
        medmlx.export_dicom_seg(small_mask, small_dir, dangling)
    assert not real_target.exists()

    # 14. Supervised output_runner refuses a symlink produced by the worker.
    decoy = tmp_path / "decoy.dcm"
    decoy.write_bytes(b"decoy")

    def fake_invoke(req: dict[str, object]) -> dict[str, object]:
        Path(cast(str, req["output_path"])).symlink_to(decoy)
        return {"output_path": req["output_path"]}

    with monkeypatch.context() as patch:
        patch.setattr(output_runner, "_invoke", fake_invoke)
        with pytest.raises(RuntimeError, match="regular DICOM SEG"):
            output_runner.export_dicom_seg(small_mask, small_dir, tmp_path / "symlink_out.dcm")
    assert not (tmp_path / "symlink_out.dcm").exists()

    # 15. CaseResult preserves model_id attribution matching RunResult.
    case = api.CaseResult.from_entry(
        {
            "index": 0,
            "ok": True,
            "result": {
                "outputs": {"mask": "budget_mask.nii.gz"},
                "artifacts": {
                    "mask": {
                        "kind": "label_map",
                        "coordinate_space": "image_voxel",
                        "labels": [{"value": 1, "name": "liver"}],
                    },
                },
            },
        },
        tmp_path,
        model_id="labelled",
    )
    case_rep = case.export_dicom_seg("mask", small_dir, tmp_path / "case_seg.dcm")
    assert case_rep["algorithm_type"] == "AUTOMATIC"
    assert _read_seg(tmp_path / "case_seg.dcm").ManufacturerModelName == "labelled"


def test_snomed_coding_brain_ventricles_pathology_and_cartilage(tmp_path: Path) -> None:
    ct_dir = tmp_path / "snomed_ct"
    _write_ct_stack(ct_dir, num_slices=2, rows=6, cols=6, slice_spacing=2.0)
    ct_nii = tmp_path / "snomed_ct.nii.gz"
    medmlx.convert_dicom(ct_dir, ct_nii)
    ct_img = nib.load(ct_nii)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None

    label_names = {
        1: "lateral_ventricle_left",
        2: "ventricle_frontal_horn_right",
        3: "third_ventricle",
        4: "fourth_ventricle",
        5: "brain_ventricle",
        6: "left_ventricle",
        7: "lung_adenocarcinoma",
        8: "lung_abnormality",
        9: "infiltrate",
        10: "consolidation",
        11: "costal_cartilages",
    }
    mask = np.zeros((6, 6, 2), dtype=np.uint8)
    for idx, val in enumerate(label_names):
        mask[idx % 6, idx // 6, 0] = val
    mask_path = tmp_path / "snomed_mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, ct_img.affine), mask_path)
    report = medmlx.export_dicom_seg(
        mask_path, ct_dir, tmp_path / "snomed.dcm", labels=label_names,
    )
    by_name = {seg["name"]: seg for seg in report["segments"]}
    lat_left = by_name["lateral_ventricle_left"]
    assert (lat_left["type_code"], lat_left["laterality"]) == ("66720007", "Left")
    frontal_right = by_name["ventricle_frontal_horn_right"]
    assert (frontal_right["type_code"], frontal_right["laterality"]) == ("66720007", "Right")
    assert by_name["third_ventricle"]["type_code"] == "49841001"
    assert by_name["fourth_ventricle"]["type_code"] == "35918002"
    assert by_name["brain_ventricle"]["type_code"] == "35764002"
    lv = by_name["left_ventricle"]
    assert (lv["type_code"], lv["laterality"]) == ("87878005", None)
    assert by_name["lung_adenocarcinoma"]["type_code"] == "108369006"
    for name in ("lung_abnormality", "infiltrate", "consolidation"):
        assert by_name[name]["type_code"] == "49755003"
    assert by_name["costal_cartilages"]["type_code"] == "309312004"


def test_export_tolerates_malformed_unrelated_source_elements(tmp_path: Path) -> None:
    ct_dir = tmp_path / "malformed_ct"
    _write_ct_stack(ct_dir, num_slices=2, rows=6, cols=6, slice_spacing=2.0)
    ct_nii = tmp_path / "malformed_ct.nii.gz"
    medmlx.convert_dicom(ct_dir, ct_nii)
    ct_img = nib.load(ct_nii)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None
    mask = np.zeros((6, 6, 2), dtype=np.uint8)
    mask[2, 3, 1] = 1
    mask_path = tmp_path / "malformed_mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, ct_img.affine), mask_path)

    # Non-numeric KVP (DS) and a private FD whose length is not a multiple of eight bytes.
    kvp, private = Tag(0x0018, 0x0060), Tag(0x0011, 0x1010)
    for path in ct_dir.glob("*.dcm"):
        ds = dcmread(path)
        ds[kvp] = RawDataElement(kvp, "DS", 4, b"N/A ", 0, False, True)
        ds[private] = RawDataElement(private, "FD", 4, bytes(4), 0, False, True)
        ds.save_as(path, enforce_file_format=True)

    report = medmlx.export_dicom_seg(
        mask_path, ct_dir, tmp_path / "malformed.dcm", labels={1: "liver"},
    )
    assert report["seg_frames"] == 1
    assert np.argwhere(dcmread(tmp_path / "malformed.dcm").pixel_array > 0).tolist() == [[3, 2]]


def test_export_shuffled_iop_drift_classic_and_perframe_enhanced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy

    import pydicom.filereader as filereader
    from pydicom.dataset import FileDataset

    real_dcmread = filereader.dcmread
    observed_reads: list[tuple[FileDataset, FileDataset]] = []

    def tracking_dcmread(
        fp: str | Path,
        *,
        specific_tags: list[str] | None = None,
        stop_before_pixels: bool = False,
    ) -> FileDataset:
        if specific_tags is not None:
            return real_dcmread(
                fp, specific_tags=specific_tags, stop_before_pixels=stop_before_pixels,
            )
        ds = real_dcmread(fp, stop_before_pixels=stop_before_pixels)
        observed_reads.append((ds, copy.deepcopy(ds)))
        return ds

    # 1. Shuffled classic stack with 1e-7 IOP drift and disagreeing SpacingBetweenSlices=5.0.
    shuffled_dir = tmp_path / "shuffled_classic"
    _st, _sr, _fr, sop_uids = _write_ct_stack(
        shuffled_dir, num_slices=4, rows=6, cols=8, row_spacing=0.8, col_spacing=1.2,
        slice_spacing=2.5, include_thickness=False,
    )
    ct_path = tmp_path / "shuffled_ct.nii.gz"
    medmlx.convert_dicom(shuffled_dir, ct_path)
    ct_img = nib.load(ct_path)
    assert isinstance(ct_img, nib.Nifti1Image) and ct_img.affine is not None

    loaded_slices = [dcmread(shuffled_dir / f"slice-{idx:03d}.dcm") for idx in range(4)]
    for path in shuffled_dir.glob("*.dcm"):
        path.unlink()
    reordered = [2, 0, 3, 1]
    for disk_idx, src_idx in enumerate(reordered):
        ds = loaded_slices[src_idx]
        ds.InstanceNumber = disk_idx + 1
        iop = [float(v) for v in ds.ImageOrientationPatient]
        iop[0] += src_idx * 1e-7
        ds.ImageOrientationPatient = iop
        ds.SpacingBetweenSlices = "5.0"
        ds.save_as(shuffled_dir / f"unsorted-{disk_idx:03d}.dcm", enforce_file_format=True)

    # Place one asymmetric voxel in noncentral slice k=2 at NIfTI (col=6, row=1, slice=2).
    mask_classic = np.zeros((8, 6, 4), dtype=np.uint8)
    mask_classic[6, 1, 2] = 1
    ras_classic = (ct_img.affine @ np.array([6.0, 1.0, 2.0, 1.0], dtype=np.float64))[:3]
    lps_classic = np.array([-ras_classic[0], -ras_classic[1], ras_classic[2]], dtype=np.float64)
    classic_mask_path = tmp_path / "shuffled_mask.nii.gz"
    nib.save(nib.Nifti1Image(mask_classic, ct_img.affine), classic_mask_path)

    with monkeypatch.context() as patch:
        patch.setattr(filereader, "dcmread", tracking_dcmread)
        classic_report = medmlx.export_dicom_seg(
            classic_mask_path, shuffled_dir, tmp_path / "shuffled.dcm", labels={1: "liver"},
        )
    assert len(observed_reads) == 4
    for actual_ds, before_ds in observed_reads:
        assert list(actual_ds.ImageOrientationPatient) == list(before_ds.ImageOrientationPatient)
        assert list(actual_ds.PixelSpacing) == list(before_ds.PixelSpacing)
        assert str(actual_ds.SpacingBetweenSlices) == str(before_ds.SpacingBetweenSlices)
    observed_reads.clear()

    assert classic_report["seg_frames"] == 1
    classic_seg_ds = dcmread(tmp_path / "shuffled.dcm")
    classic_seg = hd.seg.Segmentation.from_dataset(classic_seg_ds)
    assert int(classic_seg.NumberOfFrames) == 1
    c_shared = classic_seg_ds.SharedFunctionalGroupsSequence[0]
    c_pm = c_shared.PixelMeasuresSequence[0]
    c_po = c_shared.PlaneOrientationSequence[0]
    c_fg = classic_seg_ds.PerFrameFunctionalGroupsSequence[0]
    c_pos = np.array([float(v) for v in c_fg.PlanePositionSequence[0].ImagePositionPatient])
    c_iop = np.array([float(v) for v in c_po.ImageOrientationPatient])
    c_ps = [float(v) for v in c_pm.PixelSpacing]
    assert c_ps == pytest.approx([0.8, 1.2])
    assert float(c_pm.SpacingBetweenSlices) == pytest.approx(2.5)
    assert (
        str(c_fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
        == sop_uids[2]
    )
    assert np.allclose(
        c_pos, [float(v) for v in loaded_slices[2].ImagePositionPatient], atol=1e-4,
    )
    coords_c = np.argwhere(classic_seg_ds.pixel_array > 0)
    assert coords_c.tolist() == [[1, 6]]
    p_seg_c = c_pos + coords_c[0, 0] * c_ps[0] * c_iop[3:6] + coords_c[0, 1] * c_ps[1] * c_iop[:3]
    np.testing.assert_allclose(p_seg_c, lps_classic, atol=1e-4)

    # 2. Shuffled enhanced multi-frame DICOM carrying PixelMeasures & PlaneOrientation per frame.
    enh_dir = tmp_path / "per_frame_enhanced"
    _es, _esr, _efr, enh_sop = _write_enhanced_ct(enh_dir, num_frames=4)
    enh_dcm = enh_dir / "enhanced.dcm"
    base_enh = dcmread(enh_dcm)
    frame_pixels = np.stack(
        [np.full((8, 10), (k + 1) * 100, dtype=np.int16) for k in range(4)], axis=0,
    )
    base_enh.PixelData = frame_pixels.tobytes()
    base_enh.save_as(enh_dcm, enforce_file_format=True)

    enh_ct = tmp_path / "perframe_ct.nii.gz"
    medmlx.convert_dicom(enh_dir, enh_ct)
    enh_img = nib.load(enh_ct)
    assert isinstance(enh_img, nib.Nifti1Image) and enh_img.affine is not None
    assert int(np.asarray(enh_img.dataobj)[7, 2, 2].item()) == 300

    enh_ds = dcmread(enh_dcm)
    sfg = enh_ds.SharedFunctionalGroupsSequence[0]
    pm_proto = sfg.PixelMeasuresSequence[0]
    po_proto = sfg.PlaneOrientationSequence[0]
    del enh_ds.SharedFunctionalGroupsSequence
    shuffle_order = [2, 0, 3, 1]
    shuffled_frames: list[Dataset] = []
    # Reorder both functional groups and PixelData frames [2, 0, 3, 1] (z=4.0 at frame 1).
    for idx, src_idx in enumerate(shuffle_order):
        frame = enh_ds.PerFrameFunctionalGroupsSequence[src_idx]
        pm_copy = Dataset()
        pm_copy.PixelSpacing = list(pm_proto.PixelSpacing)
        pm_copy.SliceThickness = float(pm_proto.SliceThickness)
        pm_copy.SpacingBetweenSlices = "9.0"
        po_copy = Dataset()
        iop = [float(v) for v in po_proto.ImageOrientationPatient]
        iop[0] += idx * 1e-7
        po_copy.ImageOrientationPatient = iop
        frame.PixelMeasuresSequence = [pm_copy]
        frame.PlaneOrientationSequence = [po_copy]
        shuffled_frames.append(frame)
    enh_ds.PerFrameFunctionalGroupsSequence = shuffled_frames
    enh_ds.PixelData = frame_pixels[shuffle_order].tobytes()
    enh_ds.save_as(enh_dcm, enforce_file_format=True)

    # Single asymmetric noncentral voxel at NIfTI (col=7, row=2, slice=2 -> z=4.0 / frame 1).
    enh_mask = np.zeros((10, 8, 4), dtype=np.uint8)
    enh_mask[7, 2, 2] = 1
    ras_enh = (enh_img.affine @ np.array([7.0, 2.0, 2.0, 1.0], dtype=np.float64))[:3]
    lps_enh = np.array([-ras_enh[0], -ras_enh[1], ras_enh[2]], dtype=np.float64)
    enh_mask_path = tmp_path / "perframe_mask.nii.gz"
    nib.save(nib.Nifti1Image(enh_mask, enh_img.affine), enh_mask_path)

    with monkeypatch.context() as patch:
        patch.setattr(filereader, "dcmread", tracking_dcmread)
        enh_report = medmlx.export_dicom_seg(
            enh_mask_path, enh_dir, tmp_path / "perframe_seg.dcm", labels={1: "spleen"},
        )
    assert len(observed_reads) == 1
    actual_enh, enh_before = observed_reads[0]
    assert "SharedFunctionalGroupsSequence" not in actual_enh
    assert len(actual_enh.PerFrameFunctionalGroupsSequence) == len(
        enh_before.PerFrameFunctionalGroupsSequence
    )
    for orig_fg, after_fg in zip(
        enh_before.PerFrameFunctionalGroupsSequence,
        actual_enh.PerFrameFunctionalGroupsSequence,
        strict=True,
    ):
        assert "PlaneOrientationSequence" in after_fg and "PixelMeasuresSequence" in after_fg
        assert (
            after_fg.PlaneOrientationSequence[0].ImageOrientationPatient
            == orig_fg.PlaneOrientationSequence[0].ImageOrientationPatient
        )

    assert enh_report["seg_frames"] == 1
    enh_seg_ds = dcmread(tmp_path / "perframe_seg.dcm")
    enh_seg = hd.seg.Segmentation.from_dataset(enh_seg_ds)
    assert int(enh_seg.NumberOfFrames) == 1
    e_shared = enh_seg_ds.SharedFunctionalGroupsSequence[0]
    e_pm = e_shared.PixelMeasuresSequence[0]
    e_po = e_shared.PlaneOrientationSequence[0]
    e_fg = enh_seg_ds.PerFrameFunctionalGroupsSequence[0]
    e_src = e_fg.DerivationImageSequence[0].SourceImageSequence[0]
    e_pos = np.array([float(v) for v in e_fg.PlanePositionSequence[0].ImagePositionPatient])
    e_iop = np.array([float(v) for v in e_po.ImageOrientationPatient])
    e_ps = [float(v) for v in e_pm.PixelSpacing]
    assert str(e_src.ReferencedSOPInstanceUID) == enh_sop
    assert int(e_src.ReferencedFrameNumber) == 1
    assert e_ps == pytest.approx([0.75, 1.25])
    assert float(e_pm.SpacingBetweenSlices) == pytest.approx(2.0)
    expected_frame_ipp = [
        float(v)
        for v in enh_before.PerFrameFunctionalGroupsSequence[0]
        .PlanePositionSequence[0]
        .ImagePositionPatient
    ]
    assert np.allclose(e_pos, expected_frame_ipp, atol=1e-4)
    coords_e = np.argwhere(enh_seg_ds.pixel_array > 0)
    assert coords_e.tolist() == [[2, 7]]
    p_seg_e = e_pos + coords_e[0, 0] * e_ps[0] * e_iop[3:6] + coords_e[0, 1] * e_ps[1] * e_iop[:3]
    np.testing.assert_allclose(p_seg_e, lps_enh, atol=1e-4)
    shuffled_src = dcmread(enh_dcm)
    assert int(
        shuffled_src.pixel_array[
            int(e_src.ReferencedFrameNumber) - 1, int(coords_e[0, 0]), int(coords_e[0, 1]),
        ]
    ) == 300

    # 3. Differing per-frame PixelSpacing in enhanced DICOM is rejected.
    bad_enh_ds = dcmread(enh_dcm)
    bad_enh_ds.PerFrameFunctionalGroupsSequence[1].PixelMeasuresSequence[0].PixelSpacing = [
        1.5, 1.5,
    ]
    bad_enh_ds.save_as(enh_dcm, enforce_file_format=True)
    with pytest.raises(ValueError, match="PixelSpacing or ImageOrientationPatient varies"):
        medmlx.export_dicom_seg(
            enh_mask_path, enh_dir, tmp_path / "bad_perframe_seg.dcm", labels={1: "spleen"},
        )
