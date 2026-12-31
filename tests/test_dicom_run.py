"""End-to-end tests for DICOM folder inputs and automatic DICOM SEG export."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import anyio
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from pydicom.dataset import Dataset
from pydicom.filereader import dcmread

import medmlx
from medmlx.payloads import JobPayload, JsonValue, RunCheck
from medmlx.server import build_server
from tests.conftest import add_distribution, tool_json
from tests.dicom import read_seg, write_ct_stack

_FAKE_MODELS = '''
import types as _types
import nibabel as _nib
import numpy as _np
from pathlib import Path as _Path

DICOM_SEG = {
    "id": "dicom-seg",
    "label": "Fake DICOM Segmenter",
    "task": "segmentation",
    "run": "fakemlx:dicom_seg_ns.run",
    "cohort": "fakemlx:dicom_seg_ns.load_model",
    "requires_weights": False,
    "labels": {"1": "liver", "2": "spleen"},
    "example_arguments": {"image_path": "ct.nii.gz", "output_dir": "out"},
}

DICOM_MULTI = {
    "id": "dicom-multi",
    "label": "Fake Multi-Channel Segmenter",
    "task": "segmentation",
    "run": "fakemlx:dicom_multi_ns.run",
    "requires_weights": False,
    "labels": {"1": "kidney_left"},
    "input_requirements": [{
        "images": {
            "arterial": {"modality": "CT"},
            "venous": {"modality": "CT"},
        },
        "same_grid": True,
    }],
    "example_arguments": {
        "image_paths": {"arterial": "a.nii.gz", "venous": "v.nii.gz"},
        "output_dir": "out",
    },
}

DICOM_FEAT = {
    "id": "dicom-feat",
    "label": "Fake Feature Extractor",
    "task": "feature-extraction",
    "run": "fakemlx:dicom_feat_ns.run",
    "requires_weights": False,
    "example_arguments": {"input_path": "ct.nii.gz", "output_dir": "out"},
}

JPEG_SEG = {
    "id": "jpeg-seg",
    "label": "Fake JPEG Folder Segmenter",
    "task": "segmentation",
    "run": "fakemlx:jpeg_seg_ns.run",
    "requires_weights": False,
    "example_arguments": {"image_path": "frames", "output_dir": "out"},
}


def dicom_seg_run(
    image_path: str,
    output_dir: str,
    *,
    empty: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    src = _nib.load(image_path)
    assert isinstance(src, _nib.Nifti1Image) and src.affine is not None
    data = _np.asanyarray(src.dataobj)
    mask = _np.zeros(data.shape[:3], dtype=_np.uint8)
    if not empty:
        mask[1:4, 1:4, 0:2] = 1
        mask[4:7, 2:5, 1:3] = 2
    out = _Path(output_dir).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    mask_file = out / "mask.nii.gz"
    if mask_file.exists() and not overwrite:
        raise FileExistsError(mask_file)
    _nib.save(_nib.Nifti1Image(mask, src.affine), mask_file)
    return {
        "outputs": {"mask": mask_file.as_posix()},
        "artifacts": {
            "mask": {
                "kind": "label_map",
                "coordinate_space": "image_physical",
                "labels": [
                    {"value": 1, "name": "liver"},
                    {"value": 2, "name": "spleen"},
                ],
                "grid_of": "image_path",
            },
        },
        "details": {
            "shape": list(data.shape[:3]),
            "input_name": _Path(image_path).name,
            "input_path": image_path,
        },
    }


class _DicomSegLoaded:
    def run(
        self,
        image_path: str,
        output_dir: str,
        *,
        empty: bool = False,
        overwrite: bool = False,
    ) -> dict[str, object]:
        return dicom_seg_run(image_path, output_dir, empty=empty, overwrite=overwrite)

    def close(self) -> None:
        return None


def dicom_seg_load() -> _DicomSegLoaded:
    return _DicomSegLoaded()


def dicom_multi_run(
    image_paths: dict[str, str],
    output_dir: str,
    *,
    overwrite: bool = False,
    grid_of: str = "arterial",
) -> dict[str, object]:
    art = _nib.load(image_paths["arterial"])
    ven = _nib.load(image_paths["venous"])
    assert isinstance(art, _nib.Nifti1Image) and art.affine is not None
    assert isinstance(ven, _nib.Nifti1Image)
    assert art.shape[:3] == ven.shape[:3]
    mask = _np.zeros(art.shape[:3], dtype=_np.uint8)
    mask[1:5, 1:4, 0:2] = 1
    out = _Path(output_dir).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    mask_file = out / "mask.nii.gz"
    if mask_file.exists() and not overwrite:
        raise FileExistsError(mask_file)
    _nib.save(_nib.Nifti1Image(mask, art.affine), mask_file)
    return {
        "outputs": {"mask": mask_file.as_posix()},
        "artifacts": {
            "mask": {
                "kind": "label_map",
                "coordinate_space": "image_physical",
                "labels": [{"value": 1, "name": "kidney_left"}],
                "grid_of": grid_of,
            },
        },
        "details": {"channels": sorted(image_paths)},
    }


def dicom_feat_run(input_path: str, output_dir: str) -> dict[str, object]:
    src = _nib.load(input_path)
    assert isinstance(src, _nib.Nifti1Image)
    out = _Path(output_dir).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    report = out / "features.json"
    report.write_text(json.dumps({"shape": list(src.shape[:3])}))
    return {
        "outputs": {"features": report.as_posix()},
        "artifacts": {
            "features": {"kind": "report", "coordinate_space": "not_applicable"},
        },
        "details": {"shape": list(src.shape[:3])},
    }


def jpeg_seg_run(image_path: str, output_dir: str) -> dict[str, object]:
    folder = _Path(image_path)
    assert folder.is_dir(), f"Expected directory, got {folder}"
    frames = sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".jpg")
    out = _Path(output_dir).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "frames.json"
    summary.write_text(json.dumps({"frames": frames}))
    return {
        "outputs": {"summary": summary.as_posix()},
        "artifacts": {
            "summary": {"kind": "report", "coordinate_space": "not_applicable"},
        },
        "details": {"frame_count": len(frames)},
    }


dicom_seg_ns = _types.SimpleNamespace(run=dicom_seg_run, load_model=dicom_seg_load)
dicom_multi_ns = _types.SimpleNamespace(run=dicom_multi_run)
dicom_feat_ns = _types.SimpleNamespace(run=dicom_feat_run)
jpeg_seg_ns = _types.SimpleNamespace(run=jpeg_seg_run)
'''


@pytest.fixture
def dicom_model_site(model_site: Path) -> Path:
    add_distribution(
        model_site,
        "dicom-fake-mlx",
        "[medmlx.models]\n"
        "dicom-seg = fakemlx:DICOM_SEG\n"
        "dicom-multi = fakemlx:DICOM_MULTI\n"
        "dicom-feat = fakemlx:DICOM_FEAT\n"
        "jpeg-seg = fakemlx:JPEG_SEG\n",
    )
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _FAKE_MODELS)
    return model_site


def _write_ct_series(
    folder: Path,
    *,
    study_uid: str | None = None,
    series_uid: str | None = None,
    for_uid: str | None = None,
    prefix: str = "slice",
    hu_value: int = 50,
    suffix: str = ".dcm",
) -> tuple[str, str, str, list[str]]:
    """Write a uniform axial CT series in HU with patient and study attributes."""
    return write_ct_stack(
        folder, rows=8, cols=10, row_spacing=1.0, col_spacing=1.0, slice_spacing=2.0,
        study_uid=study_uid, series_uid=series_uid, for_uid=for_uid, prefix=prefix, suffix=suffix,
        stored_value=hu_value + 1024, RescaleIntercept=-1024.0, RescaleType="HU",
        PatientID="PAT-TEST", PatientName="Test^Patient", PatientBirthDate="", PatientSex="O",
        StudyDate="20260101", StudyTime="120000", AccessionNumber="", StudyID="1",
        ReferringPhysicianName="",
    )


def test_single_run_python_and_cli_dicom_input_and_nifti_unchanged(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """DICOM folders convert cleanly and export seg.dcm; NIfTI inputs remain unchanged."""
    del dicom_model_site
    dicom_dir = tmp_path / "abdomen_ct"
    study_uid, series_uid, for_uid, sop_uids = _write_ct_series(dicom_dir)

    # 1. Python API on DICOM folder
    out_py = tmp_path / "py_out"
    result = medmlx.run("dicom-seg", image_path=str(dicom_dir), output_dir=str(out_py))
    assert "mask" in result.outputs and "dicom_seg" in result.outputs
    seg_path = Path(result.outputs["dicom_seg"])
    mask_path = Path(result.outputs["mask"])
    assert seg_path == mask_path.parent / "seg.dcm"
    assert seg_path.is_file()
    # Temporary converted NIfTI is cleaned up and never pollutes output_dir.
    assert sorted(p.name for p in out_py.iterdir()) == ["mask.nii.gz", "seg.dcm"]
    assert result.artifacts["dicom_seg"]["kind"] == "dicom_seg"
    assert result.artifacts["dicom_seg"]["coordinate_space"] == "patient"
    assert result.artifacts["dicom_seg"].get("labels") == [
        {"value": 1, "name": "liver"},
        {"value": 2, "name": "spleen"},
    ]

    loaded = read_seg(seg_path)
    assert str(loaded.StudyInstanceUID) == study_uid
    assert str(loaded.FrameOfReferenceUID) == for_uid
    ref_series = str(loaded.ReferencedSeriesSequence[0].SeriesInstanceUID)
    assert ref_series == series_uid
    assert [s.SegmentLabel for s in loaded.SegmentSequence] == ["liver", "spleen"]
    assert str(loaded.ManufacturerModelName) == "dicom-seg"
    # Verify exact voxel round-trip against the written NIfTI mask.
    nifti_mask = np.asanyarray(cast(nib.Nifti1Image, nib.load(mask_path)).dataobj)
    seg_zyx_1 = loaded.get_pixels_by_source_instance(
        sop_uids, segment_numbers=[1],
    )[:, :, :, 0]
    seg_zyx_2 = loaded.get_pixels_by_source_instance(
        sop_uids, segment_numbers=[2],
    )[:, :, :, 0]
    np.testing.assert_array_equal(seg_zyx_1, (np.transpose(nifti_mask, (2, 1, 0)) == 1))
    np.testing.assert_array_equal(seg_zyx_2, (np.transpose(nifti_mask, (2, 1, 0)) == 2))

    # 2. Re-run with overwrite=True replaces seg.dcm cleanly; overwrite=False refuses.
    with pytest.raises(medmlx.ModelRunError, match=r"mask\.nii\.gz"):
        medmlx.run("dicom-seg", image_path=str(dicom_dir), output_dir=str(out_py))
    rerun = medmlx.run(
        "dicom-seg", image_path=str(dicom_dir), output_dir=str(out_py), overwrite=True,
    )
    assert Path(rerun.outputs["dicom_seg"]).is_file()

    # 3. CLI run on extensionless Part-10 DICOM folder (common in PACS exports)
    noext_dir = tmp_path / "pacs_noext"
    _, noext_uid, _, _ = _write_ct_series(noext_dir, suffix="")
    out_cli = tmp_path / "cli_out"
    cmd = [
        sys.executable, "-m", "medmlx", "run", "dicom-seg",
        f"image_path={noext_dir}", f"output_dir={out_cli}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    job = cast(JobPayload, json.loads(proc.stdout))
    cli_result = cast(dict[str, object], job.get("result"))
    cli_outputs = cast(dict[str, str], cli_result["outputs"])
    assert Path(cli_outputs["dicom_seg"]) == out_cli / "seg.dcm"
    assert str(read_seg(out_cli / "seg.dcm").ReferencedSeriesSequence[0].SeriesInstanceUID) == (
        noext_uid
    )

    # 4. NIfTI input behaves identically to before (no seg.dcm, no dicom_seg role)
    ct_nifti = tmp_path / "ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, ct_nifti)
    out_nifti = tmp_path / "nifti_out"
    nifti_res = medmlx.run("dicom-seg", image_path=str(ct_nifti), output_dir=str(out_nifti))
    assert "dicom_seg" not in nifti_res.outputs
    assert "dicom_seg" not in nifti_res.artifacts
    assert not (out_nifti / "seg.dcm").exists()


def test_measure_workflow_one_command_on_dicom_folder(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """`measure` on a DICOM folder produces mask, measurements, preview, and seg.dcm."""
    del dicom_model_site
    dicom_dir = tmp_path / "patient_abdomen_ct"
    study_uid, series_uid, _, _ = _write_ct_series(dicom_dir, hu_value=60)
    out_dir = tmp_path / "measured"

    cmd = [
        sys.executable, "-m", "medmlx", "run", "measure",
        f"image_path={dicom_dir}", "model_id=dicom-seg", f"output_dir={out_dir}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    job = cast(JobPayload, json.loads(proc.stdout))
    payload = cast(dict[str, object], job.get("result"))
    out_map = cast(dict[str, str], payload["outputs"])
    art_map = cast(dict[str, dict[str, object]], payload["artifacts"])

    assert Path(out_map["mask"]) == out_dir / "mask.nii.gz"
    assert Path(out_map["dicom_seg"]) == out_dir / "seg.dcm"
    assert (out_dir / "measurements.json").is_file()
    assert (out_dir / "measurements.csv").is_file()
    assert (out_dir / "report.txt").is_file()
    assert art_map["dicom_seg"]["kind"] == "dicom_seg"

    measurements = json.loads((out_dir / "measurements.json").read_text())
    assert measurements["case_id"] == "patient_abdomen_ct"
    assert measurements["source"]["image_path"] == dicom_dir.resolve().as_posix()
    assert measurements["source"]["series_uid"] == series_uid
    assert len(measurements["structures"]) == 2

    seg = read_seg(out_dir / "seg.dcm")
    assert str(seg.StudyInstanceUID) == study_uid
    assert str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID) == series_uid
    assert str(seg.ManufacturerModelName) == "dicom-seg"
    assert [s.SegmentLabel for s in seg.SegmentSequence] == ["liver", "spleen"]


@pytest.mark.parametrize("reverse", [False, True])
def test_measure_series_selection_is_independent_of_input_order(
    dicom_model_site: Path, tmp_path: Path, reverse: bool,
) -> None:
    from medmlx_core.errors import InvalidInputError

    from medmlx.dicom_run import run_with_dicom
    from medmlx.workflows import measure

    art, ven = tmp_path / "arterial", tmp_path / "venous"
    study, arterial, frame, _ = _write_ct_series(art, hu_value=120)
    _, venous, _, _ = _write_ct_series(ven, hu_value=50, study_uid=study, for_uid=frame)
    channels: dict[str, JsonValue] = {
        p.name: str(p) for p in ((ven, art) if reverse else (art, ven))
    }

    def submit(name: str, grid: str, **options: str) -> Path:
        out = tmp_path / name
        args: dict[str, JsonValue] = {
            "model_id": "dicom-multi", "image_paths": channels, "preview": False,
            "output_dir": str(out), "model_arguments": {"grid_of": grid}, **options,
        }
        run_with_dicom(measure.run, args, model_id="measure")
        return out

    with pytest.raises(InvalidInputError, match="intensity_channel"):
        submit("ambiguous", "image_paths")
    with pytest.raises(InvalidInputError, match="conflicts"):
        submit("conflict", "image_paths.arterial", seg_channel="venous")
    with pytest.raises(InvalidInputError, match="Missing declared grid channel"):
        submit("missing", "image_paths.unknown")
    for name in ("ambiguous", "conflict", "missing"):
        assert not (tmp_path / name / "mask.nii.gz").exists()

    same = submit("same", "arterial")
    mixed = submit("mixed", "image_paths", intensity_channel="venous", seg_channel="arterial")
    for folder, mean, series_uid in ((same, 120, arterial), (mixed, 50, venous)):
        doc = json.loads((folder / "measurements.json").read_text())
        assert doc["structures"][0]["intensity"]["mean"] == mean
        assert doc["source"]["series_uid"] == series_uid
        assert doc["source"]["seg_series_uid"] == arterial
        seg = read_seg(folder / "seg.dcm")
        assert str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID) == arterial


@pytest.mark.parametrize("qualified", [False, True])
def test_shared_grid_rejects_distinct_frames_before_running(
    dicom_model_site: Path, tmp_path: Path, qualified: bool,
) -> None:
    from medmlx import api
    from medmlx.dicom_run import run_with_dicom

    if qualified:
        with (dicom_model_site / "fakemlx" / "__init__.py").open("a") as stream:
            stream.write("""
images = DICOM_MULTI["input_requirements"][0]["images"]
DICOM_MULTI["input_requirements"][0]["images"] = {"image_paths."+k: v for k,v in images.items()}
""")

    art, ven = tmp_path / "art", tmp_path / "ven"
    study, _, _, _ = _write_ct_series(art)
    _write_ct_series(ven, study_uid=study)
    paths: dict[str, JsonValue] = {"arterial": str(art), "venous": str(ven)}
    args: dict[str, JsonValue] = {"image_paths": paths, "output_dir": str(tmp_path / "out")}

    def unexpected(**kwargs: JsonValue) -> None:
        pytest.fail("The runner received channels with conflicting DICOM frames")

    for model in ("dicom-multi", "measure"):
        if model == "measure":
            args["model_id"] = "dicom-multi"
        check = api.check_run_arguments(model, args)
        assert check["run_ready"] is False
        assert "frames of reference" in (check["reason"] or "")
        with pytest.raises(ValueError, match="frames of reference"):
            run_with_dicom(unexpected, args, model_id=model)


def test_multi_series_disambiguation_check_and_validation(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """Multi-series folders fail listing UIDs until series_uid is supplied."""
    del dicom_model_site
    mixed_dir = tmp_path / "mixed_study"
    study_uid, uid_a, _, _ = _write_ct_series(mixed_dir, prefix="a")
    _, uid_b, _, _ = _write_ct_series(mixed_dir, study_uid=study_uid, prefix="b", hu_value=100)

    # check_run reports blocker listing both series UIDs
    bad_check = medmlx.check_run(
        "dicom-seg", image_path=str(mixed_dir), output_dir=str(tmp_path / "c1"),
    )
    assert bad_check["run_ready"] is False
    assert bad_check["reason"] is not None
    assert uid_a in bad_check["reason"] and uid_b in bad_check["reason"]
    assert "series_uid" in bad_check["reason"]

    # run without series_uid fails listing both series UIDs
    with pytest.raises(medmlx.ModelRunError) as exc_info:
        medmlx.run("dicom-seg", image_path=str(mixed_dir), output_dir=str(tmp_path / "r1"))
    assert uid_a in str(exc_info.value) and uid_b in str(exc_info.value)
    assert "series_uid" in str(exc_info.value)

    # check_run with series_uid succeeds and populates DICOM grid shape & spacing
    ok_check = medmlx.check_run(
        "dicom-seg",
        image_path=str(mixed_dir),
        output_dir=str(tmp_path / "c2"),
        series_uid=uid_b,
    )
    assert ok_check["run_ready"] is True
    assert ok_check["image_checks"][0]["shape"] == [10, 8, 4]
    assert ok_check["image_checks"][0].get("spacing_mm") == [1.0, 1.0, 2.0]

    # CLI --series-uid and inline series_uid= both select uid_b
    out_flag = tmp_path / "flag_out"
    p_flag = subprocess.run(
        [
            sys.executable, "-m", "medmlx", "run", "dicom-seg",
            f"image_path={mixed_dir}", f"output_dir={out_flag}", "--series-uid", uid_b,
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_flag.returncode == 0, p_flag.stderr
    assert str(read_seg(out_flag / "seg.dcm").ReferencedSeriesSequence[0].SeriesInstanceUID) == (
        uid_b
    )

    out_inline = tmp_path / "inline_out"
    p_inline = subprocess.run(
        [
            sys.executable, "-m", "medmlx", "run", "dicom-seg",
            f"image_path={mixed_dir}", f"output_dir={out_inline}", f"series_uid={uid_a}",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_inline.returncode == 0, p_inline.stderr
    assert str(read_seg(out_inline / "seg.dcm").ReferencedSeriesSequence[0].SeriesInstanceUID) == (
        uid_a
    )

    # Supplying both --series-uid and series_uid= fails cleanly
    p_dup = subprocess.run(
        [
            sys.executable, "-m", "medmlx", "run", "dicom-seg",
            f"image_path={mixed_dir}", f"output_dir={tmp_path / 'dup'}",
            f"series_uid={uid_a}", "--series-uid", uid_b,
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_dup.returncode != 0
    assert "not both" in p_dup.stderr

    # Supplying series_uid on a NIfTI file fails clearly
    nifti = tmp_path / "scan.nii.gz"
    medmlx.convert_dicom(mixed_dir, nifti, series_uid=uid_a)
    with pytest.raises(medmlx.ModelRunError, match="DICOM directory"):
        medmlx.run(
            "dicom-seg", image_path=str(nifti), output_dir=str(tmp_path / "bad_uid"),
            series_uid=uid_a,
        )


def test_check_run_reads_dicom_geometry_outside_discovery_rules(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """check_run blocks a displaced slice that discovery leaves for review and passes one slice."""
    del dicom_model_site
    displaced = tmp_path / "displaced"
    _write_ct_series(displaced)
    for path in displaced.iterdir():
        image = dcmread(path)
        image.SeriesDescription = "CT ABD W WO CONTRAST"
        if image.InstanceNumber == 2:
            image.ImagePositionPatient[2] += 0.5
        image.save_as(path, enforce_file_format=True)
    blocked = medmlx.check_run(
        "dicom-seg", image_path=str(displaced), output_dir=str(tmp_path / "out_a"),
    )
    assert blocked["run_ready"] is False
    assert "Nonuniform or displaced DICOM slices" in (blocked["reason"] or "")

    single = tmp_path / "single"
    _write_ct_series(single)
    for path in single.iterdir():
        if dcmread(path).InstanceNumber != 1:
            path.unlink()
    ready = medmlx.check_run(
        "dicom-seg", image_path=str(single), output_dir=str(tmp_path / "out_b"),
    )
    assert ready["run_ready"] is True
    assert ready["image_checks"][0]["shape"] == [10, 8, 1]


def test_edge_cases_empty_mask_jpeg_dir_nonseg_and_multichannel(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """Empty masks skip seg.dcm; JPEG folders stay intact; non-seg and multi-channel work."""
    del dicom_model_site
    dicom_dir = tmp_path / "ct_series"
    study_uid, uid_art, for_uid, _ = _write_ct_series(dicom_dir, prefix="art")

    # 1. Empty mask succeeds without seg.dcm and records skip reason
    out_empty = tmp_path / "empty_out"
    empty_res = medmlx.run(
        "dicom-seg", image_path=str(dicom_dir), output_dir=str(out_empty), empty=True,
    )
    assert "mask" in empty_res.outputs
    assert "dicom_seg" not in empty_res.outputs
    assert not (out_empty / "seg.dcm").exists()
    assert isinstance(empty_res.details, dict)
    assert "no foreground" in str(empty_res.details.get("dicom_seg_skipped"))

    # 2. JPEG frame folder is NOT treated as DICOM
    jpeg_dir = tmp_path / "frames"
    jpeg_dir.mkdir()
    (jpeg_dir / "0001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (jpeg_dir / "0002.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    out_jpeg = tmp_path / "jpeg_out"
    jpeg_res = medmlx.run("jpeg-seg", image_path=str(jpeg_dir), output_dir=str(out_jpeg))
    assert jpeg_res.details == {"frame_count": 2}
    assert "dicom_seg" not in jpeg_res.outputs

    # 3. Non-segmentation model using input_path converts DICOM and writes no seg.dcm
    out_feat = tmp_path / "feat_out"
    feat_res = medmlx.run("dicom-feat", input_path=str(dicom_dir), output_dir=str(out_feat))
    assert feat_res.details == {"shape": [10, 8, 4]}
    assert "dicom_seg" not in feat_res.outputs
    assert not (out_feat / "seg.dcm").exists()

    # 4. Multi-channel image_paths with per-channel series_uid mapping
    mixed_art = tmp_path / "mixed_art"
    _, art_uid_1, _, _ = _write_ct_series(
        mixed_art, study_uid=study_uid, for_uid=for_uid, prefix="a1",
    )
    _, art_uid_2, _, _ = _write_ct_series(
        mixed_art, study_uid=study_uid, for_uid=for_uid, prefix="a2", hu_value=120,
    )
    ven_dir = tmp_path / "ven_series"
    _write_ct_series(ven_dir, study_uid=study_uid, for_uid=for_uid, prefix="v")
    out_multi = tmp_path / "multi_out"
    multi_res = medmlx.run(
        "dicom-multi",
        image_paths={"arterial": str(mixed_art), "venous": str(ven_dir)},
        series_uid={"arterial": art_uid_2},
        output_dir=str(out_multi),
    )
    assert Path(multi_res.outputs["dicom_seg"]) == out_multi / "seg.dcm"
    multi_seg = read_seg(out_multi / "seg.dcm")
    assert str(multi_seg.ReferencedSeriesSequence[0].SeriesInstanceUID) == art_uid_2
    assert [s.SegmentLabel for s in multi_seg.SegmentSequence] == ["kidney_left"]
    assert art_uid_1 != art_uid_2 and uid_art


def test_measure_uses_prepared_dicom_mode_in_session_batch_and_recovery(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    with (dicom_model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
DICOM_SEG["input_requirements"] = [
    {"images": {"image_path": {"modality": "CT"}}, "arguments": {"ct": True}}
]

class AutoSeg(_DicomSegLoaded):
    def run(self, image_path, output_dir, *, ct=False):
        assert ct is True, "The CT flag was lost after preparation"
        return dicom_seg_run(image_path, output_dir)

dicom_seg_ns.load_model = AutoSeg
""")
    _write_ct_series(tmp_path / "ct")
    preparation: dict[str, JsonValue] = {"model_id": "dicom-seg"}
    with medmlx.open_session("measure", preparation=preparation, root=tmp_path) as session:
        assert session.submit(image_path="ct", output_dir="warm", preview=False).ok

    def batch(*, resume: bool) -> None:
        with medmlx.start_cohort(
            "measure", preparation=preparation, root=tmp_path, checkpoint_dir="receipts",
            cases=[{"image_path": "ct", "output_dir": "batch", "preview": False}], resume=resume,
        ) as job:
            case = job.wait().cases[0]
            assert case.ok, case.error

    batch(resume=False)
    report = tmp_path / "batch/report.txt"
    report.unlink()
    batch(resume=True)
    assert report.is_file()

    # Prior receipts can contain an MRI-mode result for this same CT.
    manifest = tmp_path / "receipts/manifest.json"
    previous = json.loads(manifest.read_text())
    del previous["dicom_inputs"]
    manifest.write_text(json.dumps(previous))
    with pytest.raises(RuntimeError, match="dicom_inputs"):
        batch(resume=True)


def test_cohort_checkpoint_resume_and_session_with_dicom_folders(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """Cohorts and resident sessions convert DICOM per case, export seg.dcm, and resume."""
    del dicom_model_site
    single_dir = tmp_path / "case1_ct"
    _, uid1, _, _ = _write_ct_series(single_dir)
    multi_dir = tmp_path / "case2_mixed"
    study2, uid2a, _, _ = _write_ct_series(multi_dir, prefix="s1")
    _, uid2b, _, _ = _write_ct_series(multi_dir, study_uid=study2, prefix="s2", hu_value=90)

    cases: list[dict[str, JsonValue]] = [
        {"case_id": "pt-1", "image_path": str(single_dir), "output_dir": str(tmp_path / "o1")},
        {
            "case_id": "pt-2",
            "image_path": str(multi_dir),
            "series_uid": uid2b,
            "output_dir": str(tmp_path / "o2"),
        },
        {"case_id": "pt-3-ambig", "image_path": str(multi_dir), "output_dir": str(tmp_path / "o3")},
    ]
    ckpt = tmp_path / "ckpt"
    csv_path = tmp_path / "cohort.csv"
    with medmlx.start_cohort(
        "dicom-seg",
        cases=cases,
        checkpoint_dir=ckpt,
        csv_path=csv_path,
    ) as cohort:
        result = cohort.wait()

    assert len(result.cases) == 3
    c1, c2, c3 = result.cases
    assert c1.ok and Path(c1.outputs["dicom_seg"]) == tmp_path / "o1" / "seg.dcm"
    assert c2.ok and Path(c2.outputs["dicom_seg"]) == tmp_path / "o2" / "seg.dcm"
    assert not c3.ok and c3.error is not None and uid2a in c3.error["message"]
    seg1 = read_seg(tmp_path / "o1" / "seg.dcm")
    seg2 = read_seg(tmp_path / "o2" / "seg.dcm")
    assert str(seg1.ReferencedSeriesSequence[0].SeriesInstanceUID) == uid1
    assert str(seg2.ReferencedSeriesSequence[0].SeriesInstanceUID) == uid2b

    rows = list(csv.DictReader(csv_path.open()))
    assert rows[0]["outputs.dicom_seg"] == str(tmp_path / "o1" / "seg.dcm")
    assert rows[1]["outputs.dicom_seg"] == str(tmp_path / "o2" / "seg.dcm")

    # Resume reuses checkpointed DICOM cases without error.
    with medmlx.start_cohort(
        "dicom-seg",
        cases=cases,
        checkpoint_dir=ckpt,
        csv_path=csv_path,
        resume=True,
    ) as resumed:
        resumed_res = resumed.wait()
    assert resumed_res.cases[0].ok and resumed_res.cases[1].ok and not resumed_res.cases[2].ok

    # Resident session reuses DICOM conversions across unchanged steps, invalidates
    # when the DICOM folder changes, and cleans up scratch when the session closes.
    sess_out_1 = tmp_path / "sess_out_1"
    sess_out_2 = tmp_path / "sess_out_2"
    sess_out_3 = tmp_path / "sess_out_3"
    with medmlx.open_session("dicom-seg") as session:
        step1 = session.submit(
            image_path=str(multi_dir), series_uid=uid2a, output_dir=str(sess_out_1),
        )
        step2 = session.submit(
            image_path=str(multi_dir), series_uid=uid2a, output_dir=str(sess_out_2),
        )
        assert step1.ok and step2.ok
        assert isinstance(step1.details, dict) and isinstance(step2.details, dict)
        path1 = step1.details["input_path"]
        path2 = step2.details["input_path"]
        assert isinstance(path1, str) and path1 == path2
        assert Path(path1).is_file()

        _write_ct_series(
            multi_dir, study_uid=study2, series_uid=uid2a, prefix="s1", hu_value=140,
        )
        step3 = session.submit(
            image_path=str(multi_dir), series_uid=uid2a, output_dir=str(sess_out_3),
        )
        assert step3.ok
        assert isinstance(step3.details, dict)
        path3 = step3.details["input_path"]
        assert isinstance(path3, str) and path3 != path1
        assert Path(path3).is_file()
        assert not Path(path1).exists()

    for step, out_dir in (
        (step1, sess_out_1), (step2, sess_out_2), (step3, sess_out_3),
    ):
        assert Path(step.outputs["dicom_seg"]) == out_dir / "seg.dcm"
        seg_uid = str(read_seg(out_dir / "seg.dcm").ReferencedSeriesSequence[0].SeriesInstanceUID)
        assert seg_uid == uid2a
    assert not Path(path3).exists()


@pytest.mark.parametrize("restricted", [False, True])
def test_mcp_run_and_check_with_dicom_folder(
    dicom_model_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    """MCP check_run and run_model handle DICOM folders under open and restricted roots."""
    del dicom_model_site
    dicom_dir = tmp_path / "mcp_ct"
    study_uid, uid_a, _, _ = _write_ct_series(dicom_dir, prefix="a")
    _, uid_b, _, _ = _write_ct_series(dicom_dir, study_uid=study_uid, prefix="b")

    async def body() -> None:
        server = build_server(tmp_path, restrict_paths=restricted)
        async with Client(server) as client:
            checked = tool_json(
                await client.call_tool(
                    "check_run",
                    {
                        "model_id": "dicom-seg",
                        "arguments": {
                            "image_path": "mcp_ct",
                            "output_dir": "mcp_out",
                            "series_uid": uid_b,
                        },
                    },
                ),
                RunCheck,
            )
            assert checked["arguments_valid"] is True
            assert checked["run_ready"] is True
            assert checked["image_checks"][0]["path"] == str(dicom_dir.resolve())
            assert checked["image_checks"][0]["valid"]

            started = tool_json(
                await client.call_tool(
                    "run_model",
                    {
                        "model_id": "dicom-seg",
                        "arguments": {
                            "image_path": "mcp_ct",
                            "output_dir": "mcp_out",
                            "series_uid": uid_b,
                        },
                    },
                ),
                JobPayload,
            )
            job = tool_json(
                await client.call_tool(
                    "get_job", {"job_id": started["job_id"], "wait_seconds": 30},
                ),
                JobPayload,
            )
            assert job["state"] == "completed", job
            res = cast(dict[str, object], job.get("result"))
            outs = cast(dict[str, str], res["outputs"])
            seg_file = tmp_path / "mcp_out" / "seg.dcm"
            assert seg_file.is_file()
            assert Path(outs["dicom_seg"]).name == "seg.dcm"
            assert (
                str(read_seg(seg_file).ReferencedSeriesSequence[0].SeriesInstanceUID) == uid_b
            )
            assert uid_a != uid_b

    anyio.run(body)


def test_review_regressions_source_matching_stale_seg_and_atomicity(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """Protect against mismatched SEG sources, stale overwrite SEGs, and partial exports."""
    del dicom_model_site
    dicom_dir = tmp_path / "ct_a"
    study_uid, uid_a, for_uid, _ = _write_ct_series(dicom_dir, prefix="a")
    ven_dir = tmp_path / "ct_v"
    _, uid_v, _, _ = _write_ct_series(ven_dir, study_uid=study_uid, for_uid=for_uid, prefix="v")

    # 1. Empty mask with overwrite=True removes a stale positive seg.dcm.
    out_ov = tmp_path / "overwrite_empty"
    pos = medmlx.run("dicom-seg", image_path=str(dicom_dir), output_dir=str(out_ov))
    assert (out_ov / "seg.dcm").is_file() and "dicom_seg" in pos.outputs
    emp = medmlx.run(
        "dicom-seg", image_path=str(dicom_dir), output_dir=str(out_ov),
        empty=True, overwrite=True,
    )
    assert "dicom_seg" not in emp.outputs
    assert not (out_ov / "seg.dcm").exists()

    # 2. Mixed NIfTI + DICOM channels with grid_of pointing to NIfTI skips DICOM SEG export.
    art_nifti = tmp_path / "art.nii.gz"
    medmlx.convert_dicom(dicom_dir, art_nifti)
    out_mixed = tmp_path / "mixed_grid"
    mixed = medmlx.run(
        "dicom-multi",
        image_paths={"arterial": str(art_nifti), "venous": str(ven_dir)},
        output_dir=str(out_mixed),
        grid_of="arterial",
    )
    assert "dicom_seg" not in mixed.outputs
    assert not (out_mixed / "seg.dcm").exists()

    # 3. Unrecognized grid_of with two DICOM channels never picks an arbitrary series.
    out_unk = tmp_path / "unknown_grid"
    unk = medmlx.run(
        "dicom-multi",
        image_paths={"arterial": str(dicom_dir), "venous": str(ven_dir)},
        output_dir=str(out_unk),
        grid_of="unknown_channel",
    )
    assert "dicom_seg" not in unk.outputs
    assert not (out_unk / "seg.dcm").exists()

    # 4. JPEG folder containing a non-DICOM notes.dcm text file still reaches jpeg-seg.
    jpeg_dir = tmp_path / "jpeg_with_notes"
    jpeg_dir.mkdir()
    (jpeg_dir / "0001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (jpeg_dir / "notes.dcm").write_text("plain text, not DICOM")
    jpeg_res = medmlx.run(
        "jpeg-seg", image_path=str(jpeg_dir), output_dir=str(tmp_path / "jpeg_notes_out"),
    )
    assert jpeg_res.details == {"frame_count": 1}

    # 5. A mask that fails geometry is skipped with a note; the other mask's SEG is written.
    from medmlx import dicom_run

    good_ct = tmp_path / "good_ct.nii.gz"
    medmlx.convert_dicom(dicom_dir, good_ct)
    ref = cast(nib.Nifti1Image, nib.load(good_ct))
    assert ref.affine is not None
    tx_dir = tmp_path / "tx_out"
    tx_dir.mkdir()
    mask_ok = tx_dir / "mask_a.nii.gz"
    mask_bad = tx_dir / "mask_b.nii.gz"
    data = np.zeros((10, 8, 4), dtype=np.uint8)
    data[1:3, 1:3, 0:2] = 1
    nib.save(nib.Nifti1Image(data, ref.affine), mask_ok)
    shifted = ref.affine.copy()
    shifted[0, 3] += 50.0
    nib.save(nib.Nifti1Image(data, shifted), mask_bad)

    def _two_masks(image_path: str) -> dict[str, object]:
        del image_path
        return {
            "outputs": {"first": mask_ok.as_posix(), "second": mask_bad.as_posix()},
            "artifacts": {
                "first": {
                    "kind": "label_map",
                    "coordinate_space": "image_physical",
                    "labels": [{"value": 1, "name": "liver"}],
                    "grid_of": "image_path",
                },
                "second": {
                    "kind": "label_map",
                    "coordinate_space": "image_physical",
                    "labels": [{"value": 1, "name": "spleen"}],
                    "grid_of": "image_path",
                },
            },
        }

    two = dicom_run.run_with_dicom(
        _two_masks, {"image_path": str(dicom_dir)}, model_id="dicom-seg",
    )
    assert isinstance(two, dict)
    two_details = cast(dict[str, JsonValue], two["details"])
    assert "origin does not align" in str(two_details["dicom_seg_skipped"])
    assert (tx_dir / "first_seg.dcm").exists()
    assert not (tx_dir / "second_seg.dcm").exists()

    # 6. A 2D NIfTI mask from a DICOM run completes with a note instead of a SEG.
    mask_2d = tx_dir / "slice_2d.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((10, 8), dtype=np.uint8), np.eye(4)), mask_2d)

    def _mask_2d_runner(image_path: str) -> dict[str, object]:
        del image_path
        return {
            "outputs": {"mask": mask_2d.as_posix()},
            "artifacts": {
                "mask": {
                    "kind": "label_map",
                    "coordinate_space": "image_voxel",
                    "labels": [{"value": 1, "name": "liver"}],
                    "grid_of": "image_path",
                },
            },
        }

    res_2d = cast(
        dict[str, object],
        dicom_run.run_with_dicom(
            _mask_2d_runner, {"image_path": str(dicom_dir)}, model_id="dicom-seg",
        ),
    )
    assert "dicom_seg" not in cast(dict[str, str], res_2d["outputs"])
    assert not (tx_dir / "seg.dcm").exists()
    assert cast(dict[str, object], res_2d["details"])["dicom_seg_skipped"] == (
        "mask is a 2D NIfTI; DICOM SEG export needs a 3D mask"
    )

    # 7. Cohort checkpoint resume rejects a changed series_uid.
    mixed_dir = tmp_path / "ckpt_mixed"
    study_m, uid_m1, _, _ = _write_ct_series(mixed_dir, prefix="m1")
    _, uid_m2, _, _ = _write_ct_series(mixed_dir, study_uid=study_m, prefix="m2")
    ckpt_dir = tmp_path / "ckpt_uid_change"
    case_1: list[dict[str, JsonValue]] = [{
        "case_id": "c1",
        "image_path": str(mixed_dir),
        "series_uid": uid_m1,
        "output_dir": str(tmp_path / "ckpt_o1"),
    }]
    with medmlx.start_cohort("dicom-seg", cases=case_1, checkpoint_dir=ckpt_dir) as c_run:
        assert c_run.wait().cases[0].ok
    case_2: list[dict[str, JsonValue]] = [{**case_1[0], "series_uid": uid_m2}]
    with (
        pytest.raises(medmlx.ModelRunError, match="checkpoint mismatch"),
        medmlx.start_cohort(
            "dicom-seg", cases=case_2, checkpoint_dir=ckpt_dir, resume=True,
        ) as c_resumed,
    ):
        c_resumed.wait()
    assert uid_a != uid_v

    # 8. Label maps without grid_of: a mask reoriented to RAS on the source grid is exported;
    # a cropped sub-region is skipped with the export's geometry error.
    canonical_mask = tx_dir / "canonical_mask.nii.gz"
    nib.save(nib.as_closest_canonical(nib.Nifti1Image(data, ref.affine)), canonical_mask)
    cropped_csf = tx_dir / "cropped_csf.nii.gz"
    cropped_affine = ref.affine.copy()
    cropped_affine[:3, 3] += 2.0
    nib.save(
        nib.Nifti1Image(np.ones((6, 5, 3), dtype=np.uint8), cropped_affine),
        cropped_csf,
    )

    def _cropped_region_runner(image_path: str, overwrite: bool = False) -> dict[str, object]:
        del image_path, overwrite
        return {
            "outputs": {
                "mask": canonical_mask.as_posix(),
                "region_csf": cropped_csf.as_posix(),
            },
            "artifacts": {
                "mask": {
                    "kind": "label_map",
                    "coordinate_space": "image_physical",
                    "labels": [{"value": 1, "name": "liver"}],
                },
                "region_csf": {
                    "kind": "label_map",
                    "coordinate_space": "image_physical",
                    "labels": [{"value": 1, "name": "csf"}],
                },
            },
        }

    res_offgrid = cast(
        dict[str, object],
        dicom_run.run_with_dicom(
            _cropped_region_runner,
            {"image_path": str(dicom_dir), "overwrite": True},
            model_id="dicom-seg",
        ),
    )
    offgrid_outputs = cast(dict[str, str], res_offgrid["outputs"])
    offgrid_details = cast(dict[str, object], res_offgrid["details"])
    assert "dicom_seg" in offgrid_outputs
    assert "region_csf_dicom_seg" not in offgrid_outputs
    assert not (tx_dir / "region_csf_seg.dcm").exists()
    assert "does not match source DICOM grid" in str(offgrid_details["dicom_seg_skipped"])



def test_dicom_automatic_modes_and_prompts_reach_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import dicom_run, inputs, registry

    ct = tmp_path / "series"
    _write_ct_series(ct, hu_value=120)
    modes = [
        {"images": {"image_path": {"modality": kind}}, "arguments": {"modality": mode}}
        for kind, mode in [("CT", "CT_BODY"), ("MRI", "MRI_BODY"), ("MRI", "MRI_BRAIN")]
    ]
    flags = [
        {"images": {"image_path": {"modality": kind}}, "arguments": {"ct": kind == "CT"}}
        for kind in ("CT", "MRI")
    ]

    def lookup(model_id: str) -> registry.ModelSpec:
        return registry.ModelSpec(
            id=model_id, label="test", task="segmentation", run="test:run", readiness=None,
            summary=None, package=None, version=None, entry_point="test",
            input_requirements=json.dumps(modes if model_id == "automatic" else flags),
        )

    monkeypatch.setattr(registry, "get_model", lookup)

    def run(**options: JsonValue) -> object:
        return options.get("modality", options.get("ct"))

    args: dict[str, JsonValue] = {"image_path": str(ct)}
    assert dicom_run.run_with_dicom(run, args, model_id="automatic") == "CT_BODY"
    assert dicom_run.run_with_dicom(run, args, model_id="brain") is True
    # Preloading the point decoder does not make an unprompted scan interactive.
    assert dicom_run.run_with_dicom(
        run, args, model_id="automatic", preparation={"interactive": True},
    ) == "CT_BODY"
    prepared: dict[str, JsonValue] = {
        "model_id": "automatic", "preparation_arguments": {"interactive": True},
    }
    nested = dicom_run.run_with_dicom(dict, args, model_id="measure", preparation=prepared)
    assert isinstance(nested, dict) and nested["model_arguments"] == {"modality": "CT_BODY"}
    prompted: dict[str, JsonValue] = {"points": [[3, 2, 1]], "interactive": True}
    nested = dicom_run.run_with_dicom(
        dict, {**args, "model_arguments": prompted}, model_id="measure", preparation=prepared,
    )
    assert isinstance(nested, dict) and nested["model_arguments"] == prompted
    prompts: list[dict[str, JsonValue]] = [{"classes": "liver"}, {"points": [[3, 2, 1]]}]
    for prompt in prompts:
        assert dicom_run.run_with_dicom(
            run, {**args, **prompt}, model_id="automatic",
        ) is None
    with pytest.raises(ValueError, match="conflict"):
        dicom_run.run_with_dicom(run, {**args, "modality": "MRI_BODY"}, model_id="automatic")
    with pytest.raises(ValueError, match="explicit modality"):
        inputs.dicom_mode(json.loads(json.dumps(modes)), "MR", {})
    assert inputs.dicom_mode(json.loads(json.dumps(modes)), "MR", {"modality": "MRI_BRAIN"}) == {
        "modality": "MRI_BRAIN",
    }


def test_quantitative_channels_are_bound_before_conversion(
    dicom_model_site: Path, tmp_path: Path,
) -> None:
    """Do not rematch user slots or infer PET units from a file name or description."""
    from unittest.mock import patch

    from medmlx import api, dicom_run, outputs
    from tests.dicom import write_series

    with (dicom_model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
DICOM_MULTI["input_requirements"] = [{"images": {
    "image_paths.ct": {"modality": "CT", "units": "HU"},
    "image_paths.pet": {"modality": "PET", "units": "SUV", "tracer": "FDG"},
}, "same_grid": True}]
""")

    def pet(
        number: int, units: str = "GML", tracer: str = "FDG", *, study: int = 1, **tags: object,
    ) -> Path:
        agent = Dataset()
        agent.Radiopharmaceutical = tracer
        folder = tmp_path / str(number)
        value = 1144 if units == "BQML" else 3
        write_series(
            folder, number, "PT", "FDG PET SUV", study=study, Units=units, **tags,
            RadiopharmaceuticalInformationSequence=[agent], PixelSpacing=[1, 1],
            PixelData=np.full((2, 2), value, dtype="<u2").tobytes(),
        )
        return folder

    ct, second, copy = tmp_path / "ct", tmp_path / "second", tmp_path / "copy"
    for folder, number in ((ct, 1), (second, 2), (copy, 1)):
        write_series(
            folder, number, "CT", "CT", PixelSpacing=[1, 1],
            PixelData=np.full((2, 2), 120, dtype="<u2").tobytes(),
        )
    valid = pet(3)
    registered = tmp_path / "registered"
    write_series(
        registered, 10, "CT", "CT", FrameOfReferenceUID="1.2.77", PatientID="synthetic-a",
        PixelSpacing=[1, 1], PixelData=np.full((2, 2), 120, dtype="<u2").tobytes(),
    )
    registered_pet = pet(11, study=2, FrameOfReferenceUID="1.2.77", PatientID="synthetic-a")
    other = pet(12, FrameOfReferenceUID="1.2.77", PatientID="synthetic-b")
    mixed = pet(13, PatientID="synthetic-a")
    mixed_slice = mixed / "13-1.dcm"
    changed = dcmread(mixed_slice)
    changed.PatientID = "synthetic-b"
    changed.save_as(mixed_slice)
    missing_frame = pet(14, study=2)
    conflict = pet(4)
    slice_path = conflict / "4-1.dcm"
    header = dcmread(slice_path)
    header.Units = "BQML"
    header.save_as(slice_path)
    out = tmp_path / "result"

    def run(*, image_paths: dict[str, str], output_dir: str) -> dict[str, float]:
        return {
            key: float(cast(nib.Nifti1Image, nib.load(path)).get_fdata().mean())
            for key, path in image_paths.items()
        }

    def case(a: Path, b: Path) -> dict[str, JsonValue]:
        return {"image_paths": {"ct": str(a), "pet": str(b)}, "output_dir": str(out)}

    truncated = tmp_path / "pet.nii.gz"
    truncated.write_bytes(b"\x1f\x8b\x08")
    for a, b, reason in (
        (ct, truncated, "Cannot verify grid for pet"),
        (ct, second, "pet requires modality PET (found CT)"),
        (ct, ct, "ct and pet require distinct DICOM series"),
        (ct, copy, "ct and pet require distinct DICOM series"),
        (valid, ct, "ct requires modality CT (found PET)"),
        (ct, pet(5, "BQML"), "pet requires units SUV (found BQML)"),
        (ct, pet(6, "CNTS"), "pet requires units SUV (found CNTS)"),
        (ct, pet(7, ""), "pet requires units SUV (unconfirmed)"),
        (ct, pet(8, tracer="PSMA"), "pet requires tracer FDG"),
        (ct, pet(9, tracer=""), "PET tracer unconfirmed"),
        (ct, conflict, "Acquisition metadata differs across instances"),
        (ct, missing_frame, "Different DICOM studies require a shared FrameOfReferenceUID"),
        (registered, missing_frame, "Different DICOM studies require a shared FrameOfReferenceUID"),
        (ct, registered_pet, "Different DICOM studies require a shared FrameOfReferenceUID"),
        (registered, other, "Conflicting DICOM PatientID"),
        (ct, mixed, "Conflicting DICOM PatientID"),
    ):
        args = case(a, b)
        with patch.object(outputs, "convert_dicom", side_effect=AssertionError("converted")):
            check = api.check_run_arguments("dicom-multi", args)
            assert check["run_ready"] is False and reason in (check["reason"] or "")
            with pytest.raises(ValueError) as exc:
                dicom_run.run_with_dicom(run, args, model_id="dicom-multi")
            assert reason in str(exc.value)
            with pytest.raises(ValueError) as nested:
                dicom_run.run_with_dicom(
                    run, args, model_id="measure", preparation={"model_id": "dicom-multi"},
                )
            assert str(nested.value) == str(exc.value)
            assert "synthetic-" not in str(exc.value) + json.dumps(check)
    assert not out.exists()
    for paths in (
        {"ct": str(ct), "pet": str(valid)}, {"pet": str(valid), "ct": str(ct)},
        {"pet": str(registered_pet), "ct": str(registered)},
    ):
        result = dicom_run.run_with_dicom(
            run, {"image_paths": {**paths}, "output_dir": str(out)}, model_id="dicom-multi",
        )
        assert result == {"ct": 120.0, "pet": 3.0}


def test_incomplete_pet_provider_never_recommends_or_runs_unverified_dicom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx_core.declarations import InputOption

    from medmlx import dicom_run, inputs, registry
    from tests.dicom import write_series

    options: list[InputOption] = [{"images": {
        "image_paths.ct": {"modality": "CT", "units": "HU"},
        "image_paths.pet": {"modality": "PET"},
    }, "same_grid": True}]
    spec = registry.ModelSpec(
        id="nnunet-autopet2023", label="AutoPET II", task="segmentation", run="test:run",
        package="nnunet-mlx", version="0.12.0", summary=None, readiness=None,
        entry_point="test", input_requirements=json.dumps(options),
    )
    def lookup(model_id: str) -> registry.ModelSpec:
        assert model_id == spec.id
        return spec

    monkeypatch.setattr(registry, "get_model", lookup)
    write_series(tmp_path, 1, "CT", "CT", PixelSpacing=[1, 1])
    write_series(tmp_path, 2, "PT", "PET", Units="BQML", PixelSpacing=[1, 1])
    rows = medmlx.list_dicom_series(tmp_path)
    _, plans = inputs.dicom_matches(options, inputs.studies(rows), model_id=spec.id)
    assert plans[0]["input_arguments"] is None
    assert any("Upgrade nnunet-mlx" in issue for issue in plans[0]["review"])
    with pytest.raises(ValueError, match="Upgrade nnunet-mlx"):
        dicom_run.run_with_dicom(
            dict, {"image_paths": {"ct": str(tmp_path), "pet": str(tmp_path)}},
            model_id=spec.id, series_uid={"ct": "1.2.1.1", "image_paths.pet": "1.2.1.2"},
        )
    paths: dict[str, JsonValue] = {"image_paths": {"ct": "ct.nii", "pet": "suv.nii"}}
    assert dicom_run.run_with_dicom(dict, paths, model_id=spec.id) == paths
