"""Discover nested studies and turn only complete, unambiguous scans into runner inputs."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
from mcp import Client
from pydicom.filereader import dcmread

import medmlx
from medmlx import cli
from medmlx.payloads import CohortPlan
from medmlx.server import build_server
from tests.conftest import tool_json
from tests.dicom import write_series as _series


@pytest.fixture
def scans(tmp_path: Path, model_site: Path) -> Path:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
def pair(*, image_paths, output_dir):
    return {"images": len(image_paths)}

class Paired:
    pair = staticmethod(pair)
    def close(self): pass

def single(*, image_path, output_dir):
    return {"input": image_path}

THRESHOLD.update(task="workflow", run="fakemlx:pair", cohort="fakemlx:Paired",
    input_requirements=[{"images": {
        "image_paths.t1": {"modality": "MRI", "sequence": "t1"},
        "image_paths.t2": {"modality": "MRI", "sequence": "t2"},
    }, "same_grid": True}])
SLEEPER.update(run="fakemlx:single", input_requirements=[{"images": {
    "image_path": {"modality": "CT", "phase": "arterial"},
}}])
""")
    folder = tmp_path / "studies"
    folder.mkdir()
    return folder


def _pair(folder: Path, study: int, *, missing: bool = False) -> None:
    _series(folder / f"a{study}", 1, "MR", "T1", study=study, PixelSpacing=[1, 2])
    if not missing:
        _series(folder / f"b{study}", 2, "MR", "T2", study=study, PixelSpacing=[1, 2])


def test_study_selection_and_batch(scans: Path, tmp_path: Path) -> None:
    for index in range(1, 5):
        _pair(scans, index, missing=index == 2)
    _series(scans / "b3", 3, "MR", "T2", study=3, PixelSpacing=[1, 2])
    for file in (scans / "b4").glob("*.dcm"):
        image = dcmread(file)
        image.ImagePositionPatient[0] = 3
        image.save_as(file)

    plan = medmlx.discover_cohort("threshold", scans)
    assert plan["counts"] == {"ready": 1, "missing": 1, "review": 2}
    ready, missing, ambiguous, shifted = plan["studies"]
    assert ready["candidates"] == {"image_paths.t1": ["1.2.1.1"], "image_paths.t2": ["1.2.1.2"]}
    assert missing["missing"] == [{"image_paths.t2": {"modality": "MRI", "sequence": "t2"}}]
    assert ambiguous["candidates"]["image_paths.t2"] == ["1.2.3.2", "1.2.3.3"]
    assert "origins differ by 3 mm" in shifted["reasons"][0]
    assert not plan["cases"] and not list(tmp_path.rglob("*.nii.gz"))

    prepared = medmlx.prepare_cohort("threshold", "studies", "prepared", root=tmp_path)
    assert prepared["counts"] == {"prepared": 1, "missing": 1, "review": 2}
    manifest = tmp_path / "prepared" / "cases.json"
    assert prepared["manifest_path"] == str(manifest)
    assert len(list(manifest.parent.rglob("*.nii.gz"))) == 2
    cases = cli.read_cases(manifest)
    assert cases == prepared["cases"]
    assert cases[0]["case_id"] == ready["case_id"]
    result = medmlx.start_cohort("threshold", preparation={}, cases=cases).wait(timeout=10)
    assert isinstance(result.result, dict) and result.result["succeeded"] == 1
    with pytest.raises(FileExistsError):
        medmlx.prepare_cohort("threshold", scans, manifest.parent)


def test_individual_run_cli_and_mcp(
    scans: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _series(scans / "one", 1, "CT", "Arterial", PixelSpacing=[1, 1])
    assert cli.main(["discover-cohort", "sleeper", str(scans)]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["execution"] == "run_model" and found["counts"] == {"ready": 1}
    assert cli.main(["prepare-cohort", "sleeper", str(scans), str(tmp_path / "out")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["cases"] == json.loads((tmp_path / "out" / "runs.json").read_text())

    async def check_server() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            args = {"model_id": "sleeper", "directory": "studies"}
            report = await client.call_tool("discover_cohort", args)
            assert tool_json(report, CohortPlan) == found
            refused = await client.call_tool("discover_cohort", {**args, "directory": ".."})
            assert refused.is_error and "path_outside_root" in str(refused.content)
            denied = await client.call_tool("prepare_cohort", {**args, "output_dir": "../escape"})
            assert denied.is_error and "path_outside_root" in str(denied.content)
            written = await client.call_tool("prepare_cohort", {**args, "output_dir": "converted"})
            assert not written.is_error, written.content
            output = tmp_path / "converted"
            case = output / "case-000001"
            assert (case / "image-1.nii.gz").is_file()
            assert json.loads((output / "runs.json").read_text()) == [{
                "model_id": "sleeper",
                "arguments": {
                    "image_path": str(case / "image-1.nii.gz"), "output_dir": str(case / "results"),
                },
            }]
            repeated = await client.call_tool("prepare_cohort", {**args, "output_dir": "converted"})
            assert repeated.is_error and (case / "image-1.nii.gz").is_file()
            (scans / "link").symlink_to(output, target_is_directory=True)
            linked = await client.call_tool("discover_cohort", args)
            assert linked.is_error and "symlinks" in str(linked.content)

    anyio.run(check_server)


def test_check_run_finds_shifted_nifti(scans: Path) -> None:
    import nibabel as nib
    import numpy as np

    paths = {"t1": str(scans / "one.nii.gz"), "t2": str(scans / "two.nii.gz")}
    data = np.zeros((3, 4, 5), np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), paths["t1"])
    shifted = np.eye(4)
    shifted[1, 3] = 3
    nib.save(nib.Nifti1Image(data, shifted), paths["t2"])
    check = medmlx.check_run("threshold", image_paths={**paths}, output_dir="result")
    assert check["arguments_valid"] and check["run_ready"] is False
    assert "origins differ by 3 mm" in (check["reason"] or "")


def test_incomplete_or_conflicting_headers(scans: Path, tmp_path: Path) -> None:
    _series(scans / "one", 1, "CT", "Arterial")
    _series(scans / "two", 1, "CT", "Arterial Venous", study=2, PixelSpacing=[1, 1])
    for name in ("original", "copy"):
        _series(scans / name, 1, "CT", "Arterial", study=3, PixelSpacing=[1, 1])
    output = tmp_path / "prepared"
    plan = medmlx.prepare_cohort("sleeper", scans, output)
    assert plan["counts"] == {"review": 3}
    assert not output.exists() and plan["manifest_path"] is None
    incomplete, ambiguous, duplicate = plan["studies"]
    assert "PixelSpacing" in incomplete["reasons"][0]
    assert "Multiple contrast phases" in ambiguous["reasons"]
    assert "Repeated series UID" in duplicate["reasons"][0]


def test_different_frames_and_inconsistent_slices(scans: Path) -> None:
    for index, name in enumerate(("T1", "T2"), 1):
        _series(scans / "frames", index, "MR", name, FrameOfReferenceUID=f"1.2.{index}",
                PixelSpacing=[1, 1])
    _pair(scans, 2)
    file = scans / "a2" / "1-1.dcm"
    image = dcmread(file)
    image.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
    image.save_as(file)
    plan = medmlx.discover_cohort("threshold", scans)
    assert plan["counts"] == {"review": 2}
    frames, slices = plan["studies"]
    assert "frames of reference" in frames["reasons"][0]
    assert "orientation" in slices["reasons"][0]


def test_conversion_rechecks_acquisition_and_isolates_failure(
    scans: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import outputs
    from medmlx.payloads import DicomSeries

    _pair(scans, 1)
    _pair(scans, 2)
    listing = outputs.list_dicom_series

    def changed(folder: Path) -> list[DicomSeries]:
        rows = listing(folder)
        if folder.name == "b1":
            _series(folder, 2, "MR", "FLAIR", PixelSpacing=[1, 2])
        return rows

    monkeypatch.setattr(outputs, "list_dicom_series", changed)
    output = tmp_path / "prepared"
    report = medmlx.prepare_cohort("threshold", scans, output)
    assert report["counts"] == {"prepared": 1, "failed": 1}
    assert "changed after discovery" in report["studies"][0]["reasons"][0]
    assert sorted(p.name for p in output.iterdir()) == ["case-000002", "cases.json"]
    case, = cli.read_cases(output / "cases.json")
    assert case["case_id"] == "case-000002"


def test_physical_grid_with_qform_and_units(tmp_path: Path) -> None:
    import nibabel as nib
    import numpy as np

    from medmlx.grids import check_paths

    data = np.zeros((2, 3, 4), np.float32)
    first = nib.Nifti1Image(data, np.eye(4))
    first.header.set_xyzt_units("mm")
    second = nib.Nifti1Image(data, np.diag([0.001, 0.001, 0.001, 1.0]))
    second.header.set_xyzt_units("meter")
    second.set_qform(second.affine, code=1)
    second.set_sform(None, code=0)
    paths = {"first": tmp_path / "a.nii", "second": tmp_path / "b.nii.gz"}
    nib.save(first, paths["first"])
    nib.save(second, paths["second"])
    check_paths(paths)
    second.set_qform(None, code=0)
    nib.save(second, paths["second"])
    with pytest.raises(ValueError, match="No coded"):
        check_paths(paths)


def test_nifti2_shape_spacing_and_sform_priority(tmp_path: Path) -> None:
    import nibabel as nib
    import numpy as np

    from medmlx.grids import check_paths

    paths = {"first": tmp_path / "a.nii", "second": tmp_path / "b.nii.gz"}
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4), np.float32), np.eye(4)), paths["first"])
    second = nib.Nifti2Image(np.zeros((2, 3, 5), np.float32), np.diag([1.0, 1.0, 2.0, 1.0]))
    second.set_qform(np.eye(4), code=1)
    nib.save(second, paths["second"])
    with pytest.raises(ValueError, match=r"dimensions .*spacing"):
        check_paths(paths)
