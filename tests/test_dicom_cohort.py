"""Discover nested studies and turn only complete, unambiguous scans into runner inputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypedDict

import anyio
import pytest
from mcp import Client
from pydicom.filereader import dcmread

import medmlx
from medmlx import cli
from medmlx.payloads import CohortPlan, DicomSeries, ModelListPayload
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


def test_listing_follows_links_once(scans: Path, tmp_path: Path) -> None:
    """Exports assembled from linked files or folders list like ordinary ones."""
    source = tmp_path / "archive"
    source.mkdir()
    _series(source / "one", 1, "CT", "Arterial", PixelSpacing=[1, 1])
    _series(source / "two", 2, "CT", "Venous", PixelSpacing=[1, 1])
    (scans / "files").mkdir()
    for file in (source / "one").iterdir():
        (scans / "files" / file.name).symlink_to(file)
    (scans / "folder").symlink_to(source / "two", target_is_directory=True)
    (scans / "again").symlink_to(scans, target_is_directory=True)
    rows = medmlx.list_dicom_series(scans, recursive=True)
    assert sorted(Path(row.get("folder", "")).name for row in rows) == ["files", "folder"]


def test_restricted_plan_reports_an_unreadable_folder(scans: Path, tmp_path: Path) -> None:
    """An MCP plan names a folder it cannot stage and still plans the study."""
    _series(scans / "one", 1, "CT", "Arterial", PixelSpacing=[1, 1])
    notes = scans / "notes"
    notes.mkdir()
    os.mkfifo(notes / "pipe")

    async def check_server() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            report = await client.call_tool(
                "discover_cohort", {"model_id": "sleeper", "directory": "studies"},
            )
            plan = tool_json(report, CohortPlan)
            assert plan["counts"] == {"ready": 1}
            issue, = plan["issues"]
            assert issue.startswith("notes: ")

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


class _SeriesPayload(TypedDict):
    series: list[DicomSeries]


@pytest.mark.parametrize("restrict_paths", [False, True])
def test_recursive_dicom_listing_and_model_matching(
    scans: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], restrict_paths: bool,
) -> None:
    first = scans / "p1" / "st1" / "a"
    second = scans / "p1" / "st1" / "b"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (scans / "p1" / "empty").mkdir()
    _series(first, 1, "MR", "T1", study=1, PixelSpacing=[1, 2])
    _series(second, 2, "MR", "T2", study=1, PixelSpacing=[1, 2])

    assert medmlx.list_dicom_series(scans) == []
    rows = medmlx.list_dicom_series(scans, recursive=True)
    assert [row.get("folder") for row in rows] == [first.as_posix(), second.as_posix()]
    assert [row["suggested_path"] for row in rows] == ["series-001.nii.gz", "series-002.nii.gz"]
    # A recursive row still rechecks the acquisition before conversion.
    medmlx.convert_dicom(second, tmp_path / "t2.nii.gz", expected_series=rows[1])

    assert cli.main(["dicom-series", "studies", "--recursive", "--root", str(tmp_path)]) == 0
    cli_payload: _SeriesPayload = json.loads(capsys.readouterr().out)
    expected_folders = ["studies/p1/st1/a", "studies/p1/st1/b"]
    assert [row.get("folder") for row in cli_payload["series"]] == expected_folders
    assert [row["suggested_path"] for row in cli_payload["series"]] == [
        "series-001.nii.gz", "series-002.nii.gz",
    ]

    async def check_server() -> None:
        async with Client(build_server(tmp_path, restrict_paths=restrict_paths)) as client:
            listed = await client.call_tool(
                "list_dicom_series", {"directory": "studies", "recursive": True},
            )
            mcp_series = tool_json(listed, _SeriesPayload)["series"]
            assert [row.get("folder") for row in mcp_series] == expected_folders
            assert [row["suggested_path"] for row in mcp_series] == [
                "series-001.nii.gz", "series-002.nii.gz",
            ]

    anyio.run(check_server)

    code = cli.main(["models", "--dicom-dir", str(scans), "--format", "json"])
    matched: ModelListPayload = json.loads(capsys.readouterr().out)
    assert code == int(bool(matched["discovery_errors"]))
    threshold = next(model for model in matched["models"] if model["id"] == "threshold")
    dicom_matches = threshold.get("dicom_matches") or []
    assert len(dicom_matches) == 1
    assert dicom_matches[0]["candidates"] == {
        "image_paths.t1": ["1.2.1.1"], "image_paths.t2": ["1.2.1.2"],
    }


def test_bad_acquisition_fails_only_its_case(scans: Path, tmp_path: Path) -> None:
    from medmlx.payloads import JsonValue

    _pair(scans, 1)
    valid: dict[str, JsonValue] = {"t1": str(scans / "a1"), "t2": str(scans / "b1")}
    swapped: dict[str, JsonValue] = {"t1": valid["t2"], "t2": valid["t1"]}
    assert medmlx.discover_cohort("threshold", scans)["counts"] == {"ready": 1}
    output = tmp_path / "output"
    cases: list[dict[str, JsonValue]] = [
        {"case_id": name, "image_paths": files, "output_dir": str(output / name)}
        for name, files in (("swapped", swapped), ("valid", valid))
    ]
    with medmlx.start_cohort("threshold", cases=cases, batch_size=1) as job:
        bad, good = job.wait().cases
    assert bad.case_id == "swapped" and not bad.ok and bad.error is not None
    assert "t1 requires sequence t1" in bad.error["message"]
    assert good.ok and good.case_id == "valid"


def test_single_series_requires_complete_acquisition_and_explicit_selection(
    scans: Path, tmp_path: Path,
) -> None:
    from medmlx.api import check_run_arguments
    from medmlx.dicom_run import run_with_dicom
    from medmlx.payloads import JsonValue

    folder = scans / "contrast"
    for index, phase in enumerate(("Arterial", "Excretory", "Unknown"), 1):
        _series(folder, index, "CT", phase, PixelSpacing=[1, 1])
    args: dict[str, JsonValue] = {"image_path": str(folder), "output_dir": str(tmp_path / "out")}

    def predict(**kwargs: JsonValue) -> bool:
        return True

    with pytest.raises(ValueError, match="series_uid"):
        run_with_dicom(predict, args, model_id="sleeper")
    for i, expected in ((2, "found EXCRETORY"), (3, "CT phase unspecified")):
        uid = f"1.2.1.{i}"
        with pytest.raises(ValueError, match=expected):
            run_with_dicom(predict, args, model_id="sleeper", series_uid=uid)
        check = check_run_arguments("sleeper", args, series_uid=uid)
        assert check["run_ready"] is False and expected in (check["reason"] or "")
    assert run_with_dicom(predict, args, model_id="sleeper", series_uid="1.2.1.1")


def test_selected_series_requires_only_declared_facts(
    scans: Path, tmp_path: Path, model_site: Path,
) -> None:
    from medmlx.dicom_run import run_with_dicom
    from medmlx.payloads import JsonValue

    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD.update(run="fakemlx:single", input_requirements=[{"images": {
    "image_path": {"modality": "CT", "units": "HU"},
}}])
""")
    folder = scans / "mixed"
    _series(folder, 1, "CT", "Abdomen W/WO contrast", PixelSpacing=[1, 1])
    args: dict[str, JsonValue] = {"image_path": str(folder), "output_dir": str(tmp_path / "out")}

    def predict(**kwargs: JsonValue) -> bool:
        return Path(str(kwargs["image_path"])).is_file()

    row, = medmlx.list_dicom_series(folder)
    assert row["image_input"] is None and "Mixed contrast description" in row["review"]
    with pytest.raises(ValueError, match="requires phase arterial"):
        run_with_dicom(predict, args, model_id="sleeper")
    assert run_with_dicom(predict, args, model_id="threshold")


@pytest.mark.parametrize("supervised", [False, True])
def test_same_study_cannot_join_conflicting_patients(
    scans: Path, tmp_path: Path, supervised: bool,
) -> None:
    from contextlib import closing, nullcontext

    from medmlx import dicom_cohort
    from medmlx.restricted import RestrictedRoot

    _series(scans / "first", 1, "MR", "T1", PixelSpacing=[1, 1], PatientID="synthetic-a")
    _series(scans / "second", 2, "MR", "T2", PixelSpacing=[1, 1], PatientID="synthetic-b")
    output = tmp_path / "out"
    with closing(RestrictedRoot(tmp_path)) if supervised else nullcontext() as restricted:
        for destination in (None, output):
            plan = dicom_cohort.plan(
                "threshold", scans, destination, supervised=supervised, restricted=restricted,
            )
            assert plan["counts"] == {"review": 1}
            reasons = plan["studies"][0]["reasons"]
            assert reasons == ["Conflicting DICOM PatientID across channels"]
            assert "synthetic-" not in json.dumps(plan)
            assert not output.exists()


def test_pairing_rechecked_before_the_first_conversion(
    scans: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import outputs

    _series(scans / "first", 1, "MR", "T1", PixelSpacing=[1, 1], PatientID="synthetic-a")
    _series(scans / "second", 2, "MR", "T2", PixelSpacing=[1, 1], PatientID="synthetic-a")
    verify = outputs.check_dicom_pairing

    def change_after_selection(sources: list[tuple[str, str]]) -> None:
        verify(sources)
        _series(scans / "second", 2, "MR", "T2", PixelSpacing=[1, 1], PatientID="synthetic-b")

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("unverified inputs reached conversion")

    monkeypatch.setattr(outputs, "check_dicom_pairing", change_after_selection)
    monkeypatch.setattr(outputs, "convert_dicom", unexpected)
    plan = medmlx.prepare_cohort("threshold", scans, tmp_path / "prepared")
    assert plan["counts"] == {"failed": 1} and not plan["cases"]
    assert plan["studies"][0]["reasons"] == ["Conflicting DICOM PatientID across channels"]
