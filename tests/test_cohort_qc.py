"""End-to-end contracts for segmentation review queues, geometry and exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

import anyio
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from numpy.typing import NDArray
from PIL import Image

import medmlx
from medmlx import cli
from medmlx.payloads import JobPayload, QCReport
from medmlx.server import build_server


def _pair(
    folder: Path, name: str, mask: NDArray[np.generic], *, shift: float = 0,
) -> dict[str, str]:
    image_path = folder / "scan.nii.gz"
    mask_path = folder / f"{name}.nii.gz"
    affine = np.diag([2.0, 2.0, 5.0, 1.0])
    if not image_path.exists():
        image = np.zeros(mask.shape, dtype=np.int16)
        image[2:4, 2:4, 3] = 100
        nib.save(nib.Nifti1Image(image, affine), image_path)
    affine[0, 3] = shift
    nib.save(nib.Nifti1Image(mask, affine), mask_path)
    return {"case_id": name, "mask_path": mask_path.name, "image_path": image_path.name}


def _read(queue: QCReport) -> list[dict[str, str]]:
    with Path(queue["csv_path"]).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_fragmentation_boundary_volume_and_display(tmp_path: Path) -> None:
    data = np.zeros((16, 16, 8), np.uint8)
    data[2:4, 2:4, 3] = 1
    data[4, 4, 4] = 1  # Corner connectivity belongs to the first component.
    data[0, 9, 3] = 1
    data[8:11, 8, 2] = 2
    case = _pair(tmp_path, "one", data)
    case["case_id"] = "=untrusted"
    queue = medmlx.qc_cohort(
        [case], "review", root=tmp_path,
        rules=[{"value": 1, "min_ml": 0.2}, {"value": 2, "max_ml": 0.05}],
    )
    assert queue["counts"] == {"review": 1}
    decision, = queue["flagged"]
    assert set(decision["flags"]) == {
        "1:boundary_contact", "1:fragmented", "1:below_min_ml", "2:above_max_ml",
    }
    first, second = _read(queue)
    assert first["case_id"] == "'=untrusted"
    assert first["components"] == "2" and first["largest_component_voxels"] == "5"
    assert json.loads(first["boundary_faces"]) == ["i-"]
    assert json.loads(first["bbox_ijk"]) == [[0, 5], [2, 10], [3, 5]]
    assert float(first["volume_ml"]) == pytest.approx(0.12)
    assert second["components"] == "1"
    assert decision["overlay_path"]
    assert decision["axial_index"] == 3 and decision["focus_label"] == 1
    with Image.open(decision["overlay_path"]) as preview:
        rgb = np.asarray(preview)
        # RAS [2:4, 2:4] appears at lower right in radiological display.
        source = rgb[-512:, :512]
        overlay = rgb[-512:, -512:]
        assert source[410, 410, 0] == source[410, 410, 2] > 0
        assert overlay[410, 410, 2] > overlay[410, 410, 0] > 0
        assert not overlay[100, 100].any()
    metrics = json.loads(Path(queue["report_path"]).read_text())["cases"][0]["metrics"]
    assert metrics["image_grid"]["orientation"] == "RAS"
    assert metrics["mask_grid"]["sform_code"] == 2
    assert metrics["mask_grid"]["spacing_mm"] == [2, 2, 5]
    with pytest.raises(FileExistsError):
        medmlx.qc_cohort([case], "review", root=tmp_path)


def test_invalid_cases_are_isolated_and_never_overlaid(tmp_path: Path) -> None:
    data = np.zeros((10, 10, 6), np.float32)
    data[2, 2, 2] = 1
    cases = [_pair(tmp_path, "good", data), _pair(tmp_path, "shifted", data, shift=1)]
    for index, value in enumerate((-1, 0.1, np.nan)):
        data[2, 2, 2] = value
        cases.append(_pair(tmp_path, f"invalid{index}", data))
    cases.append({**cases[0], "case_id": "unreadable", "mask_path": "missing.nii"})
    queue = medmlx.qc_cohort(cases, "qc", root=tmp_path)
    assert queue["counts"] == {"pass": 1, "failed": 5}
    assert "origins differ by 1 mm" in (queue["flagged"][0]["error"] or "")
    assert all(row["error"] and not row["overlay_path"] for row in queue["flagged"])
    assert len(_read(queue)) == 6
    assert not list((tmp_path / "qc").glob("*.png"))


def test_required_labels_and_negative_controls(tmp_path: Path) -> None:
    data = np.zeros((10, 10, 6), np.uint8)
    empty = _pair(tmp_path, "empty", data)
    data[2, 2, 2] = data[7, 7, 2] = 2
    islands = _pair(tmp_path, "islands", data)
    queue = medmlx.qc_cohort([empty, islands], "qc", root=tmp_path)
    assert queue["counts"] == {"failed": 1, "review": 1}
    assert queue["flagged"][0]["flags"] == ["empty_mask"]
    assert all(row["overlay_path"] for row in queue["flagged"])
    allowed = medmlx.qc_cohort([empty, islands], "controls", root=tmp_path,
                                allow_empty=True, rules=[{"value": 2, "min_largest_fraction": 0}])
    assert allowed["counts"] == {"pass": 2}
    required = medmlx.qc_cohort([empty], "required", root=tmp_path, allow_empty=True,
                                 rules=[{"value": 1, "required": True}])
    assert required["flagged"][0]["flags"] == ["1:missing_required"]


def test_sparse_labels_and_half_open_grid_bounds(tmp_path: Path) -> None:
    mask = np.zeros((16, 20, 7), np.uint32)
    mask[8:10, 3:5, -1] = 1_000_000_000
    case = _pair(tmp_path, "large", mask)
    result = medmlx.qc_cohort([case], "qc", root=tmp_path)
    row, = _read(result)
    assert row["value"] == "1000000000" and row["voxels"] == "4"
    assert json.loads(row["bbox_ijk"]) == [[8, 10], [3, 5], [6, 7]]
    assert json.loads(row["boundary_faces"]) == ["k+"]
    assert result["flagged"][0]["axial_index"] == 6
    assert result["flagged"][0]["overlay_path"]


def test_reject_invalid_rules_before_writing(tmp_path: Path) -> None:
    case = {"image_path": "scan.nii", "mask_path": "output.nii"}
    rules: list[dict[str, object]] = [
        {"value": 1, "min_largest_fraction": 1.1}, {"value": 1, "min_ml": float("nan")},
        {"value": 1, "required": "false"}, {"value": 1, "min_ml": 10, "max_ml": 1},
        {"value": 1, "min_mL": 8},
    ]
    for rule in rules:
        with pytest.raises(ValueError):
            medmlx.qc_cohort([case], tmp_path / "qc", rules=[rule])
    assert not (tmp_path / "qc").exists()


def test_outlier_reference_is_per_label_and_excludes_failed_cases(tmp_path: Path) -> None:
    cases: list[dict[str, str]] = []
    for index, length in enumerate((2, 2, 3, 3, 3, 3, 4, 15, 15)):
        data = np.zeros((20, 20, 8), np.uint8)
        data[2:2 + length, 4, 3] = 1
        if index < 8:
            data[3, 3, 2] = 2
        cases.append(_pair(tmp_path, f"row{index}", data))
    rules = [{"value": 2, "required": True}]
    queue = medmlx.qc_cohort(cases, "review", root=tmp_path, rules=rules)
    assert queue["counts"] == {"pass": 7, "review": 1, "failed": 1}
    assert queue["fences_ml"]["1"] == pytest.approx([0.04, 0.08])
    assert queue["flagged"][0]["flags"] == ["1:volume_outlier"]
    assert queue["flagged"][0]["case_id"] == "row7"
    small = medmlx.qc_cohort(cases[1:], "small", root=tmp_path, rules=rules)
    assert small["fences_ml"] == {}


def test_job_labels_channel_choice_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    data = np.zeros((12, 12, 7), np.uint8)
    data[1:4, 2:4, 2] = 1
    pair = _pair(tmp_path, "one", data)
    cases = [{"case_id": "a", "image_paths": {"ct": pair["image_path"]}},
             {"case_id": "b", "image_paths": {"ct": pair["image_path"]}}]
    result = {
        "outputs": {"seg": pair["mask_path"]},
        "artifacts": {"seg": {
            "kind": "label_map", "coordinate_space": "image_physical", "grid_of": "image_paths",
            "labels": [{"value": 1, "name": "liver"}],
        }},
    }
    job = {"state": "completed", "model_id": "example", "result": {"cases": [
        {"index": 0, "case_id": "a", "ok": True, "result": result},
        {"index": 1, "case_id": "b", "ok": False, "error": {"message": "bad scan"}},
    ]}}
    for name, contents in (("input", cases), ("job", job), ("rules", [{"value": 1, "min_ml": 1}])):
        (tmp_path / name).write_text(json.dumps(contents))
    assert cli.main([
        "qc-cohort", "--cases", str(tmp_path / "input"), "--output-dir", "qc",
        "--job", str(tmp_path / "job"), "--role", "seg", "--channel", "ct",
        "--root", str(tmp_path), "--rules", str(tmp_path / "rules"),
    ]) == 1
    queue = json.loads(capsys.readouterr().out)
    assert queue["counts"] == {"review": 1, "failed": 1}
    first, second = _read(queue)
    assert first["name"] == "liver" and "below_min_ml" in first["flags"]
    assert "bad scan" in second["error"] and not second["overlay_path"]
    with pytest.raises(ValueError, match="case_id"):
        medmlx.qc_cohort(cases[::-1], "other", job=job, root=tmp_path)
    data[2, 2, 2] = 9
    _pair(tmp_path, "one", data)
    changed = medmlx.qc_cohort(cases, "changed", job=job, channel="ct", role="seg", root=tmp_path)
    assert "Unexpected mask labels" in (changed["flagged"][0]["error"] or "")
    assert not changed["flagged"][0]["overlay_path"]


def test_mcp_restricted_review_and_real_cohort_job(tmp_path: Path, model_site: Path) -> None:
    data = np.zeros((12, 12, 7), np.uint8)
    data[2, 2, 2] = 1
    pair = _pair(tmp_path, "one", data)
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
def load_model(): return Loaded()
class Loaded:
    def run(self, *, image_path, output_path):
        import shutil
        shutil.copyfile(image_path, output_path)
        return {"outputs": {"mask": output_path}, "artifacts": {"mask": {
            "kind": "label_map", "coordinate_space": "image_physical",
            "labels": [{"value": 1, "name": "test label"}], "grid_of": "image_path",
        }}}
    def close(self): pass
""")

    async def check() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            cases = [{"case_id": "a", "image_path": pair["mask_path"], "output_path": "out.nii.gz"}]
            request = {"model_id": "threshold", "cases": cases}
            started = await client.call_tool("run_cohort", request)
            assert not started.is_error, started.content
            job_id = cast(JobPayload, started.structured_content)["job_id"]
            done = await client.call_tool("get_job", {"job_id": job_id, "wait_seconds": 10})
            assert cast(JobPayload, done.structured_content)["state"] == "completed", done.content
            args = {"job_id": job_id, "cases": cases, "output_dir": "quality",
                    "rules": [{"value": 1, "min_ml": 1}]}
            checked = await client.call_tool("qc_cohort", args)
            assert not checked.is_error, checked.content
            report = cast(QCReport, checked.structured_content)
            assert report["counts"] == {"review": 1}, report
            assert _read(report)[0]["name"] == "test label"
            assert Path(report["flagged"][0]["overlay_path"] or "").is_file()
            assert "medmlx-qc-" not in Path(report["report_path"]).read_text()
            for request in ({"cases": [pair], "output_dir": "../escape"},
                            {"cases": [{**pair, "mask_path": "../x.nii"}], "output_dir": "bad"}):
                denied = await client.call_tool("qc_cohort", request)
                assert denied.is_error and "path_outside_root" in str(denied.content)

    anyio.run(check)
