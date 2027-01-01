"""List cases from file patterns and score masks against references."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import cast

import anyio
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from nibabel.orientations import aff2axcodes
from numpy.typing import NDArray

import medmlx
from medmlx import cli, outputs
from medmlx.cohort_qc import job_entries
from medmlx.mask_agreement import score_masks
from medmlx.payloads import EvaluationReport, JsonValue
from medmlx.server import build_server
from tests.conftest import tool_json


def _mask(path: Path, *boxes: tuple[int, slice, slice, slice],
          shape: tuple[int, int, int] = (20, 20, 20),
          spacing: tuple[float, float, float] = (1, 1, 1), shift: float = 0) -> Path:
    data = np.zeros(shape, dtype=np.uint8)
    for value, i, j, k in boxes:
        data[i, j, k] = value
    affine = np.diag([*spacing, 1.0])
    affine[0, 3] = shift
    return _write(path, data, affine)


def _write(path: Path, data: NDArray[np.uint8], affine: NDArray[np.float64]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    return path


def test_scores_match_hand_calculations_on_anisotropic_voxels(tmp_path: Path) -> None:
    # Two 4 x 4 x 4 cubes, one moved by a single 3 mm slice: 48 of 64 voxels overlap.
    cube = slice(4, 8)
    reference = _mask(tmp_path / "r.nii.gz", (1, cube, cube, cube), spacing=(1, 1, 3))
    moved = _mask(tmp_path / "m.nii.gz", (1, cube, cube, slice(5, 9)), spacing=(1, 1, 3))
    score, = score_masks(moved, reference, tolerance_mm=2)
    assert score["status"] == "scored" and score["dice"] == 0.75
    assert score["precision"] == score["sensitivity"] == 0.75
    assert score["prediction_ml"] == score["reference_ml"] == pytest.approx(0.192)
    # Each surface has 56 voxels. The 16 of the outer slice lie 3 mm from the other cube, and
    # the 4 center voxels of the facing slice are 1 mm inside the other surface.
    assert score["hd95_mm"] == 3
    assert score["mean_surface_distance_mm"] == pytest.approx((16 * 3 + 4 * 1) / 56)
    assert score["surface_dice"] == pytest.approx(40 / 56)
    near, = score_masks(moved, reference, tolerance_mm=3)
    assert near["surface_dice"] == 1
    # Five steps of 0.4 mm are 2 mm, although the header stores 0.4 with rounding.
    dots = [
        _mask(tmp_path / f"{i}.nii", (1, slice(i, i + 1), cube, cube), spacing=(0.4, 1, 1))
        for i in (2, 7)
    ]
    limit, = score_masks(*dots, tolerance_mm=2)
    assert limit["surface_dice"] == 1
    apart = [
        _mask(tmp_path / f"apart{i}.nii", (1, slice(i, i + 1), cube, cube),
              spacing=(1.00006103515625, 1, 1))
        for i in (2, 3)
    ]
    beyond, = score_masks(*apart, tolerance_mm=1)
    assert beyond["surface_dice"] == 0
    same, = score_masks(reference, reference)
    assert (same["dice"], same["hd95_mm"], same["surface_dice"]) == (1, 0, 1)


def test_orientation_and_rounding_do_not_change_a_grid(tmp_path: Path) -> None:
    data = np.zeros((20, 18, 16), dtype=np.uint8)
    data[3:9, 4:10, 5:12] = 1
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    first = _write(tmp_path / "a.nii.gz", data, affine)
    flipped = affine.copy()
    flipped[0, 0], flipped[0, 3] = -1, 19.002
    score, = score_masks(_write(tmp_path / "b.nii.gz", data[::-1], flipped), first)
    assert score["dice"] == 1
    with pytest.raises(ValueError, match=r"differ by up to 0\.5 mm"):
        score_masks(_mask(tmp_path / "c.nii.gz", shape=(20, 18, 16), shift=0.5), first)
    with pytest.raises(ValueError, match="dimensions differ"):
        score_masks(_mask(tmp_path / "d.nii.gz"), first)


def test_header_forms_that_round_to_different_axes_at_45_degrees_agree(tmp_path: Path) -> None:
    """At 135 degrees two world axes are equally close, so the header form decides the order."""
    turn = np.sqrt(0.5) * 1.5
    affine = np.array([[-turn, -turn, 0, 10], [turn, -turn, 0, -20], [0, 0, 1.5, 30], [0, 0, 0, 1]])
    data = np.zeros((16, 12, 4), dtype=np.uint8)
    data[2:5, 6:11, 1:3] = 1
    first = _write(tmp_path / "sform.nii", data, affine)
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, 1)
    image.set_sform(None, 0)
    second = tmp_path / "qform.nii"
    nib.save(image, second)
    axes: list[tuple[str | None, ...]] = []
    for path in (first, second):
        stored = nib.load(path)
        assert isinstance(stored, nib.Nifti1Image) and stored.affine is not None
        axes.append(aff2axcodes(stored.affine))
    assert axes[0] != axes[1]
    for prediction, reference in ((first, second), (second, first)):
        score, = score_masks(prediction, reference)
        assert score["dice"] == 1 and score["hd95_mm"] == 0


def test_masks_that_cannot_be_compared_are_refused(tmp_path: Path) -> None:
    dot = slice(2, 3)
    thin = _mask(tmp_path / "thin.nii", (1, dot, dot, slice(1)), shape=(6, 6, 1))
    thick = _mask(
        tmp_path / "thick.nii", (1, dot, dot, slice(1)), shape=(6, 6, 1), spacing=(1, 1, 5),
    )
    with pytest.raises(ValueError, match="differ by up to 2 mm"):
        score_masks(thin, thick)
    close = _mask(
        tmp_path / "close.nii", (1, dot, dot, slice(1)), shape=(6, 6, 1), spacing=(1, 1, 1.08),
    )
    with pytest.raises(ValueError, match="voxel volumes differ by 8%"):
        score_masks(close, thin)
    flat = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(np.ones((4, 4), dtype=np.uint8), np.eye(4)), flat)
    with pytest.raises(ValueError, match="must be a 3D mask"):
        score_masks(flat, flat)

    # Without a coded transform, the direction of the axes is unknown.
    data = np.zeros((6, 6, 6), dtype=np.uint8)
    data[1:3, 2:4, 2:4] = 1
    coded = _write(tmp_path / "coded.nii", data, np.diag([1.0, 1, 1, 1]))
    image = nib.Nifti1Image(data, None)
    nib.save(image, tmp_path / "plain.nii")
    with pytest.raises(ValueError, match="No coded NIfTI"):
        score_masks(tmp_path / "plain.nii", coded)

    pair = _mask(tmp_path / "pair.nii", (1, dot, dot, dot), (2, dot, dot, slice(8, 9)))
    copy = _mask(tmp_path / "copy.nii", (1, dot, dot, dot), (2, dot, dot, slice(8, 9)))
    for names in ({1: "kidney", 2: "kidney"}, {1: "label_2"}):
        with pytest.raises(ValueError, match="Labels 1 and 2 are both named"):
            score_masks(pair, copy, names=names)

    # float32 cannot tell 2**24 from 2**24 + 1.
    large = np.zeros((4, 4, 4), dtype=np.int32)
    large[1, 1, 1] = 2**24 + 1
    paths = tmp_path / "f.nii", tmp_path / "i.nii"
    nib.save(nib.Nifti1Image((large - (large > 0)).astype(np.float32), np.eye(4)), paths[0])
    nib.save(nib.Nifti1Image(large, np.eye(4)), paths[1])
    assert [score["status"] for score in score_masks(*paths)] == ["false_positive", "missed"]


def _cohort(folder: Path) -> list[dict[str, JsonValue]]:
    """Write four cases: agreement, a missed label, a false positive and a bad grid."""
    a, b = slice(2, 6), slice(10, 14)
    _mask(folder / "masks/p1.nii.gz", (1, a, a, a), (2, b, b, b))
    _mask(folder / "labels/p1.nii.gz", (1, a, a, a), (2, b, b, slice(10, 12)))
    _mask(folder / "masks/p2.nii.gz", (1, a, a, a))
    _mask(folder / "labels/p2.nii.gz", (1, a, a, a), (2, b, b, b))
    _mask(folder / "masks/p10.nii.gz", (3, a, a, a))
    _mask(folder / "labels/p10.nii.gz", (1, a, a, a))
    _mask(folder / "masks/p11.nii.gz", (1, a, a, a))
    _mask(folder / "labels/p11.nii.gz", (1, a, a, a), shape=(20, 20, 21))
    return medmlx.list_cases(
        {"mask_path": "masks/{case}.nii.gz", "reference_path": "labels/{case}.nii.gz"},
        root=folder,
    )


def test_cohort_counts_missed_and_absent_structures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    cases = _cohort(tmp_path)
    assert [case["case_id"] for case in cases] == ["p1", "p2", "p10", "p11"]
    report = medmlx.evaluate_cohort(cases, "report", root=tmp_path)
    assert (report["case_count"], report["evaluated"]) == (4, 3)
    assert [row["case_id"] for row in report["failed"]] == ["p11"]
    assert "dimensions differ" in report["failed"][0]["error"]
    first, second, third = report["labels"]
    assert first["counts"] == {"scored": 2, "missed": 1, "false_positive": 0, "absent": 0}
    assert second["counts"] == {"scored": 1, "missed": 1, "false_positive": 0, "absent": 1}
    assert third["counts"] == {"scored": 0, "missed": 0, "false_positive": 1, "absent": 2}
    dice = second["scores"]["dice"]
    # 2 * 32 / (64 + 32) in one case, 0 in the missed one. The absent case does not count.
    assert dice and dice["cases"] == 2 and dice["mean"] == pytest.approx(1 / 3)
    assert third["scores"]["hd95_mm"] is None
    with Path(report["cases_csv_path"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * 3 + 1 and rows[-1]["status"] == "failed"
    saved = json.loads(Path(report["report_path"]).read_text())
    assert saved["labels"] == report["labels"] and len(saved["cases"]) == 3

    # The reference counts everything as one structure.
    (tmp_path / "cases.json").write_text(json.dumps(cases[:1]))
    (tmp_path / "labels.json").write_text(json.dumps(
        [{"name": "any", "prediction": [1, 2], "reference": [1, 2]}],
    ))
    assert cli.main([
        "evaluate", "--cases", str(tmp_path / "cases.json"), "--output-dir", "merged",
        "--labels", str(tmp_path / "labels.json"), "--root", str(tmp_path),
    ]) == 0
    merged, = json.loads(capsys.readouterr().out)["labels"]
    assert merged["name"] == "any"
    assert math.isclose(merged["scores"]["dice"]["mean"], 2 * 96 / (128 + 96))


def test_cohort_job_supplies_masks_and_names(tmp_path: Path) -> None:
    _cohort(tmp_path)
    cases: list[dict[str, JsonValue]] = [
        {"case_id": name, "image_path": "unused.nii.gz"} for name in ("p1", "p2")
    ]
    labels: JsonValue = [{"value": 1, "name": "liver"}, {"value": 2, "name": "tumor"}]
    job: dict[str, JsonValue] = {"state": "completed", "model_id": "m", "result": {"cases": [
        {"index": 0, "case_id": "p1", "ok": True, "result": {
            "outputs": {"mask": str(tmp_path / "masks/p1.nii.gz")},
            "artifacts": {"mask": {
                "kind": "label_map", "coordinate_space": "image_physical", "labels": labels,
            }},
        }},
        {"index": 1, "case_id": "p2", "ok": False, "error": {"message": "ran out of memory"}},
    ]}}
    report = medmlx.evaluate_cohort(
        cases, "report", job=job, reference="labels/{case}.nii.gz", root=tmp_path,
    )
    assert [row["name"] for row in report["labels"]] == ["liver", "tumor"]
    assert report["failed"] == [
        {"case_id": "p2", "error": "Cohort case failed: ran out of memory"},
    ]


def test_results_never_reach_another_case(tmp_path: Path) -> None:
    _cohort(tmp_path)
    entries: list[JsonValue] = [
        {"index": index, "ok": True, "result": {
            "outputs": {"mask": str(tmp_path / f"{name}/mask.nii.gz")},
            "artifacts": {"mask": {"kind": "label_map", "coordinate_space": "image_physical"}},
        }}
        for index, name in enumerate(("p1", "p2"))
    ]
    job: dict[str, JsonValue] = {"state": "completed", "result": {"cases": entries}}
    unnamed: list[dict[str, JsonValue]] = [
        {"image_path": "x.nii.gz", "output_dir": f"{name}/", "reference_path": f"labels/{name}"}
        for name in ("p2", "p1")
    ]
    with pytest.raises(ValueError, match="written for a different case"):
        medmlx.evaluate_cohort(unnamed, "report", job=job, root=tmp_path)
    with pytest.raises(ValueError, match="written for a different case"):
        medmlx.qc_cohort(unnamed, "review", job=job, root=tmp_path)
    # Folders with the same last name do not make two locations one.
    nested = [
        {**case, "output_dir": f"{case['output_dir']}out"} for case in unnamed
    ]
    for index, name in enumerate(("p1", "p2")):
        entry = cast(dict[str, dict[str, dict[str, str]]], entries[index])
        entry["result"]["outputs"]["mask"] = str(tmp_path / f"{name}/out/mask.nii.gz")
        # A second output in the right folder does not vouch for the mask.
        own = str(nested[index]["output_dir"])
        entry["result"]["outputs"]["preview"] = str(tmp_path / own / "preview.png")
    with pytest.raises(ValueError, match="written for a different case"):
        medmlx.evaluate_cohort(nested, "report", job=job, root=tmp_path)
    # One place has one path, whether it is relative or goes through ".." or a link.
    (tmp_path / "p1").mkdir()
    (tmp_path / "p2").mkdir()
    (tmp_path / "p1/link").symlink_to(tmp_path / "p2")
    (tmp_path / "alias").symlink_to(tmp_path / "p1")
    cases: list[dict[str, JsonValue]] = [
        {"output_dir": "", "reference_path": f"labels/{name}.nii.gz"} for name in ("p1", "p2")
    ]
    for places, written, good in (
        (("1", "x/1"), ("x/1", "1"), False),
        (("p1", "../p1"), ("../p1", "p1"), False),
        (("p1", "p2"), ("p1/../p2", "p1"), False),
        (("p1", "p2"), ("p1/link", "p2"), False),
        (("", "p2"), ("p2", "p2"), False),
        (("alias", str(tmp_path / "p2")), ("p1", "p1/link"), True),
    ):
        for index, (place, folder) in enumerate(zip(places, written, strict=True)):
            cases[index]["output_dir"] = place
            entry = cast(dict[str, dict[str, dict[str, str]]], entries[index])
            entry["result"]["outputs"]["mask"] = f"{folder}/mask.nii.gz"
        if not good:
            with pytest.raises(ValueError, match="written for a different case"):
                medmlx.evaluate_cohort(cases, "report", job=job, root=tmp_path)
    owners = job_entries(cases, job, "mask", tmp_path)
    assert owners == entries
    for ids, reason in (
        (["p1", "sub/../p1"], "cannot be part of a reference file name"),
        (["p1", "P1"], "name the same reference file"),
        ([None], "every case needs one"),
    ):
        listed = [{"mask_path": "masks/p1.nii.gz"} | ({"case_id": key} if key else {})
                 for key in ids]
        with pytest.raises(ValueError, match=reason):
            medmlx.evaluate_cohort(
                listed, "report", reference="labels/{case}.nii.gz", root=tmp_path,
            )
    assert not (tmp_path / "report").exists() and not (tmp_path / "review").exists()


def test_files_belong_to_one_case(tmp_path: Path) -> None:
    for name in ("a", "a_mask", "b", "b_mask", "c"):
        _mask(tmp_path / f"flat/{name}.nii")
    flat: dict[str, JsonValue] = {
        "image_path": " flat/{case}.nii", "mask_path": "flat/{case}_mask.nii",
    }
    with pytest.raises(ValueError, match=r"1 of 3 cases lack an input: c \(mask_path\)"):
        medmlx.list_cases(flat, root=tmp_path)
    cases = medmlx.list_cases(flat, root=tmp_path, skip_incomplete=True)
    assert [(case["case_id"], case["image_path"]) for case in cases] == [
        ("a", "flat/a.nii"), ("b", "flat/b.nii"),
    ]
    _mask(tmp_path / "flat/a_mask_mask.nii")
    with pytest.raises(ValueError, match=r"a_mask\.nii fits both case 'a' and case 'a_mask'"):
        medmlx.list_cases(flat, root=tmp_path, skip_incomplete=True)

    _mask(tmp_path / "upper/P1.nii")
    _mask(tmp_path / "lower/p1.nii")
    with pytest.raises(ValueError, match="differ only in capitalization"):
        medmlx.list_cases(
            {"mask_path": "upper/{case}.nii", "reference_path": "lower/{case}.nii"}, root=tmp_path,
        )
    with pytest.raises(ValueError, match=r"Put \{case\} in output_dir"):
        medmlx.list_cases(
            {"image_path": "flat/{case}.nii", "output_dir": "out/{case}/../run"}, root=tmp_path,
        )


def test_case_patterns_cover_channels_folders_and_gaps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("scan2", "scan10", "scan1"):
        for channel in ("0000", "0001"):
            _mask(tmp_path / f"in/{name}_{channel}.nii.gz")
        _mask(tmp_path / f"nested/{name}/{name}-t1.nii.gz")
    (tmp_path / "in/._scan9_0000.nii.gz").write_bytes(b"")
    arguments: dict[str, JsonValue] = {
        "image_paths": {"ct": "in/{case}_0000.nii.gz", "pet": "in/{case}_0001.nii.gz"},
        "output_dir": "out/{case}", "overwrite": True,
    }
    cases = medmlx.list_cases(arguments, root=tmp_path)
    assert [case["case_id"] for case in cases] == ["scan1", "scan2", "scan10"]
    assert cases[2] == {
        "case_id": "scan10", "output_dir": "out/scan10", "overwrite": True,
        "image_paths": {"ct": "in/scan10_0000.nii.gz", "pet": "in/scan10_0001.nii.gz"},
    }
    nested = medmlx.list_cases({"image_path": "nested/{case}/{case}-t1.nii.gz"}, root=tmp_path)
    assert nested[0]["image_path"] == "nested/scan1/scan1-t1.nii.gz"
    folders = medmlx.list_cases({"image_path": str(tmp_path / "nested/{case}")})
    assert folders[0]["image_path"] == str(tmp_path / "nested/scan1")

    (tmp_path / "in/scan2_0001.nii.gz").unlink()
    with pytest.raises(ValueError, match=r"1 of 3 cases lack an input: scan2 \(image_paths.pet\)"):
        medmlx.list_cases(arguments, root=tmp_path)
    kept = medmlx.list_cases(arguments, root=tmp_path, skip_incomplete=True)
    assert [case["case_id"] for case in kept] == ["scan1", "scan10"]
    changes: list[tuple[dict[str, JsonValue], str]] = [
        ({"output_dir": "out"}, "Put {case} in output_dir"),
        ({"case_id": "x"}, "case_id comes from"),
        ({"image_paths": {"ct": "in/none_{case}.nii"}}, "No files match"),
        ({"image_paths": {"ct": "in/scan1_0000.nii.gz"}}, "Put {case} in an input path"),
    ]
    for changed, reason in changes:
        with pytest.raises(ValueError, match=reason.replace("{", r"\{")):
            medmlx.list_cases({**arguments, **changed}, root=tmp_path, skip_incomplete=True)
    assert cli.main([
        "cases", "--root", str(tmp_path), "image_path=nested/{case}/{case}-t1.nii.gz",
        "output_dir=out/{case}",
    ]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3


@pytest.mark.parametrize("restricted", [False, True])
def test_mcp_lists_and_evaluates_inside_the_root(tmp_path: Path, *, restricted: bool) -> None:
    root = tmp_path / "root"
    _cohort(root)
    _mask(tmp_path / "outside/p1.nii.gz")

    async def exercise() -> None:
        server = build_server(root=root, restrict_paths=restricted)
        async with Client(server) as client:
            listed = tool_json(await client.call_tool("list_cases", {"arguments": {
                "mask_path": "masks/{case}.nii.gz", "reference_path": "labels/{case}.nii.gz",
            }}), dict[str, list[dict[str, JsonValue]]])
            report = tool_json(await client.call_tool("evaluate_cohort", {
                "cases": listed["cases"], "output_dir": "report", "tolerance_mm": 1.0,
            }), EvaluationReport)
            direct = medmlx.evaluate_cohort(
                medmlx.list_cases({"mask_path": "masks/{case}.nii.gz",
                                   "reference_path": "labels/{case}.nii.gz"}, root=root),
                tmp_path / "direct", tolerance_mm=1, root=root,
            )
            assert report["labels"] == direct["labels"] and report["evaluated"] == 3
            assert Path(report["report_path"]).is_file()
            if restricted:
                outside = await client.call_tool("list_cases", {"arguments": {
                    "mask_path": str(tmp_path / "outside/{case}.nii.gz"),
                }})
                assert outside.is_error
                # Neither a linked folder nor a linked case is looked up outside the root.
                (root / "link").symlink_to(tmp_path / "outside")
                (root / "nested").mkdir()
                (root / "nested/p1").symlink_to(tmp_path / "outside")
                for pattern in (" link/{case}.nii.gz", "nested/{case}/p1.nii.gz"):
                    linked = await client.call_tool(
                        "list_cases", {"arguments": {"mask_path": pattern}},
                    )
                    assert linked.is_error and "outside the" in str(linked.content)
                escaped = await client.call_tool("evaluate_cohort", {
                    "cases": [{"case_id": "p1", "mask_path": "masks/p1.nii.gz"}],
                    "output_dir": "escaped", "reference": "../outside/{case}.nii.gz",
                })
                assert escaped.is_error and not (root / "escaped").exists()

    anyio.run(exercise)
    assert outputs.summarize_output(root / "masks/p1.nii.gz")["labels"]
