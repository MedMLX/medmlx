"""Follow structures and separate lesions between two scans with different grids."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, cast

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import ModelExecutionError
from medmlx_core.outputs import artifact
from numpy.typing import NDArray
from pydicom.filereader import dcmread

import medmlx
from medmlx import dicom_run, registry
from medmlx.payloads import JsonValue
from medmlx.workflows import compare_scans
from medmlx.workflows.lesion_pairs import find_lesions
from medmlx.workflows.measure_geometry import LoadedVolumes, load_canonical_volumes
from tests.dicom import write_series

_LABELS = {"1": "liver", "2": "tumor"}


class _Inputs(TypedDict):
    baseline_path: str
    baseline_mask_path: str
    followup_path: str
    followup_mask_path: str


def _save(path: Path, data: NDArray[np.generic], spacing: tuple[float, float, float],
          *, flip: bool = False) -> str:
    affine = np.diag([*spacing, 1.0])
    if flip:
        # Store the first axis right to left, with the same physical positions.
        data = data[::-1].copy()
        affine[0, 0], affine[0, 3] = -spacing[0], (data.shape[0] - 1) * spacing[0]
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    return str(path)


def _shifted(shift_mm: tuple[float, float, float]) -> Callable[..., dict[str, object]]:
    """Register by a known translation: baseline position = follow-up position + shift."""
    def register(
        *, moving_path: str, fixed_path: str, moving_segmentation_path: str, output_dir: str,
        moving_modality: str, fixed_modality: str,
    ) -> dict[str, object]:
        assert moving_modality == fixed_modality == "ct"
        moving, labels, fixed = (
            cast(nib.Nifti1Image, nib.load(path))
            for path in (moving_path, moving_segmentation_path, fixed_path)
        )
        assert moving.affine is not None and fixed.affine is not None and labels.affine is not None
        np.testing.assert_allclose(labels.affine, moving.affine)
        assert labels.shape == moving.shape
        grid = np.moveaxis(np.indices(fixed.shape), 0, -1)
        points = grid @ fixed.affine[:3, :3].T + fixed.affine[:3, 3] + np.array(shift_mm)
        inverse = np.linalg.inv(moving.affine)
        index = np.rint(points @ inverse[:3, :3].T + inverse[:3, 3]).astype(int)
        inside = np.all((index >= 0) & (index < np.array(moving.shape)), axis=-1)
        i, j, k = np.where(inside[..., None], index, 0).transpose(3, 0, 1, 2)
        folder = Path(output_dir)
        folder.mkdir()
        outputs: dict[str, str] = {}
        for role, source in (("warped_moving", moving), ("warped_segmentation", labels)):
            data = np.where(inside, np.asarray(source.dataobj)[i, j, k], 0)
            outputs[role] = str(folder / f"{role}.nii.gz")
            nib.save(nib.Nifti1Image(data, fixed.affine), outputs[role])
        field = np.broadcast_to(
            np.array(shift_mm, dtype=np.float32) * np.array([-1, -1, 1], dtype=np.float32),
            (*fixed.shape, 1, 3),
        )
        outputs["displacement_field"] = str(folder / "displacement_field.nii.gz")
        nib.save(nib.Nifti1Image(field.copy(), fixed.affine), outputs["displacement_field"])
        kinds = {"warped_moving": "registered_image", "warped_segmentation": "label_map",
                 "displacement_field": "transform"}
        return {
            "outputs": outputs,
            "artifacts": {
                role: artifact(
                    kind=kind, coordinate_space="image_physical", grid_of="fixed_path",
                    labels=[] if kind == "label_map" else None,
                )
                for role, kind in kinds.items()
            },
            "details": {"mean_displacement_mm": 1.0, "max_displacement_mm": 2.0},
        }
    return register


def _scans(folder: Path) -> _Inputs:
    """Write a 1 mm baseline and a 2 mm follow-up of one patient, moved 4 mm along x.

    Positions below are baseline millimeters. The follow-up starts at z = 40 mm and ends at
    z = 120 mm, while the baseline covers 0 to 100 mm.
    """
    rng = np.random.default_rng(3)
    before = np.zeros((80, 60, 100), dtype=np.uint8)
    before[4:70, 4:50, 45:95] = 1
    before[10:20, 10:20, 50:60] = 2     # shrinks from 1 mL to 0.216 mL
    before[40:50, 10:20, 50:60] = 2     # disappears
    before[10:20, 30:40, 50:60] = 2     # merges with the next one
    before[26:36, 30:40, 50:60] = 2
    before[60:64, 40:44, 10:14] = 2     # lies below the follow-up scan
    after = np.zeros((40, 30, 40), dtype=np.uint8)

    def box(x: tuple[int, int], y: tuple[int, int], z: tuple[int, int]) -> tuple[slice, ...]:
        """Convert baseline millimeters to follow-up voxels."""
        return tuple(
            slice((start - offset) // 2, (stop - offset) // 2)
            for (start, stop), offset in zip((x, y, z), (4, 0, 40), strict=True)
        )

    after[box((4, 70), (4, 50), (46, 96))] = 1
    after[box((12, 18), (12, 18), (52, 58))] = 2
    after[box((10, 36), (30, 40), (50, 60))] = 2
    after[box((56, 62), (14, 20), (80, 86))] = 2    # appears
    after[box((56, 62), (14, 20), (108, 114))] = 2  # lies above the baseline scan
    images = [
        (100.0 * mask + rng.normal(50, 5, mask.shape)).astype(np.float32)
        for mask in (before, after)
    ]
    return {
        "baseline_path": _save(folder / "a.nii.gz", images[0], (1, 1, 1), flip=True),
        "baseline_mask_path": _save(folder / "a-mask.nii.gz", before, (1, 1, 1), flip=True),
        "followup_path": _save(folder / "b.nii.gz", images[1], (2, 2, 2)),
        "followup_mask_path": _save(folder / "b-mask.nii.gz", after, (2, 2, 2)),
    }


def test_lesions_are_followed_on_their_original_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((4, 0, 40)))
    result = compare_scans.run(
        **_scans(tmp_path), labels=_LABELS, lesions="tumor", modality="ct", case_id="=P1",
        output_dir=tmp_path / "out",
    )
    outputs = cast(dict[str, str], result["outputs"])
    report = json.loads(Path(outputs["comparison"]).read_text())
    liver, tumor = report["structures"]
    # The follow-up scan starts at the liver's right border.
    assert liver["structure"] == "liver" and liver["at_scan_edge"] == ["followup"]
    assert tumor["at_scan_edge"] == []
    assert tumor["baseline"]["volume_ml"] == 4.064 and tumor["followup"]["volume_ml"] == 3.248
    assert tumor["change_ml"] == -0.816 and tumor["change_percent"] == -20.1

    rows = {row["status"]: row for row in report["lesions"]}
    assert len(report["lesions"]) == len(rows) == 6
    assert rows["matched"]["baseline_ml"] == 1 and rows["matched"]["followup_ml"] == 0.216
    assert rows["matched"]["change_percent"] == -78.4
    assert rows["matched"]["matched_by"] == "overlap"
    assert rows["merged"]["baseline_ml"] == 2 and rows["merged"]["followup_ml"] == 2.6
    assert len(rows["merged"]["baseline_components"]) == 2
    assert rows["resolved"]["followup_ml"] == 0 and rows["resolved"]["change_ml"] == -1
    assert rows["new"]["baseline_ml"] == 0 and rows["new"]["change_percent"] is None
    # Outside the other scan's field of view, a lesion is neither resolved nor new.
    assert rows["outside_followup_scan"]["followup_ml"] is None
    assert rows["outside_followup_scan"]["change_ml"] is None
    assert rows["outside_baseline_scan"]["baseline_ml"] is None

    with Path(outputs["lesions_table"]).open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert [row["status"] for row in table] == [row["status"] for row in report["lesions"]]
    assert table[0]["case_id"] == "'=P1"
    assert Path(outputs["aligned_baseline"]).is_file()
    assert "tumor, matched: 1.0 -> 0.216 mL (-0.784 mL, -78.4%)" in (
        Path(outputs["report"]).read_text()
    )
    assert not list(tmp_path.glob(".compare-scans-*"))


@pytest.mark.parametrize("role", ["warped_moving", "warped_segmentation", "displacement_field"])
def test_registration_outputs_must_share_the_followup_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str,
) -> None:
    register = _shifted((4, 0, 40))

    def misplaced(**arguments: str) -> dict[str, object]:
        result = register(**arguments)
        path = cast(dict[str, str], result["outputs"])[role]
        image = nib.load(path)
        assert isinstance(image, nib.Nifti1Image) and image.affine is not None
        affine = image.affine.copy()
        affine[0, 3] += 12.0  # The shape still matches, but the voxel centers do not.
        nib.save(nib.Nifti1Image(np.asarray(image.dataobj), affine), path)
        return result

    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", misplaced)
    with pytest.raises(ModelExecutionError, match=role):
        compare_scans.run(
            **_scans(tmp_path), labels=_LABELS, lesions="tumor", modality="ct",
            output_dir=tmp_path / "out", preview=False,
        )
    assert not (tmp_path / "out").exists()


def _oblique(*degrees: float) -> NDArray[np.float64]:
    """Rotate 1.5 mm voxels about the x, y and z axes in turn."""
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    for axis, angle in enumerate(np.deg2rad(degrees)):
        turn = np.eye(4)
        first, second = (axis + 1) % 3, (axis + 2) % 3
        turn[first, first] = turn[second, second] = np.cos(angle)
        turn[first, second], turn[second, first] = -np.sin(angle), np.sin(angle)
        affine = turn @ affine
    affine[:3, 3] = [10.0, -20.0, 30.0]
    return affine


@pytest.mark.parametrize("degrees", [(0.0, 0.0, 135.0), (0.0, 45.0, 45.0)])
def test_alignment_keeps_voxel_order_when_two_world_axes_are_equally_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, degrees: tuple[float, float, float],
) -> None:
    """At 45 degrees, header rounding decides which world axis a voxel axis is closest to."""
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((0, 0, 0)))
    affine = _oblique(*degrees)
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    mask[2:5, 9:13, 6:8] = 1
    noise = np.random.default_rng(0).normal(0, 50, mask.shape).astype(np.float32)
    for name, data in (("scan", noise), ("mask", mask)):
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, tmp_path / f"{name}.nii")
    result = compare_scans.run(
        baseline_path=tmp_path / "scan.nii", followup_path=tmp_path / "scan.nii",
        baseline_mask_path=tmp_path / "mask.nii", followup_mask_path=tmp_path / "mask.nii",
        labels={"1": "tumor"}, lesions="tumor", modality="ct", preview=False,
        output_dir=tmp_path / "out",
    )
    outputs = cast(dict[str, str], result["outputs"])
    row, = json.loads(Path(outputs["comparison"]).read_text())["lesions"]
    assert (row["status"], row["matched_by"]) == ("matched", "overlap")

    # A mask with only a qform reads the same grid with different rounding than the field.
    image = nib.Nifti1Image(mask, affine)
    image.set_qform(affine, 1)
    image.set_sform(None, 0)
    nib.save(image, tmp_path / "qform.nii")
    index = np.moveaxis(np.indices(mask.shape), 0, -1)
    shift = index * [0.2, -0.1, 0.15]
    stored = (shift * [-1, -1, 1]).astype(np.float32)[:, :, :, None]
    nib.save(nib.Nifti1Image(stored, affine), tmp_path / "field.nii")
    mapping = compare_scans.ScanMapping(
        tmp_path / "field.nii", load_canonical_volumes(tmp_path / "qform.nii"),
    )
    points = index @ affine[:3, :3].T + affine[:3, 3]
    np.testing.assert_allclose(
        mapping.to_baseline(points.reshape(-1, 3)), (points + shift).reshape(-1, 3), atol=1e-4,
    )


def test_lesion_map_keeps_the_transform_of_a_nifti2_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    register = _shifted((0, 0, 0))

    def exact(**arguments: str) -> dict[str, object]:
        labels, moving = (
            cast(nib.Nifti1Image, nib.load(arguments[role]))
            for role in ("moving_segmentation_path", "moving_path")
        )
        assert labels.affine is not None and moving.affine is not None
        # Registration rejects a label map more than 1e-4 mm from its scan.
        np.testing.assert_allclose(labels.affine, moving.affine, rtol=0, atol=1e-4)
        return register(**arguments)

    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", exact)
    affine = np.eye(4)
    affine[0, 3] = 3000.12  # float32 stores this 1.2e-4 mm away.
    mask = np.zeros((12, 12, 12), dtype=np.uint8)
    mask[4:7, 4:7, 4:7] = 1
    noise = np.random.default_rng(0).normal(0, 50, mask.shape).astype(np.float32)
    for name, data in (("scan", noise), ("mask", mask)):
        image = nib.Nifti2Image(data, affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, tmp_path / f"{name}.nii")
    result = compare_scans.run(
        baseline_path=tmp_path / "scan.nii", followup_path=tmp_path / "scan.nii",
        baseline_mask_path=tmp_path / "mask.nii", followup_mask_path=tmp_path / "mask.nii",
        labels={"1": "tumor"}, lesions="tumor", modality="ct", preview=False,
        output_dir=tmp_path / "out",
    )
    assert cast(dict[str, object], result["details"])["lesion_counts"] == {"matched": 1}


def test_size_filter_keeps_both_sides_of_a_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((0, 0, 0)))
    before, after = np.zeros((2, 32, 12, 12), dtype=np.uint8)
    before[1:6, 1:6, 1:6] = after[1:5, 1:5, 1:6] = 2
    before[12:16, 1:5, 1:6] = after[12:17, 1:6, 1:6] = 2
    before[26, 2, 2] = after[26, 2, 2] = 2
    scan = _save(tmp_path / "ct.nii", before.astype(np.float32), (1, 1, 1))
    compare_scans.run(
        baseline_path=scan, followup_path=scan,
        baseline_mask_path=_save(tmp_path / "before.nii", before, (1, 1, 1)),
        followup_mask_path=_save(tmp_path / "after.nii", after, (1, 1, 1)),
        labels=_LABELS, lesions="tumor", modality="ct", min_lesion_ml=0.1,
        output_dir=tmp_path / "out", preview=False,
    )
    report = json.loads((tmp_path / "out/comparison.json").read_text())
    assert report["skipped_small_lesions"] == {"baseline": 1, "followup": 1}
    assert sorted(
        (row["status"], row["baseline_ml"], row["followup_ml"]) for row in report["lesions"]
    ) == [("matched", 0.08, 0.125), ("matched", 0.125, 0.08)]


def test_registration_id_limit_applies_before_size_filtering(tmp_path: Path) -> None:
    mask = np.zeros((81, 81, 81), dtype=np.uint8)
    mask[::2, ::2, ::2] = 2  # 41³ isolated specks do not fit in the registration label map.
    path = tmp_path / "specks.nii"
    _save(path, mask, (1, 1, 1))
    with pytest.raises(ValueError, match="65535 lesions before size filtering"):
        find_lesions(load_canonical_volumes(path), [2], min_ml=0.1)


def test_nearby_lesions_pair_only_within_the_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((0, 0, 0)))
    before, after = np.zeros((2, 40, 40, 40), dtype=np.uint8)
    before[5:10, 5:10, 5:10] = after[14:19, 5:10, 5:10] = 2
    # One baseline voxel is lost on the coarser grid of the follow-up.
    before[31, 31, 31] = 2
    coarse = np.zeros((20, 20, 20), dtype=np.uint8)
    coarse[7:9, 3:5, 3:5] = 2
    for name, mask, spacing in (("same", after, 1.0), ("coarse", coarse, 2.0)):
        grid = (spacing, spacing, spacing)
        noise = np.random.default_rng(1).normal(0, 50, mask.shape).astype(np.float32)
        first = np.random.default_rng(1).normal(0, 50, before.shape).astype(np.float32)
        paths: _Inputs = {
            "baseline_path": _save(tmp_path / "a.nii.gz", first, (1, 1, 1)),
            "baseline_mask_path": _save(tmp_path / "am.nii.gz", before, (1, 1, 1)),
            "followup_path": _save(tmp_path / "b.nii.gz", noise, grid),
            "followup_mask_path": _save(tmp_path / "bm.nii.gz", mask, grid),
        }
        for limit, expected in ((10.0, ["matched", "resolved"]), (
            2.0, ["resolved", "resolved", "new"],
        )):
            out = tmp_path / f"{name}-{limit}"
            compare_scans.run(
                **paths, labels=_LABELS, lesions=["tumor"], modality="ct",
                max_distance_mm=limit, output_dir=out, preview=False,
            )
            rows = json.loads((out / "comparison.json").read_text())["lesions"]
            assert sorted(row["status"] for row in rows) == sorted(expected)
            if limit == 10:
                assert rows[0]["matched_by"] == "distance"
                assert 4 <= rows[0]["distance_mm"] <= 6


def _lesions(
    folder: Path, before: NDArray[np.uint8], after: NDArray[np.uint8], step: float = 1,
    limit: float = 10,
) -> list[dict[str, JsonValue]]:
    """Follow two label values that share the name ``mass`` between unmoved scans."""
    folder.mkdir()
    texture = np.random.default_rng(1)
    paths: _Inputs = {
        "baseline_path": _save(
            folder / "a.nii", texture.normal(0, 50, before.shape).astype(np.float32), (1, 1, 1),
        ),
        "baseline_mask_path": _save(folder / "am.nii", before, (1, 1, 1)),
        "followup_path": _save(
            folder / "b.nii", texture.normal(0, 50, after.shape).astype(np.float32),
            (step, step, step),
        ),
        "followup_mask_path": _save(folder / "bm.nii", after, (step, step, step)),
    }
    compare_scans.run(
        **paths, labels={"1": "mass", "2": "mass", "3": "cyst"}, lesions=["mass", "cyst"],
        modality="ct", output_dir=folder / "out", preview=False,
        max_distance_mm=limit,
    )
    rows = json.loads((folder / "out/comparison.json").read_text())["lesions"]
    return cast(list[dict[str, JsonValue]], rows)


def _voxels(size: int, *points: tuple[int, int]) -> NDArray[np.uint8]:
    """Draw single voxels as (x, label) in the middle of a scan that is ``size`` wide."""
    data = np.zeros((size, 12, 12), dtype=np.uint8)
    for x, label in points:
        data[x, 6, 6] = label
    return data


def test_lesion_positions_do_not_depend_on_the_other_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((0, 0, 0)))

    # One voxel past the last follow-up slice is not covered, so it did not resolve.
    row, = _lesions(tmp_path / "edge", _voxels(24, (12, 1)), _voxels(12))
    assert row["status"] == "outside_followup_scan" and row["change_ml"] is None
    row, = _lesions(tmp_path / "new", _voxels(12), _voxels(24, (12, 1)))
    assert row["status"] == "outside_baseline_scan" and row["change_ml"] is None

    # The limit itself still pairs two lesions.
    row, = _lesions(tmp_path / "limit", _voxels(24, (2, 1)), _voxels(24, (12, 1)))
    assert row["status"] == "matched" and row["distance_mm"] == 10

    # A 1 mm lesion at x = 5 mm vanishes on a 2 mm grid. It keeps its own position.
    before = _voxels(24, (5, 1))
    after = np.zeros((12, 6, 6), dtype=np.uint8)
    after[3, 3, 3] = 1
    row, = _lesions(tmp_path / "coarse", before, after, 2, limit=1.5)
    assert row["status"] == "matched" and row["distance_mm"] == 1
    rows = _lesions(tmp_path / "far", before, after, 2, limit=0.5)
    assert [item["status"] for item in rows] == ["new", "resolved"]

    # Both values named "mass" are followed, each against its own value.
    rows = _lesions(
        tmp_path / "names", _voxels(24, (2, 1), (20, 2)), _voxels(24, (2, 1), (20, 2)),
    )
    assert [(item["label"], item["status"]) for item in rows] == [(1, "matched"), (2, "matched")]
    assert _lesions(tmp_path / "none", _voxels(24), _voxels(24)) == []


def test_positions_follow_a_curved_displacement_both_ways(tmp_path: Path) -> None:
    grid = np.stack(np.meshgrid(*[np.arange(60) * 2.0] * 3, indexing="ij"), axis=-1)
    shift = np.stack([
        30 + 6 * np.sin(grid[..., 1] / 25), 4 * np.cos(grid[..., 2] / 30), grid[..., 0] * 0.08,
    ], axis=-1)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    path = tmp_path / "field.nii"
    stored = (shift * [-1, -1, 1]).astype(np.float32)[:, :, :, None]
    nib.save(nib.Nifti1Image(stored, affine), path)
    followup = cast("LoadedVolumes", SimpleNamespace(
        affine_mm=affine, geometry={"spacing_mm": [2.0, 2.0, 2.0]},
    ))
    mapping = compare_scans.ScanMapping(path, followup)
    inner = (slice(5, 55, 7),) * 3
    points, expected = grid[inner].reshape(-1, 3), (grid + shift)[inner].reshape(-1, 3)
    np.testing.assert_allclose(mapping.to_baseline(points), expected, atol=0.05)
    np.testing.assert_allclose(mapping.to_followup(expected), points, atol=0.1)

    # The coarse copy of the displacement keeps the last voxels of each axis.
    ramp = np.zeros((8, 8, 8, 1, 3), dtype=np.float32)
    ramp[..., 0, 0] = -0.1 * np.arange(8)[:, None, None]
    nib.save(nib.Nifti1Image(ramp, np.eye(4)), path)
    edge = compare_scans.ScanMapping(path, cast("LoadedVolumes", SimpleNamespace(
        affine_mm=np.eye(4), geometry={"spacing_mm": [1.0, 1.0, 1.0]},
    )))
    np.testing.assert_allclose(edge.to_baseline(np.array([[7.0, 3, 3]])), [[7.7, 3, 3]], atol=1e-5)


def test_inverse_checks_the_round_trip_before_matching(tmp_path: Path) -> None:
    path = tmp_path / "field.nii"
    field = np.zeros((64, 3, 3, 1, 3), dtype=np.float32)
    followup = cast("LoadedVolumes", SimpleNamespace(
        affine_mm=np.eye(4), geometry={"spacing_mm": [1.0, 1.0, 1.0]},
    ))
    # x -> 2x makes an undamped fixed-point iteration oscillate between 0 and 41.
    field[..., 0, 0] = -np.arange(64)[:, None, None]
    nib.save(nib.Nifti1Image(field, np.eye(4)), path)
    mapping = compare_scans.ScanMapping(path, followup)
    point = np.array([[41.0, 1.0, 1.0]])
    np.testing.assert_allclose(mapping.to_followup(point), [[20.5, 1, 1]], atol=0.005)
    # Neither step converges for x -> 5x. Never return the last estimate.
    field[..., 0, 0] = -4 * np.arange(64)[:, None, None]
    nib.save(nib.Nifti1Image(field, np.eye(4)), path)
    with pytest.raises(ModelExecutionError, match="did not converge"):
        compare_scans.ScanMapping(path, followup).to_followup(point)
    field[1, 1, 1, 0, 0] = np.nan  # Between the 4 mm samples.
    nib.save(nib.Nifti1Image(field, np.eye(4)), path)
    with pytest.raises(ModelExecutionError, match="non-finite"):
        compare_scans.ScanMapping(path, followup).to_followup(point)


def test_masks_keep_large_labels_apart_and_state_their_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", _shifted((0, 0, 0)))
    data = np.zeros((8, 8, 8), dtype=np.float32)
    data[3, 3, 3] = 2**24
    mask, image = _save(tmp_path / "mask.nii", data, (1, 1, 1)), tmp_path / "scan.nii"
    noise = np.random.default_rng(0).normal(size=data.shape).astype(np.float32)
    _save(image, noise, (1, 1, 1))
    # float32 cannot tell 2**24 from 2**24 + 1.
    names: dict[str, str] = {str(2**24): "cyst", str(2**24 + 1): "tumor"}
    result = cast(dict[str, dict[str, str]], compare_scans.run(
        output_dir=tmp_path / "out", baseline_path=image, followup_path=image,
        baseline_mask_path=mask, followup_mask_path=mask, labels=names,
        lesions=["cyst", "tumor"], modality="ct", preview=False,
    ))
    row, = json.loads(Path(result["outputs"]["comparison"]).read_text())["lesions"]
    assert (row["structure"], row["status"]) == ("cyst", "matched")

    # Nor can float64 tell 2**53 from 2**53 + 1.
    wide = np.zeros((8, 8, 8), dtype=np.int64)
    wide[1, 1, 1], wide[6, 6, 6] = 2**53, 2**53 + 1
    grid = nib.Nifti1Image(wide, np.eye(4), dtype=np.int64)
    grid.header.set_xyzt_units("mm")
    nib.save(grid, tmp_path / "wide.nii")
    lesions, _, _ = find_lesions(
        load_canonical_volumes(tmp_path / "wide.nii"), [2**53, 2**53 + 1], min_ml=0,
    )
    assert [(item.label, item.voxels.tolist()) for item in lesions] == [
        (2**53, [[1, 1, 1]]), (2**53 + 1, [[6, 6, 6]]),
    ]

    single = np.where(wide == 2**53, wide, 0).astype(np.float64)
    _save(tmp_path / "single.nii", single, (1, 1, 1))
    lesions, _, _ = find_lesions(
        load_canonical_volumes(tmp_path / "single.nii"), [2**53, 2**53 + 1], min_ml=0,
    )
    assert [item.label for item in lesions] == [2**53]

    nib.save(nib.Nifti1Image(data, None), tmp_path / "plain.nii")
    with pytest.raises(ValueError, match="followup_mask_path: No coded NIfTI"):
        compare_scans.run(
            output_dir=tmp_path / "plain", baseline_mask_path=mask,
            followup_mask_path=tmp_path / "plain.nii", preview=False,
        )


def test_volumes_need_no_alignment_or_scans(tmp_path: Path) -> None:
    scans = _scans(tmp_path)
    labels: dict[str, JsonValue] = {**_LABELS}
    result = medmlx.run(
        "compare-scans", labels=labels, output_dir=str(tmp_path / "out"),
        baseline_mask_path=scans["baseline_mask_path"],
        followup_mask_path=scans["followup_mask_path"],
    )
    assert "lesions_table" not in result.outputs and "aligned_baseline" not in result.outputs
    with Path(result.outputs["structures_table"]).open(newline="") as stream:
        liver, tumor = csv.DictReader(stream)
    assert liver["structure"] == "liver" and float(tumor["change_ml"]) == -0.816
    assert isinstance(result.details, dict) and result.details["alignment"] is None


def test_dicom_time_points_suit_the_segmentation_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def series(name: str, modality: str) -> str:
        write_series(
            tmp_path / name, 1, modality, "Portal venous" if modality == "CT" else "Axial T1",
            study=len(name), FrameOfReferenceUID=f"1.2.3.{len(name)}", SliceThickness=1,
            PixelSpacing=[1, 1], Rows=12, Columns=12, RescaleType="HU",
            PixelData=np.full((12, 12), 120, dtype="<u2").tobytes(),
        )
        return str(tmp_path / name)

    loads: list[object] = []

    def predict(*, image_path: str, output_dir: str) -> dict[str, object]:
        scan = cast(nib.Nifti1Image, nib.load(image_path))
        mask = np.zeros(scan.shape, dtype=np.uint8)
        mask[2:7 if "first" in image_path else 9, 2:7] = 1
        path = Path(output_dir) / "mask.nii.gz"
        path.parent.mkdir()
        nib.save(nib.Nifti1Image(mask, scan.affine), path)
        return {
            "outputs": {"mask": str(path)},
            "artifacts": {"mask": artifact(
                kind="label_map", coordinate_space="image_physical", grid_of="image_path",
                labels=[{"value": 1, "name": "kidney"}, {"value": 2, "name": "kidney tumor"},
                        {"value": 3, "name": "kidney cyst"}],
            )},
            "details": {"training_labels": {}},
        }

    def load_model(**options: object) -> SimpleNamespace:
        loads.append(options)
        return SimpleNamespace(run=predict, close=lambda: None)

    def resolve(reference: str) -> Callable[..., SimpleNamespace]:
        assert reference == registry.get_model("nnunet-kits2023").cohort
        return load_model

    monkeypatch.setattr("medmlx.cohort.resolve", resolve)
    first, second, other = series("first", "CT"), series("second", "CT"), series("mri", "MR")
    arguments: dict[str, JsonValue] = {
        "baseline_path": first, "followup_path": other, "model_id": "nnunet-kits2023",
        "preview": False, "output_dir": str(tmp_path / "out"),
    }
    reason = r"followup_path: .*requires modality CT \(found MRI\)"
    check = medmlx.check_run("compare-scans", root=None, **arguments)
    assert re.search(reason, check["reason"] or "")
    with pytest.raises(ValueError, match=reason):
        dicom_run.run_with_dicom(compare_scans.run, arguments, model_id="compare-scans")
    arguments["followup_path"] = second
    for name, patient in (("first", "A"), ("second", "B")):
        for path in (tmp_path / name).iterdir():
            header = dcmread(path)
            header.PatientID = patient
            header.save_as(path)
    check = medmlx.check_run("compare-scans", root=None, **arguments)
    assert check["run_ready"] is False and "different DICOM PatientIDs" in (check["reason"] or "")
    with pytest.raises(ValueError, match="different DICOM PatientIDs"):
        dicom_run.run_with_dicom(compare_scans.run, arguments, model_id="compare-scans")
    # Any file can hold the conflicting ID, not only the first one.
    for path, patient in zip(sorted((tmp_path / "second").iterdir()), ("", "B"), strict=True):
        header = dcmread(path)
        header.PatientID = patient
        header.save_as(path)
    with pytest.raises(ValueError, match="different DICOM PatientIDs"):
        dicom_run.run_with_dicom(compare_scans.run, arguments, model_id="compare-scans")
    for path in (tmp_path / "second").iterdir():
        header = dcmread(path)
        header.PatientID = "A"
        header.save_as(path)
    check = medmlx.check_run("compare-scans", root=None, **arguments)
    assert {item["parameter"] for item in check["image_checks"]} == {
        "baseline_path", "followup_path",
    }
    result = cast(dict[str, dict[str, str]], dicom_run.run_with_dicom(
        compare_scans.run, arguments, model_id="compare-scans",
    ))
    assert len(loads) == 1
    kidney, = json.loads(Path(result["outputs"]["comparison"]).read_text())["structures"]
    assert kidney["change_ml"] == 0.02 and kidney["change_percent"] == 40
    for time, study in (("baseline", "1.2.5"), ("followup", "1.2.6")):
        exported = dcmread(result["outputs"][f"{time}_mask_dicom_seg"])
        assert exported.StudyInstanceUID == study


@pytest.mark.parametrize(("change", "reason"), [
    ({"followup_mask_path": None}, "both baseline_mask_path and followup_mask_path"),
    ({"followup_path": None}, "both baseline_path and followup_path"),
    ({"baseline_path": None, "followup_path": None}, "Supply baseline_path, followup_path"),
    ({"modality": None}, "modality"),
    ({"lesions": None}, "apply only with lesions"),
    ({"lesions": "cyst"}, "No label is named 'cyst'. The masks have: liver, tumor"),
    ({"max_distance_mm": float("nan")}, "max_distance_mm"),
])
def test_incomplete_comparisons_fail_before_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object], reason: str,
) -> None:
    def unexpected(**_: object) -> None:
        raise AssertionError("aligned")

    monkeypatch.setattr("unigradicon_mlx.tasks.unigradicon.run", unexpected)
    arguments = {**_scans(tmp_path), "labels": _LABELS, "lesions": "tumor", "modality": "ct",
                 "output_dir": str(tmp_path / "out"), "preview": False, **change}
    run = cast(Callable[..., object], compare_scans.run)
    with pytest.raises(ValueError, match=reason):
        run(**arguments)
    assert not (tmp_path / "out").exists()
