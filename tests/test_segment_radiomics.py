"""Multi-organ reports must retain the single-label provider's spatial metadata."""

from __future__ import annotations

import csv
import errno
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import OutputLabel, artifact

from medmlx.workflows.segment_radiomics import run


@pytest.mark.parametrize("resample", [False, True])
def test_region_reports_match_independent_provider_runs(
    tmp_path: Path, resample: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlxradiomics")
    pytest.importorskip("totalsegmentator_mlx")
    from mlxradiomics.medmlx import run as extract_radiomics

    # A nonconstant CT-like phantom with rotated axes and a nonzero origin.
    x, y, z = np.indices((32, 32, 16))
    data = ((x * 17 + y * 3 - z * 11) % 280 - 100).astype(np.int16)
    labels = np.zeros(data.shape, dtype=np.uint8)
    labels[3:9, 3:12, 4:10] = 3
    labels[20:30, 17:28, 6:15] = 6
    grid = np.array([[0, -1.1, 0, 19], [1.2, 0, 0, -7], [0, 0, 2.0, 11], [0, 0, 0, 1]])
    image, mask = tmp_path / "image.nii.gz", tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(data, grid), image)
    nib.save(nib.Nifti1Image(labels, grid), mask)
    params = tmp_path / "settings.yaml"
    spacing = "  resampledPixelSpacing: [1, 1, 1]\n  padDistance: 1\n" if resample else ""
    params.write_text(
        f"setting:\n  label: 99\n  normalize: true\n  binWidth: 0.5\n{spacing}"
        "imageType:\n  Original: {}\n  Square: {}\n"
        "featureClass:\n  firstorder: [Mean, Variance]\n  glcm: [Contrast]\n"
        "  glrlm: [ShortRunEmphasis]\n  glszm: [SmallAreaEmphasis]\n"
    )
    def segment(*, output_dir: Path, **kwargs: object) -> dict[str, object]:
        output_dir.mkdir()
        saved = output_dir / mask.name
        saved.write_bytes(mask.read_bytes())
        declared: list[OutputLabel] = [
            {"name": name, "value": value} for name, value in regions.items()
        ]
        return {"outputs": {"mask": str(saved)}, "artifacts": {"mask": artifact(
            kind="label_map", coordinate_space="image_physical", grid_of="image_path",
            labels=declared,
        )}}

    monkeypatch.setattr("totalsegmentator_mlx.medmlx.run", segment)
    stage = tmp_path / "output"
    regions = {"second": 6, "first": 3}
    result = run(image_path=image, structure=list(regions), case_id="=test", params_path=params,
                 output_dir=stage)
    reports = json.loads((stage / "features.json").read_text())["regions"]
    with (stage / "features.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for (name, label), report, row in zip(regions.items(), reports, rows, strict=True):
        measured = extract_radiomics(
            image_path=image, mask_path=mask, output_dir=tmp_path / name,
            params_path=params, label=label,
        )
        expected = json.loads(Path(measured["outputs"]["features"]).read_text())
        assert report == {"case_id": "=test", "structure": name, "label": label, "report": expected}
        assert row["case_id"] == "'=test" and row["structure"] == name
        assert row["label"] == str(label)
        assert list(row)[3:] == list(expected["features"])
        assert all(float(row[key]) == value for key, value in expected["features"].items())
        execution = expected["details"]["execution"]
        source = execution["source_geometry"]
        assert source["shape"] == [16, 32, 32] and source["origin"] == [-19, 7, 11]
        assert execution["settings"]["label"] == label
        assert any("glcm" in key.lower() for key in expected["features"])
        assert any(key.lower().startswith("square_") for key in expected["features"])
    grids = [item["report"]["details"]["execution"]["image_geometry"] for item in reports]
    assert (grids[0]["origin"] != grids[1]["origin"]) is resample
    metadata = json.loads(json.dumps(result["details"]))["provenance"]
    assert metadata["providers"]["mlxradiomics"]["parameters"]["labels"] == regions
    assert metadata["transformations"]["segmentation_grid"] == "image_path"
    single_stage = tmp_path / "single-output"
    run(image_path=image, structure="first", params_path=params, output_dir=single_stage)
    assert json.loads((single_stage / "features.json").read_text()) == reports[1]["report"]
    regions["absent"] = 7
    with pytest.raises(InvalidInputError, match="label"):
        run(image_path=image, structure=["first", "absent"], params_path=params,
            output_dir=tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
    with pytest.raises(FileExistsError):
        run(image_path=image, structure=["second", "first"], params_path=params, output_dir=stage)
    assert json.loads((stage / "features.json").read_text())["regions"] == reports


def _install_fake_providers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_segment: Callable[[Path], None] | None = None,
    fault: str = "",
) -> None:
    def segment(*, output_dir: Path, **kwargs: object) -> dict[str, object]:
        output_dir.mkdir()
        if on_segment is not None:
            on_segment(output_dir)
        mask = output_dir / "mask.nii.gz"
        image = Path(str(kwargs["image_path"]))
        affine = np.eye(4)
        volume = np.ones((2, 3, 4), dtype=np.uint8)
        nib.save(nib.Nifti1Image(volume, affine), image)
        if fault == "shifted":
            affine[0, 3] = 5.0
        nib.save(nib.Nifti1Image(volume, affine), mask)
        return {
            "outputs": {"mask": str(mask)},
            "artifacts": {"mask": artifact(
                kind="label_map", coordinate_space="image_physical", grid_of="image_path",
                labels=[{"name": "liver", "value": 1}],
            )},
        }

    def extract_radiomics(*, output_dir: Path, **kwargs: object) -> dict[str, object]:
        features = output_dir / "features.json"
        features.write_text('{"features": {"Mean": 1.0}}', encoding="utf-8")
        table = output_dir / "features.csv"
        if fault == "removed_mask":
            (output_dir / "mask.nii.gz").unlink()
        if fault != "missing_table":
            table.write_text("Mean\n1.0\n", encoding="utf-8")
        return {
            "details": {"label": 1},
            "outputs": {"features": str(features), "features_table": str(table)},
            "artifacts": {
                "features": artifact(kind="report", coordinate_space="not_applicable"),
                "features_table": artifact(kind="measurement", coordinate_space="not_applicable"),
            },
        }

    def extract_regions(**kwargs: object) -> dict[int, object]:
        return {1: {"schema_version": 2, "mode": "roi",
                    "details": {"label": 2 if fault == "wrong_label" else 1},
                    "features": {"minus": "-Infinity", "undefined": "NaN"}}}


    radiomics = ModuleType("mlxradiomics.medmlx")
    radiomics.__dict__.update(run=extract_radiomics, extract_regions=extract_regions)
    totalseg = ModuleType("totalsegmentator_mlx.medmlx")
    totalseg.__dict__["run"] = segment
    monkeypatch.setitem(sys.modules, "mlxradiomics.medmlx", radiomics)
    monkeypatch.setitem(sys.modules, "totalsegmentator_mlx.medmlx", totalseg)


def test_empty_worker_control_dir_does_not_stage_in_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MEDMLX_WORKER_CONTROL_DIR", "")
    staged_dirs: list[Path] = []
    _install_fake_providers(monkeypatch, on_segment=staged_dirs.append)

    run(image_path=tmp_path / "ct.nii.gz", structure="liver", output_dir=tmp_path / "out")

    assert len(staged_dirs) == 1
    assert not staged_dirs[0].is_relative_to(cwd.resolve())
    assert list(cwd.iterdir()) == []


def test_cross_volume_publish_copies_via_hidden_sibling_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_providers(monkeypatch)
    real_rename = os.rename
    calls = 0

    def rename_exdev_once(
        src: str | os.PathLike[str], dst: str | os.PathLike[str],
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", rename_exdev_once)
    destination = tmp_path / "out"
    result = run(image_path=tmp_path / "ct.nii.gz", structure="liver", output_dir=destination)

    assert calls == 2
    assert result["outputs"] == {
        "mask": str(destination / "mask.nii.gz"),
        "features": str(destination / "features.json"),
        "features_table": str(destination / "features.csv"),
    }
    assert (destination / "mask.nii.gz").is_file()
    assert json.loads((destination / "features.json").read_text(encoding="utf-8")) == {
        "features": {"Mean": 1.0},
    }
    assert not any(child.name.startswith(".segment-radiomics-") for child in tmp_path.iterdir())


@pytest.mark.parametrize(("fault", "message"), [
    ("missing_table", "features_table"), ("wrong_label", "label"),
    ("shifted", "Grid mismatch"), ("removed_mask", "mask"),
])
def test_invalid_provider_result_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str,
) -> None:
    _install_fake_providers(monkeypatch, fault=fault)
    with pytest.raises((ValueError, ModelExecutionError), match=message):
        run(image_path=tmp_path / "ct.nii.gz", output_dir=tmp_path / "out",
            structure=["liver"] if fault == "wrong_label" else "liver")
    assert not (tmp_path / "out").exists()


def test_numeric_feature_cells_preserve_nonfinite_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_providers(monkeypatch)
    out = tmp_path / "out"
    run(image_path=tmp_path / "ct.nii.gz", structure=["liver"], case_id="-42", output_dir=out)
    with (out / "features.csv").open(newline="") as f:
        row, = csv.DictReader(f)
    assert row["case_id"] == "'-42"
    assert float(row["minus"]) == -math.inf and math.isnan(float(row["undefined"]))


def test_missing_multi_region_interface_stops_before_segmentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages: list[Path] = []
    _install_fake_providers(monkeypatch, on_segment=stages.append)
    monkeypatch.delattr(sys.modules["mlxradiomics.medmlx"], "extract_regions")
    with pytest.raises(InvalidInputError, match="mlxradiomics"):
        run(image_path=tmp_path / "ct.nii.gz", structure=["liver"], output_dir=tmp_path / "out")
    assert not stages and not (tmp_path / "out").exists()
