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

from medmlx import cohort, families
from medmlx.cohort_files import Record, export_csv
from medmlx.payloads import JsonValue
from medmlx.restricted import relative_values
from medmlx.workflows.segment_radiomics import load_model, run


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
) -> list[str]:
    """Install both providers and return the log of segmenter loads and closes."""
    log: list[str] = []

    def segment(*, output_dir: Path, **kwargs: object) -> dict[str, object]:
        output_dir.mkdir()
        if on_segment is not None:
            on_segment(output_dir)
        mask = output_dir / "mask.nii.gz"
        image = Path(str(kwargs["image_path"]))
        affine = np.eye(4)
        volume = np.ones((2, 3, 4), dtype=np.uint8)
        if not image.exists():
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
        output_dir = Path(output_dir)
        features = output_dir / "features.json"
        features.write_text('{"features": {"Mean": -1.0}}', encoding="utf-8")
        table = output_dir / "features.csv"
        if fault == "removed_mask":
            (output_dir / "mask.nii.gz").unlink()
        if fault != "missing_table":
            table.write_text("Mean\n-1.0\n", encoding="utf-8")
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

    class Segmenter:
        def __init__(self, *, weights_path: object = None) -> None:
            log.append(f"load {weights_path}")

        def run(self, *, output_dir: Path, image_path: Path, classes: list[str], mode: str,
                ) -> dict[str, object]:
            log.append(f"{classes} {mode}")
            return segment(output_dir=output_dir, image_path=image_path)

        def close(self) -> None:
            log.append("close")

    radiomics = ModuleType("mlxradiomics.medmlx")
    radiomics.__dict__.update(run=extract_radiomics, extract_regions=extract_regions)
    totalseg = ModuleType("totalsegmentator_mlx.medmlx")
    totalseg.__dict__.update(run=segment, load_model=Segmenter)
    monkeypatch.setitem(sys.modules, "mlxradiomics.medmlx", radiomics)
    monkeypatch.setitem(sys.modules, "totalsegmentator_mlx.medmlx", totalseg)
    return log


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
        "features": {"Mean": -1.0},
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


@pytest.mark.parametrize("interface", ["run", "extract_regions"])
def test_missing_radiomics_interface_stops_before_segmentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interface: str,
) -> None:
    stages: list[Path] = []
    _install_fake_providers(monkeypatch, on_segment=stages.append)
    monkeypatch.delattr(sys.modules["mlxradiomics.medmlx"], interface)
    with pytest.raises(InvalidInputError, match="mlxradiomics"):
        run(image_path=tmp_path / "ct.nii.gz", structure=["liver"], output_dir=tmp_path / "out")
    assert not stages and not (tmp_path / "out").exists()


def test_cohort_table_leaves_a_feature_missing_from_one_region_empty(tmp_path: Path) -> None:
    table, study = tmp_path / "features.csv", tmp_path / "study.csv"
    table.write_text("case_id,structure,label,Mean,Variance\na,liver,1,-1.5,\na,spleen,2,2,3\n")
    entry: dict[str, JsonValue] = {
        "index": 0, "ok": True, "result": {"outputs": {"features_table": str(table)}},
    }
    export_csv(study, "segment-radiomics", ["a"], [Record(entry, 1, 1.0)],
               directory=None, replace=False)
    with study.open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert {key: value for key, value in row.items() if key.startswith("features.")} == {
        "features.liver.Mean": "-1.5", "features.liver.Variance": "",
        "features.spleen.Mean": "2", "features.spleen.Variance": "3",
    }


def test_cohort_table_reads_a_folder_named_tilde_inside_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, worker = tmp_path / "home", tmp_path / "worker"
    for folder, value in ((home, "1"), (worker / "~", "2")):
        folder.mkdir(parents=True)
        (folder / "features.csv").write_text(f"Mean\n{value}\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(worker)
    entry = relative_values({"index": 0, "ok": True, "result": {
        "outputs": {"features_table": str(Path.cwd() / "~" / "features.csv")}}})
    export_csv(Path("study.csv"), "mlxradiomics", ["a"], [Record(entry, 1, 1.0)],
               directory=None, replace=False)
    with Path("study.csv").open(newline="") as stream:
        assert next(csv.DictReader(stream))["features.Mean"] == "2"


@pytest.mark.parametrize("structure", ["liver", ["liver"]])
def test_loaded_model_matches_single_runs_and_loads_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, structure: str | list[str],
) -> None:
    log = _install_fake_providers(monkeypatch)
    image = tmp_path / "ct.nii.gz"
    alone = run(
        image_path=image, structure=structure, output_dir=tmp_path / "alone", mode="fast",
        weights_path="weights",
    )
    with load_model(weights_path="weights") as model:
        for name in ("a", "b"):
            result = model.run(
                image_path=image, structure=structure, output_dir=tmp_path / name, mode="fast",
            )
            assert result["details"] == alone["details"]
            assert result["artifacts"] == alone["artifacts"]
            for file in ("features.json", "features.csv"):
                assert (tmp_path / name / file).read_bytes() == (
                    tmp_path / "alone" / file).read_bytes()
    assert log == ["load weights", *["['liver'] fast"] * 2, "close"]
    with pytest.raises(RuntimeError, match="closed"):
        model.run(image_path=image, structure=structure, output_dir=tmp_path / "late")


def test_cohort_writes_one_feature_row_per_case_and_refuses_mixed_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = _install_fake_providers(monkeypatch)
    versions = {"totalsegmentator-mlx": "1.0", "mlxradiomics": "1.0"}
    def installed(name: str) -> str:
        return versions.get(name, "0")

    monkeypatch.setattr(families, "installed_version", installed)
    monkeypatch.setenv("MEDMLX_WORKER_CONTROL_DIR", str(tmp_path))
    images = [tmp_path / f"{name}.nii.gz" for name in ("one", "several", "bad")]
    for image in images:
        nib.save(nib.Nifti1Image(np.ones((2, 3, 4), dtype=np.uint8), np.eye(4)), image)
    structures: list[JsonValue] = ["liver", ["liver"], "spleen"]
    cases: list[dict[str, JsonValue]] = [
        {"case_id": image.name[:-7], "image_path": str(image), "structure": structure,
         "output_dir": str(tmp_path / f"{image.name[:-7]}-out")}
        for image, structure in zip(images, structures, strict=True)
    ]

    def study(*, resume: bool) -> dict[str, JsonValue]:
        return cohort.run(
            prepare="medmlx.workflows.segment_radiomics:load_model", operation="run",
            preparation={}, cases=cases, model_id="segment-radiomics", version="1",
            output_checkpoint_dir=str(tmp_path / "state"),
            output_csv_path=str(tmp_path / "study.csv"), resume=resume,
        )

    result = study(resume=False)
    assert (result["succeeded"], result["failed"]) == (2, 1)
    assert (log.count("load None"), log.count("close")) == (1, 1)
    with (tmp_path / "study.csv").open(newline="") as stream:
        one, several, bad = csv.DictReader(stream)
    assert [row["case_id"] for row in (one, several, bad)] == ["one", "several", "bad"]
    assert one["features.Mean"] == "-1.0" and one["features.liver.minus"] == ""
    assert several["features.liver.minus"] == "-Infinity"
    assert several["features.liver.undefined"] == "NaN" and several["features.Mean"] == ""
    assert bad["status"] == "failed" and bad["features.Mean"] == ""

    table = (tmp_path / "study.csv").read_bytes()
    assert study(resume=True)["succeeded"] == 2
    assert (tmp_path / "study.csv").read_bytes() == table
    assert log.count("load None") == 1  # Finished cases never load the segmenter again.

    # A deleted file is restored beside its unchanged siblings; an edited one is refused.
    folder = tmp_path / "several-out"
    kept, lost = folder / "features.json", folder / "features.csv"
    before, content = kept.stat(), lost.read_bytes()
    lost.unlink()
    assert study(resume=True)["succeeded"] == 2
    assert lost.read_bytes() == content and kept.stat() == before
    lost.unlink()
    edited = kept.read_bytes()
    kept.write_text("{}")
    with pytest.raises(ValueError, match="Outputs changed"):
        study(resume=True)
    assert kept.read_text() == "{}" and not lost.exists()
    kept.write_bytes(edited)
    os.utime(kept, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert study(resume=True)["succeeded"] == 2 and lost.read_bytes() == content
    versions["mlxradiomics"] = "2.0"
    with pytest.raises(ValueError, match=r"[Cc]heckpoint|changed|differ"):
        study(resume=True)
