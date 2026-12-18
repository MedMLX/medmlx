"""Decoded voxel IDs have the same meaning in every measurement entry point."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

import medmlx
from medmlx.payloads import JsonValue
from medmlx.workflows import measure
from tests.conftest import add_distribution

# Input files contain literal decoded voxels. Shadow the provider distribution
# in the test site so neither the workers nor the caller need weights.
_PROVIDER = """
from pathlib import Path
from shutil import copyfile

def declare(model, labels):
    return dict(id=model, label=model, task="segmentation", labels=labels,
                cohort="decoded:load_model", requires_weights=False)

kits21 = declare("nnunet-kits2021", {1: "kidney", 2: "kidney tumor", 3: "kidney cyst"})
kits23 = declare("nnunet-kits2023", {1: "kidney", 2: "kidney tumor", 3: "kidney cyst"})
lld = declare("nnunet-lld-mmri", {1: "liver lesion"})

def run(*, model, image_path, output_dir, legacy=False):
    if model == "nnunet-lld-mmri":
        labels = {1: "lesion" if legacy else "liver lesion"}
    else:
        raw = "cyst" if model == "nnunet-kits2021" else "masses"
        labels = {1: "kidney", 2: "kidney tumor", 3: raw if legacy else "kidney cyst"}
    target = Path(output_dir) / "mask.nii"
    target.parent.mkdir()
    copyfile(image_path, target)
    artifact = dict(kind="label_map", coordinate_space="image_physical", grid_of="image_path",
                    labels=[dict(value=k, name=v) for k,v in labels.items()])
    return {"outputs": {"mask": str(target)}, "artifacts": {"mask": artifact}}

class Prepared:
    def __init__(self, model):
        self.model = model

    def run(self, *, image_path, output_dir, legacy=False):
        return run(model=self.model, image_path=image_path, output_dir=output_dir, legacy=legacy)

    def close(self):
        pass

def load_model(*, model) -> Prepared:
    return Prepared(model)
"""


@pytest.fixture(autouse=True)
def decoded(model_site: Path) -> Iterator[None]:
    (model_site / "decoded.py").write_text(_PROVIDER)
    add_distribution(
        model_site, "nnunet-mlx",
        "[medmlx.models]\nnnunet-kits2021 = decoded:kits21\n"
        "nnunet-kits2023 = decoded:kits23\nnnunet-lld-mmri = decoded:lld\n",
    )
    yield
    sys.modules.pop("decoded", None)


@pytest.mark.parametrize("model", ["nnunet-kits2021", "nnunet-kits2023", "nnunet-lld-mmri"])
def test_named_measurement_round_trip(model: str, tmp_path: Path) -> None:
    kidney = model != "nnunet-lld-mmri"
    preset = "kidneys" if kidney else "liver"
    names = {1: "kidney", 3: "kidney cyst"} if kidney else {1: "liver lesion"}
    data = np.zeros((24, 14, 14), np.uint8)
    data[2:12, 2:12, 2:12] = 1
    if kidney:
        data[12:22, 2:12, 2:12] = 3
    affine = np.eye(4)
    affine[:3, 3] = [-11.5, 42, -4]
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    scan = tmp_path / "scan.nii"
    nib.save(image, scan)
    setup: dict[str, JsonValue] = {"model_id": model, "preset": preset}
    case: dict[str, JsonValue] = {"case_id": "scan-a", "image_path": str(scan), "preview": False}

    cold = medmlx.run("measure", root=tmp_path, output_dir="cold", **case, **setup)
    with medmlx.open_session("measure", root=tmp_path, preparation=setup) as session:
        warm = session.submit(output_dir="warm", **case)
    with medmlx.start_cohort(
        "measure", root=tmp_path, preparation=setup, csv_path="cases.csv",
        cases=[{**case, "output_dir": "cohort"}],
    ) as job:
        batch, = job.wait().cases
    assert warm.ok and batch.ok, (warm.error, batch.error)
    assert batch.case_id == "scan-a"

    summaries: list[object] = []
    for result in (cold, warm, batch):
        mask = Path(result.outputs["mask"])
        written = nib.load(mask)
        assert isinstance(written, nib.Nifti1Image)
        np.testing.assert_array_equal(np.asanyarray(written.dataobj), data)
        np.testing.assert_array_equal(written.affine, affine)
        assert written.header.get_xyzt_units()[0] == "mm"
        artifact = result.artifacts["mask"]
        assert artifact.get("grid_of") == "image_path"
        labels = {row["value"]: row["name"] for row in artifact.get("labels") or []}
        assert labels == ({**names, 2: "kidney tumor"} if kidney else names)

        reloaded = tmp_path / f"{mask.parent.name}-reloaded"
        measure.run(
            mask_path=mask, image_path=scan, case_id="scan-a", model_id=model, preset=preset,
            output_dir=reloaded, preview=False,
        )
        for folder in (mask.parent, reloaded):
            doc = json.loads((folder / "measurements.json").read_text())
            assert doc["case_id"] == "scan-a" and doc["source"]["model_id"] == model
            assert (tmp_path / doc["source"]["mask_path"]).resolve() == mask.resolve()
            assert doc["geometry"]["units"] == "mm" and doc["geometry"]["spacing_mm"] == [1, 1, 1]
            assert doc["provenance"]["transformations"]["affine_mm"] == affine.tolist()
            assert {row["label"]: row["name"] for row in doc["structures"]} == names
            with (folder / "measurements.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            assert {int(row["label"]): row["structure"] for row in rows} == names
            assert all(int(row["voxels"]) == 1000 and float(row["volume_ml"]) == 1 for row in rows)
            report = (folder / "report.txt").read_text()
            assert "scan-a" in report and "1.0 mL" in report
            assert ("laterality unavailable" if kidney else "Liver: n/a") in report
            summaries.append(doc["summary"])
        assert isinstance(result.details, dict)
        assert result.details["summary"] == summaries[-1]

    assert all(summary == summaries[0] for summary in summaries)
    summary = summaries[0]
    assert isinstance(summary, dict)
    with (tmp_path / "cases.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["case_id"] == "scan-a"
    if kidney:
        assert summary["total_kidney_volume_ml"] == 2 and summary["total_cyst_volume_ml"] == 1
        assert summary["right_kidney_ml"] is None and summary["left_kidney_ml"] is None
        assert float(row["details.summary.total_kidney_volume_ml"]) == 2
        assert row["details.summary.left_kidney_ml"] == ""
    else:
        assert summary["lesion_volume_ml"] == 1
        assert summary["liver_volume_ml"] is None and summary["tumor_burden_percent"] is None
        assert float(row["details.summary.lesion_volume_ml"]) == 1
        assert row["details.summary.tumor_burden_percent"] == ""


@pytest.mark.parametrize(("model", "raw", "corrected"), [
    ("nnunet-kits2021", "cyst", "renal cyst"),
    ("nnunet-kits2023", "masses", "renal cyst"),
    ("nnunet-lld-mmri", "lesion", "hepatic lesion"),
])
def test_training_name_requires_explicit_correction(
    tmp_path: Path, model: str, raw: str, corrected: str,
) -> None:
    liver = model == "nnunet-lld-mmri"
    value = 1 if liver else 3
    scan = tmp_path / "scan.nii"
    image = nib.Nifti1Image(np.full((10, 10, 10), value, np.uint8), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, scan)
    out = tmp_path / "out"
    with measure.MeasureSession(model_id=model, preset="liver" if liver else "kidneys") as session:
        with pytest.raises(InvalidInputError, match=raw):
            session.run(image_path=scan, output_dir=out, model_arguments={"legacy": True})
        assert not out.exists()
        session.run(image_path=scan, output_dir=out, model_arguments={"legacy": True},
                    labels={str(value): corrected}, preview=False)
    doc = json.loads((out / "measurements.json").read_text())
    assert doc["structures"][0]["name"] == corrected
    assert doc["summary"]["lesion_volume_ml" if liver else "total_cyst_volume_ml"] == 1


def test_saved_mask_requires_a_meaning_for_every_foreground_value(tmp_path: Path) -> None:
    mask = tmp_path / "mask.nii"
    image = nib.Nifti1Image(np.full((10, 10, 10), 8, np.uint8), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, mask)
    out = tmp_path / "scan"
    with pytest.raises(InvalidInputError, match=r"foreground values.*8"):
        measure.run(mask_path=mask, model_id="nnunet-kits2023", preset="kidneys",
                    output_dir=out, preview=False)
    assert not out.exists()
    measure.run(mask_path=mask, model_id="nnunet-kits2023", preset="kidneys",
                output_dir=out, labels={"8": "kidney cyst"}, preview=False)
    doc = json.loads((out / "measurements.json").read_text())
    assert doc["summary"]["total_cyst_volume_ml"] == 1


def test_checkpoint_distinguishes_changed_label_meanings(
    tmp_path: Path, model_site: Path,
) -> None:
    mask = tmp_path / "mask.nii"
    image = nib.Nifti1Image(np.ones((10, 10, 10), np.uint8), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, mask)

    def batch(resume: bool) -> None:
        with medmlx.start_cohort(
            "measure", root=tmp_path, checkpoint_dir="records", resume=resume,
            preparation={"model_id": "nnunet-kits2021", "preset": "kidneys"},
            cases=[{"mask_path": str(mask), "output_dir": "out", "preview": False}],
        ) as job:
            assert job.wait().cases[0].ok

    batch(False)
    batch(True)
    module = model_site / "decoded.py"
    module.write_text(module.read_text().replace('"kidney cyst"', '"changed anatomy"'))
    with pytest.raises(medmlx.ModelRunError, match="checkpoint mismatch in dependencies"):
        batch(True)
