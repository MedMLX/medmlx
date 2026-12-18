"""Prepared measurements validate all scans before opening the first network."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import medmlx
from medmlx.workflows.measure import MeasureSession
from tests.conftest import add_distribution

# A shared loader with a preparation-only setting and a per-case override.
_PROVIDER = """
from pathlib import Path
from shutil import copyfile

MODEL = {
    "id": "prepared-seg", "task": "segmentation", "label": "Prepared segmenter",
    "cohort": "prepared_seg:load_model", "validate_arguments": "prepared_seg:validate",
    "labels": {"1": "liver"},
}

def validate(*, model, coarse, refine, **_):
    if model != "prepared-seg":
        raise ValueError("wrong model")
    if coarse and refine:
        raise ValueError("coarse segmentation does not support refinement")

def run(*, model, image_path, output_dir, weights_path, coarse=False, refine=False):
    raise AssertionError("expected prepared execution")

class Prepared:
    def __init__(self, root):
        self.root = root

    def run(self, *, image_path, output_dir, refine=None):
        path = Path(output_dir) / "mask.nii"
        path.parent.mkdir()
        copyfile(image_path, path)
        if (self.root / "cancel").exists():
            raise KeyboardInterrupt
        return {"outputs": {"mask": str(path)}}

    def close(self):
        with (self.root / "events").open("a") as stream:
            stream.write("close ")

def load_model(*, model, weights_path, coarse=True, refine=False) -> Prepared:
    root = Path(weights_path)
    with (root / "events").open("a") as stream:
        stream.write(f"load:{model} ")
    if (root / "fail").exists():
        raise RuntimeError("weights unavailable")
    return Prepared(root)
"""


@pytest.fixture
def scan(model_site: Path, tmp_path: Path) -> Iterator[Path]:
    (model_site / "prepared_seg.py").write_text(_PROVIDER)
    add_distribution(
        model_site, "prepared-seg", "[medmlx.models]\nprepared-seg = prepared_seg:MODEL"
    )
    image = nib.Nifti1Image(np.ones((10, 10, 10), np.uint8), np.eye(4))
    image.header.set_xyzt_units("mm")
    path = tmp_path / "image.nii"
    nib.save(image, path)
    yield path
    sys.modules.pop("prepared_seg", None)


def test_mask_and_scan_alternation_reuses_one_segmenter(scan: Path, tmp_path: Path) -> None:
    events = tmp_path / "events"
    MeasureSession(model_id="prepared-seg", weights_path=tmp_path).close()
    with MeasureSession(
        preset="liver",
        model_id="prepared-seg",
        weights_path=tmp_path,
        preparation_arguments={"coarse": False, "refine": True},
    ) as session:
        session.run(mask_path=scan, preview=False, output_dir=tmp_path / "mask")
        with pytest.raises(ValueError, match="cannot switch"):
            session.run(image_path=scan, model_id="threshold", output_dir=tmp_path / "conflict")
        with pytest.raises(ValueError, match="coarse"):
            session.run(
                image_path=scan, model_arguments={"coarse": True}, output_dir=tmp_path / "x"
            )
        with pytest.raises(FileNotFoundError):
            session.run(image_path=tmp_path / "gone.nii", output_dir=tmp_path / "missing")
        assert not events.exists()
        session.run(image_path=scan, case_id="A", preview=False, output_dir=tmp_path / "A")
        session.run(mask_path=scan, preview=False, output_dir=tmp_path / "mask2")
        session.run(
            image_path=scan,
            case_id="B",
            preview=False,
            output_dir=tmp_path / "B",
            model_arguments={"refine": False},
        )
        assert events.read_text().split() == ["load:prepared-seg"]
    session.close()
    assert events.read_text().split() == ["load:prepared-seg", "close"]
    for name, refine in (("A", True), ("B", False)):
        report = json.loads((tmp_path / name / "measurements.json").read_text())
        assert report["case_id"] == name
        assert report["summary"]["liver_volume_ml"] == 1
        assert Path(report["source"]["mask_path"]).is_file()
        settings = report["provenance"]["providers"]["prepared-seg"]["parameters"]
        assert settings["coarse"] is False and settings["refine"] is refine


def test_late_invalid_options_prevent_all_loading(scan: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="coarse segmentation"):
        medmlx.start_cohort(
            "measure",
            root=tmp_path,
            batch_size=1,
            preparation={"model_id": "prepared-seg", "weights_path": str(tmp_path)},
            cases=[
                {"image_path": str(scan), "output_dir": "first"},
                {
                    "image_path": str(scan),
                    "output_dir": "last",
                    "model_arguments": {"refine": True},
                },
            ],
        )
    assert not (tmp_path / "events").exists()
    assert not (tmp_path / "first").exists()


def test_load_retry_and_interruption_release_resources(scan: Path, tmp_path: Path) -> None:
    fail = tmp_path / "fail"
    fail.touch()
    out = tmp_path / "result"
    with (
        pytest.raises(KeyboardInterrupt),
        MeasureSession(
            model_id="prepared-seg",
            weights_path=tmp_path,
        ) as session,
    ):
        with pytest.raises(RuntimeError, match="weights unavailable"):
            session.run(image_path=scan, output_dir=out)
        fail.unlink()
        (tmp_path / "cancel").touch()
        session.run(image_path=scan, output_dir=out)
    assert not out.exists() and not list(tmp_path.glob(".measure-*"))
    assert (tmp_path / "events").read_text().split() == [
        "load:prepared-seg",
        "load:prepared-seg",
        "close",
    ]


@pytest.mark.parametrize("nested", [False, True])
def test_missing_channel_in_later_case_stops_the_batch(
    model_site: Path, tmp_path: Path, nested: bool,
) -> None:
    (model_site / "paired.py").write_text("""
MODEL = dict(id="paired", label="Paired", task="segmentation",
             cohort="paired:load_model", requires_weights=False,
             input_requirements=[{"images": {
                 "image_paths.ct": {"modality": "CT"}, "image_paths.pet": {"modality": "PET"},
             }}])

def run(*, image_paths, output_dir):
    raise AssertionError("unexpected scan")

class Model:
    run = staticmethod(run)

def load_model() -> Model:
    raise AssertionError("unexpected loader")
""")
    add_distribution(model_site, "paired", "[medmlx.models]\npaired = paired:MODEL\n")
    try:
        with pytest.raises(ValueError, match=r"case 1.*missing pet"):
            medmlx.start_cohort(
                "measure" if nested else "paired", root=tmp_path,
                preparation={"model_id": "paired"} if nested else {},
                cases=[
                    {"image_paths": {"ct": "ct.nii", "pet": "pet.nii"}, "output_dir": "a"},
                    {"image_paths": {"ct": "ct.nii"}, "output_dir": "b"},
                ],
            )
    finally:
        sys.modules.pop("paired", None)
