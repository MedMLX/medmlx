"""Declarations name their task's operation, and shared runners receive their model ID."""

from __future__ import annotations

from pathlib import Path

import pytest
from medmlx_core.declarations import ImageInput

import medmlx
from medmlx import api
from tests.conftest import add_distribution

_MODELS = '''
import types

def _segment(*, model, image_path, overwrite=False):
    return {"model": model, "image_path": image_path}

shared = types.SimpleNamespace(run=_segment)
FIRST = {"id": "shared-first", "label": "First", "task": "segmentation",
         "run": "fakemlx:shared.run", "requires_weights": False}
SECOND = dict(FIRST, id="shared-second", label="Second")
MISNAMED = {"id": "misnamed", "label": "Misnamed", "task": "segmentation",
            "run": "fakemlx:sleep", "requires_weights": False}
DEFAULTED = {"id": "defaulted", "label": "Defaulted", "task": "correspondence",
             "requires_weights": False}
'''


@pytest.fixture
def shared_site(model_site: Path) -> Path:
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _MODELS)
    add_distribution(model_site, "shared-mlx", (
        "[medmlx.models]\nshared-first = fakemlx:FIRST\nshared-second = fakemlx:SECOND\n"
        "misnamed = fakemlx:MISNAMED\ndefaulted = fakemlx:DEFAULTED\n"
    ))
    return model_site


def test_shared_runner_gets_each_declarations_id_and_hides_model(
    shared_site: Path, tmp_path: Path,
) -> None:
    names = [row["name"] for row in api.describe_model("shared-second")["parameters"]]
    assert names == ["image_path", "overwrite"]

    result = medmlx.run("shared-second", image_path="ct.nii.gz", root=tmp_path)
    assert result.result == {"model": "shared-second", "image_path": "ct.nii.gz"}
    with pytest.raises(ValueError, match="sets model itself"):
        medmlx.run("shared-first", image_path="ct.nii.gz", model="shared-second",
                   root=tmp_path)


def test_a_runner_not_named_for_its_task_is_a_discovery_error(shared_site: Path) -> None:
    listed = api.list_models()
    assert "misnamed" not in {model["id"] for model in listed["models"]}
    assert any("must name the package's run function, not sleep" in error["error"]
               for error in listed["discovery_errors"])
    original = [error.copy() for error in listed["discovery_errors"]]
    listed["discovery_errors"][0]["error"] = "edited by caller"
    assert api.list_models()["discovery_errors"] == original


def test_an_omitted_run_is_the_entry_point_modules_run(shared_site: Path) -> None:
    described = api.describe_model("defaulted")
    assert described["run"] == "fakemlx:run"
    assert [row["name"] for row in described["parameters"]] == [
        "image_path", "output_path", "level"]


def test_match_distinct_images_and_check_named_channels(model_site: Path, tmp_path: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
def phases(*, image_paths):
    return {}

THRESHOLD.update(task="workflow", run="fakemlx:phases", requires_weights=False,
                 input_requirements=[{"images": {
                     "image_paths.reference": {"modality": "CT"},
                     "image_paths.early": {"modality": "CT", "phase": "arterial"},
                 }, "same_grid": True}])
""")
    early: ImageInput = {"modality": "ct", "phase": "arterial"}
    late: ImageInput = {"modality": "CT", "phase": "venous"}
    assert not api.list_models(family="segment", available_inputs=[early])["models"]
    assert not api.list_models(family="segment", available_inputs=[late, late])["models"]
    for scans in ([early, late], [late, early]):
        result = api.list_models(family="segment", available_inputs=scans)
        assert [row["id"] for row in result["models"]] == ["threshold"]

    missing = api.check_run("threshold", image_paths={"reference": "a.nii"}, root=tmp_path)
    assert not missing["arguments_valid"] and missing["run_ready"] is False
    assert "early" in (missing["reason"] or "")
    extra = api.check_run(
        "threshold", image_paths={"reference": "a.nii", "early": "b.nii", "late": "c.nii"},
        root=tmp_path,
    )
    assert not extra["arguments_valid"] and "unexpected late" in (extra["reason"] or "")
    valid = api.check_run(
        "threshold", image_paths={"early": "b.nii", "reference": "a.nii"}, root=tmp_path,
    )
    assert valid["arguments_valid"] and valid["run_ready"] is False  # Files still missing.


def test_malformed_input_declaration_is_isolated(model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["input_requirements"] = [{"images": {"image_path": {"modality": "MRI", "seq": "t1"}}}]
""")
    listed = api.list_models(family="segment")
    assert "sleeper" in {row["id"] for row in listed["models"]}
    assert any("image_path.seq" in error["error"] for error in listed["discovery_errors"])
    with pytest.raises(ValueError, match="available_inputs"):
        api.list_models(available_inputs=[])


def test_optional_train_reference_is_discovered_without_warnings(model_site: Path) -> None:
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(
        module.read_text()
        + '\nTRAINABLE = {"id": "trainable", "label": "Trainable", "task": "segmentation",'
        ' "run": "fakemlx:run", "train": "fakemlx:train", "requires_weights": True}\n'
        'BAD_TRAIN = {"id": "bad-train", "label": "Bad", "task": "segmentation",'
        ' "run": "fakemlx:run", "train": "not_a_reference", "requires_weights": True}\n'
    )
    add_distribution(
        model_site,
        "train-mlx",
        "[medmlx.models]\ntrainable = fakemlx:TRAINABLE\nbad-train = fakemlx:BAD_TRAIN\n",
    )
    listed = api.list_models()
    assert not listed["discovery_warnings"]
    found = {model["id"]: model for model in listed["models"]}
    assert found["trainable"].get("train") == "fakemlx:train"
    assert "bad-train" not in found
    assert any(
        "field 'train' must be a 'module:attribute' reference" in error["error"]
        for error in listed["discovery_errors"]
    )
