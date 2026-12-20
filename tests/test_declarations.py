"""Declarations name their task's operation, and shared runners receive their model ID."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from medmlx_core.declarations import ImageInput

import medmlx
from medmlx import api, registry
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


def test_shared_metadata_is_allowed_but_unknown_fields_still_warn(model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD.update(devices=["mlx"], tensor_contract={"schema_version": "example.tensor_contract.v1"},
                 future_field=True)
""")
    discovery = registry.discover()
    assert "threshold" in discovery.models
    assert [warning["warning"] for warning in discovery.warnings
            if warning["entry_point"] == "threshold = fakemlx:THRESHOLD"] == [
        "Ignored unknown field(s): future_field",
    ]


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


def test_curation_metadata_and_broken_providers(model_site: Path) -> None:
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(
        module.read_text()
        + '\nCURATED = {"id": "curated-primary", "label": "Curated", "task": "segmentation",'
        ' "run": "fakemlx:run", "requires_weights": False, "tier": "primary",'
        ' "species": "Mouse", "license": "Apache-2.0", "superseded_by": "threshold"}\n'
        'BAD_TIER = {"id": "bad-tier", "label": "BadTier", "task": "segmentation",'
        ' "run": "fakemlx:run", "tier": "gold"}\n'
    )
    add_distribution(
        model_site,
        "curated-mlx",
        "[medmlx.models]\ncurated-primary = fakemlx:CURATED\nbad-tier = fakemlx:BAD_TIER\n"
        "nnunet-broken-provider = missing_provider_module:MODEL\n",
    )
    registry.clear_cache()
    spec = registry.get_model("curated-primary")
    assert spec.license == "Apache-2.0"
    assert spec.effective_superseded_by() == "threshold"

    listed = api.list_models()
    found = {row["id"]: row for row in listed["models"]}
    assert found["curated-primary"].get("tier") == "primary"
    assert "threshold" not in {row["id"] for row in api.list_models(tier="specialist")["models"]}
    assert found["curated-primary"]["species"] == "mouse"
    assert "bad-tier" not in found
    assert any("field 'tier'" in err["error"] for err in listed["discovery_errors"])

    # An installed provider that fails to load reports its error, not an install command.
    for model_id, cause in (
        ("nnunet-broken-provider", "No module named 'missing_provider_module'"),
        ("bad-tier", "field 'tier' must be one of"),
    ):
        with pytest.raises(LookupError, match="installed but cannot be used") as failure:
            registry.get_model(model_id)
        assert cause in str(failure.value) and "uv pip install" not in str(failure.value)


def test_missing_model_installation_requires_an_exact_registration() -> None:
    empty = registry.Discovery({}, [])
    with pytest.raises(LookupError) as missing:
        empty.get_model("nnunet-btcv")
    assert "uv pip install nnunet-mlx" in str(missing.value)
    assert "medmlx[segment]" in str(missing.value)

    for unknown in ("nnunet-typo", "totalsegmentator-mrr", "medgemma-private"):
        with pytest.raises(LookupError) as typo:
            empty.get_model(unknown)
        assert "uv pip install" not in str(typo.value)


def test_misspelling_suggests_an_installed_model(model_site: Path) -> None:
    with pytest.raises(LookupError, match="Did you mean: threshold") as typo:
        registry.get_model("thresholdd")
    assert "uv pip install" not in str(typo.value)


def test_get_model_and_discover_agree_across_aliases_and_collisions(
    model_site: Path,
) -> None:
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(
        module.read_text()
        + '\nALIAS_TARGET = {"id": "alias-target", "label": "Alias", "task": "segmentation",'
        ' "run": "fakemlx:run", "requires_weights": False}\n'
        'MISMATCH = {"id": "actual-id", "label": "Mismatch", "task": "segmentation",'
        ' "run": "fakemlx:run", "requires_weights": False}\n'
        'DUP_A = {"id": "dup-model", "label": "Provider A", "task": "segmentation",'
        ' "run": "fakemlx:run", "requires_weights": False}\n'
        'DUP_B = dict(DUP_A, label="Provider B")\n'
    )
    add_distribution(
        model_site,
        "alias-mlx",
        "[medmlx.models]\nep_alias = fakemlx:ALIAS_TARGET\n"
        "wrong_ep = fakemlx:MISMATCH\nsleeper2 = fakemlx:SLEEPER\n"
        "dup-model = fakemlx:DUP_A\nlegacy-name = fakemlx:DUP_B\n",
    )
    # Two entry points declaring one id serve neither, even before full discovery ran.
    registry.clear_cache()
    with pytest.raises(LookupError, match="declared more than once"):
        registry.get_model("dup-model")
    disc = registry.discover()
    assert registry.get_model("alias-target") == disc.get_model("alias-target")
    assert registry.get_model("actual-id") == disc.get_model("actual-id")
    for missing_or_dup in ("wrong_ep", "sleeper", "sleeper2", "dup-model"):
        with pytest.raises(LookupError):
            disc.get_model(missing_or_dup)
        with pytest.raises(LookupError):
            registry.get_model(missing_or_dup)


def _count_probe_runs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    real_run = subprocess.run
    counts = [0]

    def counted_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        counts[0] += 1
        payload = kwargs["input"]
        timeout = kwargs["timeout"]
        assert isinstance(payload, str) and isinstance(timeout, float)
        assert kwargs["text"] is True
        return real_run(
            args,
            input=payload,
            capture_output=bool(kwargs["capture_output"]),
            text=True,
            timeout=timeout,
            check=bool(kwargs["check"]),
        )

    monkeypatch.setattr(registry.subprocess, "run", counted_run)
    return counts


def test_system_exit_declaration_is_isolated_in_single_probe(
    model_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (model_site / "exit_import.py").write_text("import sys\nsys.exit(2)\n")
    (model_site / "exit_callable.py").write_text("import sys\ndef model():\n    sys.exit(0)\n")
    add_distribution(
        model_site,
        "exit-mlx",
        "[medmlx.models]\nexit-import = exit_import:MODEL\nexit-callable = exit_callable:model\n",
    )
    counts = _count_probe_runs(monkeypatch)
    registry.clear_cache()
    discovery = registry.discover()
    assert counts[0] == 1
    assert {"threshold", "sleeper"} <= set(discovery.models)
    errors = {row["entry_point"]: row["error"] for row in discovery.errors}
    assert errors["exit-import = exit_import:MODEL"] == "SystemExit: 2"
    assert errors["exit-callable = exit_callable:model"] == "SystemExit: 0"
    assert "exit_import" not in sys.modules
    assert "exit_callable" not in sys.modules


def test_os_exit_declaration_is_isolated_without_importing_in_parent(model_site: Path) -> None:
    (model_site / "crash_nonzero.py").write_text(
        'import os, sys\nsys.stderr.write("native abort\\n")\nsys.stderr.flush()\nos._exit(3)\n'
    )
    (model_site / "crash_zero.py").write_text("import os\nos._exit(0)\n")
    (model_site / "good_extra.py").write_text(
        'MODEL = {"id": "good-extra", "label": "Good", "task": "workflow",'
        ' "run": "fakemlx:sleep"}\n'
    )
    add_distribution(
        model_site,
        "crash-mlx",
        "[medmlx.models]\ncrash-nonzero = crash_nonzero:MODEL\ncrash-zero = crash_zero:MODEL\n",
    )
    add_distribution(
        model_site, "good-extra-mlx", "[medmlx.models]\ngood-extra = good_extra:MODEL\n",
    )
    registry.clear_cache()
    discovery = registry.discover()
    assert {"threshold", "sleeper", "good-extra"} <= set(discovery.models)
    errors = {row["entry_point"]: row["error"] for row in discovery.errors}
    assert "code 3" in errors["crash-nonzero = crash_nonzero:MODEL"]
    assert "code 0" in errors["crash-zero = crash_zero:MODEL"]
    assert "crash_nonzero" not in sys.modules
    assert "crash_zero" not in sys.modules
    assert "good_extra" not in sys.modules


def test_bisection_preserves_duplicate_id_conflicts(model_site: Path) -> None:
    (model_site / "dup_a.py").write_text(
        'MODEL = {"id": "dup-model", "label": "A", "task": "workflow", "run": "fakemlx:sleep"}\n'
    )
    (model_site / "dup_b.py").write_text(
        'MODEL = {"id": "dup-model", "label": "B", "task": "workflow", "run": "fakemlx:sleep"}\n'
    )
    (model_site / "crash_mid.py").write_text("import os\nos._exit(4)\n")
    add_distribution(model_site, "a-dup", "[medmlx.models]\ndup-a = dup_a:MODEL\n")
    add_distribution(model_site, "b-crash", "[medmlx.models]\ncrash-mid = crash_mid:MODEL\n")
    add_distribution(model_site, "z-dup", "[medmlx.models]\ndup-b = dup_b:MODEL\n")
    registry.clear_cache()
    discovery = registry.discover()
    assert "dup-model" not in discovery.models
    assert "threshold" in discovery.models
    errors = {row["entry_point"]: row["error"] for row in discovery.errors}
    assert errors["dup-a = dup_a:MODEL"] == "Model id 'dup-model' is declared more than once"
    assert errors["dup-b = dup_b:MODEL"] == "Model id 'dup-model' is declared more than once"
    assert "code 4" in errors["crash-mid = crash_mid:MODEL"]


def test_cache_key_ignores_unrelated_directories_and_invalidates_on_entry_point_metadata(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_distribution(model_site, "removable-mlx", "[medmlx.models]\nfuture = fakemlx:FUTURE\n")
    (model_site / "added_mod.py").write_text(
        'ONE = {"id": "added-one", "label": "One", "task": "workflow", "run": "fakemlx:sleep"}\n'
        'TWO = {"id": "added-two", "label": "Two", "task": "workflow", "run": "fakemlx:sleep"}\n'
    )
    counts = _count_probe_runs(monkeypatch)
    registry.clear_cache()

    first = registry.discover()
    assert counts[0] == 1
    assert "future" in first.models
    assert "future" in registry.discover().models
    assert counts[0] == 1

    # Unrelated directories inside or added to sys.path must not retrigger discovery.
    (model_site / "unrelated_dir").mkdir()
    assert "future" in registry.discover().models
    assert counts[0] == 1

    extra_path = tmp_path / "extra_import_dir"
    extra_path.mkdir()
    monkeypatch.setattr(sys, "path", [str(extra_path), *sys.path])
    assert "future" in registry.discover().models
    assert counts[0] == 1

    # Adding, editing, or removing distribution entry-point metadata invalidates the cache.
    add_distribution(model_site, "added-mlx", "[medmlx.models]\none = added_mod:ONE\n")
    second = registry.discover()
    assert counts[0] == 2
    assert "added-one" in second.models

    entry_points_file = model_site / "added_mlx-1.2.3.dist-info" / "entry_points.txt"
    entry_points_file.write_text("[medmlx.models]\ntwo-model = added_mod:TWO\n")
    third = registry.discover()
    assert counts[0] == 3
    assert "added-two" in third.models
    assert "added-one" not in third.models

    shutil.rmtree(model_site / "removable_mlx-1.2.3.dist-info")
    fourth = registry.discover()
    assert counts[0] == 4
    assert "future" not in fourth.models
    assert "added-two" in fourth.models

    registry.clear_cache()
    registry.discover()
    assert counts[0] == 5
