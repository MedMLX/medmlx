"""Installed provider contracts, plus supervised runs for supplied reference cases.

Use MEDMLX_PROVIDER_CASES to supply a JSON object keyed by model ID. Each value
has "arguments" (without output_dir), expected "roles" and optional "masks"
keyed by role, containing reference, labels and grid_of. A list of cases for
one model exercises distinct inputs in a single prepared worker. Input paths are
relative to the manifest. Outputs and worker state stay in pytest's tmp_path.
Set MEDMLX_REQUIRED_CASES to a comma-separated list of model IDs to fail instead
of skipping when the manifest or any required case is missing.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
import pytest
from medmlx_core.declarations import EstimateImage
from medmlx_core.testing import MaskFixture, assert_provider_outputs
from medmlx_core.volumes import read_volume
from numpy.typing import NDArray

import medmlx
from medmlx import inputs, registry, validation
from medmlx.arguments import validate_options
from medmlx.payloads import JsonValue


def test_installed_discovery_is_isolated() -> None:
    """Catch providers missing from discovery and accelerator imports in the parent."""
    subprocess.run([sys.executable, "-I", "-c", """
import sys
from importlib.metadata import entry_points
from medmlx import registry
index = registry.discover()
assert not index.errors, index.errors
assert len(index.models) == len(entry_points(group='medmlx.models')) > 0
assert not {'mlx', 'torch', 'monai', 'tensorflow', 'jax'} & sys.modules.keys()
"""], check=True)


def test_lightweight_declarations() -> None:
    """Require provider candidates to load even on a host with no MLX installation."""
    if not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Enable when testing provider candidates directly")
    # Imports and preflight must also work outside the supervisor process.
    subprocess.run([sys.executable, "-c", """
import inspect
import sys
from importlib.metadata import entry_points
from medmlx import registry, validation
class Guard:
    def find_spec(self, name, *args):
        if name in {'mlx', 'torch', 'monai', 'tensorflow', 'jax'}:
            raise AssertionError(f'Provider preflight imported {name}')
sys.meta_path.insert(0, Guard())
for entry in entry_points(group='medmlx.models'):
    declaration = entry.load()
    if callable(declaration):
        declaration()
for spec in registry.discover().models.values():
    runner = registry.resolve(spec.run)
    arguments = registry.bound_arguments(spec, runner, spec.example())
    bound = inspect.signature(runner).bind(**arguments)
    bound.apply_defaults()
    registry.resolve(spec.validate_arguments)(**bound.arguments)
    validation.estimate_peak_bytes(spec, bound.arguments, [], {})
"""], check=True)


def _split(
    spec: registry.ModelSpec, arguments: dict[str, JsonValue],
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    assert spec.cohort
    loader = registry.resolve(spec.cohort)
    signature = inspect.signature(loader)
    preparation = {k: v for k, v in arguments.items() if k in signature.parameters}
    case = {k: v for k, v in arguments.items() if k not in preparation}
    signature.bind(**registry.bound_arguments(spec, loader, preparation))
    return preparation, case


@pytest.mark.parametrize("spec", list(registry.discover().models.values()), ids=lambda s: s.id)
def test_installed_contract(spec: registry.ModelSpec, tmp_path: Path) -> None:
    """Bind actual runner and loader examples without reading images or weights."""
    runner = registry.resolve(spec.run)
    signature = inspect.signature(runner)
    assert "root" not in signature.parameters
    example = spec.example()
    assert example is not None, f"Supply an example to check {spec.id} offline"
    bound = signature.bind(**registry.bound_arguments(spec, runner, example))
    validate_options(runner, bound)
    bound.apply_defaults()
    if spec.input_requirements:
        options = json.loads(spec.input_requirements)
        for option in options:
            for name in option["images"]:
                assert name.partition(".")[0] in signature.parameters
            assert option.get("arguments", {}).keys() <= signature.parameters.keys()
        if "image_paths" in bound.arguments:
            inputs.check_channels(options, bound.arguments["image_paths"])
    if os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        assert spec.validate_arguments, spec.id
    if spec.validate_arguments:
        registry.resolve(spec.validate_arguments)(**bound.arguments)
    if spec.estimate_peak_bytes:
        device: dict[str, object] = {"device_name": "Apple M5 Max"}
        estimate = validation.estimate_peak_bytes
        assert estimate(spec, bound.arguments, [], device) is None
        if spec.id in {"medgemma", "medgemma-2"}:
            # These estimates depend on the checkpoint, not the source image dimensions.
            family, gb = ("gemma3", 4.5) if spec.id == "medgemma" else ("gemma4", 6.6)
            (tmp_path / "config.json").write_text(json.dumps({"model_type": family}))
            checkpoint = {**bound.arguments, "weights_path": tmp_path}
            assert estimate(spec, checkpoint, [], device) == round(gb * 1e9)
        elif spec.input_requirements:
            keys = json.loads(spec.input_requirements)[0]["images"]
            headers: list[EstimateImage] = [
                {"shape": [192, 256, 256], "spacing_mm": [1.0, 1.0, 1.0], "parameter": k}
                for k in keys
            ]
            smaller = estimate(spec, bound.arguments, headers, device)
            for header in headers:
                header["shape"] = [1024, 1024, 750]
            larger = estimate(spec, bound.arguments, headers, device)
            if smaller is not None and larger is not None:
                assert larger >= smaller > 0
            if os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
                assert smaller and larger and larger > smaller, spec.id
    if spec.cohort:
        _, case = _split(spec, example)
        operation = registry.case_signature(spec)
        if operation is not None:
            if spec.id == "lesiondiffusion" and "lesion_mask_path" in operation.parameters:
                # Prepared draws reuse a supplied lesion. The one-shot example generates it.
                case.pop("bbox_size_mm", None)
                case["lesion_mask_path"] = "lesion.nii.gz"
            operation.bind(**case)
            close = registry.operation_signature(spec.cohort, "close")
            assert close is not None
            close.bind()


class _Mask(TypedDict):
    reference: str
    labels: dict[str, str]
    grid_of: str | None


class _Case(TypedDict):
    arguments: dict[str, JsonValue]
    roles: list[str]
    masks: NotRequired[dict[str, _Mask]]


def _read_mask(path: Path) -> NDArray[np.generic]:
    """Decode a fixture mask array from NIfTI, NumPy or raster image output."""
    if path.name.lower().endswith((".nii", ".nii.gz")):
        return read_volume(path, dtype=None).data
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    from PIL import Image

    with Image.open(path) as raster:
        assert getattr(raster, "n_frames", 1) == 1, "Use NumPy for mask stacks"
        return np.asarray(raster)


def test_provider_cases(tmp_path: Path) -> None:
    """Compare fresh runs with a shared worker, repeating its first input at the end."""
    required = {
        item.strip() for item in os.getenv("MEDMLX_REQUIRED_CASES", "").split(",") if item.strip()
    }
    filename = os.getenv("MEDMLX_PROVIDER_CASES")
    if not filename:
        assert not required, f"MEDMLX_PROVIDER_CASES is required for {sorted(required)}"
        pytest.skip("Supply reference inputs for model execution")
    manifest = Path(filename).resolve()
    assert manifest.is_file(), f"Missing provider case manifest: {manifest}"
    cases = cast(dict[str, _Case | list[_Case]], json.loads(manifest.read_text()))
    missing = required - cases.keys()
    assert not missing, f"Missing required provider cases: {sorted(missing)}"
    assert cases
    for name, entry in cases.items():
        spec = registry.get_model(name)
        fixtures = entry if isinstance(entry, list) else [entry]
        assert fixtures, f"No input for {name}"
        root = manifest.parent
        checks: list[tuple[_Case, dict[str, MaskFixture], dict[str, Path]]] = []
        for index, fixture in enumerate(fixtures):
            masks = {
                role: MaskFixture(
                    Path(item["reference"]), {int(k): v for k, v in item["labels"].items()},
                    item["grid_of"],
                )
                for role, item in fixture.get("masks", {}).items()
            }
            result = medmlx.run(
                name, root=root, output_dir=str(tmp_path / name / f"cold-{index}"),
                **fixture["arguments"],
            )
            assert isinstance(result.result, dict)
            cold = assert_provider_outputs(
                result.result, roles=fixture["roles"], masks=masks, root=root,
            )
            paths = {role: root / path for role, path in cold.paths.items()}
            checks.append((fixture, masks, paths))
        if not spec.cohort:
            continue
        preparation, _ = _split(spec, fixtures[0]["arguments"])
        with medmlx.open_session(name, root=root, preparation=preparation) as session:
            for index, (fixture, masks, paths) in enumerate([*checks, checks[0]]):
                setup, case = _split(spec, fixture["arguments"])
                assert setup == preparation, f"{name} needs the same weights and loader options"
                submitted = session.submit(output_dir=str(tmp_path / name / str(index)), **case)
                assert submitted.ok and isinstance(submitted.result, dict), submitted.error
                warm = assert_provider_outputs(
                    submitted.result, roles=fixture["roles"], masks=masks, root=root,
                )
                for role, path in paths.items():
                    candidate = root / warm.paths[role]
                    assert not path.samefile(candidate), f"{name} reused the cold {role} file"
                    if role in masks:
                        expected, actual = _read_mask(path), _read_mask(candidate)
                        assert actual.dtype == expected.dtype
                        assert np.array_equal(actual, expected), (
                            f"{name} {role} warm run {index} differed from cold run"
                        )
                    elif path.suffix == ".npy":
                        np.testing.assert_allclose(
                            np.load(candidate, allow_pickle=False),
                            np.load(path, allow_pickle=False),
                            rtol=1e-5, atol=1e-6, equal_nan=False,
                        )
        assert session.closed

@pytest.mark.parametrize(("model", "invalid"), [
    ("biomedclip", {"texts": [""]}),
    ("biomedparse-v2", {"prompt_batch_size": 0}),
    ("fdg-pet-ct", {"count_level": -1}),
    ("flexible-unet", {"overwrite": "false"}),
    ("flexray", {"threshold": 2.0}),
    ("lesiondiffusion", {"organ": "invalid"}),
    ("lung-nodule", {"precision": "invalid"}),
    ("medgemma", {"prompt": ""}),
    ("medgemma-2", {"max_new_tokens": 0}),
    ("medsam2", {"frame_index": -1}),
    ("merlin", {"input_path": "tensor.npy"}),
    ("merlin-five-year", {"metadata_path": None}),
    ("merlin-report", {"metadata_path": None}),
    ("merlin-text", {"text": []}),
    ("mlx-generate-ctmr-ct", {"ct_qc_max_attempts": 0}),
    ("mlx-generate-ctmr-mr", {"precision": "invalid"}),
    ("mlx-generate-ctmr-mr-brain", {"precision": "invalid"}),
    ("mlx-reason-ct", {"max_new_tokens": -1}),
    ("mlxradiomics", {"max_scratch_mib": -1}),
    ("segment-radiomics", {"case_id": " "}),
    ("multigradicon", {"fixed_modality": "invalid"}),
    ("unigradicon", {"moving_modality": "invalid"}),
    ("nninteractive", {"point_labels": None}),
    ("nninteractive", {"points_voxels": None, "point_labels": None,
                       "prompts": [{"scribble_path": "bad\x00.nii", "label": 1}]}),
    ("nninteractive", {"prompts": [{"point": [1, 2, 3], "label": 1}]}),
    ("nninteractive", {"points_voxels": None, "point_labels": None,
                       "prompts": [{"box": [[0, 1], [0, 2], [0, 3]], "label": 2}]}),
    ("radimagenet-resnet50", {"output_selection": "invalid"}),
    ("nnunet-liver", {"patch_size": 17}),
    ("nnunet-brats2021", {"fold": 19}),
    ("totalsegmentator", {"classes": ["unrecognized_structure"]}),
    ("totalsegmentator-mr", {"roi_subset": ["invalid_anatomy"]}),
    ("musclemap", {"chunk_size": -1}),
    ("synthseg", {"crop": [32, 64]}),
    ("unest", {"sw_batch_size": 0}),
    ("swin-unetr", {"sw_batch_size": -1}),
    ("segresnet-renal-cect", {"streaming": "true"}),
    ("mlx-segment-ct", {"point_labels": [1]}),
    ("reason-ct-tools", {"max_steps": 1}),
    ("reason-ct-tools", {"hu_window": [5, -5]}),
])
def test_provider_rejects_invalid_options(model: str, invalid: dict[str, JsonValue]) -> None:
    """Exercise providers directly so supervisor checks cannot hide a missing validator."""
    spec = registry.discover().models.get(model)
    if spec is None:
        pytest.skip(f"{model} is not installed")
    if not spec.validate_arguments and not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Earlier provider release without a validator")
    assert spec.validate_arguments
    runner = registry.resolve(spec.run)
    arguments = registry.bound_arguments(spec, runner, {**(spec.example() or {}), **invalid})
    bound = inspect.signature(runner).bind(**arguments)
    bound.apply_defaults()
    with pytest.raises(ValueError):
        registry.resolve(spec.validate_arguments)(**bound.arguments)


@pytest.mark.parametrize(("model", "key"), [
    ("biomedparse-v2", "image_path"),
    ("merlin", "input_path"),
    ("merlin-five-year", "input_path"),
    ("merlin-report", "input_path"),
])
def test_series_directory_preflight(model: str, key: str) -> None:
    """Directory conversion occurs after provider argument checks."""
    if not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Requires current local runtime candidates")
    spec = registry.get_model(model)
    assert spec.validate_arguments
    example = {**(spec.example() or {}), key: "dicom/series"}
    registry.resolve(spec.validate_arguments)(**example)


def test_estimator_controls() -> None:
    """Worker batch size, spacing and cropping should affect the relevant working sets."""
    if not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Requires current local runtime candidates")

    def budget(model: str, *, mm: float = 1.0, **overrides: JsonValue) -> int:
        spec = registry.get_model(model)
        runner = registry.resolve(spec.run)
        arguments = {**(spec.example() or {}), **overrides}
        bound = inspect.signature(runner).bind(**registry.bound_arguments(spec, runner, arguments))
        bound.apply_defaults()
        header: EstimateImage = {
            "shape": [512, 512, 320], "spacing_mm": [mm] * 3, "parameter": "image_path",
        }
        value = validation.estimate_peak_bytes(spec, bound.arguments, [header], {})
        assert value is not None
        return value

    for model in ("totalsegmentator-body", "totalsegmentator-vertebrae-body"):
        assert budget(model) >= 2_650_000_000 + 8 * 512 * 512 * 320
        assert budget(model, mm=2.0) > budget(model)
    liver = budget("totalsegmentator", mm=0.8, mode="coarse", classes=["liver"])
    assert liver < 1_200_000_000
    assert budget("totalsegmentator", mm=0.8, mode="coarse") > 5_000_000_000
    assert budget("totalsegmentator", mode="coarse", classes=["liver"]) > 5_000_000_000
    assert budget("musclemap", chunk_size=64) > budget("musclemap")
    assert budget("unest", sw_batch_size=8) > budget("unest", sw_batch_size=4)
    assert budget("synthseg") > budget("synthseg", crop=[128, 128, 128])
    assert budget("totalsegmentator", mm=2.0) > budget("totalsegmentator")
    assert budget("totalsegmentator") > budget("totalsegmentator", mode="coarse")
    assert budget("swin-unetr", mm=2.0) > budget("swin-unetr", mm=2.0, streaming=True)
