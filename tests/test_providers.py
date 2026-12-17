"""Installed provider contracts, plus supervised runs for supplied reference cases.

Use MEDMLX_PROVIDER_CASES to supply a JSON object keyed by model ID. Each value
has "arguments" (without output_dir), expected "roles" and optional "masks"
keyed by role, containing reference, labels and grid_of. Input paths are
relative to the manifest. Outputs and worker state stay in pytest's tmp_path.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

import pytest
from medmlx_core.declarations import EstimateImage
from medmlx_core.testing import MaskFixture, assert_provider_outputs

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
    # Inspect declarations themselves, independent of the hub's process boundary.
    subprocess.run([sys.executable, "-c", """
import sys
from importlib.metadata import entry_points
class Guard:
    def find_spec(self, name, *args):
        if name in {'mlx', 'torch', 'monai', 'tensorflow', 'jax'}:
            raise AssertionError(f'{entry.name} imported {name}')
sys.meta_path.insert(0, Guard())
for entry in entry_points(group='medmlx.models'):
    declaration = entry.load()
    if callable(declaration):
        declaration()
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
def test_installed_contract(spec: registry.ModelSpec) -> None:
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
    if spec.validate_arguments:
        registry.resolve(spec.validate_arguments)(**bound.arguments)
    if spec.estimate_peak_bytes:
        device: dict[str, object] = {"device_name": "Apple M5 Max"}
        estimate = validation.estimate_peak_bytes
        assert estimate(spec, bound.arguments, [], device) is None
        if spec.input_requirements:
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
    masks: dict[str, _Mask]


def test_provider_cases(tmp_path: Path) -> None:
    """Run each supplied case cold and, for prepared providers, twice in the same worker."""
    filename = os.getenv("MEDMLX_PROVIDER_CASES")
    if not filename:
        pytest.skip("Supply reference inputs for model execution")
    manifest = Path(filename).resolve()
    cases = cast(dict[str, _Case], json.loads(manifest.read_text()))
    assert cases
    for name, fixture in cases.items():
        spec = registry.get_model(name)
        arguments = fixture["arguments"]
        masks = {
            role: MaskFixture(
                Path(item["reference"]), {int(k): v for k, v in item["labels"].items()},
                item["grid_of"],
            )
            for role, item in fixture.get("masks", {}).items()
        }
        result = medmlx.run(
            name, root=manifest.parent, output_dir=str(tmp_path / name / "single"), **arguments,
        )
        assert isinstance(result.result, dict)
        assert_provider_outputs(
            result.result, roles=fixture["roles"], masks=masks, root=manifest.parent,
        )
        if not spec.cohort:
            continue
        preparation, case = _split(spec, arguments)
        with medmlx.open_session(name, root=manifest.parent, preparation=preparation) as session:
            for index in range(2):
                submitted = session.submit(output_dir=str(tmp_path / name / str(index)), **case)
                assert submitted.ok and isinstance(submitted.result, dict), submitted.error
                assert_provider_outputs(
                    submitted.result, roles=fixture["roles"], masks=masks, root=manifest.parent,
                )
        assert session.closed

@pytest.mark.parametrize(("model", "invalid"), [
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

    assert budget("musclemap", chunk_size=64) > budget("musclemap")
    assert budget("unest", sw_batch_size=8) > budget("unest", sw_batch_size=4)
    assert budget("synthseg") > budget("synthseg", crop=[128, 128, 128])
    assert budget("totalsegmentator", mm=2.0) > budget("totalsegmentator")
    assert budget("totalsegmentator") > budget("totalsegmentator", mode="coarse")
    assert budget("swin-unetr", mm=2.0) > budget("swin-unetr", mm=2.0, streaming=True)
