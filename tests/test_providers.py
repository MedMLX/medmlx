"""Installed provider contracts, plus supervised runs for supplied reference cases.

Use MEDMLX_PROVIDER_CASES to supply a JSON object keyed by model ID. Each value
has "arguments" (without output_dir), expected "roles" and optional "masks"
keyed by role, containing reference, labels, grid_of, and optional foreground
(bool), min_voxels and max_voxels (mapping label ID strings to voxel counts).
A list of cases for one model exercises distinct inputs in a single prepared
worker. Input paths are relative to the manifest. Outputs and worker state stay
in pytest's tmp_path. Set MEDMLX_REQUIRED_CASES to a comma-separated list of
model IDs to fail instead of skipping when the manifest or any required case is
missing.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
import pytest
from medmlx_core.declarations import EstimateImage, InputOption
from medmlx_core.testing import MaskFixture, assert_provider_outputs
from medmlx_core.volumes import read_volume
from numpy.typing import NDArray

import medmlx
from medmlx import inputs, provenance, registry, validation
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


def test_candidate_checkpoint_coverage() -> None:
    """Every installed named nnU-Net entry has exactly one offline reference."""
    if not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Compare matching candidate wheels only")
    try:
        provider = distribution("nnunet-mlx")
    except PackageNotFoundError:
        pytest.skip("nnunet-mlx is outside this provider selection")
    expected = {ep.name for ep in provider.entry_points.select(group="medmlx.models")}
    expected.remove("nnunet")  # The generic folder runner takes a user-supplied checkpoint.
    rows = medmlx.list_checkpoints()["checkpoints"]
    assert sorted(row["model_id"] for row in rows) == sorted(expected)
    assert all(row["runner_installed"] for row in rows)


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
    assert spec.validate_arguments, f"{spec.id} {spec.version} has no preflight validator"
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
        preparation, case = _split(spec, example)
        operation = registry.case_signature(spec)
        if operation is not None:
            if spec.id == "lesiondiffusion" and "lesion_mask_path" in operation.parameters:
                # Prepared draws reuse a supplied lesion. The one-shot example generates it.
                case.pop("bbox_size_mm", None)
                case["lesion_mask_path"] = "lesion.nii.gz"
            operation.bind(**case)
            registry.validate_prepared(spec, preparation, case)
            close = registry.operation_signature(spec.cohort, "close")
            assert close is not None
            close.bind()


class _Mask(TypedDict):
    reference: str
    labels: dict[str, str]
    grid_of: str | None
    foreground: NotRequired[bool]
    min_voxels: NotRequired[dict[str, int]]
    max_voxels: NotRequired[dict[str, int]]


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


def _parse_voxel_bounds(
    raw: Mapping[str, int], *, allowed: set[int], field: str, context: str, role: str,
) -> dict[int, int]:
    """Validate per-label voxel count bounds from a JSON provider case manifest."""
    bounds: dict[int, int] = {}
    for key, limit in raw.items():
        label_id = int(key)
        assert label_id in allowed, (
            f"{context}: {role} {field} label {label_id} not in {sorted(allowed)}"
        )
        raw_limit: object = limit
        assert not isinstance(raw_limit, bool) and isinstance(raw_limit, int) and raw_limit >= 0, (
            f"{context}: {role} {field}[{key!r}] must be a non-negative int, got {raw_limit!r}"
        )
        bounds[label_id] = raw_limit
    return bounds


def _assert_mask_expectations(
    specs: Mapping[str, _Mask],
    paths: Mapping[str, Path],
    *,
    context: str,
) -> None:
    """Assert optional per-mask foreground presence and per-label voxel bounds."""
    for role, spec in specs.items():
        min_raw = spec.get("min_voxels")
        max_raw = spec.get("max_voxels")
        if "foreground" not in spec and min_raw is None and max_raw is None:
            continue
        parsed_labels = {int(k) for k in spec["labels"]}
        allowed = {0, *parsed_labels} if parsed_labels else {0, 1}
        min_bounds = (
            _parse_voxel_bounds(
                min_raw, allowed=allowed, field="min_voxels", context=context, role=role,
            )
            if min_raw is not None
            else {}
        )
        max_bounds = (
            _parse_voxel_bounds(
                max_raw, allowed=allowed, field="max_voxels", context=context, role=role,
            )
            if max_raw is not None
            else {}
        )
        for label_id in min_bounds.keys() & max_bounds.keys():
            assert min_bounds[label_id] <= max_bounds[label_id], (
                f"{context}: {role} label {label_id} min_voxels {min_bounds[label_id]} "
                f"> max_voxels {max_bounds[label_id]}"
            )
        array = _read_mask(paths[role])
        if "foreground" in spec:
            raw_foreground: object = spec["foreground"]
            assert isinstance(raw_foreground, bool), (
                f"{context}: {role} foreground must be a bool, got {raw_foreground!r}"
            )
            foreground_voxels = int(np.count_nonzero(array))
            if raw_foreground:
                assert foreground_voxels > 0, (
                    f"{context}: {role} expected foreground voxels, got empty mask"
                )
            else:
                assert foreground_voxels == 0, (
                    f"{context}: {role} expected empty mask, got {foreground_voxels} foreground"
                )
        for label_id, minimum in min_bounds.items():
            count = int(np.count_nonzero(array == label_id))
            assert count >= minimum, (
                f"{context}: {role} label {label_id} had {count} voxels < min {minimum}"
            )
        for label_id, maximum in max_bounds.items():
            count = int(np.count_nonzero(array == label_id))
            assert count <= maximum, (
                f"{context}: {role} label {label_id} had {count} voxels > max {maximum}"
            )


def test_mask_expectations(tmp_path: Path) -> None:
    """Positive, negative and legacy mask specs should enforce foreground and voxel bounds."""
    positive_path = tmp_path / "positive.npy"
    negative_path = tmp_path / "negative.npy"
    binary_path = tmp_path / "binary.npy"
    positive = np.zeros((4, 4, 4), dtype=np.uint8)
    positive[0:2, 0:2, 0:2] = 1
    positive[2:4, 0:1, 0:2] = 2
    binary = (positive == 1).astype(np.uint8)
    np.save(positive_path, positive)
    np.save(negative_path, np.zeros((4, 4, 4), dtype=np.uint8))
    np.save(binary_path, binary)

    def mask_spec(
        *,
        labels: dict[str, str] | None = None,
        foreground: bool | None = None,
        min_voxels: dict[str, int] | None = None,
        max_voxels: dict[str, int] | None = None,
    ) -> _Mask:
        spec: _Mask = {
            "reference": "image.nii.gz",
            "labels": {"1": "organ", "2": "lesion"} if labels is None else labels,
            "grid_of": "image_path",
        }
        if foreground is not None:
            spec["foreground"] = foreground
        if min_voxels is not None:
            spec["min_voxels"] = min_voxels
        if max_voxels is not None:
            spec["max_voxels"] = max_voxels
        return spec

    # Legacy manifests without foreground or voxel bounds remain valid.
    legacy = mask_spec()
    _assert_mask_expectations({"mask": legacy}, {"mask": positive_path}, context="legacy-pos")
    _assert_mask_expectations({"mask": legacy}, {"mask": negative_path}, context="legacy-neg")

    positive_spec = mask_spec(
        foreground=True, min_voxels={"1": 8, "2": 4}, max_voxels={"1": 8, "2": 4},
    )
    _assert_mask_expectations({"mask": positive_spec}, {"mask": positive_path}, context="pos-ok")
    with pytest.raises(AssertionError, match="expected foreground"):
        _assert_mask_expectations(
            {"mask": positive_spec}, {"mask": negative_path}, context="pos-empty",
        )
    with pytest.raises(AssertionError, match="label 2 had 4 voxels < min 5"):
        _assert_mask_expectations(
            {"mask": mask_spec(min_voxels={"2": 5})},
            {"mask": positive_path},
            context="pos-below-min",
        )
    with pytest.raises(AssertionError, match="label 1 had 8 voxels > max 7"):
        _assert_mask_expectations(
            {"mask": mask_spec(max_voxels={"1": 7})},
            {"mask": positive_path},
            context="pos-above-max",
        )

    negative_spec = mask_spec(foreground=False, max_voxels={"1": 0, "2": 0})
    _assert_mask_expectations({"mask": negative_spec}, {"mask": negative_path}, context="neg-ok")
    with pytest.raises(AssertionError, match="expected empty mask"):
        _assert_mask_expectations(
            {"mask": negative_spec}, {"mask": positive_path}, context="neg-nonempty",
        )

    binary_spec = mask_spec(labels={}, foreground=True, min_voxels={"1": 8}, max_voxels={"1": 8})
    _assert_mask_expectations({"mask": binary_spec}, {"mask": binary_path}, context="binary-ok")

    with pytest.raises(AssertionError, match="not in"):
        _assert_mask_expectations(
            {"mask": mask_spec(max_voxels={"9": 0})},
            {"mask": negative_path},
            context="unknown-label",
        )
    with pytest.raises(AssertionError, match="min_voxels 5 > max_voxels 4"):
        _assert_mask_expectations(
            {"mask": mask_spec(min_voxels={"1": 5}, max_voxels={"1": 4})},
            {"mask": positive_path},
            context="inverted-bounds",
        )


def _run_identity(
    spec: registry.ModelSpec, result: Mapping[str, object],
) -> dict[str, object]:
    """Compare semantic outputs and loaded model identity, excluding paths and timing."""
    details = result.get("details")
    return {
        "artifacts": result.get("artifacts"),
        "provider": provenance.provider(spec.package, spec.version, {}, result=result),
        "workflow": (
            cast(Mapping[str, object], details).get("provenance")
            if isinstance(details, Mapping) else None
        ),
    }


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
        checks: list[tuple[
            _Case, dict[str, MaskFixture], dict[str, Path], dict[str, object],
        ]] = []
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
            _assert_mask_expectations(
                fixture.get("masks", {}), paths, context=f"{name} cold run {index}",
            )
            checks.append((fixture, masks, paths, _run_identity(spec, result.result)))
        if not spec.cohort:
            continue
        preparation, _ = _split(spec, fixtures[0]["arguments"])
        with medmlx.open_session(name, root=root, preparation=preparation) as session:
            for index, (fixture, masks, paths, identity) in enumerate([*checks, checks[0]]):
                setup, case = _split(spec, fixture["arguments"])
                assert setup == preparation, f"{name} needs the same weights and loader options"
                submitted = session.submit(output_dir=str(tmp_path / name / str(index)), **case)
                assert submitted.ok and isinstance(submitted.result, dict), submitted.error
                warm = assert_provider_outputs(
                    submitted.result, roles=fixture["roles"], masks=masks, root=root,
                )
                assert _run_identity(spec, submitted.result) == identity, (
                    f"{name} warm run {index} changed artifacts or provenance"
                )
                warm_paths = {role: root / path for role, path in warm.paths.items()}
                _assert_mask_expectations(
                    fixture.get("masks", {}), warm_paths, context=f"{name} warm run {index}",
                )
                for role, path in paths.items():
                    candidate = warm_paths[role]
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
    ("biomedparse-v2", {"prompt_batch_size": 0}),
    ("biomedparse-v2", {"slice_batch_size": 0}),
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
    spec = registry.discover().models.get(model)
    if spec is None:
        pytest.skip(f"{model} is not installed")
    assert spec.validate_arguments
    example = {**(spec.example() or {}), key: "dicom/series"}
    registry.resolve(spec.validate_arguments)(**example)


def test_siam_preparation_and_zoom_are_validated_together() -> None:
    """The same provider check must reject incompatible direct and nested options."""
    siam = registry.discover().models.get("siam-v4")
    if siam is None:
        pytest.skip("SIAM v4 is not installed")
    if not siam.cohort or not siam.validate_arguments:
        if os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
            pytest.fail("SIAM v4 candidate must support prepared option validation")
        pytest.skip("Installed SIAM v4 lacks prepared option validation")
    measure = registry.get_model("measure")
    scan: dict[str, JsonValue] = {"image_path": "input.nii", "output_dir": "out"}
    options: dict[str, JsonValue] = {"zoom": 2, "zoom_highres_only": True}
    case = {**scan, "model_arguments": options}
    with pytest.raises(ValueError, match="zoom_highres_only") as direct:
        registry.validate_prepared(siam, {"lowres": True}, {**scan, **options})
    with pytest.raises(ValueError) as nested:
        registry.validate_prepared(
            measure, {"model_id": siam.id, "preparation_arguments": {"lowres": True}}, case,
        )
    assert str(nested.value) == str(direct.value)
    registry.validate_prepared(siam, {"lowres": False}, {**scan, **options})
    registry.validate_prepared(
        measure, {"model_id": siam.id, "preparation_arguments": {"lowres": False}}, case,
    )


def test_siam_requires_the_requested_subset_in_an_explicit_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local weights path must not fall back to downloading missing region files."""
    spec = registry.discover().models.get("siam-v4")
    if spec is None:
        pytest.skip("SIAM v4 is not installed")
    import nibabel as nib

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    (tmp_path / "weights").mkdir()
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), tmp_path / "head.nii")
    check = medmlx.check_run(
        "siam-v4", root=tmp_path, image_path="head.nii", weights_path="weights",
        regions="Head", output_dir="out",
    )
    assert check["weights"]["source"] == "argument"
    assert check["weights"]["path"] == str((tmp_path / "weights").resolve())
    assert check["run_ready"] is False
    reason = check["reason"] or ""
    if spec.missing_cached_files:
        assert check["weights"].get("missing_files")
        assert "incomplete" in reason
    else:
        assert "missing_files" not in check["weights"]
        assert "Cannot verify" in reason
        assert "upgrade" in reason.lower()
        assert (spec.package or "nnunet-mlx") in reason
        assert "empty" in reason
        (tmp_path / "weights/config.json").write_text("{}")
        unverified = medmlx.check_run(
            "siam-v4", root=tmp_path, image_path="head.nii", weights_path="weights",
            regions="Head", output_dir="out",
        )
        assert unverified["run_ready"] is None
        assert "Cannot verify" in (unverified["reason"] or "")


def test_measure_preset_respects_explicit_subset() -> None:
    from medmlx.workflows import measure
    from medmlx.workflows.measure_presets import PRESETS

    if "totalsegmentator" not in registry.discover().models:
        pytest.skip("TotalSegmentator is not installed")
    for preset in ("liver", "spleen", "kidneys"):
        defaults = PRESETS[preset]
        label = defaults.default_classes[0]
        plan = measure.validate_arguments(
            image_path="scan.nii", output_dir="out", preset=preset,
            model_arguments={"roi_subset": [label]},
        )
        assert plan and plan.effective["classes"] is None
        assert plan.effective["roi_subset"] == [label]
        plan = measure.validate_arguments(
            image_path="scan.nii", output_dir="out", preset=preset,
            model_arguments={"roi_subset": None},
        )
        assert plan and plan.effective["classes"] == list(defaults.default_classes)
        with pytest.raises(ValueError, match="roi_subset"):
            measure.validate_arguments(
                image_path="scan.nii", output_dir="out", preset=preset, classes=label,
                model_arguments={"roi_subset": [label]},
            )


def test_installed_ctmr_never_selects_mri_body_on_ct() -> None:
    """Installed mlx-segment-ct must reject unsafe CT defaults and accept explicit CT_BODY."""
    spec = registry.discover().models.get("mlx-segment-ctmr")
    if spec is None:
        pytest.skip("mlx-segment-ct is not installed")
    assert spec.input_requirements is not None
    options = cast(list[InputOption], json.loads(spec.input_requirements))
    has_mode_arguments = any("modality" in option.get("arguments", {}) for option in options)
    if has_mode_arguments:
        assert inputs.dicom_mode(options, "CT", {}, model_id=spec.id) == {"modality": "CT_BODY"}
    else:
        with pytest.raises(ValueError, match="CT_BODY"):
            inputs.dicom_mode(options, "CT", {}, model_id=spec.id)
    assert inputs.dicom_mode(
        options, "CT", {"modality": "CT_BODY"}, model_id=spec.id,
    ) == {"modality": "CT_BODY"}
    assert inputs.dicom_mode(options, "CT", {"classes": "liver"}, model_id=spec.id) == {}
    with pytest.raises(ValueError, match="conflict"):
        inputs.dicom_mode(options, "CT", {"modality": "MRI_BODY"}, model_id=spec.id)


def test_estimator_controls() -> None:
    """Worker batch size, spacing and cropping should affect the relevant working sets."""
    if not os.environ.get("MEDMLX_CHECK_DECLARATIONS"):
        pytest.skip("Requires current local runtime candidates")

    installed = registry.discover().models

    def budget(model: str, *, mm: float = 1.0, **overrides: JsonValue) -> int:
        spec = installed[model]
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

    checked = 0
    for model in ("totalsegmentator-body", "totalsegmentator-vertebrae-body"):
        if model in installed:
            assert budget(model) >= 2_650_000_000 + 8 * 512 * 512 * 320
            assert budget(model, mm=2.0) > budget(model)
            checked += 1
    if "totalsegmentator" in installed:
        liver = budget("totalsegmentator", mm=0.8, mode="coarse", classes=["liver"])
        assert liver < 1_400_000_000
        assert budget("totalsegmentator", mm=0.8, mode="coarse") > 5_000_000_000
        assert budget("totalsegmentator", mode="coarse", classes=["liver"]) > 5_000_000_000
        assert budget("totalsegmentator", mm=2.0) > budget("totalsegmentator")
        assert budget("totalsegmentator") > budget("totalsegmentator", mode="coarse")
        checked += 1
    if "musclemap" in installed:
        assert budget("musclemap", chunk_size=64) > budget("musclemap")
        checked += 1
    if "unest" in installed:
        assert budget("unest", sw_batch_size=8) > budget("unest", sw_batch_size=4)
        checked += 1
    if "synthseg" in installed:
        assert budget("synthseg") > budget("synthseg", crop=[128, 128, 128])
        checked += 1
    if "swin-unetr" in installed:
        assert budget("swin-unetr", mm=2.0) > budget("swin-unetr", mm=2.0, streaming=True)
        checked += 1
    if not checked:
        pytest.skip("None of the estimator control providers are installed")
