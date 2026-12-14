"""Control-plane boundary tests for discovery, path confinement, outputs, jobs, and probes."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from medmlx import api, outputs, probe, registry
from medmlx.jobs import Jobs
from tests.conftest import BROKEN_MLX, USABLE_MLX, add_distribution, set_mlx


def _discover_declaration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    model_id: str,
    declaration_source: str,
) -> registry.Discovery:
    """Install one synthetic model declaration on ``sys.path`` and discover it."""
    (tmp_path / f"{module_name}.py").write_text(
        f"MODEL = {declaration_source}\ndef run(): return {{}}\n",
        encoding="utf-8",
    )
    add_distribution(tmp_path, model_id, f"[medmlx.models]\n{model_id} = {module_name}:MODEL\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    registry.clear_cache()
    try:
        return registry.discover()
    finally:
        sys.modules.pop(module_name, None)
        registry.clear_cache()


@pytest.mark.parametrize("peak", [float("nan"), float("inf"), float("-inf"), -0.1, 0.0])
def test_registry_discovers_error_on_invalid_peak_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peak: float,
) -> None:
    discovered = _discover_declaration(
        tmp_path,
        monkeypatch,
        "bad_peak_mod",
        "bad-peak",
        (
            "{'id': 'bad-peak', 'label': 'Bad', 'task': 'segmentation', "
            f"'run': 'bad_peak_mod:run', 'peak_memory_gb': float({str(peak)!r})}}"
        ),
    )
    assert "bad-peak" not in discovered.models
    assert any(
        "bad-peak" in err["entry_point"] and "peak_memory_gb" in err["error"]
        for err in discovered.errors
    )


@pytest.mark.parametrize(
    "labels_source",
    [
        "{'-1': 'organ'}",
        "{'٢': 'organ'}",
        "{'1.5': 'organ'}",
        "{'abc': 'organ'}",
        "{'1': 'a', '01': 'b'}",
    ],
    ids=["negative", "non-ascii-digit", "decimal", "alphabetic", "duplicate-padded"],
)
def test_registry_rejects_invalid_or_duplicate_label_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels_source: str,
) -> None:
    discovered = _discover_declaration(
        tmp_path,
        monkeypatch,
        "bad_lbl_mod",
        "bad-lbl",
        (
            "{'id': 'bad-lbl', 'label': 'Bad', 'task': 'segmentation', "
            f"'run': 'bad_lbl_mod:run', 'labels': {labels_source}}}"
        ),
    )
    assert "bad-lbl" not in discovered.models
    assert any("bad-lbl" in err["entry_point"] for err in discovered.errors)


def test_nifti_shape_rejects_non_nifti_and_invalid_dimensions(tmp_path: Path) -> None:
    non_nifti = tmp_path / "not_nifti.nii"
    non_nifti.write_bytes(b"\x00" * 348)
    with pytest.raises(ValueError, match="not a NIfTI"):
        api.nifti_shape(non_nifti)

    bad_dims = bytearray(348)
    struct.pack_into("<i", bad_dims, 0, 348)
    struct.pack_into("<8h", bad_dims, 40, 3, 4, 0, 4, 1, 1, 1, 1)
    bad_dims[344:348] = b"n+1\x00"
    invalid_path = tmp_path / "bad_dims.nii"
    invalid_path.write_bytes(bad_dims)
    with pytest.raises(ValueError, match="invalid NIfTI dimensions"):
        api.nifti_shape(invalid_path)


@pytest.mark.parametrize("ws", ["", "  "], ids=["plain", "whitespace-padded"])
def test_paths_outside_catches_nested_sibling_and_whitespace_paths(
    tmp_path: Path, ws: str,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    sibling = f"{ws}{root}-other/secret.nii.gz{ws}"
    outside = api.paths_outside({"nested": [{"image_paths": [sibling]}]}, root=root)
    assert outside


def test_outputs_reject_1d_and_nonfinite_zoom_and_range(tmp_path: Path) -> None:
    p1d = tmp_path / "one_d.nii"
    img1d = nib.Nifti1Image(np.array([1.0, 2.0, 3.0], dtype=np.float32), np.eye(4))
    img1d.to_filename(p1d)
    with pytest.raises(ValueError):
        outputs.summarize_output(p1d, root=tmp_path)

    pnan = tmp_path / "nan.nii"
    img_nan = nib.Nifti1Image(np.full((2, 2, 2), np.nan, dtype=np.float32), np.eye(4))
    img_nan.to_filename(pnan)
    assert outputs.summarize_output(pnan, root=tmp_path)["value_range"] is None

    pzero = tmp_path / "zero_zoom.nii"
    raw = bytearray(pnan.read_bytes())
    struct.pack_into("<f", raw, 88, float("nan"))  # pixdim[3], the slice spacing
    pzero.write_bytes(raw)
    with pytest.raises(ValueError, match="zoom"):
        outputs.summarize_output(pzero, root=tmp_path)
    with pytest.raises(ValueError, match="zoom"):
        outputs.preview_output(pzero, root=tmp_path)


def test_corrupt_response_json_marks_job_failed(
    tmp_path: Path, model_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_text = Path.read_text

    def read_packet(path: Path, encoding: str | None = None) -> str:
        if path.name == "response.json":
            return "{"
        return read_text(path, encoding=encoding)

    monkeypatch.setattr(Path, "read_text", read_packet)
    jobs = Jobs(tmp_path)
    try:
        job = jobs.start("sleeper", "fakemlx:sleep", {"seconds": 0}, holds_memory=False)
        payload = jobs.get(job.job_id, wait_seconds=10).to_payload()
        assert payload["exit_code"] == 0
        assert payload["state"] == "failed"
    finally:
        jobs.close()


def test_runtime_info_recovers_after_repair_and_isolates_device_info(model_site: Path) -> None:
    set_mlx(model_site, BROKEN_MLX)
    assert not probe.runtime_info()["mlx"]["usable"]
    set_mlx(model_site, USABLE_MLX)
    recovered = probe.runtime_info()["mlx"]
    assert recovered["usable"]
    device = recovered.get("device_info")
    assert device is not None
    device["device_name"] = "edited by caller"
    assert probe.runtime_info()["mlx"].get("device_info") == {"device_name": "Apple test GPU"}
