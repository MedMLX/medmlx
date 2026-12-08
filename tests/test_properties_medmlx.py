"""Property-based tests for MedMLX control-plane boundaries."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from medmlx import api, outputs, probe, registry
from medmlx.jobs import Jobs
from tests.conftest import BROKEN_MLX, USABLE_MLX, set_mlx


@settings(deadline=None)
@given(peak=st.sampled_from([float("nan"), float("inf"), float("-inf"), -0.1, 0.0]))
def test_registry_discovers_error_on_invalid_peak_memory(peak: float) -> None:
    with TemporaryDirectory() as tmp:
        site = Path(tmp)
        mod = site / "bad_peak_mod.py"
        mod.write_text(
            f"MODEL = {{'id': 'bad-peak', 'label': 'Bad', 'task': 'segmentation', "
            f"'run': 'bad_peak_mod:run', 'peak_memory_gb': float({str(peak)!r})}}\n"
            f"def run(): return {{}}\n",
            encoding="utf-8",
        )
        dist = site / "bad_peak-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text("Name: bad-peak\nVersion: 1.0\n", encoding="utf-8")
        (dist / "entry_points.txt").write_text(
            "[medmlx.models]\nbad-peak = bad_peak_mod:MODEL\n", encoding="utf-8"
        )
        sys.path.insert(0, str(site))
        try:
            registry.clear_cache()
            discovered = registry.discover()
            assert "bad-peak" not in discovered.models
            assert any(
                "bad-peak" in err["entry_point"] and "peak_memory_gb" in err["error"]
                for err in discovered.errors
            )
        finally:
            sys.path.remove(str(site))
            sys.modules.pop("bad_peak_mod", None)
            registry.clear_cache()


@given(bad_key=st.sampled_from(["-1", "٢", "1.5", "abc"]))
def test_registry_rejects_non_ascii_or_invalid_label_keys(bad_key: str) -> None:
    with TemporaryDirectory() as tmp:
        site = Path(tmp)
        mod = site / "bad_lbl_mod.py"
        mod.write_text(
            f"MODEL = {{'id': 'bad-lbl', 'label': 'Bad', 'task': 'segmentation', "
            f"'run': 'bad_lbl_mod:run', 'labels': {{{bad_key!r}: 'organ'}}}}\n"
            f"def run(): return {{}}\n",
            encoding="utf-8",
        )
        dist = site / "bad_lbl-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text("Name: bad-lbl\nVersion: 1.0\n", encoding="utf-8")
        (dist / "entry_points.txt").write_text(
            "[medmlx.models]\nbad-lbl = bad_lbl_mod:MODEL\n", encoding="utf-8"
        )
        sys.path.insert(0, str(site))
        try:
            registry.clear_cache()
            discovered = registry.discover()
            assert "bad-lbl" not in discovered.models
            assert any("bad-lbl" in err["entry_point"] for err in discovered.errors)
        finally:
            sys.path.remove(str(site))
            sys.modules.pop("bad_lbl_mod", None)
            registry.clear_cache()


def test_registry_rejects_duplicate_padded_label_keys() -> None:
    with TemporaryDirectory() as tmp:
        site = Path(tmp)
        mod = site / "dup_lbl_mod.py"
        mod.write_text(
            "MODEL = {'id': 'dup-lbl', 'label': 'Dup', 'task': 'segmentation', "
            "'run': 'dup_lbl_mod:run', 'labels': {'1': 'a', '01': 'b'}}\n"
            "def run(): return {}\n",
            encoding="utf-8",
        )
        dist = site / "dup_lbl-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text("Name: dup-lbl\nVersion: 1.0\n", encoding="utf-8")
        (dist / "entry_points.txt").write_text(
            "[medmlx.models]\ndup-lbl = dup_lbl_mod:MODEL\n", encoding="utf-8"
        )
        sys.path.insert(0, str(site))
        try:
            registry.clear_cache()
            discovered = registry.discover()
            assert "dup-lbl" not in discovered.models
            assert any("dup-lbl" in err["entry_point"] for err in discovered.errors)
        finally:
            sys.path.remove(str(site))
            sys.modules.pop("dup_lbl_mod", None)
            registry.clear_cache()


@given(header_bytes=st.binary(min_size=348, max_size=540))
def test_nifti_shape_rejects_arbitrary_non_nifti_bytes(header_bytes: bytes) -> None:
    if header_bytes[344:348] in (b"n+1\x00", b"ni1\x00") or header_bytes[4:8] in (
        b"n+2\x00",
        b"ni2\x00",
    ):
        return
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "not_nifti.nii"
        path.write_bytes(header_bytes)
        with pytest.raises(ValueError):
            api.nifti_shape(path)


@given(
    suffix=st.text(alphabet="abc123_-", min_size=1, max_size=8),
    ws=st.sampled_from(["", "  "]),
)
def test_paths_outside_catches_nested_sibling_and_whitespace_paths(
    suffix: str, ws: str
) -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspace"
        root.mkdir()
        sibling = f"{ws}{root}{suffix}/secret.nii.gz{ws}"
        outside = api.paths_outside(
            {"nested": [{"image_paths": [sibling]}]}, root=root
        )
        assert outside


def test_outputs_reject_1d_and_nonfinite_zoom_and_range() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        p1d = root / "one_d.nii"
        img1d = nib.Nifti1Image(np.array([1.0, 2.0, 3.0], dtype=np.float32), np.eye(4))
        img1d.to_filename(p1d)
        with pytest.raises(ValueError):
            outputs.summarize_output(p1d, root=root)

        pnan = root / "nan.nii"
        img_nan = nib.Nifti1Image(np.full((2, 2, 2), np.nan, dtype=np.float32), np.eye(4))
        img_nan.to_filename(pnan)
        assert outputs.summarize_output(pnan, root=root)["value_range"] is None

        pzero = root / "zero_zoom.nii"
        raw = bytearray(pnan.read_bytes())
        struct.pack_into("<f", raw, 88, float("nan"))  # pixdim[3], the slice spacing
        pzero.write_bytes(raw)
        with pytest.raises(ValueError, match="zoom"):
            outputs.summarize_output(pzero, root=root)
        with pytest.raises(ValueError, match="zoom"):
            outputs.preview_output(pzero, root=root)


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
