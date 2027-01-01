"""Public Python/CLI calls preserve worker failures and finite JSON arguments."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path
from time import time
from types import SimpleNamespace
from typing import cast

import huggingface_hub
import nibabel as nib
import numpy as np
import pytest
from huggingface_hub.utils import httpx
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core import _download_progress
from tqdm.auto import tqdm

import medmlx
from medmlx import api, cli, registry
from medmlx.cli import read_arguments
from medmlx.jobs import Jobs
from medmlx.payloads import JsonValue
from tests.conftest import add_distribution


def test_python_and_cli_execute_the_same_runner_and_report_failures(
    model_site: Path, tmp_path: Path,
) -> None:
    """Exercise real worker processes, relative paths and the CLI's JSON boundary."""
    (tmp_path / "image.json").write_text("[0.1, 0.7, 0.8]")
    arguments: dict[str, JsonValue] = {"image_path": "image.json", "output_path": "mask.json"}
    result = medmlx.run("threshold", **arguments, root=tmp_path)
    assert result.job["state"] == "completed"
    assert result.job["log_tail"] == ""  # This runner emits no diagnostics.
    assert result.result == {"output_path": "mask.json", "foreground": 2}
    assert json.loads((tmp_path / "mask.json").read_text()) == [False, True, True]
    (tmp_path / "arguments.json").write_text(json.dumps({**arguments, "level": 0.75}))
    command = [sys.executable, "-m", "medmlx", "run", "threshold",
               "--arguments", "arguments.json", "--root", str(tmp_path)]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["result"]["foreground"] == 1
    # Pairs are accepted on both sides of an option.
    inline = [sys.executable, "-m", "medmlx", "run", "threshold", "image_path=image.json",
              "--root", str(tmp_path), "output_path=mask.json", "level=0.75"]
    completed = subprocess.run(inline, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["result"]["foreground"] == 1
    with pytest.raises(medmlx.ModelRunError, match="failing: provider failure") as failure:
        medmlx.run("failing", message="provider failure", root=tmp_path)
    assert (failure.value.category, failure.value.hint, failure.value.state) == (
        "AssetNotReadyError", "Run medmlx setup failing", "failed")
    (tmp_path / "arguments.json").write_text('{"level": NaN}')
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert failed.returncode == 1


def test_preflight_and_start_reject_invalid_runner_options(
    model_site: Path, tmp_path: Path,
) -> None:
    """A runner annotation is checked before launch even without a provider validator."""
    (tmp_path / "image.json").write_text("[0.1]")
    arguments: dict[str, JsonValue] = {
        "image_path": "image.json", "output_path": "mask.json", "level": "bad",
    }
    check = medmlx.check_run("threshold", root=tmp_path, **arguments)
    assert check["arguments_valid"] is False
    assert "level must be a finite number" in (check["reason"] or "")
    with (
        pytest.raises(ValueError, match="level must be a finite number"),
        medmlx.start("threshold", root=tmp_path, **arguments),
    ):
        pytest.fail("An invalid request reached worker launch")


def test_training_worker_streams_progress_and_stops_cooperatively(
    model_site: Path, tmp_path: Path,
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD["train"] = "fakemlx:train"

def train(*, progress, stop_requested):
    import time
    progress(epoch=1)
    deadline = time.monotonic() + 10
    while not stop_requested():
        if time.monotonic() > deadline:
            raise TimeoutError("trainer did not receive a stop request")
        time.sleep(0.01)
    progress(stage="exporting")
    return {"status": "stopped"}
""")
    with medmlx.start_training("threshold", {}, root=tmp_path) as training:
        events = training.progress()
        assert next(events) == {"epoch": 1}
        training.request_stop()
        assert list(events) == [{"stage": "exporting"}]
        assert training.wait().result == {"status": "stopped"}


@pytest.mark.parametrize("text", ['{"x": [1e400]}', '{"x": NaN}', "[]", "{"])
def test_arguments_reject_nonfinite_values_nonobjects_and_bad_json(
    tmp_path: Path, text: str,
) -> None:
    path = tmp_path / "arguments.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_arguments(path)


@pytest.mark.parametrize(
    "pair", ["level=high", "level=nan", "levle=0.75", "level:=[1", "level", "image_path=a"],
)
def test_inline_arguments_reject_unknown_ill_typed_and_repeated_values(
    model_site: Path, pair: str,
) -> None:
    with pytest.raises(ValueError):
        cli.inline_arguments("threshold", [pair, "image_path=image.json"])


def test_inline_arguments_preserve_finite_values_with_lazy_return_annotation(
    model_site: Path,
) -> None:
    @given(level=st.floats(allow_nan=False, allow_infinity=False, width=64))
    @settings(max_examples=30, deadline=None)
    def check(level: float) -> None:
        arguments = cli.inline_arguments(
            "threshold", ["image_path=image=case.json", f"level={level!r}"],
        )
        assert arguments["image_path"] == "image=case.json"
        parsed = arguments["level"]
        assert isinstance(parsed, float) and parsed.hex() == level.hex()

    check()


@pytest.mark.parametrize(
    ("options", "total"),
    [(["threshold", "--progress"], 100), (["threshold", "--progress"], None),
     (["--all", "--progress"], 100), (["threshold"], 100)],
    ids=["known-total", "unknown-total", "all", "quiet"],
)
def test_setup_cli_emits_only_progress_json_on_stderr(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], options: list[str], total: int | None,
) -> None:
    """Use the real API and core downloader; only Hub IO is replaced."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(_download_progress, "monotonic", lambda: 0.0)
    model = registry.get_model("threshold")
    monkeypatch.setattr(registry, "discover", lambda: registry.Discovery({model.id: model}, []))

    class Hub:
        def model_info(self, repo: str, *, revision: str | None = None,
                       files_metadata: bool = False) -> SimpleNamespace:
            assert (repo, revision) == ("MedMLX/threshold", None)
            return SimpleNamespace(sha="a" * 40, siblings=[
                SimpleNamespace(rfilename="network.safetensors", size=None),
            ])

    def download(
        repo: str, *, local_dir: Path, tqdm_class: type[tqdm[object]], **_kwargs: object,
    ) -> str:
        bar = tqdm_class((), total=total, unit="B", desc="Reconstructing (incomplete total...)")
        bar.update(100)
        (local_dir / "network.safetensors").write_bytes(b"weights")
        record = local_dir / ".cache/huggingface/download/network.safetensors.metadata"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{'a' * 40}\netag\n{time()}\n")
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert cli.main(["setup", *options]) == 0
    captured = capsys.readouterr()
    arguments = {"weights_path": str(tmp_path / "cache" / "threshold")}
    if "--all" in options:
        assert json.loads(captured.out) == {
            "complete": True, "models": [{
                "model_id": "threshold", "arguments": arguments,
                "source_url": "https://huggingface.co/MedMLX/threshold", "revision": "a" * 40,
            }], "manual": [], "errors": [], "discovery_errors": [],
        }
    else:
        assert json.loads(captured.out) == arguments
    if "--progress" in options:
        lines = [json.loads(line) for line in captured.err.splitlines()]
        preparing = [{"message": "Preparing threshold · 1 of 1"}] if "--all" in options else []
        assert lines == [
            *preparing,
            {"message": "Downloading MedMLX/threshold…"},
            {"message": "Downloading MedMLX/threshold…", "model_id": "threshold",
             "bytes": 0, "total_bytes": total},
            {"message": "Downloading MedMLX/threshold…", "model_id": "threshold",
             "bytes": 100, "total_bytes": total},
            {"message": "Weights are available for threshold."},
        ]
    else:
        assert captured.err == ""


def test_cli_memory_cohort_summarize_preview_and_dicom(
    model_site: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise the new CLI subcommands against real outputs and a fake cohort provider."""
    import nibabel as nib
    import numpy as np

    assert cli.main(["memory"]) == 0
    mem = json.loads(capsys.readouterr().out)
    assert "available_gb" in mem and "active_runs" in mem

    # Cohort CLI runs multiple cases with one loaded provider.
    provider = model_site / "fakemlx" / "__init__.py"
    provider.write_text(
        provider.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class _CliCohort:\n"
        + "    def __init__(self, level=0.5):\n"
        + "        self.level = level\n"
        + "    def run(self, *, image_path, output_path):\n"
        + "        return run(image_path, output_path, level=self.level)\n"
        + "    def close(self):\n"
        + "        pass\n"
        + "def load_model(*, level=0.5):\n"
        + "    return _CliCohort(level=level)\n"
    )
    (tmp_path / "in.json").write_text("[0.2, 0.9]")
    prep_file = tmp_path / "prep.json"
    prep_file.write_text('{"level": 0.5}')
    cases_file = tmp_path / "cases.json"
    for failures in (0, 1, 2):
        cases_file.write_text(json.dumps([
            {"image_path": "missing.json" if i < failures else "in.json",
             "output_path": f"out{i}.json"} for i in range(2)
        ]))
        status = cli.main([
            "cohort", "threshold", "--preparation", str(prep_file),
            "--cases", str(cases_file), "--root", str(tmp_path),
        ])
        cohort_job = json.loads(capsys.readouterr().out)
        assert status == int(failures > 0)
        assert cohort_job["state"] == "completed"
        assert cohort_job["result"]["succeeded"] == 2 - failures
        assert cohort_job["result"]["failed"] == failures
        assert [case["ok"] for case in cohort_job["result"]["cases"]] == [
            i >= failures for i in range(2)
        ]

    mask = np.zeros((8, 8, 4), dtype=np.uint8)
    mask[2:6, 2:6, 1:3] = 1
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.stack((np.zeros_like(mask), mask), axis=-1), np.eye(4)), mask_path)
    assert cli.main(["summarize", "mask.nii.gz", "--frame", "1", "--root", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["kind"] == "labels" and summary["labels"][0]["voxels"] == 32

    assert cli.main([
        "preview", "mask.nii.gz", "--frame", "1", "--output", "preview.png",
        "--root", str(tmp_path),
    ]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (tmp_path / "preview.png").read_bytes().startswith(b"\x89PNG")
    assert preview["summary"]["labels"][0]["voxels"] == 32
    # Refuses overwrite without --overwrite.
    assert cli.main([
        "preview", "mask.nii.gz", "--frame", "1", "--output", "preview.png",
        "--root", str(tmp_path),
    ]) == 1
    _ = capsys.readouterr()

    # Empty folder is rejected cleanly by dicom-series / convert-dicom.
    empty = tmp_path / "empty_dcm"
    empty.mkdir()
    assert cli.main(["dicom-series", "empty_dcm", "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"series": []}
    assert cli.main(["convert-dicom", "empty_dcm", "scan.nii.gz", "--root", str(tmp_path)]) == 1
    _ = capsys.readouterr()


def test_cli_formats_table_compact_and_json_when_piped(
    model_site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    for command in (
        ["models", "--family", "segment"],
        ["packages"],
        ["memory"],
        ["checkpoints", "siam"],
        ["setup"],
        ["recommend", "threshold"],
    ):
        cli.main([*command, "--format", "table"])
        table = capsys.readouterr().out
        if command[0] == "memory":
            assert "Memory:" in table
        else:
            assert "---" in table
        cli.main([*command, "--format", "compact"])
        compact = capsys.readouterr().out
        assert compact.strip() and not compact.lstrip().startswith("{")

    # Non-TTY defaults to JSON; TTY defaults to table.
    cli.main(["memory"])
    assert json.loads(capsys.readouterr().out)["max_runs"] >= 1
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    cli.main(["memory"])
    tty_out = capsys.readouterr().out
    assert tty_out.startswith("Memory:")


def test_cli_demo_and_single_run_progress(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
from pathlib import Path as _Path
import types as _types
import nibabel as _nib
import numpy as _np
from medmlx_core.timing import measure_stage as _measure_stage

def _demo_run(*, image_path, output_dir, overwrite=False):
    with _measure_stage("inference"):
        pass
    out = _Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overwrites.txt").write_text(str(bool(overwrite)), encoding="utf-8")
    img = _nib.load(image_path)
    mask = _np.zeros(img.shape, dtype=_np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    mask_path = out / "seg_result.nii.gz"
    report_path = out / "report.json"
    report_path.write_text('{"ok": true}', encoding="utf-8")
    _nib.save(_nib.Nifti1Image(mask, img.affine), mask_path)
    return {
        "outputs": {"report": str(report_path), "seg_output": str(mask_path)},
        "artifacts": {
            "report": {"kind": "report", "coordinate_space": "not_applicable"},
            "seg_output": {
                "kind": "label_map", "coordinate_space": "image_voxel",
                "labels": [{"value": 1, "name": "liver"}],
            },
        },
        "details": {"ok": True},
    }

demo_mod = _types.SimpleNamespace(run=_demo_run)

THRESHOLD.update(
    run="fakemlx:demo_mod.run",
    labels={"1": "liver"},
    requires_weights=False,
)
""")
    registry.clear_cache()

    with pytest.raises(SystemExit) as help_exit:
        cli.main(["demo", "--help"])
    assert help_exit.value.code == 0
    _ = capsys.readouterr()

    # Create sample NIfTI archive returned by mocked httpx.stream.
    ct_file = tmp_path / "src_ct.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4)), ct_file)
    ct_bytes = ct_file.read_bytes()

    class _FakeResp:
        def __init__(self, content: bytes = ct_bytes) -> None:
            self._content = content
            self.headers = {"Content-Length": str(len(content))}

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self, chunk_size: int) -> list[bytes]:
            return [self._content[:64], self._content[64:]]

    def _fake_stream(*_args: object, **_kwargs: object) -> _FakeResp:
        return _FakeResp()

    cache_dir = tmp_path / "asset-cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(cache_dir))

    # Corrupt downloaded gzip (valid gzip magic, non-NIfTI payload) is rejected without caching.
    bad_gz = gzip.compress(b"corrupt nifti body" * 4)

    def _bad_stream(*_args: object, **_kwargs: object) -> _FakeResp:
        return _FakeResp(bad_gz)

    with monkeypatch.context() as patch:
        patch.setattr(httpx, "stream", _bad_stream)
        assert cli.main([
            "demo", "--model", "threshold", "--output", str(tmp_path / "bad-dl"),
            "--root", str(tmp_path),
        ]) == 1
        _ = capsys.readouterr()
    sample_cache = cache_dir / "samples" / "example_ct_sm.nii.gz"
    assert not sample_cache.exists()

    # Corrupt cached .nii.gz (valid gzip header, invalid NIfTI) triggers clean re-download.
    sample_cache.parent.mkdir(parents=True, exist_ok=True)
    sample_cache.write_bytes(bad_gz)
    monkeypatch.setattr(httpx, "stream", _fake_stream)

    # Single-case ModelRun streams progress & selects label_map artifact over report.json.
    demo_dir = tmp_path / "demo-out"
    assert cli.main([
        "demo", "--model", "threshold", "--output", str(demo_dir), "--root", str(tmp_path),
        "--format", "json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_id"] == "threshold"
    assert Path(cast(str, payload["mask_path"])).name == "seg_result.nii.gz"
    assert (demo_dir / "overwrites.txt").read_text(encoding="utf-8") == "False"
    assert Path(cast(str, payload["preview_path"])).read_bytes().startswith(b"\x89PNG")
    assert payload["summary"]["labels"][0]["name"] == "liver"

    # Re-run with --overwrite and --format table verifies cached CT reuse & overwrite=True.
    def _unexpected_stream(*_args: object, **_kwargs: object) -> _FakeResp:
        raise AssertionError("should reuse cached CT")

    monkeypatch.setattr(httpx, "stream", _unexpected_stream)
    demo_dir2 = tmp_path / "demo-out-2"
    assert cli.main([
        "demo", "--model", "threshold", "--output", str(demo_dir2), "--root", str(tmp_path),
        "--overwrite", "--format", "table",
    ]) == 0
    table_out = capsys.readouterr().out
    assert "liver" in table_out and "Preview PNG:" in table_out
    assert (demo_dir2 / "overwrites.txt").read_text(encoding="utf-8") == "True"


def test_cli_window_negative_range_and_tty_models_curation(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Negative CT HU range with space-separated --window -150,250.
    scan = np.linspace(-1000.0, 400.0, 64, dtype=np.float32).reshape((4, 4, 4))
    nib.save(nib.Nifti1Image(scan, np.eye(4)), tmp_path / "ct.nii.gz")
    out_png = tmp_path / "win.png"
    assert cli.main([
        "preview", "ct.nii.gz", "--output", str(out_png), "--window", "-150,250",
        "--root", str(tmp_path),
    ]) == 0
    _ = capsys.readouterr()
    assert out_png.read_bytes().startswith(b"\x89PNG")

    # The default table hides non-human models.
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
MOUSE_SEG = {
    "id": "mouse-seg", "label": "Mouse Seg", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "species": "mouse",
}
""")
    add_distribution(model_site, "mouse-mlx", "[medmlx.models]\nmouse-seg = fakemlx:MOUSE_SEG\n")
    registry.clear_cache()
    with monkeypatch.context() as patch:
        patch.setattr(sys.stdout, "isatty", lambda: True)
        cli.main(["models"])
        tty_models = capsys.readouterr().out
        assert "threshold" in tty_models
        assert "sleeper" in tty_models
        assert "mouse-seg" not in tty_models
        assert "medmlx models --all" in tty_models

        cli.main(["models", "--all"])
        all_models = capsys.readouterr().out
        assert "threshold" in all_models and "sleeper" in all_models and "mouse-seg" in all_models

        cli.main(["models", "--family", "segment", "--format", "json"])
        json_models = json.loads(capsys.readouterr().out)
        assert {"threshold", "sleeper"} <= {row["id"] for row in json_models["models"]}

    # TTY table/compact formatting for describe, check, and summarize.
    cli.main(["describe", "threshold", "--format", "table"])
    assert "ARGUMENT" in capsys.readouterr().out
    cli.main(["summarize", "ct.nii.gz", "--root", str(tmp_path), "--format", "table"])
    assert "Value range:" in capsys.readouterr().out
    cli.main([
        "check", "threshold", "image_path=missing.json", "output_path=out.json",
        "--root", str(tmp_path), "--format", "table",
    ])
    assert "BLOCKED" in capsys.readouterr().out


def test_run_streams_stage_progress(model_site: Path, tmp_path: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
from medmlx_core.timing import measure_stage

def run(image_path, output_path):
    with measure_stage("inference"):
        return {}
""")
    (tmp_path / "in.json").write_text("[0.5]")
    arguments: dict[str, JsonValue] = {"image_path": "in.json", "output_path": "out.json"}
    with api.start_run("threshold", arguments, root=tmp_path) as model_run:
        assert "inference" in [event.get("stage") for event in model_run.progress()]


def test_explicit_label_names_win_over_a_declaration(model_site: Path, tmp_path: Path) -> None:
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4)), mask_path)
    named = api.summarize_output(mask_path, model_id="threshold", labels={1: "liver"})
    assert (named["names_from"], named["labels"][0]["name"]) == (None, "liver")


def test_check_ignores_provider_default_paths(model_site: Path, tmp_path: Path) -> None:
    """A provider default naming a file inside its model folder is not a root input path."""
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
def run(image_path, output_path, *, checkpoint="model.safetensors"):
    return {}
""")
    (tmp_path / "in.json").write_text("[0.5]")
    check = api.check_run("threshold", image_path="in.json", output_path="out.json", root=tmp_path)
    assert [row["parameter"] for row in check["path_checks"]] == ["image_path"]


def test_readiness_cli_pages(model_site: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["readiness", "--limit", "1", "--offset", "1"]) == 0
    page = json.loads(capsys.readouterr().out)
    assert len(page["models"]) == 1 and page["offset"] == 1
    assert cli.main(["readiness"]) == 0
    full_page = json.loads(capsys.readouterr().out)
    assert len(full_page["models"]) == full_page["total_count"] > 1


def test_recommendations_match_modalities_and_species(
    model_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
SPEC_PATHO = {
    "id": "patho-vlm", "label": "Pathology VLM", "task": "report-generation",
    "run": "fakemlx:run", "requires_weights": False, "summary": "WSI histopathology",
    "input_requirements": [{"images": {"image_path": {"modality": "histopathology"}}}],
}
SPEC_XRAY = {
    "id": "cxr-seg", "label": "Radiograph Seg", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "summary": "Radiographs analyzer",
    "input_requirements": [{"images": {"image_path": {"modality": "x-ray"}}}],
}
SPEC_ENDO = {
    "id": "endo-seg", "label": "Endoscopy Seg", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "summary": "Endoscopic polyp finder",
    "input_requirements": [{"images": {"image_path": {"modality": "endoscopic"}}}],
}
MOUSE_MODEL = {
    "id": "mouse-liver", "label": "Mouse Liver", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "species": "mouse", "summary": "Liver",
    "input_requirements": [{"images": {"image_path": {"modality": "CT"}}}],
}
HUMAN_MODEL = {
    "id": "human-liver", "label": "Human Liver", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "species": "human", "summary": "Liver",
    "input_requirements": [{"images": {"image_path": {"modality": "CT"}}}],
}
CTMR_MODEL = {
    "id": "ctmr-liver", "label": "Liver", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "summary": "Liver",
    "input_requirements": [
        {"images": {"image_path": {"modality": "CT"}}},
        {"images": {"image_path": {"modality": "MRI"}}},
    ],
}
MRI_LIVER = {
    "id": "mri-liver", "label": "MRI Liver Tumor", "task": "segmentation",
    "run": "fakemlx:run", "requires_weights": False, "summary": "HCC liver tumor",
    "input_requirements": [{"images": {"image_path": {"modality": "MRI"}}}],
}
""")
    add_distribution(
        model_site,
        "extra-ux-mlx",
        "[medmlx.models]\npatho-vlm = fakemlx:SPEC_PATHO\ncxr-seg = fakemlx:SPEC_XRAY\n"
        "endo-seg = fakemlx:SPEC_ENDO\nmouse-liver = fakemlx:MOUSE_MODEL\n"
        "human-liver = fakemlx:HUMAN_MODEL\nctmr-liver = fakemlx:CTMR_MODEL\n"
        "mri-liver = fakemlx:MRI_LIVER\n",
    )
    registry.clear_cache()

    assert "ctmr-liver" in [row["id"] for row in api.list_models(modality="MR")["models"]]
    assert "ctmr-liver" in [
        row["id"] for row in api.list_models(available_inputs=[{"modality": "MR"}])["models"]
    ]
    assert "cxr-seg" in [
        row["id"] for row in api.list_models(available_inputs=[{"modality": "xray"}])["models"]
    ]
    ct_hcc = api.recommend_models("segment HCC liver tumor on CT", limit=10)
    assert "mri-liver" not in [r["id"] for r in ct_hcc["recommendations"]]
    radiology_ids = {
        "threshold", "cxr-seg", "endo-seg", "mouse-liver", "human-liver", "ctmr-liver", "mri-liver",
    }
    discovered = registry.discover()
    radiology_only = registry.Discovery(
        {mid: spec for mid, spec in discovered.models.items() if mid in radiology_ids},
        [],
    )
    with monkeypatch.context() as patch:
        patch.setattr(registry, "discover", lambda: radiology_only)
        assert (
            api.recommend_models("histopathology whole slide image", limit=10)["total_matches"] == 0
        )
    # Rank only the fakes: installed liver models can fill all 25 results.
    fake_ids = radiology_ids | {"patho-vlm"}
    fakes = registry.Discovery(
        {mid: spec for mid, spec in discovered.models.items() if mid in fake_ids}, [],
    )
    monkeypatch.setattr(registry, "discover", lambda: fakes)
    # Separate CT and MRI alternatives serve "CT or MRI" and outrank a CT-only model.
    either = [
        r["id"] for r in
        api.recommend_models("segment the liver on CT or MRI", limit=25)["recommendations"]
    ]
    assert either.index("ctmr-liver") < either.index("human-liver")
    patho = api.recommend_models("pathology report", limit=25)["recommendations"]
    assert "patho-vlm" in [r["id"] for r in patho]
    wsi = api.recommend_models("wsi report", limit=25)["recommendations"]
    assert "patho-vlm" in [r["id"] for r in wsi]
    xray = api.recommend_models("segment radiographs", limit=25)["recommendations"]
    assert "cxr-seg" in [r["id"] for r in xray]
    xray2 = api.recommend_models("segment x-ray", limit=25)["recommendations"]
    assert "cxr-seg" in [r["id"] for r in xray2]
    endo = api.recommend_models("segment endoscopy lesion", limit=25)["recommendations"]
    assert "endo-seg" in [r["id"] for r in endo]

    both_species = {
        r["id"]
        for r in api.recommend_models(
            "segment mouse and human liver on CT", limit=25,
        )["recommendations"]
    }
    assert {"mouse-liver", "human-liver"} <= both_species
    mouse_only = {
        r["id"]
        for r in api.recommend_models("segment mouse liver on CT", limit=25)["recommendations"]
    }
    assert "mouse-liver" in mouse_only and "human-liver" not in mouse_only
    human_only = {
        r["id"]
        for r in api.recommend_models("segment liver on CT", limit=25)["recommendations"]
    }
    assert "human-liver" in human_only and "mouse-liver" not in human_only


def test_cli_text_formats_keep_ranking_every_row_and_setup_failures(
    model_site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
TITLE_MATCH = {"id": "zz-zebrafin", "label": "Zebrafin segmentation", "task": "segmentation",
               "run": "fakemlx:run", "requires_weights": False}
LABEL_MATCH = {"id": "aa-multi", "label": "Multi organ", "task": "segmentation",
               "run": "fakemlx:run", "requires_weights": False,
               "labels": {"1": "zebrafin", "2": "spleen"}}
BENCH = dict(TITLE_MATCH, id="bb-zebrafin", superseded_by="zz-zebrafin")
""")
    add_distribution(model_site, "zebrafin-mlx", (
        "[medmlx.models]\nzz-zebrafin = fakemlx:TITLE_MATCH\naa-multi = fakemlx:LABEL_MATCH\n"
        "bb-zebrafin = fakemlx:BENCH\n"
    ))
    registry.clear_cache()
    # Text formats keep the API's relevance order for a query.
    ranked = [row["id"] for row in api.list_models(query="zebrafin")["models"]]
    assert ranked.index("zz-zebrafin") < ranked.index("aa-multi")
    for mode in ("compact", "table"):
        cli.main(["models", "--query", "zebrafin", "--format", mode])
        lines = capsys.readouterr().out.splitlines()
        listed = [word for line in lines for word in line.split()[:1] if word in ranked]
        assert listed == ranked
    # Equally relevant matches keep the same score regardless of replacement.
    recs = {
        row["id"]: row for row in api.recommend_models("zebrafin")["recommendations"]
    }
    assert recs["bb-zebrafin"]["score"] == recs["zz-zebrafin"]["score"]
    assert recs["bb-zebrafin"].get("superseded_by") == "zz-zebrafin"
    cli.main(["models", "--format", "compact"])
    assert "bb-zebrafin" in {line.split("\t")[0] for line in capsys.readouterr().out.splitlines()}

    # Text formats name manual models and discovery failures, not only JSON.
    manual = registry.ModelSpec(
        id="manual-model", label="Manual", task="segmentation", run="fakemlx:run",
        readiness=None, summary=None, package=None, version=None,
        entry_point="manual-model = fakemlx:MANUAL", setup_supported=False,
    )
    discovery = registry.Discovery(
        {manual.id: manual}, [{"entry_point": "bad = broken:MODEL", "error": "ImportError: x"}],
    )
    monkeypatch.setattr(registry, "discover", lambda: discovery)
    for mode in ("table", "compact"):
        assert cli.main(["setup", "--all", "--format", mode]) == 1
        out = capsys.readouterr().out
        assert "manual-model" in out and "supplied by hand" in out
        assert "bad = broken:MODEL" in out and "ImportError: x" in out

    class _FakeRun:
        def __enter__(self) -> _FakeRun:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def progress(self) -> list[dict[str, object]]:
            return []

        def wait(self) -> SimpleNamespace:
            return SimpleNamespace(job={
                "model_id": "manual-model", "state": "completed", "job_id": "j1",
                "outputs_error": "missing mask\nmissing\tmetrics",
            })

    def _fake_start_run(*_args: object, **_kwargs: object) -> _FakeRun:
        return _FakeRun()

    monkeypatch.setattr(api, "start_run", _fake_start_run)
    assert cli.main(["run", "manual-model", "--format", "compact"]) == 0
    assert capsys.readouterr().out == (
        "manual-model\tcompleted\tj1\toutputs_error=missing mask missing metrics\n"
    )


def test_cohort_job_id_names_labels_from_case_artifacts(
    model_site: Path, tmp_path: Path,
) -> None:
    """A summary addressed by a cohort's job_id takes label names from the case artifact."""
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
class _MaskCohort:
    def run(self, *, image_path, output_path):
        import nibabel as nib
        import numpy as np
        mask = np.zeros((4, 4, 4), dtype=np.uint8)
        mask[1:3, 1:3, 1:3] = 1
        nib.save(nib.Nifti1Image(mask, np.eye(4)), output_path)
        return {
            "outputs": {"mask": output_path},
            "artifacts": {"mask": {
                "kind": "label_map", "coordinate_space": "image_voxel",
                "labels": [{"value": 1, "name": "liver"}],
            }},
        }

    def close(self):
        pass

def load_model():
    return _MaskCohort()

THRESHOLD["cohort"] = "fakemlx:load_model"
""")
    registry.clear_cache()
    (tmp_path / "in.json").write_text("[0.5]")
    jobs = Jobs(tmp_path)
    try:
        job = api.start_cohort_job(
            jobs, "threshold", {}, [{"image_path": "in.json", "output_path": "case0.nii.gz"}],
        )
        assert jobs.get(job["job_id"], wait_seconds=None).state == "completed"
        summary = api.summarize_job_output(
            jobs, "./case0.nii.gz", job_id=job["job_id"], model_id=None,
        )
    finally:
        jobs.close()
    assert summary["names_from"] == "outputs"
    assert [row["name"] for row in summary["labels"]] == ["liver"]


def test_cli_says_what_is_wrong_with_a_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    absent = tmp_path / "absent.nii.gz"
    assert cli.main(["summarize", str(absent)]) == 1
    assert capsys.readouterr().err == f"medmlx: FileNotFoundError: {absent}\n"


def test_reader_that_closes_the_pipe_gets_no_traceback() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "medmlx", "models", "--all"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert process.stdout is not None and process.stderr is not None
    process.stdout.close()
    assert process.stderr.read() == ""
    assert process.wait(timeout=60) == 1
    process.stderr.close()
