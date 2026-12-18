"""Public Python/CLI calls preserve worker failures and finite JSON arguments."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core import _download_progress
from tqdm.auto import tqdm

import medmlx
from medmlx import cli, registry
from medmlx.cli import read_arguments
from medmlx.payloads import JsonValue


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
        def model_info(self, repo: str) -> SimpleNamespace:
            assert repo == "MedMLX/threshold"
            return SimpleNamespace(sha="a" * 40)

    def download(
        repo: str, *, local_dir: Path, tqdm_class: type[tqdm[object]], **_kwargs: object,
    ) -> str:
        bar = tqdm_class((), total=total, unit="B", desc="Reconstructing (incomplete total...)")
        bar.update(100)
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
            }], "errors": [], "discovery_errors": [],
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


def test_cli_formats_table_compact_json_and_siam_checkpoint(
    model_site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    siam = medmlx.list_checkpoints("siam")["checkpoints"]
    assert len(siam) == 1 and siam[0]["id"] == "siam-hf" and siam[0]["model_id"] == "siam"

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
