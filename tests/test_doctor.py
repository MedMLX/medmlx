"""Installation diagnostics stay separate from inference and private provider output."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

import medmlx
from medmlx import _doctor, cli, diagnostics, memory, probe, registry
from medmlx.diagnostics import ModelHealth
from medmlx.payloads import RuntimePayload
from tests.conftest import add_distribution


def _installed() -> ModelHealth:
    return {
        "total": 1, "passed": 1, "discovery_errors": 0, "cached": 1, "download": 0,
        "manual": 0, "not_required": 0, "peak_gb": 4.0,
    }


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> ModelHealth:
    """A working host with private details in its unfiltered runtime response."""
    runtime: RuntimePayload = {
        "machine": "arm64", "platform": "private-host", "python": "3.13.0",
        "packages": {"mlx": "0.32.5+private.build", "medmlx-core": metadata.version("medmlx-core")},
        "mlx": {"usable": True, "metal_available": True, "reason": "private-log",
                "device_info": {"device_name": "private-device"}},
    }
    models = _installed()
    monkeypatch.setattr(diagnostics.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(diagnostics.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(probe, "runtime_info", lambda: runtime)
    monkeypatch.setattr(memory, "total_bytes", lambda: 32_000_000_000)
    monkeypatch.setattr(memory, "available_bytes", lambda: 8_000_000_000)

    def model_report(model_id: str | None) -> ModelHealth:
        return models

    monkeypatch.setattr(diagnostics, "_models", model_report)
    return models


def test_doctor_cli_keeps_only_shareable_fields(
    installed: ModelHealth, capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["doctor", "private-id"]) == 0
    raw = capsys.readouterr()
    assert not raw.err and "private" not in raw.out
    report = json.loads(raw.out)
    assert report["status"] == "ok" and report["models"] == installed
    assert report["packages"]["mlx"] == "0.32.5"
    for mode in ("table", "compact"):
        assert cli.main(["doctor", "private-id", "--format", mode]) == 0
        message = capsys.readouterr().out
        assert "private" not in message
        assert "4 GB estimated" in message and "1 cached" in message


def test_doctor_optional_weights_and_memory_are_advisory(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed.update(cached=0, download=1)
    report = medmlx.doctor("custom")
    assert report["status"] == "ok" and "medmlx setup" in report["tips"][0]
    installed.update(download=0, manual=1)
    monkeypatch.setattr(memory, "available_bytes", lambda: 2_000_000_000)
    report = medmlx.doctor("custom")
    assert report["status"] == "warning" and report["available_gb"] == 2.0
    assert "local weights" in report["tips"][0]
    assert "peak" in report["warnings"][0]
    installed["peak_gb"] = 64.0
    assert "smaller model" in medmlx.doctor("custom")["warnings"][0]
    monkeypatch.setattr(memory, "available_bytes", lambda: None)
    assert medmlx.doctor()["available_gb"] is None


def test_doctor_base_install_and_unavailable_target(
    installed: ModelHealth, capsys: pytest.CaptureFixture[str],
) -> None:
    installed.update(total=0, passed=0, cached=0, peak_gb=None)
    assert medmlx.doctor()["status"] == "warning"
    assert cli.main(["doctor", "mlx-segment-ct"]) == 1
    output = capsys.readouterr().out
    assert "medmlx[segment]" in output and "mlx-segment-ct" not in output
    for mode in ("table", "compact"):
        assert cli.main(["doctor", "mlx-segment-private", "--format", mode]) == 1
        output = capsys.readouterr().out
        assert "Check the ID" in output and "private" not in output
        assert "uv pip install" not in output
    assert cli.main(["doctor", "/private/input.nii.gz"]) == 1
    assert "private" not in capsys.readouterr().out
    installed["discovery_errors"] = 1
    assert "discovery" in medmlx.doctor()["errors"][0]
    assert "medmlx[segment]" in str(medmlx.doctor("mlx-segment-ct")["errors"])


def test_doctor_workflow_has_install_hint(installed: ModelHealth) -> None:
    installed["passed"] = 0
    report = medmlx.doctor("segment-radiomics")
    assert report["status"] == "error" and "medmlx[segment,vision]" in report["errors"][0]


def test_doctor_checks_normalized_dependency_names(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def incompatible(name: str) -> SimpleNamespace:
        return SimpleNamespace(version="0.14", metadata={}, requires=["MedMLX_Core>=999"])

    monkeypatch.setattr(metadata, "distribution", incompatible)
    report = medmlx.doctor()
    assert report["status"] == "error" and "matching medmlx-core" in report["errors"][0]


def test_doctor_handles_missing_or_damaged_metadata(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> NoReturn:
        raise metadata.PackageNotFoundError("private-path")

    def broken(name: str) -> SimpleNamespace:
        return SimpleNamespace(version="0.14+private", metadata={}, requires=["/private/path"])

    for lookup in (missing, broken):
        monkeypatch.setattr(metadata, "distribution", lookup)
        report = medmlx.doctor()
        assert report["status"] == "error" and "metadata" in report["errors"][0]
        assert "private" not in str(report) and report["models"] == installed


def test_doctor_isolated_worker_and_probe_failures(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_probe() -> NoReturn:
        raise ValueError("private-message")

    def broken_worker(model_id: str | None) -> NoReturn:
        raise subprocess.CalledProcessError(1, "private-command", stderr="private-error")

    monkeypatch.setattr(probe, "runtime_info", broken_probe)
    monkeypatch.setattr(diagnostics, "_models", broken_worker)
    report = medmlx.doctor()
    assert report["status"] == "error" and report["metal_available"] is None
    assert report["models"] is None and "PYTHONPATH" in report["errors"][-1]
    assert report["packages"]["medmlx-core"] and "private" not in str(report)
    assert not any("matching medmlx-core" in error for error in report["errors"])


def test_doctor_does_not_echo_invalid_environment_or_probe_errors(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDMLX_MAX_RUNS", "private-value")
    monkeypatch.setattr(probe, "runtime_info", lambda: {
        "packages": {"mlx": "0.32.5", "medmlx-core": metadata.version("medmlx-core")},
        "mlx": {"usable": False, "reason": "private path", "metal_available": False},
    })
    report = medmlx.doctor()
    assert report["status"] == "error" and report["metal_available"] is False
    assert "MEDMLX_MAX_RUNS" in str(report) and "private" not in str(report)
    monkeypatch.setattr(diagnostics.platform, "machine", lambda: "x86_64")
    assert "arm64" in medmlx.doctor()["errors"][0]


def test_doctor_isolates_noisy_provider_and_never_reads_inputs(
    model_site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    run_registry: Path,
) -> None:
    cache = model_site / "private-cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(cache))
    (model_site / "noisy.py").write_text("""
import os
import sys
MODEL = dict(id='private-provider', label='private-label', task='segmentation',
             run='noisy:run', readiness='noisy:ready')
def ready():
    print("private-message")
    print("private-stderr", file=sys.stderr)
    os.write(1, b'private-native-output')
    raise RuntimeError("private-error")
def run():
    raise AssertionError("Unexpected inference")
""")
    add_distribution(model_site, "noisy", "[medmlx.models]\nprivate-provider = noisy:MODEL\n")
    assert cli.main(["doctor", "private-provider"]) == 1
    raw = capsys.readouterr()
    assert not raw.err and "private" not in raw.out
    report = json.loads(raw.out)
    assert report["models"]["total"] == 1 and report["models"]["passed"] == 0
    assert "Provider check failed" in report["errors"][0]
    assert not cache.exists() and not run_registry.exists()


def test_doctor_rejects_provider_visible_only_on_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "private_provider.py").write_text("""
MODEL = dict(id="private-test", label="test", task="segmentation", run="private_provider:run")
def run():
    raise AssertionError("Unexpected inference")
""")
    add_distribution(tmp_path, "sample", "[medmlx.models]\nprivate-test = private_provider:MODEL\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    assert "private-test" in registry.discover().models
    report = medmlx.doctor("private-test")
    assert report["status"] == "error" and "private" not in str(report)
    assert report["models"] is not None and report["models"]["total"] == 0
    assert "same virtual environment" in report["errors"][-1]


def test_doctor_provider_timeout_preserves_hardware_report(
    installed: ModelHealth, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(model_id: str | None) -> ModelHealth:
        raise subprocess.TimeoutExpired("private-command", 90)

    monkeypatch.setattr(diagnostics, "_models", timeout)
    report = medmlx.doctor()
    assert report["models"] is None and report["metal_available"]
    assert "timed out" in report["errors"][0] and "private" not in str(report)


def test_doctor_counts_actual_sources_and_filters_optional_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty"))
    specs = {
        name: registry.ModelSpec(
            id=name, label=name, task=task, run="medmlx.probe:runtime_info", readiness=None,
            summary=None, package="sample", version="1", entry_point=name,
            requires_weights=requires, setup_supported=automatic,
        )
        for name, task, requires, automatic in [
            ("mlx-segment-ct", "segmentation", True, True),
            ("manual", "segmentation", True, False),
            ("simple", "segmentation", False, False),
            ("optional", "workflow", False, False),
        ]
    }
    monkeypatch.setattr(registry, "discover", lambda: registry.Discovery(specs, []))
    summary = _doctor.inspect_models(None)
    assert summary["total"] == summary["passed"] == 3
    assert summary["manual"] == summary["not_required"] == summary["download"] == 1
    assert _doctor.inspect_models("optional")["total"] == 1
    assert not (tmp_path / "empty").exists()
