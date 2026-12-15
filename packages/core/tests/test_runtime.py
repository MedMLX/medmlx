"""Host and device readiness contract, with Darwin arm64 simulated."""

import json
import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from medmlx_core import errors, runtime


@contextmanager
def _darwin_arm64(backend: SimpleNamespace) -> Generator[None]:
    """Simulate only platform, sysctl and backend boundaries, never readiness gates."""

    def sysctl(command: list[str], **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            stdout="Apple M3\n" if "brand_string" in command[-1] else "17179869184\n"
        )

    with (
        patch.object(runtime.platform, "system", return_value="Darwin"),
        patch.object(runtime.platform, "machine", return_value="arm64"),
        patch.object(runtime.platform, "mac_ver", return_value=("15.0", ("", "", ""), "")),
        patch("subprocess.run", side_effect=sysctl),
        patch.object(runtime, "_load_mlx_core", return_value=backend),
        patch.object(runtime, "_reduced_float32_matmul", return_value=False),
    ):
        yield


@pytest.mark.parametrize("version", ["0.32.4", "0.32.5.post1", "0.32.5+metal", "0.32.5.0"])
def test_simulated_darwin_arm64_selects_metal_and_refuses_cpu_fallback(version: str) -> None:
    selected: list[str] = []
    backend = SimpleNamespace(
        __version__=version, metal=SimpleNamespace(is_available=lambda: True), gpu="gpu",
        default_device=lambda: "Device(gpu, 0)", set_default_device=selected.append,
    )
    with _darwin_arm64(backend):
        report = runtime.require_mlx_device("  MLX ")
        assert report.available and report.reason is None
        assert (report.apple_chip, report.memory_bytes) == ("Apple M3", 17179869184)
        assert runtime.import_mlx() is backend
        assert selected == ["gpu"]
        with pytest.raises(errors.MissingDependencyError):
            runtime.require_mlx_device("cpu")
        backend.metal.is_available = lambda: False
        assert not runtime.probe_mlx_runtime().available
        with pytest.raises(errors.MissingDependencyError):
            runtime.require_mlx_runtime()


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "x86_64"), ("Linux", "x86_64")])
def test_unsupported_hosts_are_rejected_before_loading_mlx(system: str, machine: str) -> None:
    with (
        patch.object(runtime.platform, "system", return_value=system),
        patch.object(runtime.platform, "machine", return_value=machine),
        patch.object(runtime, "_load_mlx_core") as load_backend,
    ):
        assert not runtime.probe_mlx_runtime().available
        with pytest.raises(errors.MissingDependencyError):
            runtime.require_mlx_runtime()
        load_backend.assert_not_called()


def test_missing_mlx_reports_unavailable() -> None:
    with patch.object(runtime, "_load_mlx_core", side_effect=ImportError("not installed")):
        assert not runtime.probe_mlx_runtime().available
        with pytest.raises(errors.MissingDependencyError):
            runtime.import_mlx()


def test_report_serializes_without_backend_objects() -> None:
    metal = SimpleNamespace(is_available=lambda: True)
    backend = SimpleNamespace(__version__="0.32.4", metal=metal)
    with patch.object(runtime, "_load_mlx_core", return_value=backend):
        payload = runtime.probe_mlx_runtime().to_payload()
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize("version", ["0.32.3", "0.32.5rc1", "0.33.0", "unknown"])
def test_unsupported_mlx_versions_fail_before_backend_execution(version: str) -> None:
    with (
        patch.object(runtime.platform, "system", return_value="Darwin"),
        patch.object(runtime.platform, "machine", return_value="arm64"),
        patch.object(runtime, "_load_mlx_core", return_value=SimpleNamespace(__version__=version)),
    ):
        report = runtime.probe_mlx_runtime()
        assert not report.available and report.mlx_version == version
        assert report.reason is not None and f"found {version}" in report.reason
        with pytest.raises(errors.MissingDependencyError, match=f"found {version}"):
            runtime.import_mlx()


@pytest.mark.parametrize(("value", "expected"), [(None, "0"), ("1", "1")])
def test_full_float32_default_keeps_an_explicit_choice(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: str
) -> None:
    if value is None:
        monkeypatch.delenv(runtime.TF32_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(runtime.TF32_VARIABLE, value)
    runtime.default_full_float32()
    assert os.environ[runtime.TF32_VARIABLE] == expected


@pytest.mark.parametrize(("value", "refused"), [("0", True), ("1", False)])
def test_reduced_float32_is_refused_without_opt_in(
    monkeypatch: pytest.MonkeyPatch, value: str, refused: bool
) -> None:
    monkeypatch.setenv(runtime.TF32_VARIABLE, value)
    with patch.object(runtime, "_reduced_float32_matmul", return_value=True):
        if refused:
            with pytest.raises(errors.MissingDependencyError):
                runtime.require_full_float32()
        else:
            runtime.require_full_float32()


def test_import_selects_full_float32_before_mlx_reads_it() -> None:
    # MLX fixes the setting at its first matmul, so each case needs a fresh process.
    code = """
import os
import medmlx_core
assert os.environ["MLX_ENABLE_TF32"] == "0"
mx = medmlx_core.import_mlx()
value = mx.full((64, 64), 1.0 + 2.0**-15, dtype=mx.float32)
product = mx.matmul(value, mx.ones((64, 64), dtype=mx.float32))
assert product[0, 0].item() == 64.0 + 2.0**-9
"""
    environment = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    subprocess.run([sys.executable, "-c", code], check=True, env=environment)


def test_request_and_require_tf32(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(runtime.TF32_VARIABLE, "0")
    runtime.request_tf32(False)
    assert os.environ[runtime.TF32_VARIABLE] == "0"
    runtime.request_tf32(True)
    assert os.environ[runtime.TF32_VARIABLE] == "1"
    with (
        patch.object(runtime, "_reduced_float32_matmul", return_value=False),
        pytest.raises(errors.InvalidInputError, match="precision='tf32'"),
    ):
        runtime.require_tf32()
    with patch.object(runtime, "_reduced_float32_matmul", return_value=True):
        runtime.require_tf32()


def test_evaluate_and_apple_gpu_generation_helpers() -> None:
    from typing import TYPE_CHECKING, cast

    from medmlx_core.typing import MlxRuntime

    if TYPE_CHECKING:
        from mlx.core import array

    evaluated: list[tuple[object, ...]] = []
    tensor = cast("array", object())

    def _record_eval(*values: object) -> None:
        evaluated.append(values)

    backend = SimpleNamespace(
        metal=SimpleNamespace(is_available=lambda: True),
        device_info=lambda: {"architecture": "applegpu_g17s"},
        eval=_record_eval,
    )
    typed_backend = cast(MlxRuntime, backend)
    with patch.object(runtime, "import_mlx", return_value=typed_backend):
        runtime.evaluate(tensor)
        assert evaluated == [(tensor,)]
        assert runtime.apple_gpu_generation() == 17

    with patch.object(runtime, "_macos_release", return_value=(26, 2)):
        assert runtime.supports_nax(typed_backend) is True
        assert runtime.supports_pre_nax_simdgroup_conv(typed_backend) is False

    m3 = cast(
        MlxRuntime,
        SimpleNamespace(
            metal=SimpleNamespace(is_available=lambda: True),
            device_info=lambda: {"architecture": "applegpu_g15g"},
        ),
    )
    with patch.object(runtime, "_macos_release", return_value=(26, 2)):
        assert runtime.apple_gpu_generation(m3) == 15
        assert runtime.supports_nax(m3) is False
        assert runtime.supports_pre_nax_simdgroup_conv(m3) is True


@pytest.mark.parametrize(
    ("total_gib", "expected_mib"),
    [(None, 1024), (16, 512), (24, 512), (32, 1024), (48, 1024), (64, 2048), (128, 2048)],
)
def test_recommended_cache_limit_bytes_scales_with_host_memory(
    total_gib: int | None, expected_mib: int
) -> None:
    if total_gib is None:
        with patch.object(runtime, "_memory_bytes", return_value=None):
            assert runtime.recommended_cache_limit_bytes() == expected_mib << 20
    else:
        assert runtime.recommended_cache_limit_bytes(total_gib << 30) == expected_mib << 20


def test_apply_default_cache_limit_honors_env_overrides_and_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from medmlx_core.typing import MlxRuntime

    limits: list[int] = []
    backend = cast(MlxRuntime, SimpleNamespace(set_cache_limit=limits.append))

    monkeypatch.delenv(runtime.CACHE_LIMIT_VARIABLE, raising=False)
    with patch.object(runtime, "_memory_bytes", return_value=16 << 30):
        assert runtime.apply_default_cache_limit(backend) == 512 << 20
    assert limits == [512 << 20]

    for raw, expected in [("0", 0), ("256", 256 << 20), (" 768 ", 768 << 20)]:
        monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, raw)
        assert runtime.apply_default_cache_limit(backend) == expected
    assert limits[1:] == [0, 256 << 20, 768 << 20]

    for disabled in ("unlimited", "OFF", " None "):
        monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, disabled)
        assert runtime.apply_default_cache_limit(backend) is None
    assert len(limits) == 4

    for invalid in ("-1", "1.5", "abc", "\u00b2"):
        monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, invalid)
        with pytest.raises(errors.InvalidInputError, match=runtime.CACHE_LIMIT_VARIABLE):
            runtime.apply_default_cache_limit(backend)

    # Explicit limit_bytes overrides the environment variable, and rejects negatives.
    monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, "unlimited")
    assert runtime.apply_default_cache_limit(backend, limit_bytes=64 << 20) == 64 << 20
    assert limits[-1] == 64 << 20
    with pytest.raises(errors.InvalidInputError, match="limit_bytes"):
        runtime.apply_default_cache_limit(backend, limit_bytes=-1)


def test_import_mlx_applies_cache_limit_once_per_env_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected: list[str] = []
    limits: list[int] = []
    backend = SimpleNamespace(
        __version__="0.32.5",
        metal=SimpleNamespace(is_available=lambda: True),
        gpu="gpu",
        default_device=lambda: "Device(gpu, 0)",
        set_default_device=selected.append,
        set_cache_limit=limits.append,
    )
    monkeypatch.setattr(runtime, "_default_cache_limit_key", None)
    monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, "384")
    with _darwin_arm64(backend):
        assert runtime.import_mlx() is backend
        assert runtime.import_mlx() is backend
        assert limits == [384 << 20]
        monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, "512")
        assert runtime.import_mlx() is backend
        assert limits == [384 << 20, 512 << 20]
