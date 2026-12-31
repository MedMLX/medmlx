"""Host and device readiness contract, with Darwin arm64 simulated."""

import json
import os
import platform
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from medmlx_core import budget, errors, precision_tiers, runtime
from medmlx_core.precision_tiers import Precision


@contextmanager
def _darwin_arm64(backend: SimpleNamespace) -> Generator[None]:
    """Simulate an Apple M3 host with 16 GiB of memory."""

    backend.device_info = {"gpu": {"architecture": "applegpu_g15g"}}.__getitem__
    with (
        patch.object(runtime.platform, "system", return_value="Darwin"),
        patch.object(runtime.platform, "machine", return_value="arm64"),
        patch.object(runtime.platform, "mac_ver", return_value=("15.0", ("", "", ""), "")),
        patch("subprocess.run", return_value=SimpleNamespace(stdout="Apple M3\n")),
        patch.object(budget, "physical_memory_bytes", return_value=16 << 30),
        patch.object(runtime, "_load_mlx_core", return_value=backend),
    ):
        yield


@pytest.mark.parametrize("version", ["0.32.5", "0.32.5.post1", "0.32.5+metal", "0.32.5.0"])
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
    backend = SimpleNamespace(__version__="0.32.5", metal=metal)
    with patch.object(runtime, "_load_mlx_core", return_value=backend):
        payload = runtime.probe_mlx_runtime().to_payload()
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize(("pages", "expected"), [(1 << 20, 16 << 30), (-1, None)])
def test_host_report_and_cache_use_available_physical_memory(
    pages: int, expected: int | None,
) -> None:
    values = {"SC_PHYS_PAGES": pages, "SC_PAGE_SIZE": 16384}
    budget.physical_memory_bytes.cache_clear()
    try:
        with (
            patch.object(runtime.platform, "system", return_value="Darwin"),
            patch.object(runtime.platform, "machine", return_value="x86_64"),
            patch.object(os, "sysconf", side_effect=values.__getitem__),
        ):
            assert runtime.probe_mlx_runtime().memory_bytes == expected
            expected_mib = 1024 if expected is None else 512
            assert runtime.recommended_cache_limit_bytes() == expected_mib << 20
    finally:
        budget.physical_memory_bytes.cache_clear()


@pytest.mark.parametrize("version", ["0.32.3", "0.32.4", "0.33.0rc1", "0.34.0", "unknown"])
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
    with patch.object(runtime, "tf32_active", return_value=True):
        if refused:
            with pytest.raises(errors.MissingDependencyError):
                runtime.require_full_float32()
        else:
            runtime.require_full_float32()


@pytest.mark.parametrize("initial", [None, "1"])
def test_linux_host_import_preserves_precision_environment(initial: str | None) -> None:
    # Simulate the platform only after importing NumPy with its native configuration.
    code = f"""
import os
import sys
import numpy
sys.platform = "linux"
assert os.environ.get("MLX_ENABLE_TF32") == {initial!r}
import medmlx_core.outputs
import medmlx_core.geometry
import medmlx_core.volumes
import medmlx_core.transforms
assert os.environ.get("MLX_ENABLE_TF32") == {initial!r}
assert "mlx" not in sys.modules and "mlx.core" not in sys.modules
"""
    environment = dict(os.environ)
    if initial is None:
        environment.pop("MLX_ENABLE_TF32", None)
    else:
        environment["MLX_ENABLE_TF32"] = initial
    subprocess.run([sys.executable, "-c", code], check=True, env=environment)


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires MLX on Apple silicon",
)
def test_import_selects_full_float32_before_mlx_reads_it() -> None:
    # A fresh process has no cached MLX environment value or configuration override.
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
        patch.object(runtime, "tf32_active", return_value=False),
        pytest.raises(errors.InvalidInputError, match="precision='tf32'"),
    ):
        runtime.require_tf32()
    with patch.object(runtime, "tf32_active", return_value=True):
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
        gpu="gpu",
        device_info={"gpu": {"architecture": "applegpu_g17s"}}.__getitem__,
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


@pytest.mark.parametrize(
    ("architecture", "generation", "nax"),
    [
        ("applegpu_g15g", 15, False),
        ("applegpu_g17p", 17, False),
        ("applegpu_g17g", 17, True),
        ("applegpu_g18p", 18, True),
    ],
)
def test_nax_support_follows_the_gpu_variant(
    architecture: str, generation: int, nax: bool
) -> None:
    """A phone-class generation 17 GPU has no neural accelerators, unlike an M5."""
    from typing import cast

    from medmlx_core.typing import MlxRuntime

    gpu = cast(
        MlxRuntime,
        SimpleNamespace(
            metal=SimpleNamespace(is_available=lambda: True),
            gpu="gpu",
            device_info={"gpu": {"architecture": architecture}}.__getitem__,
        ),
    )
    assert runtime.apple_gpu_generation(gpu) == generation
    with patch.object(runtime, "_macos_release", return_value=(26, 2)):
        assert runtime.supports_nax(gpu) is nax
        assert runtime.supports_pre_nax_simdgroup_conv(gpu) is not nax
    with patch.object(runtime, "_macos_release", return_value=(26, 1)):
        assert runtime.supports_nax(gpu) is False


@pytest.mark.parametrize(
    ("total_gib", "expected_mib"),
    [(None, 1024), (16, 512), (24, 512), (32, 1024), (48, 1024), (64, 2048), (128, 2048)],
)
def test_recommended_cache_limit_bytes_scales_with_host_memory(
    total_gib: int | None, expected_mib: int
) -> None:
    if total_gib is None:
        with patch.object(budget, "physical_memory_bytes", return_value=None):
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
    with patch.object(budget, "physical_memory_bytes", return_value=16 << 30):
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


@pytest.mark.parametrize(
    ("setting", "caller", "inside"),
    [
        (None, 8 << 30, 2 << 30),
        ("  ", 8 << 30, 2 << 30),
        (None, 128 << 20, 128 << 20),
        ("256", 8 << 30, 256 << 20),
        (" 4096 ", 1 << 30, 1 << 30),
        ("0", 8 << 30, 0),
        ("OFF", 8 << 30, None),
        ("unlimited", 1 << 30, None),
    ],
)
@pytest.mark.parametrize("fails", [False, True])
def test_bounded_cache_limit_keeps_stricter_limits_and_restores(
    monkeypatch: pytest.MonkeyPatch,
    setting: str | None,
    caller: int,
    inside: int | None,
    fails: bool,
) -> None:
    from typing import cast

    from medmlx_core.typing import MlxRuntime

    limit = caller

    def set_cache_limit(value: int) -> int:
        nonlocal limit
        previous, limit = limit, value
        return previous

    backend = cast(MlxRuntime, SimpleNamespace(set_cache_limit=set_cache_limit))
    if setting is None:
        monkeypatch.delenv(runtime.CACHE_LIMIT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, setting)
    with (
        pytest.raises(ZeroDivisionError) if fails else nullcontext(),
        runtime.bounded_cache_limit(backend, 2 << 30) as applied,
    ):
        assert applied == inside
        assert limit == (caller if inside is None else inside)
        if fails:
            raise ZeroDivisionError
    assert limit == caller


@pytest.mark.parametrize("setting", ["-1", "1.5", "1GiB", "\u0661\u0662"])
def test_bounded_cache_limit_rejects_invalid_values_before_changing_mlx(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    from typing import cast

    from medmlx_core.typing import MlxRuntime

    limits: list[int] = []
    backend = cast(MlxRuntime, SimpleNamespace(set_cache_limit=limits.append))
    monkeypatch.setenv(runtime.CACHE_LIMIT_VARIABLE, setting)
    with (
        pytest.raises(errors.InvalidInputError, match=runtime.CACHE_LIMIT_VARIABLE),
        runtime.bounded_cache_limit(backend, 2 << 30),
    ):
        pass
    assert limits == []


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


def test_require_runtime_restores_tf32_env_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from medmlx_core.precision_tiers import require_runtime
    from medmlx_core.typing import MlxRuntime

    no_metal = cast(MlxRuntime, SimpleNamespace(metal=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setenv(runtime.TF32_VARIABLE, "0")
    with pytest.raises(RuntimeError, match="Metal"):
        require_runtime("tf32", mx=no_metal)
    assert os.environ.get(runtime.TF32_VARIABLE) == "0"

    monkeypatch.delenv(runtime.TF32_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match="Metal"):
        require_runtime("tf32", mx=no_metal)
    assert runtime.TF32_VARIABLE not in os.environ


@pytest.mark.parametrize("initial", [None, "0"])
def test_prepare_runtime_restores_tf32_on_import_failure(
    monkeypatch: pytest.MonkeyPatch, initial: str | None,
) -> None:
    if initial is None:
        monkeypatch.delenv(runtime.TF32_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(runtime.TF32_VARIABLE, initial)
    with (
        patch.object(runtime, "_load_mlx_core", side_effect=ImportError("not installed")),
        pytest.raises(errors.MissingDependencyError),
    ):
        precision_tiers.prepare_runtime("tf32")
    assert os.environ.get(runtime.TF32_VARIABLE) == initial


def test_full_precision_uses_effective_mode_on_pre_nax_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(runtime.TF32_VARIABLE, "1")
    selected: list[str] = []
    backend = SimpleNamespace(
        __version__="0.32.5", metal=SimpleNamespace(is_available=lambda: True), gpu="gpu",
        default_device=lambda: "Device(gpu, 0)", set_default_device=selected.append,
    )
    with _darwin_arm64(backend):
        assert precision_tiers.prepare_runtime("source-fp32") is backend
        precision_tiers.require_runtime("source-fp32")
        backend.metal.is_available = lambda: False
        assert not runtime.tf32_active()


def test_tf32_checks_follow_live_metal_products_and_scoped_overrides() -> None:
    # Isolate the process-wide config and default device from other tests.
    code = """
import os
import mlx.core as mx
from medmlx_core import errors, precision_tiers, runtime

mx.set_default_device(mx.cpu)
key = runtime.TF32_VARIABLE

def check():
    # The low bit survives an FP32 product but rounds away in TF32.
    a = mx.full((2, 2), 1.0 + 2.0**-15, dtype=mx.float32)
    cell = mx.matmul(a, mx.ones((2, 2)), stream=mx.gpu)[0, 0].item()
    rounded = cell != 2.0 + 2.0**-14
    assert runtime.tf32_active() is rounded
    assert precision_tiers.reduced_float32_matmul() is rounded
    assert mx.default_device() == mx.cpu
    precision_tiers.check_matmul_precision("tf32" if rounded else "source-fp32")
    try:
        precision_tiers.check_matmul_precision("source-fp32" if rounded else "tf32")
    except errors.InvalidInputError:
        pass
    else:
        raise AssertionError("accepted the wrong precision tier")

check()
mx.config.update(key, 1)
check()
with mx.config.scoped_update(MLX_ENABLE_TF32=0):
    check()
check()
mx.config.update(key, 0)
check()
try:
    precision_tiers.prepare_runtime("tf32")
except errors.InvalidInputError:
    assert os.environ[key] == "0"
else:
    raise AssertionError("overrode explicit FP32 config")
"""
    env = {**os.environ, runtime.TF32_VARIABLE: "0"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.parametrize(("profile", "variable"), [("tf32", "1"), ("source-fp32", "0")])
def test_require_runtime_serializes_concurrent_tf32_updates(
    monkeypatch: pytest.MonkeyPatch, profile: Precision, variable: str,
) -> None:
    """A waiting check must not observe a failing one's MLX_ENABLE_TF32=1 before rollback."""
    import threading
    from typing import Protocol, cast

    from medmlx_core.typing import MlxRuntime

    class _LockProto(Protocol):
        def acquire(self, blocking: bool = ..., timeout: float = ...) -> bool: ...
        def release(self) -> None: ...
        def __enter__(self) -> bool: ...
        def __exit__(self, *_exc: object) -> None: ...

    failing_entered = threading.Event()
    second_acquiring = threading.Event()
    release_fail = threading.Event()
    second_entered = threading.Event()
    waiter_threads: set[threading.Thread] = set()
    errors_seen: list[BaseException] = []

    lock_name = next(name for name in vars(precision_tiers) if name.endswith("LOCK"))
    inner_lock = cast(_LockProto, getattr(precision_tiers, lock_name))

    class _TrackedLock:
        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if threading.current_thread() in waiter_threads and blocking:
                second_acquiring.set()
            return inner_lock.acquire(blocking, timeout)

        def release(self) -> None:
            inner_lock.release()

        def __enter__(self) -> bool:
            return self.acquire()

        def __exit__(self, *_exc: object) -> None:
            self.release()

    tracked_lock = _TrackedLock()

    def slow_fail() -> bool:
        failing_entered.set()
        assert release_fail.wait(timeout=5.0)
        assert not second_entered.is_set()
        return False

    def fast_ok() -> bool:
        second_entered.set()
        return True

    no_metal = cast(MlxRuntime, SimpleNamespace(metal=SimpleNamespace(is_available=slow_fail)))
    yes_metal = cast(MlxRuntime, SimpleNamespace(metal=SimpleNamespace(is_available=fast_ok)))
    monkeypatch.setattr(precision_tiers, lock_name, tracked_lock)
    monkeypatch.setattr(runtime, "tf32_active", lambda: profile == "tf32")
    monkeypatch.setattr(precision_tiers, "tf32_active", lambda: profile == "tf32")
    monkeypatch.setenv(runtime.TF32_VARIABLE, "0")

    def run_failing() -> None:
        with pytest.raises(RuntimeError, match="Metal"):
            precision_tiers.require_runtime("tf32", mx=no_metal)

    def run_succeeding() -> None:
        try:
            assert failing_entered.wait(timeout=2.0)
            precision_tiers.require_runtime(profile, mx=yes_metal)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors_seen.append(exc)

    t1 = threading.Thread(target=run_failing)
    t2 = threading.Thread(target=run_succeeding)
    waiter_threads.add(t2)
    t1.start()
    t2.start()
    try:
        assert failing_entered.wait(timeout=2.0)
        assert tracked_lock.acquire(blocking=False) is False
        assert second_acquiring.wait(timeout=2.0)
        assert not second_entered.is_set()
    finally:
        release_fail.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
    assert tracked_lock.acquire(blocking=False)
    tracked_lock.release()
    assert not errors_seen and second_entered.is_set()
    assert os.environ.get(runtime.TF32_VARIABLE) == variable
