"""Explicit MLX host readiness. Never a silent fallback."""

from __future__ import annotations

import os
import platform
import re
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Protocol, cast

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion

if TYPE_CHECKING:
    from collections.abc import Generator

    from mlx.core import Device

    from medmlx_core.typing import ArrayTree, MlxRuntime

from medmlx_core.errors import InvalidInputError, MissingDependencyError

# mlx is a base dependency (platform-conditional on Darwin arm64 in pyproject.toml),
# never a pip extra, so no extra name can fix a missing or unsupported install;
# MissingDependencyError.extra documents None for exactly this case.
MLX_EXTRA: str | None = None
_UNSUPPORTED_HINT = (
    "Install medmlx-core on macOS Apple Silicon with Metal available, then call import_mlx()."
)
TF32_VARIABLE = "MLX_ENABLE_TF32"
CACHE_LIMIT_VARIABLE = "MEDMLX_MLX_CACHE_LIMIT_MB"
_MLX_VERSIONS = SpecifierSet(">=0.32.4,<0.34", prereleases=False)
_GIB = 1 << 30
_MIB = 1 << 20
_default_cache_limit_key: tuple[int, str | None] | None = None


def default_full_float32() -> None:
    """Default MLX to full-float32 products unless the user chose another setting.

    With ``MLX_ENABLE_TF32`` unset, MLX lets float32 matmul and some convolutions
    use reduced-precision products on M5, which can break numerical parity with
    reference implementations. MLX reads the variable when the process first runs such an
    operation and keeps that choice for the life of the process. This sets it to
    ``"0"`` only when it is unset; an explicit value, including ``"1"``, is kept.
    Importing ``medmlx_core`` on macOS calls it, so it is process-wide like
    :func:`import_mlx`'s device selection.
    """

    os.environ.setdefault(TF32_VARIABLE, "0")


def require_full_float32() -> None:
    """Reject reduced float32 matmul unless the user explicitly opted in.

    An explicit ``MLX_ENABLE_TF32`` other than ``"0"`` is the user's choice of
    reduced precision and is accepted. Otherwise a reduced product means MLX had
    already fixed its setting before :func:`default_full_float32` ran.

    Raises:
        MissingDependencyError: Float32 matmul uses reduced precision without an
            explicit opt-in.
    """

    if os.environ.get(TF32_VARIABLE, "0") != "0":
        return
    if _reduced_float32_matmul():
        raise MissingDependencyError(
            "MLX float32 matmul is using reduced precision; float32 results would not "
            "match the reference implementations",
            extra=MLX_EXTRA,
            hint=f"Set {TF32_VARIABLE}=0 before the process runs any MLX operation, "
            f"or set {TF32_VARIABLE}=1 to accept reduced precision.",
        )


def request_tf32(enabled: bool = True) -> None:
    """Opt into MLX TF32 float32 products before the process's first float32 matmul.

    MLX reads ``MLX_ENABLE_TF32`` when the process runs its first float32 matrix
    multiplication and fixes that choice for the process lifetime. Calling this
    with ``enabled=True`` sets ``MLX_ENABLE_TF32=1``; ``enabled=False`` leaves
    the environment unchanged.
    """
    if enabled:
        os.environ[TF32_VARIABLE] = "1"


def tf32_active() -> bool:
    """Return the cached process-wide TF32 float32 matmul status."""
    return _reduced_float32_matmul()


def require_tf32() -> None:
    """Require reduced-precision TF32 float32 products to be active in this process.

    Raises:
        InvalidInputError: The host or process is running full-precision float32
            products instead of TF32 (e.g. non-M5 hardware or an earlier float32
            product fixed ``MLX_ENABLE_TF32=0``).
    """
    if not _reduced_float32_matmul():
        raise InvalidInputError(
            "precision='tf32' is not active: it requires an Apple M5 or newer GPU on "
            "macOS 26.2 or newer and MLX started with MLX_ENABLE_TF32=1 before the "
            "process's first float32 product."
        )


@dataclass(frozen=True, slots=True)
class MlxHostReport:
    """Host facts gathered before an explicit native MLX run.

    ``available`` is True only when the host is macOS on Apple Silicon, ``mlx``
    imports with a supported version, and its Metal GPU is available. When it is
    False, ``reason`` says which check failed and ``hint`` says how to proceed;
    both are None when it is True. Probed facts that do not apply or cannot be
    read are None: ``mlx_version`` without an importable MLX, ``macos_version``
    and ``memory_bytes`` off macOS, and ``apple_chip`` off Apple Silicon.
    ``apple_chip`` falls back to the machine string (``arm64``) when the CPU brand
    string cannot be read. ``memory_bytes`` is total physical memory in bytes.
    """

    available: bool
    mlx_version: str | None
    macos_version: str | None
    apple_chip: str | None
    memory_bytes: int | None
    python_version: str
    platform_system: str
    platform_machine: str
    reason: str | None
    hint: str | None

    def to_payload(self) -> dict[str, object]:
        """Return every field as a JSON-serializable mapping keyed by field name."""
        return {
            "available": self.available,
            "mlx_version": self.mlx_version,
            "macos_version": self.macos_version,
            "apple_chip": self.apple_chip,
            "memory_bytes": self.memory_bytes,
            "python_version": self.python_version,
            "platform_system": self.platform_system,
            "platform_machine": self.platform_machine,
            "reason": self.reason,
            "hint": self.hint,
        }


def probe_mlx_runtime() -> MlxHostReport:
    """Probe the host for a usable MLX Metal runtime without selecting a fallback.

    Checks in order: the host is Darwin arm64; ``mlx`` imports and its version is
    at least 0.32.4 and below 0.34 (three numeric components, so pre-release
    strings are rejected); and ``mlx.core.metal.is_available()``. Does not raise
    for an unsupported host; the first failed check is recorded in the report.
    Importing ``mlx`` is the only side effect, and it does not change the default
    device.
    """

    system = platform.system()
    machine = platform.machine()
    mx, version, reason = _inspect_backend(system, machine)
    return MlxHostReport(
        available=mx is not None,
        mlx_version=version,
        macos_version=_macos_version(system),
        apple_chip=_apple_chip(system, machine),
        memory_bytes=_memory_bytes(system),
        python_version=platform.python_version(),
        platform_system=system,
        platform_machine=machine,
        reason=reason,
        hint=_UNSUPPORTED_HINT if reason is not None else None,
    )


def require_mlx_runtime() -> MlxHostReport:
    """Return the host report if MLX is available, else raise.

    Raises:
        MissingDependencyError: ``probe_mlx_runtime`` reports the host unavailable;
            the message carries the probe's reason and hint.
    """

    report = probe_mlx_runtime()
    if report.available:
        return report
    raise MissingDependencyError(
        report.reason or "MLX is not available on this host",
        extra=MLX_EXTRA,
        hint=report.hint or _UNSUPPORTED_HINT,
    )


def require_mlx_device(device: str) -> MlxHostReport:
    """Check that ``device`` names MLX and that the host can run it.

    Args:
        device: Requested device name. Only ``"mlx"`` is accepted, ignoring case
            and surrounding whitespace; any other value is refused rather than
            mapped to another backend.

    Returns:
        The ready host report.

    Raises:
        MissingDependencyError: ``device`` is not ``"mlx"``, or the host cannot
            run MLX on Metal.
    """

    requested = device.strip().casefold()
    if requested != "mlx":
        raise MissingDependencyError(
            f"An MLX execution route requires an explicit mlx device; got {device!r}",
            extra=MLX_EXTRA,
            hint="Request the MLX runtime; no backend fallback is selected.",
        )
    return require_mlx_runtime()


def _load_mlx_core():
    # Infer the module itself so callers retain MLX's installed API signatures.
    import mlx.core as mx

    return mx


@cache
def _reduced_float32_matmul() -> bool:
    # 1 + 2**-15 needs 16 mantissa bits and TF32 keeps 10, so a reduced product
    # rounds it to 1. MLX takes the reduced path from 2x2 upward; the setting is
    # fixed per process, so one probe answers for the process.
    mx = _load_mlx_core()
    if not mx.metal.is_available():
        return False
    value = mx.full((2, 2), 1.0 + 2.0**-15, dtype=mx.float32)
    product = mx.matmul(value, mx.ones((2, 2), dtype=mx.float32), stream=mx.gpu)
    return product[0, 0].item() != 2.0 + 2.0**-14


def _inspect_backend(system: str, machine: str):
    """Check the execution requirements without collecting host-report metadata."""
    if (system, machine) != ("Darwin", "arm64"):
        return None, None, (
            "MLX inference requires macOS on Apple Silicon with Metal; "
            f"this host is {system} {machine}"
        )
    try:
        mx = _load_mlx_core()
    except ImportError:
        return None, None, "mlx is not installed"
    version, reason = _mlx_version(getattr(mx, "__version__", None))
    if reason is not None:
        return None, version, reason
    if not hasattr(mx, "metal") or not mx.metal.is_available():
        return None, version, "MLX Metal GPU is not available; refusing a CPU or host fallback"
    return mx, version, None


def _mlx_version(version: object) -> tuple[str | None, str | None]:
    if isinstance(version, str) and version.strip():
        return _checked_mlx_version(version)
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version

    try:
        return _checked_mlx_version(package_version("mlx"))
    except PackageNotFoundError:
        return None, "mlx is installed but reports no version"


def _checked_mlx_version(version: str) -> tuple[str, str | None]:
    with suppress(InvalidVersion):
        if version in _MLX_VERSIONS:
            return version, None
    return version, (
        f"MLX >=0.32.4,<0.34 is required; found {version}. Install a supported MLX version."
    )


def _macos_version(system: str) -> str | None:
    if system != "Darwin":
        return None
    version = platform.mac_ver()[0]
    return version or None


def _apple_chip(system: str, machine: str) -> str | None:
    if system != "Darwin" or machine != "arm64":
        return None
    try:
        import subprocess

        completed = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return machine
    brand = completed.stdout.strip()
    return brand or machine


def _memory_bytes(system: str) -> int | None:
    if system != "Darwin":
        return None
    try:
        import subprocess

        completed = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    raw = completed.stdout.strip()
    if not raw.isdigit():
        return None
    return int(raw)


def recommended_cache_limit_bytes(total_memory_bytes: int | None = None) -> int:
    """Choose a bounded MLX free-buffer cache cap from host unified memory.

    Uncapped MLX allocator caches hold gigabytes of freed buffers between sliding
    windows and cases, doubling or quadrupling process footprint on 16-32 GB Macs
    with negligible wall-time gain.
    """
    total = _memory_bytes(platform.system()) if total_memory_bytes is None else total_memory_bytes
    if total is None:
        return _GIB
    if total <= 24 * _GIB:
        return 512 * _MIB
    if total <= 48 * _GIB:
        return _GIB
    return 2 * _GIB


def cache_limit_bytes(default_bytes: int | None = None) -> int | None:
    """Return the MLX free-buffer cache cap in bytes, or None when it is turned off.

    ``MEDMLX_MLX_CACHE_LIMIT_MB`` replaces ``default_bytes`` when set: a non-negative
    integer in MiB, or ``off`` / ``unlimited`` / ``none`` for no cap. Without
    ``default_bytes`` the default is :func:`recommended_cache_limit_bytes`.

    Raises:
        InvalidInputError: The variable holds any other value.
    """
    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return recommended_cache_limit_bytes() if default_bytes is None else default_bytes
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return None
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) * _MIB


@contextmanager
def bounded_cache_limit(
    mx: MlxRuntime, default_bytes: int | None = None
) -> Generator[int | None]:
    """Cap MLX's free-buffer cache for one run and restore the caller's limit on exit.

    The cap is :func:`cache_limit_bytes`. A stricter limit already in force is kept.
    Yields the limit in effect, or None when the environment turns the cap off and
    the current limit is left alone. The limit is process-global, so callers that
    run on several threads must hold their own lock around this.
    """
    cap = cache_limit_bytes(default_bytes)
    if cap is None:
        yield None
        return
    previous = mx.set_cache_limit(cap)
    try:
        if previous < cap:
            mx.set_cache_limit(previous)
        yield min(previous, cap)
    finally:
        mx.set_cache_limit(previous)


def apply_default_cache_limit(
    mx: MlxRuntime | None = None, *, limit_bytes: int | None = None
) -> int | None:
    """Apply a RAM-adaptive MLX cache limit unless disabled by ``MEDMLX_MLX_CACHE_LIMIT_MB``.

    Set ``MEDMLX_MLX_CACHE_LIMIT_MB`` to a non-negative integer in MiB to override
    the default cap, or to ``off`` / ``unlimited`` to leave MLX uncapped.
    """
    target: int | None = limit_bytes
    if target is None:
        target = cache_limit_bytes()
        if target is None:
            return None
    elif isinstance(target, bool) or target < 0:
        raise InvalidInputError(f"limit_bytes must be non-negative; got {target}")
    runtime = import_mlx() if mx is None else mx
    setter = getattr(runtime, "set_cache_limit", None)
    if callable(setter):
        setter(target)
        return target
    return None


def import_mlx() -> MlxRuntime:
    """Import ``mlx.core``, make the Metal GPU the default device and check float32.

    The default device is process-global, so this changes it for every MLX user
    in the process.

    Returns:
        The ``mlx.core`` module.

    Raises:
        MissingDependencyError: The host is not supported, MLX is missing or an
            unsupported version, Metal is unavailable, the default device is
            still not the GPU after selecting it, or float32 matmul is reduced
            precision without an explicit opt-in (:func:`require_full_float32`).
    """
    global _default_cache_limit_key

    mx, _, reason = _inspect_backend(platform.system(), platform.machine())
    if mx is None:
        assert reason is not None
        raise MissingDependencyError(reason, extra=MLX_EXTRA, hint=_UNSUPPORTED_HINT)
    mx.set_default_device(mx.gpu)
    current = str(mx.default_device()).casefold()
    if "gpu" not in current:
        raise MissingDependencyError(
            f"MLX default device is {mx.default_device()!s}, not GPU",
            extra=MLX_EXTRA,
            hint=_UNSUPPORTED_HINT,
        )
    require_full_float32()
    runtime = cast("MlxRuntime", mx)
    key = (id(runtime), os.environ.get(CACHE_LIMIT_VARIABLE))
    if key != _default_cache_limit_key:
        apply_default_cache_limit(runtime)
        _default_cache_limit_key = key
    return runtime


def evaluate(*values: ArrayTree) -> None:
    """Materialize lazy MLX arrays on the default Metal GPU runtime."""
    import_mlx().eval(*values)


@lru_cache(maxsize=1)
def _macos_release() -> tuple[int, ...]:
    """Major and minor macOS version; ``platform.mac_ver`` reads a plist on every call."""
    return tuple(int(part) for part in (platform.mac_ver()[0] or "0").split(".")[:2])


def _apple_gpu(mx: MlxRuntime | None) -> tuple[int, str] | None:
    """Return the Apple GPU family number and its last architecture letter."""
    runtime = import_mlx() if mx is None else mx
    if not runtime.metal.is_available():
        return None
    # The caller can select the CPU as default while running Metal kernels.
    architecture = str(runtime.device_info(runtime.gpu).get("architecture", ""))
    match = re.fullmatch(r"applegpu_g(\d+)\w*", architecture)
    return None if match is None else (int(match.group(1)), architecture[-1])


def apple_gpu_generation(mx: MlxRuntime | None = None) -> int | None:
    """Return the Apple GPU family number (for example ``17`` on M5), or ``None``.

    The number alone does not show whether the GPU has NAX: an A18 Pro is also
    ``17``. Use :func:`supports_nax` for that.
    """
    gpu = _apple_gpu(mx)
    return None if gpu is None else gpu[0]


def _has_nax(gpu: tuple[int, str]) -> bool:
    """Whether the GPU has neural accelerators, by the same rule as MLX.

    Phone-class GPUs (``applegpu_g17p``, used in some Macs) gained them one
    generation later than the M-series.
    """
    generation, variant = gpu
    return generation >= (18 if variant == "p" else 17)


def supports_nax(mx: MlxRuntime | None = None) -> bool:
    """Whether the GPU has neural accelerators (M5 family) and macOS is 26.2 or newer."""
    gpu = _apple_gpu(mx)
    return gpu is not None and _has_nax(gpu) and _macos_release() >= (26, 2)


def supports_pre_nax_simdgroup_conv(mx: MlxRuntime | None = None) -> bool:
    """Whether Metal is an Apple GPU without neural accelerators (M1-M4 simdgroup MMA)."""
    gpu = _apple_gpu(mx)
    return gpu is not None and not _has_nax(gpu)


class DeviceRuntime(Protocol):
    """Anything exposing ``default_device()``, typically ``mlx.core``."""

    def default_device(self) -> Device: ...


def mlx_default_device_name(mx: DeviceRuntime) -> str:
    """Return the live MLX default-device string."""

    return str(mx.default_device())


__all__ = [
    "CACHE_LIMIT_VARIABLE",
    "MLX_EXTRA",
    "MlxHostReport",
    "apple_gpu_generation",
    "apply_default_cache_limit",
    "bounded_cache_limit",
    "cache_limit_bytes",
    "evaluate",
    "import_mlx",
    "mlx_default_device_name",
    "probe_mlx_runtime",
    "recommended_cache_limit_bytes",
    "request_tf32",
    "require_mlx_device",
    "require_mlx_runtime",
    "require_tf32",
    "supports_nax",
    "supports_pre_nax_simdgroup_conv",
    "tf32_active",
]
