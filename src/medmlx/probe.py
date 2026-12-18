"""Report the MLX runtime from a child process, so a native failure stays contained."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from typing import cast

from medmlx._process import worker_command
from medmlx.payloads import MlxProbe, RuntimePayload

_TIMEOUT_SECONDS = 60
type _ProbeKey = tuple[
    str, tuple[str, ...], str | None, str | None, str | None, str | None, str | None
]
_CACHE: dict[_ProbeKey, RuntimePayload] = {}


def clear_cache() -> None:
    """Clear the cached MLX runtime probe results."""
    _CACHE.clear()


def _probe_environment() -> dict[str, str]:
    """Copy the parent environment without its ambient Python import path."""
    return {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}


def runtime_info() -> RuntimePayload:
    """Return platform facts and what MLX reports, probed in a child process.

    ``packages`` gives the installed versions of ``mlx``, ``medmlx-core`` and
    ``mcp`` (``None`` when absent). ``mlx.usable`` is true only on macOS arm64
    with Metal available; otherwise ``mlx.reason`` says why. A probe that
    exits nonzero or exceeds 60 seconds is reported as unusable rather than
    raised, containing native MLX failures in the child process. A usable probe
    does not validate a model, its input or its checkpoint.
    """

    packages = {name: _version(name) for name in ("mlx", "medmlx-core", "mcp")}
    cache_key: _ProbeKey = (
        sys.executable,
        tuple(sys.path),
        os.environ.get("PYTHONPATH"),
        os.environ.get("MLX_ENABLE_TF32"),
        packages["mlx"],
        packages["medmlx-core"],
        packages["mcp"],
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return deepcopy(cached)

    payload: RuntimePayload = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": packages,
        "mlx": {"usable": False},
    }
    try:
        completed = subprocess.run(
            worker_command("medmlx.probe"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
            env=_probe_environment(),
        )
    except subprocess.TimeoutExpired:
        payload["mlx"] = {"usable": False, "reason": f"probe timed out after {_TIMEOUT_SECONDS}s"}
        return payload
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()[-1:] or [f"exit {completed.returncode}"]
        payload["mlx"] = {"usable": False, "reason": f"probe failed: {detail[0]}"}
        return payload
    try:
        payload["mlx"] = cast(MlxProbe, json.loads(completed.stdout))
    except (ValueError, TypeError) as error:
        payload["mlx"] = {"usable": False, "reason": f"malformed probe output: {error}"}
        return payload
    if payload["mlx"]["usable"]:
        if len(_CACHE) >= 16:
            _CACHE.clear()
        _CACHE[cache_key] = deepcopy(payload)
    return payload


def _probe() -> MlxProbe:
    system, machine = platform.system(), platform.machine()
    if (system, machine) != ("Darwin", "arm64"):
        return {
            "usable": False,
            "reason": f"MedMLX requires macOS arm64 (Apple Silicon); found {system} {machine}",
        }
    try:
        import mlx.core as mx

        metal_available = bool(mx.metal.is_available())
        report: MlxProbe = {
            "usable": metal_available,
            "version": cast(str | None, getattr(mx, "__version__", None)),
            "metal_available": metal_available,
        }
        if not metal_available:
            return {**report, "reason": "MLX Metal GPU is not available"}
        report["default_device"] = str(mx.default_device())
        report["device_info"] = {
            str(key): _plain(value) for key, value in mx.device_info().items()
        }
        return report
    except Exception as error:
        return {"usable": False, "reason": f"{type(error).__name__}: {error}"}


def _plain(value: object) -> str | int | float | bool | None:
    return value if isinstance(value, str | int | float | bool) or value is None else str(value)


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> None:
    """Write the runtime probe once when invoked by a worker launcher."""
    print(json.dumps(_probe()))


if __name__ == "__main__":
    main()
