"""A fake installed model package that declares MedMLX entry points."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from importlib.metadata import distribution
from pathlib import Path
from typing import cast

import pytest
from mcp.types import CallToolResult, TextContent


def tool_json[T](result: CallToolResult, kind: type[T]) -> T:
    """Assert a tool call succeeded and decode its JSON TextContent payload."""
    assert not result.is_error, result.content
    assert result.structured_content is None
    text = next(item.text for item in result.content if isinstance(item, TextContent))
    return cast(T, json.loads(text))

_MODULE = '''
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Real adapters keep types from their MLX modules lazy; inline CLI arguments must not need them.
    from fakemlx_runtime import RunResult

THRESHOLD = {
    "id": "threshold",
    "label": "Threshold",
    "task": "segmentation",
    "run": "fakemlx:run",
    "readiness": "fakemlx:weights_missing",
    "summary": "Marks values above a level.",
}
SLEEPER = {"id": "sleeper", "label": "Sleeper", "task": "workflow", "run": "fakemlx:sleep"}
FAILING = {"id": "failing", "label": "Failing", "task": "workflow", "run": "fakemlx:fail"}
CRASHING = {"id": "crashing", "label": "Crashing", "task": "workflow", "run": "fakemlx:crash"}
INVALID = {"id": "invalid", "label": "Invalid", "task": "workflow"}
FUTURE = {"id": "future", "label": "Future", "task": "workflow", "run": "fakemlx:sleep",
          "future_field": True}


def run(image_path: str, output_path: str, *, level: float = 0.5) -> RunResult:
    """Threshold a JSON array.

    Args:
        image_path: JSON array of finite scalar values.
        output_path: Destination JSON mask.
        level: Unitless cutoff; values strictly greater become foreground.
    """
    values = json.loads(Path(image_path).read_text())
    mask = [value > level for value in values]
    Path(output_path).write_text(json.dumps(mask))
    return {"output_path": output_path, "foreground": sum(mask)}


def weights_missing() -> dict[str, object]:
    return {"ready": False, "reason": "weights not staged", "setup_hint": "stage the weights"}


def sleep(seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    return {}


def fail(message: str) -> dict[str, object]:
    from medmlx_core.errors import AssetNotReadyError
    raise AssetNotReadyError(message, hint="Run medmlx setup failing")


def crash() -> None:
    os._exit(3)
'''

_ENTRY_POINTS = """\
[medmlx.models]
threshold = fakemlx:THRESHOLD
sleeper = fakemlx:SLEEPER
failing = fakemlx:FAILING
crashing = fakemlx:CRASHING
invalid = fakemlx:INVALID
missing = fakemlx_absent:MODEL
"""


_FAMILIES = {
    "segment": ["fakemlx"],
    "generate": ["absent-mlx @ git+https://example.invalid/absent-mlx.git@v9.0.0"],
    "vision": [],
    "vlm": [],
}

USABLE_MLX = """
__version__ = "0.0-fake"
peak_bytes = 0


def get_peak_memory():
    return peak_bytes


def default_device():
    return "Device(gpu, 0)"


def device_info():
    return {"device_name": "Apple test GPU"}


class metal:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_info():
        return device_info()
"""
BROKEN_MLX = 'raise ImportError("simulated broken MLX installation")\n'
NO_METAL_MLX = USABLE_MLX.replace("return True", "return False")


def add_distribution(
    site: Path, name: str, entry_points: str = "", requires: list[str] | None = None
) -> None:
    info = site / f"{name.replace('-', '_')}-1.2.3.dist-info"
    info.mkdir()
    lines = ["Metadata-Version: 2.1", f"Name: {name}", "Version: 1.2.3"]
    lines += [f"Requires-Dist: {requirement}" for requirement in requires or []]
    (info / "METADATA").write_text("\n".join(lines) + "\n")
    if entry_points:
        (info / "entry_points.txt").write_text(entry_points)


def set_mlx(site: Path, source: str) -> None:
    """Shadow MLX with a fake whose import succeeds or fails, for the runtime probe."""

    (site / "mlx").mkdir(exist_ok=True)
    (site / "mlx" / "__init__.py").write_text("")
    (site / "mlx" / "core.py").write_text(source)


@pytest.fixture(autouse=True)
def run_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own machine-wide run registry."""
    folder = tmp_path / "runs"
    monkeypatch.setenv("MEDMLX_RUN_REGISTRY", str(folder))
    return folder


@pytest.fixture(autouse=True)
def peak_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep each test's measured peaks out of the machine's shared cache."""
    path = tmp_path / "peaks.json"
    monkeypatch.setenv("MEDMLX_PEAKS", str(path))
    return path


@pytest.fixture
def worker_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give isolated workers installed test providers without modifying the real environment."""
    environment = tmp_path / "worker-env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    python = environment / "bin" / "python"
    site = Path(subprocess.check_output(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip())
    dependencies = sysconfig.get_path("purelib")
    (site / "dependencies.pth").write_text(f"import site; site.addsitedir({dependencies!r})\n")
    monkeypatch.setattr(sys, "executable", str(python))
    return site


@pytest.fixture
def model_site(worker_site: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Install ``fakemlx``, fake families, and a usable fake MLX for this process and workers."""

    medmlx_entries = distribution("medmlx").read_text("entry_points.txt") or ""
    site = worker_site
    (site / "fakemlx").mkdir(parents=True)
    (site / "fakemlx" / "__init__.py").write_text(_MODULE)
    add_distribution(site, "fakemlx", _ENTRY_POINTS)
    requirements = [
        f"{item} ; extra == '{family}'" for family, members in _FAMILIES.items() for item in members
    ]
    add_distribution(site, "medmlx", entry_points=medmlx_entries, requires=requirements)
    set_mlx(site, USABLE_MLX)
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    importlib.invalidate_caches()
    # Each test writes its own copy of the fake package; never reuse another test's import.
    sys.modules.pop("fakemlx", None)
    # Discovery imports real model packages in-process, and some import mlx.core
    # at load; with the site first on sys.path that resolves to the fake MLX.
    # Scope both to this test so later tests see the real MLX again.
    real_mlx = {name: sys.modules.pop(name, None) for name in ("mlx", "mlx.core")}
    yield site
    sys.modules.pop("fakemlx", None)
    for name, module in real_mlx.items():
        sys.modules.pop(name, None)
        if module is not None:
            sys.modules[name] = module
