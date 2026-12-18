"""A stalled or broken import cannot make healthy declarations disappear."""

import os
import sys
import time
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from medmlx import registry


@pytest.mark.parametrize("fault", [
    "time.sleep(30)", "os.write(1, b'{}\\n')", "os.write(1, b'[' * 50000 + b'\\n')",
])
def test_discovery_recovers_without_metadata_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    marker = tmp_path / "pid"
    entries = [
        EntryPoint(name=name, value=f"{name}:MODEL", group="medmlx.models")
        for name in ("alpha", "middle", "omega")
    ]
    for entry in entries:
        prefix = ""
        if entry.name == "middle":
            prefix = f"""
import os, time
from pathlib import Path
marker = Path({str(marker)!r})
if not marker.exists():
    marker.write_text(str(os.getpid()))
    {fault}
"""
        (tmp_path / f"{entry.name}.py").write_text(
            prefix + f'MODEL = dict(id="{entry.name}", task="segmentation", label="OK")\n'
        )
    def installed(*, group: str) -> list[EntryPoint]:
        return entries

    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    monkeypatch.setattr(registry, "entry_points", installed)
    monkeypatch.setattr(registry, "_PROBE_TIMEOUT_SECONDS", 2.0)
    registry.clear_cache()
    try:
        started = time.monotonic()
        first = registry.discover()
        assert time.monotonic() - started < 2.5
        assert set(first.models) == {"alpha", "omega"}
        assert [error["entry_point"] for error in first.errors] == ["middle = middle:MODEL"]
        assert "middle" not in sys.modules
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)
        assert set(registry.discover().models) == {"alpha", "middle", "omega"}
    finally:
        registry.clear_cache()
