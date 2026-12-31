"""Agent-facing contracts: readiness that can say ready, weight downloads as jobs,
coded errors, an optional root restriction, and background runs from Python."""

from __future__ import annotations

import gzip
import json
import math
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import anyio
import pytest
from mcp import Client

import medmlx
from medmlx import cli
from medmlx.payloads import JobPayload, JsonValue, RunCheck
from medmlx.server import build_server
from tests.conftest import add_distribution, tool_json

# A weight-free model with a NIfTI input, a model with automatic weights, and one
# whose weights can only be supplied by hand.
_AGENT_MODELS = '''
SHAPE = {"id": "shape", "label": "Shape", "task": "workflow", "run": "fakemlx:shape",
         "requires_weights": False, "validate_arguments": "fakemlx:validate_shape",
         "estimate_peak_bytes": "fakemlx:estimate_shape"}
WEIGHTED = {"id": "weighted", "label": "Weighted", "task": "workflow", "run": "fakemlx:weighted"}
MANUAL = {"id": "manual", "label": "Manual", "task": "workflow", "run": "fakemlx:weighted",
          "setup_supported": False}
PAIRED = {"id": "paired", "label": "Paired", "task": "workflow", "run": "fakemlx:paired",
          "weights_from": {"first_weights_path": "weighted", "second_weights_path": "other"}}


def estimate_shape(*, arguments, images, device):
    if images and images[0]["spacing_mm"] is not None:
        return int(images[0]["shape"][0] * images[0]["spacing_mm"][2] * 1e9)
    return None


def validate_shape(image_path):
    if image_path is None:
        raise ValueError("shape requires an image")


def shape(image_path: str | None = None) -> dict[str, object]:
    return {"image_path": image_path}


def weighted(image_path: str, weights_path: str | None = None) -> dict[str, object]:
    return {"weights_path": weights_path}


def paired(
    image_path: str, first_weights_path: str | None = None, second_weights_path: str | None = None,
) -> dict[str, object]:
    return {}
'''
_AGENT_ENTRY_POINTS = (
    "[medmlx.models]\nshape = fakemlx:SHAPE\nweighted = fakemlx:WEIGHTED\nmanual = fakemlx:MANUAL\n"
    "paired = fakemlx:PAIRED\n"
)
REVISION = "a" * 40


@pytest.fixture
def agent_site(model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The fake model site plus the agent models, with an empty managed weights cache."""
    add_distribution(model_site, "agent-mlx", _AGENT_ENTRY_POINTS)
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _AGENT_MODELS)
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "cache"))
    return model_site


def write_nifti(path: Path, shape: tuple[int, ...], *, version: int = 1, order: str = "<") -> Path:
    """Write a minimal valid int16 NIfTI file of zeros on a 1 mm grid.

    Readiness reads only the header, but it admits inputs as the runtimes'
    reader would, so the header must describe real voxels.
    """
    dims = (len(shape), *shape, *([1] * (7 - len(shape))))
    pixdim = (1.0,) * 8
    if version == 1:
        header = bytearray(348)
        struct.pack_into(f"{order}i", header, 0, 348)
        struct.pack_into(f"{order}8h", header, 40, *dims)
        struct.pack_into(f"{order}2h", header, 70, 4, 16)  # int16 datatype, bitpix
        struct.pack_into(f"{order}8f", header, 76, *pixdim)
        struct.pack_into(f"{order}f", header, 108, 352.0)
        header[123] = 2  # millimetres
        header[344:348] = b"n+1\0"
    else:
        header = bytearray(540)
        struct.pack_into(f"{order}i", header, 0, 540)
        header[4:12] = b"n+2\0\r\n\x1a\n"
        struct.pack_into(f"{order}2h", header, 12, 4, 16)
        struct.pack_into(f"{order}8q", header, 16, *dims)
        struct.pack_into(f"{order}8d", header, 104, *pixdim)
        struct.pack_into(f"{order}q", header, 168, 544)
        struct.pack_into(f"{order}i", header, 500, 2)
    data = bytes(header) + bytes(4) + bytes(2 * math.prod(shape))
    if path.name.endswith(".gz"):
        with gzip.open(path, "wb") as stream:
            stream.write(data)
    else:
        path.write_bytes(data)
    return path


def _row(model_id: str, arguments: dict[str, object], root: Path) -> RunCheck:
    return medmlx.check_run(model_id, root=root, **cast(dict[str, JsonValue], arguments))


def _with_client(
    root: Path, body: Callable[[Client], Awaitable[None]], *, restrict_paths: bool = False,
) -> None:
    async def run() -> None:
        async with Client(build_server(root, restrict_paths=restrict_paths)) as client:
            await body(client)

    anyio.run(run)


async def _error(client: Client, tool: str, arguments: dict[str, object]) -> str:
    """Call a tool that must fail and return its message after the SDK's prefix."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    text = "".join(getattr(item, "text", "") for item in result.content)
    prefix = f"Error executing tool {tool}: "
    return text.removeprefix(prefix)


def test_run_check_is_true_only_when_every_check_passes(agent_site: Path, tmp_path: Path) -> None:
    ct = write_nifti(tmp_path / "ct.nii.gz", (32, 32, 16))
    assert medmlx.nifti_shape(write_nifti(tmp_path / "b.nii", (8, 9, 2), order=">")) == [8, 9, 2]
    assert medmlx.nifti_shape(write_nifti(tmp_path / "c.nii", (5, 6, 7), version=2)) == [5, 6, 7]
    ready = _row("shape", {"image_path": "ct.nii.gz"}, tmp_path)
    assert ready["run_ready"] is True and ready["reason"] is None
    assert ready["weights"] == {"required": False, "source": None, "path": None}
    assert ready["image_checks"][0]["shape"] == [32, 32, 16]

    (tmp_path / "broken.nii.gz").write_bytes(b"not gzip")
    broken = _row("shape", {"image_path": "broken.nii.gz"}, tmp_path)
    assert broken["run_ready"] is False and "Unreadable NIfTI" in str(broken["reason"])

    (tmp_path / "image.json").write_text("[1]")
    unchecked = _row("shape", {"image_path": "image.json"}, tmp_path)
    assert unchecked["run_ready"] is None and "not NIfTI" in str(unchecked["reason"])

    downloads = _row("weighted", {"image_path": str(ct)}, tmp_path)
    assert (downloads["run_ready"], downloads["weights"]["source"]) == (None, "download")

    cached = tmp_path / "cache" / "weighted"
    cached.mkdir(parents=True)
    (cached / ".medmlx-revision").write_text(REVISION)
    from_cache = _row("weighted", {"image_path": str(ct)}, tmp_path)
    assert (from_cache["run_ready"], from_cache["weights"]) == (
        True, {"required": True, "source": "cache", "path": cached.as_posix()})

    (tmp_path / "weights").mkdir()
    supplied = _row("weighted", {"image_path": str(ct), "weights_path": "weights"}, tmp_path)
    assert (supplied["run_ready"], supplied["weights"]["source"]) == (True, "argument")

    manual = _row("manual", {"image_path": str(ct)}, tmp_path)
    assert manual["run_ready"] is False and "needs a local weights_path" in str(manual["reason"])

    # A workflow reads the cache of each model it names, and its weight folders
    # are weights rather than unchecked inputs.
    pending = _row("paired", {"image_path": str(ct)}, tmp_path)
    assert (pending["run_ready"], pending["weights"]["source"]) == (None, "download")
    other = tmp_path / "cache" / "other"
    other.mkdir()
    (other / ".medmlx-revision").write_text(REVISION)
    both_cached = _row("paired", {"image_path": str(ct)}, tmp_path)
    assert (both_cached["run_ready"], both_cached["weights"]) == (
        True, {"required": True, "source": "cache", "path": None})
    folders = {"first_weights_path": "weights", "second_weights_path": "weights"}
    both_given = _row("paired", {"image_path": str(ct), **folders}, tmp_path)
    assert (both_given["run_ready"], both_given["weights"]["source"]) == (True, "argument")


@pytest.mark.parametrize(("version", "order"), [(1, "<"), (2, ">")])
def test_header_estimate_controls_memory_fit(
    agent_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int, order: str,
) -> None:
    """Read spacing in microns in both header formats before comparing against available RAM."""
    from medmlx import memory

    path = write_nifti(tmp_path / "scan.nii", (3, 4, 5), version=version, order=order)
    header = bytearray(path.read_bytes())
    if version == 1:
        struct.pack_into(f"{order}3f", header, 80, 1000, 1000, 2000)
        header[123] = 3
    else:
        struct.pack_into(f"{order}3d", header, 112, 1000, 1000, 2000)
        struct.pack_into(f"{order}i", header, 500, 3)
    path.write_bytes(header)
    monkeypatch.setattr(memory, "available_bytes", lambda: 5_000_000_000)
    checked = medmlx.check_run("shape", image_path=path.name, root=tmp_path)
    assert checked["run_ready"] is True
    assert checked["image_checks"][0].get("spacing_mm") == [1.0, 1.0, 2.0]
    peak = checked["memory"]
    assert (peak["peak_memory_source"], peak["effective_peak_memory_gb"], peak["fits"]) == (
        "input_estimate", 6.0, False,
    )


def test_estimate_receives_paths_resolved_against_root(
    agent_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An estimator reading weights_path metadata sees the file under root, not the cwd."""
    seen: dict[str, object] = {}

    def record(*, arguments: dict[str, object], images: object, device: object) -> None:
        seen.update(arguments)

    path = write_nifti(tmp_path / "scan.nii", (3, 4, 5))
    header = bytearray(path.read_bytes())
    struct.pack_into("<3f", header, 80, 1, 1, 2)
    path.write_bytes(header)
    monkeypatch.setattr("fakemlx.estimate_shape", record)
    monkeypatch.chdir(tmp_path.parent)
    medmlx.check_run("shape", image_path=path.name, root=tmp_path)
    assert seen["image_path"] == tmp_path / "scan.nii"


def test_check_cli_rejects_provider_argument_error(
    agent_site: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["check", "shape", "--root", str(tmp_path)]) == 1
    check = json.loads(capsys.readouterr().out)
    assert (check["run_ready"], check["arguments_valid"]) == (False, False)
    assert "shape requires an image" in check["reason"]


def test_setup_model_downloads_as_a_job_and_rejects_manual_assets(
    agent_site: Path, tmp_path: Path,
) -> None:
    async def body(client: Client) -> None:
        started = await client.call_tool("setup_model", {"model_id": "shape"})
        job = tool_json(started, JobPayload)
        finished = await client.call_tool("get_job", {"job_id": job["job_id"], "wait_seconds": 60})
        payload = tool_json(finished, JobPayload)
        assert payload["state"] == "completed", payload["log_tail"]
        assert payload.get("result") == {
            "model_id": "shape", "arguments": {}, "source_url": None, "revision": None}
        manual = await _error(client, "setup_model", {"model_id": "manual"})
        assert manual.startswith("manual_setup: ") and "\nNext: " in manual
        assert (await _error(client, "setup_model", {"model_id": "absent"})).startswith(
            "unknown_model: ")
        assert (await _error(client, "get_job", {"job_id": "nope"})).startswith("unknown_job: ")

    _with_client(tmp_path, body)


def test_restricted_root_rejects_paths_outside_it(agent_site: Path, tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    write_nifti(root / "ct.nii.gz", (4, 4, 4))
    write_nifti(root / "ct.nii", (4, 4, 4))
    outside = write_nifti(tmp_path / "outside.nii.gz", (4, 4, 4))

    async def body(client: Client) -> None:
        for name in ("ct.nii.gz", "ct.nii"):
            inside = await client.call_tool(
                "check_run", {"model_id": "shape", "arguments": {"image_path": name}})
            assert tool_json(inside, RunCheck)["run_ready"] is True
        requests: tuple[tuple[str, dict[str, object]], ...] = (
            ("check_run", {"model_id": "shape", "arguments": {"image_path": str(outside)}}),
            ("run_model", {"model_id": "shape", "arguments": {"image_path": "../outside.nii.gz"}}),
            ("run_model", {"model_id": "shape",
                           "arguments": {"image_paths": {"ct": "../outside.nii.gz"}}}),
        )
        for tool, arguments in requests:
            assert (await _error(client, tool, arguments)).startswith("path_outside_root: ")

    _with_client(root, body, restrict_paths=True)


def test_python_start_returns_at_once_and_can_wait_or_cancel(
    model_site: Path, tmp_path: Path,
) -> None:
    (tmp_path / "image.json").write_text("[0.1, 0.9]")
    arguments: dict[str, JsonValue] = {"image_path": "image.json", "output_path": "mask.json"}
    finished = medmlx.start("threshold", **arguments, root=tmp_path).wait()
    assert finished.job["state"] == "completed"
    with medmlx.start("sleeper", seconds=30, root=tmp_path) as run:
        assert run.status()["state"] == "running"
        with pytest.raises(TimeoutError):
            run.wait(timeout=0.2)
        assert run.cancel()["state"] == "cancelled"
