"""MCP contracts: stdio wiring, entry point discovery, and supervised runs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import cast

import anyio
import pytest
from mcp import Client, MCPError, StdioServerParameters
from mcp.types import TextResourceContents

from medmlx import api, cli
from medmlx.payloads import (
    DiscoveryError,
    JobPayload,
    JobSummaryListPayload,
    JobSummaryPayload,
    ModelDescription,
    ModelListPagePayload,
    ModelPayload,
    ReadinessPayload,
    RecommendationPayload,
    RunCheck,
    RuntimeToolPayload,
    SessionClosePayload,
    SessionPayload,
    SessionStepPayload,
)
from medmlx.server import build_server
from tests.conftest import BROKEN_MLX, NO_METAL_MLX, add_distribution, set_mlx, tool_json

_TOOLS = {
    "cancel_job", "check_run", "close_session", "describe_model", "get_job", "list_jobs",
    "list_models", "model_readiness", "open_session",
    "recommend_models", "setup_model", "session_step", "run_model", "run_cohort", "runtime_info",
    "list_cases", "evaluate_cohort",
    "list_dicom_series", "convert_dicom", "export_dicom_seg", "summarize_output",
    "preview_output",
    "discover_cohort", "prepare_cohort", "qc_cohort",
}
_SERVED = ["crashing", "failing", "sleeper", "threshold"]
# Real MedMLX packages may be installed alongside the fakes; assertions look only at the fakes.
_FAKE_PACKAGES = {"fakemlx", "otherpkg", "loose-mlx"}
_FAKE_ENTRY_POINTS = ("fakemlx:", "fakemlx_absent:")


def _fake_ids(models: Sequence[ModelPayload]) -> list[str]:
    return sorted(model["id"] for model in models if model["package"] in _FAKE_PACKAGES)


def _fake_errors(errors: list[DiscoveryError]) -> list[DiscoveryError]:
    return [item for item in errors
            if item["entry_point"].split(" = ")[1].startswith(_FAKE_ENTRY_POINTS)]


def _with_client(
    root: Path, body: Callable[[Client], Awaitable[None]], *, restricted: bool = False,
) -> None:
    async def run() -> None:
        async with Client(build_server(root, restrict_paths=restricted)) as client:
            await body(client)

    anyio.run(run)


async def _call[T](client: Client, tool: str, arguments: dict[str, object], kind: type[T]) -> T:
    """Call a tool that must succeed and decode its JSON text content as ``kind``."""
    result = await client.call_tool(tool, arguments)
    return tool_json(result, kind)


async def _jobs(client: Client) -> list[JobSummaryPayload]:
    return (await _call(client, "list_jobs", {}, JobSummaryListPayload))["jobs"]


async def _start(client: Client, model_id: str, arguments: dict[str, object]) -> JobPayload:
    request: dict[str, object] = {"model_id": model_id, "arguments": arguments}
    return await _call(client, "run_model", request, JobPayload)


async def _finish(client: Client, model_id: str, arguments: dict[str, object]) -> JobPayload:
    started = await _start(client, model_id, arguments)
    assert started["state"] == "running"
    request: dict[str, object] = {"job_id": started["job_id"], "wait_seconds": 60}
    return await _call(client, "get_job", request, JobPayload)


def _check_input_descriptions(owner: str, schema: dict[str, object]) -> None:
    fields = cast(dict[str, dict[str, object]], schema.get("properties", {}))
    for name, field in fields.items():
        description = field.get("description")
        assert isinstance(description, str) and description.strip(), f"{owner}.{name}"


def test_stdio_server_discovers_models_and_reports_the_runtime(
    model_site: Path, tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    server = StdioServerParameters(command=sys.executable,
                                   args=["-m", "medmlx", "serve", "--root", str(root)],
                                   env=dict(os.environ), cwd=tmp_path)

    async def run() -> None:
        async with Client(server) as client:
            listed_tools = (await client.list_tools()).tools
            assert {tool.name for tool in listed_tools} == _TOOLS
            guide = (Path(__file__).parents[1] / "docs/mcp.md").read_text(encoding="utf-8")
            table = guide.split("## Tool reference", 1)[1].strip().split("\n\n", 1)[0]
            documented = re.findall(r"^\| `([a-z_]+)` \| ([^|]+) \|", table, re.MULTILINE)
            assert sorted(name for name, _ in documented) == sorted(_TOOLS)
            for tool in listed_tools:
                assert tool.description and tool.description.strip(), tool.name
                _check_input_descriptions(tool.name, tool.input_schema)
                definitions = cast(dict[str, dict[str, object]], tool.input_schema.get("$defs", {}))
                for name, schema in definitions.items():
                    _check_input_descriptions(f"{tool.name}.{name}", schema)
                args = dict(documented)[tool.name].lower()
                required, _, optional = args.partition("optional")
                properties = cast(dict[str, object], tool.input_schema["properties"])
                expected = set(cast(list[str], tool.input_schema.get("required", [])))
                assert set(re.findall(r"`(\w+)`", required)) == expected, tool.name
                others = properties.keys() - expected
                assert set(re.findall(r"`(\w+)`", optional)) == others, tool.name
            assert all(tool.output_schema is None for tool in listed_tools)
            listed = await _call(
                client, "list_models", {"verbose": True, "limit": 200}, ModelListPagePayload,
            )
            assert _fake_ids(cast(Sequence[ModelPayload], listed["models"])) == _SERVED
            runtime = await _call(client, "runtime_info", {}, RuntimeToolPayload)
            assert runtime["root"] == root.resolve().as_posix()
            assert runtime["memory"]["max_runs"] == 1
            assert "runtime_packages" not in runtime
            assert runtime["mlx"] == {
                "usable": True, "version": "0.0-fake", "metal_available": True,
                "default_device": "Device(gpu, 0)",
                "device_info": {"device_name": "Apple test GPU"},
            }

    anyio.run(run)


def test_stdout_carries_only_protocol_messages(model_site: Path, tmp_path: Path) -> None:
    """A provider that prints while it is imported must not write to the client."""
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write('\nprint("provider banner")\n')
    requests: list[dict[str, object]] = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {
            "name": "describe_model", "arguments": {"model_id": "threshold"},
        }},
    ]
    with subprocess.Popen(
        [sys.executable, "-m", "medmlx", "serve", "--root", str(tmp_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as server:
        assert server.stdin is not None and server.stdout is not None
        for request in requests:
            server.stdin.write(json.dumps({"jsonrpc": "2.0", **request}) + "\n")
            server.stdin.flush()
            if "id" in request:
                assert json.loads(server.stdout.readline())["id"] == request["id"]
        rest, errors = server.communicate(timeout=30)
    assert rest == ""
    assert "provider banner" in errors


def test_missing_output_error_says_what_is_wrong(model_site: Path, tmp_path: Path) -> None:
    async def body(client: Client) -> None:
        result = await client.call_tool("summarize_output", {"path": "absent.nii.gz"})
        assert result.is_error
        assert "filesystem_error: FileNotFoundError: " in str(result.content)

    _with_client(tmp_path, body)


@pytest.mark.parametrize("restricted", [False, True])
def test_run_model_executes_in_the_root_and_returns_the_result(
    model_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    (tmp_path / "values.json").write_text("[0.2, 0.7, 0.9]")

    async def body(client: Client) -> None:
        job = await _finish(client, "threshold",
                            {"image_path": "values.json", "output_path": "mask.json"})
        assert job["state"] == "completed", job["log_tail"]
        assert job.get("result") == {"output_path": "mask.json", "foreground": 2}

    _with_client(tmp_path, body, restricted=restricted)
    assert json.loads((tmp_path / "mask.json").read_text()) == [False, True, True]


@pytest.mark.parametrize("restricted", [False, True])
def test_run_cohort_tool_executes_multiple_cases_and_enforces_root(
    model_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    provider.write_text(
        provider.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class _CohortModel:\n"
        + "    def __init__(self, level=0.5):\n"
        + "        self.level = level\n"
        + "    def run(self, *, image_path, output_path):\n"
        + "        if Path(image_path).read_text() == 'crash':\n"
        + "            Path(output_path).write_text('partial')\n"
        + "            os._exit(3)\n"
        + "        return run(image_path, output_path, level=self.level)\n"
        + "    def close(self):\n"
        + "        pass\n"
        + "def load_model(*, level=0.5):\n"
        + "    return _CohortModel(level=level)\n"
    )
    (tmp_path / "a.json").write_text("[0.2, 0.8]")
    (tmp_path / "b.json").write_text("[0.9, 0.9]")

    async def body(client: Client) -> None:
        started = await _call(
            client,
            "run_cohort",
            {
                "model_id": "threshold",
                "preparation": {"level": 0.5},
                "cases": [
                    {"image_path": "a.json", "output_path": "out_a.json"},
                    {"image_path": "b.json", "output_path": "out_b.json"},
                ],
            },
            JobPayload,
        )
        job = await _call(
            client, "get_job", {"job_id": started["job_id"], "wait_seconds": 60}, JobPayload,
        )
        assert job["state"] == "completed", job["log_tail"]
        assert job.get("result") == {
            "succeeded": 2, "failed": 0,
            "cases": [
                {"index": 0, "ok": True, "result": {"output_path": "out_a.json", "foreground": 1}},
                {"index": 1, "ok": True, "result": {"output_path": "out_b.json", "foreground": 2}},
            ]
        }
        arguments: dict[str, object] = {
            "model_id": "threshold", "batch_size": 1,
            "checkpoint_dir": "checkpoints", "csv_path": "study.csv",
            "cases": [
                {"case_id": "CT1", "image_path": "a.json", "output_path": "saved_a.json"},
                {"case_id": "CT2", "image_path": "b.json", "output_path": "saved_b.json"},
            ],
        }

        async def cohort(**options: object) -> JobPayload:
            started = await _call(client, "run_cohort", {**arguments, **options}, JobPayload)
            return await _call(
                client, "get_job", {"job_id": started["job_id"], "wait_seconds": 60}, JobPayload,
            )

        if restricted:
            (tmp_path / "b.json").write_text("crash")
            failed = await cohort()
            assert failed["state"] == "failed" and failed["exit_code"] == 3, failed
            assert "progress" in failed and failed["progress"]["completed"] == 1
            assert (tmp_path / "saved_a.json").is_file()
            assert (tmp_path / "checkpoints" / "case-000000.json").is_file()
            assert not (tmp_path / "saved_b.json").exists()
            assert not (tmp_path / "study.csv").exists()
            (tmp_path / "b.json").write_text("[0.9, 0.9]")

        completed = await cohort(resume=restricted)
        assert completed["state"] == "completed", completed
        assert "progress" in completed and completed["progress"]["skipped"] == int(restricted)
        assert json.loads((tmp_path / "saved_b.json").read_text()) == [True, True]
        table = (tmp_path / "study.csv").read_text()
        assert "CT1" in table and "saved_a.json" in table and "/paths/root/" not in table
        again = await cohort(resume=True)
        assert again["state"] == "completed", again
        assert "progress" in again and again["progress"]["skipped"] == 2
        assert (tmp_path / "study.csv").read_text() == table
        if restricted:
            for key, value in (("checkpoint_dir", "../outside"), ("csv_path", "../table.csv")):
                rejected = await client.call_tool("run_cohort", {**arguments, key: value})
                assert rejected.is_error
            blocked = await client.call_tool(
                "run_cohort",
                {
                    "model_id": "threshold",
                    "cases": [{"image_path": "/etc/hosts", "output_path": "out_c.json"}],
                },
            )
            assert blocked.is_error

    _with_client(tmp_path, body, restricted=restricted)
    assert json.loads((tmp_path / "out_a.json").read_text()) == [False, True]
    assert json.loads((tmp_path / "out_b.json").read_text()) == [True, True]


def test_worker_failures_are_reported_and_the_server_keeps_serving(
    model_site: Path, tmp_path: Path,
) -> None:
    async def body(client: Client) -> None:
        failed = await _finish(client, "failing", {"message": "bad input"})
        assert failed["state"] == "failed"
        assert failed.get("error") == {
            "type": "AssetNotReadyError", "message": "bad input",
            "category": "AssetNotReadyError", "hint": "Run medmlx setup failing",
        }
        crashed = await _finish(client, "crashing", {})
        assert crashed["state"] == "failed" and crashed["exit_code"] == 3
        error = crashed.get("error")
        assert error is not None and error["type"] == "WorkerExited"
        listed = await _call(
            client, "list_models", {"verbose": True, "limit": 200}, ModelListPagePayload,
        )
        assert _fake_ids(cast(Sequence[ModelPayload], listed["models"])) == _SERVED

    _with_client(tmp_path, body)


@pytest.mark.parametrize(
    ("result", "error_type"),
    [
        ("[1, 2]", "TypeError"),
        ('{"details": [{False: "value"}]}', "TypeError"),
        ('{"details": {"value": object()}}', "TypeError"),
        ('{"details": {"value": float("nan")}}', "ValueError"),
    ],
    ids=["not-an-object", "non-string-key", "not-serializable", "non-finite"],
)
def test_run_result_contract_reports_invalid_output(
    model_site: Path, tmp_path: Path, result: str, error_type: str,
) -> None:
    (model_site / "invalid_result.py").write_text(
        'MODEL = {"id": "invalid-result", "label": "Invalid result", "task": "workflow", '
        '"run": "invalid_result:run"}\n'
        f"def run():\n    return {result}\n"
    )
    add_distribution(
        model_site, "invalid-result", "[medmlx.models]\ninvalid-result = invalid_result:MODEL\n"
    )

    async def body(client: Client) -> None:
        job = await _finish(client, "invalid-result", {})
        assert job["state"] == "failed" and job["exit_code"] == 1
        error = job.get("error")
        assert error is not None and error["type"] == error_type

    _with_client(tmp_path, body)


@pytest.mark.parametrize(
    ("model_id", "arguments"),
    [("threshold", {"image_path": "a", "output_path": "b", "bogus": 1}), ("nope", {})],
    ids=["bad-arguments", "unknown-model"],
)
def test_run_model_rejects_bad_requests_before_starting_a_worker(
    model_site: Path, tmp_path: Path, model_id: str, arguments: dict[str, object],
) -> None:
    async def body(client: Client) -> None:
        result = await client.call_tool("run_model", {"model_id": model_id, "arguments": arguments})
        assert result.is_error
        assert await _jobs(client) == []

    _with_client(tmp_path, body)


def test_cancel_job_stops_a_running_worker(model_site: Path, tmp_path: Path) -> None:
    async def body(client: Client) -> None:
        started = await _start(client, "sleeper", {"seconds": 30})
        job = await _call(client, "cancel_job", {"job_id": started["job_id"]}, JobPayload)
        assert job["state"] == "cancelled" and job["exit_code"] != 0

    _with_client(tmp_path, body)


def test_run_model_limits_a_session_to_one_active_worker(
    model_site: Path, tmp_path: Path,
) -> None:
    async def body(client: Client) -> None:
        first = await _start(client, "sleeper", {"seconds": 30})
        rejected = await client.call_tool(
            "run_model", {"model_id": "sleeper", "arguments": {"seconds": 30}})
        assert rejected.is_error
        assert [job["job_id"] for job in await _jobs(client)] == [first["job_id"]]
        await _call(client, "cancel_job", {"job_id": first["job_id"]}, JobPayload)
        assert (await _finish(client, "sleeper", {"seconds": 0.1}))["state"] == "completed"

    _with_client(tmp_path, body)


def test_discovery_reports_bad_entry_points_and_drops_duplicate_ids(
    model_site: Path, tmp_path: Path,
) -> None:
    add_distribution(model_site, "otherpkg", "[medmlx.models]\nsleeper2 = fakemlx:SLEEPER\n")

    async def body(client: Client) -> None:
        listed = await _call(
            client, "list_models", {"verbose": True, "limit": 200}, ModelListPagePayload,
        )
        assert _fake_ids(cast(Sequence[ModelPayload], listed["models"])) == [
            "crashing", "failing", "threshold",
        ]
        assert {item["entry_point"] for item in _fake_errors(listed["discovery_errors"])} == {
            "invalid = fakemlx:INVALID",
            "missing = fakemlx_absent:MODEL",
            "sleeper = fakemlx:SLEEPER",
            "sleeper2 = fakemlx:SLEEPER",
        }

    _with_client(tmp_path, body)


def test_discovery_keeps_a_model_with_unknown_fields_and_warns(model_site: Path) -> None:
    add_distribution(model_site, "otherpkg", "[medmlx.models]\nfuture = fakemlx:FUTURE\n")
    listed = api.list_models()
    assert "future" in _fake_ids(listed["models"])
    assert [item for item in listed["discovery_warnings"]
            if item["entry_point"] == "future = fakemlx:FUTURE"] == [
        {"entry_point": "future = fakemlx:FUTURE",
         "warning": "Ignored unknown field(s): future_field"}]
    assert "future = fakemlx:FUTURE" not in {
        item["entry_point"] for item in listed["discovery_errors"]}


def test_models_command_prints_discovery_and_fails_on_bad_entry_points(
    model_site: Path,
) -> None:
    completed = subprocess.run([sys.executable, "-m", "medmlx", "models"],
                               capture_output=True, text=True, check=False)
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert _fake_ids(payload["models"]) == _SERVED
    assert len(_fake_errors(payload["discovery_errors"])) == 2


def test_readiness_and_description_come_from_the_package(
    model_site: Path, tmp_path: Path,
) -> None:
    async def body(client: Client) -> None:
        readiness = await _call(client, "model_readiness",
                                {"model_ids": ["threshold", "sleeper"]}, ReadinessPayload)
        assert readiness["mlx_usable"] is True
        threshold, sleeper = readiness["models"]
        assert (threshold["runtime_ready"], sleeper["runtime_ready"]) == (False, True)
        assert threshold["setup_hint"] == "stage the weights"
        described = await _call(client, "describe_model", {"model_id": "threshold"},
                                ModelDescription)
        assert (described["package"], described["family"]) == ("fakemlx", "segment")
        assert [
            (row["name"], row["required"], row["default"]) for row in described["parameters"]
        ] == [("image_path", True, None), ("output_path", True, None), ("level", False, 0.5)]
        assert described["parameters"][2]["description"] == (
            "Unitless cutoff; values strictly greater become foreground."
        )

    _with_client(tmp_path, body)


@pytest.mark.parametrize("restricted", [False, True])
def test_check_run_checks_supplied_paths_without_running(
    model_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    (tmp_path / "image.json").write_text("[0.2, 0.8]")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + '\nTHRESHOLD.pop("readiness")\n')

    async def body(client: Client) -> None:
        async def check(model_id: str, arguments: dict[str, object]) -> RunCheck:
            request: dict[str, object] = {"model_id": model_id, "arguments": arguments}
            return await _call(client, "check_run", request, RunCheck)

        paths = {"output_path": "mask.json"}
        missing = await check("threshold", {"image_path": "absent.json", **paths})
        assert (missing["runtime_ready"], missing["run_ready"], missing["arguments_valid"]) == (
            True, False, True)
        assert str(tmp_path.resolve() / "absent.json") in str(missing["reason"])
        present = await check("threshold", {"image_path": "image.json", **paths})
        assert present["run_ready"] is None
        # root is MedMLX's own keyword; from a client it is just an unknown argument.
        invalid = await check("sleeper", {"seconds": 0, "root": "."})
        assert (invalid["run_ready"], invalid["arguments_valid"]) == (False, False)
        assert not (tmp_path / "mask.json").exists()
        assert await _jobs(client) == []

    _with_client(tmp_path, body, restricted=restricted)


@pytest.mark.parametrize("source", [BROKEN_MLX, NO_METAL_MLX], ids=["broken-mlx", "no-metal"])
def test_readiness_fails_every_model_when_mlx_is_unusable(
    model_site: Path, tmp_path: Path, source: str,
) -> None:
    set_mlx(model_site, source)

    async def body(client: Client) -> None:
        runtime = await _call(client, "runtime_info", {}, RuntimeToolPayload)
        assert runtime["mlx"]["usable"] is False and runtime["mlx"].get("reason")
        readiness = await _call(client, "model_readiness",
                                {"model_ids": ["threshold", "sleeper"]}, ReadinessPayload)
        assert readiness["mlx_usable"] is False
        assert [row["runtime_ready"] for row in readiness["models"]] == [False, False]
        assert readiness["models"][0]["setup_hint"] == "stage the weights"
        listed = await _call(
            client, "list_models", {"verbose": True, "limit": 200}, ModelListPagePayload,
        )
        assert _fake_ids(cast(Sequence[ModelPayload], listed["models"])) == _SERVED
        result = await client.call_tool(
            "run_model", {"model_id": "sleeper", "arguments": {"seconds": 0}})
        assert result.is_error
        assert await _jobs(client) == []

    _with_client(tmp_path, body)


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "x86_64"), ("Windows", "arm64")])
def test_runtime_probe_rejects_unsupported_hosts_before_importing_mlx(
    model_site: Path, system: str, machine: str,
) -> None:
    set_mlx(model_site, 'raise AssertionError("MLX must not import on unsupported hosts")\n')
    code = (
        "import platform, runpy\n"
        f"platform.system = lambda: {system!r}\n"
        f"platform.machine = lambda: {machine!r}\n"
        "runpy.run_module('medmlx.probe', run_name='__main__')\n"
    )
    completed = subprocess.run([sys.executable, "-c", code],
                               check=True, capture_output=True, text=True)
    report = json.loads(completed.stdout)
    assert report["usable"] is False
    assert f"{system} {machine}" in report["reason"]  # Not the import of the poisoned MLX.


def test_package_import_loads_no_mlx_or_reference_stack() -> None:
    code = (
        "import sys\n"
        "import medmlx.server\n"
        "assert medmlx.list_models()['models']\n"
        "loaded = {name.split('.')[0] for name in sys.modules}\n"
        "assert not loaded & {'mlx', 'torch', 'monai'}, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_find_cohort_by_declared_label_across_python_cli_and_mcp(
    model_site: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD.update(summary="Abdominal CT", labels={2: "kidney_right", 3: "kidney_left",
                 4: "left adrenal gland", 23: "kidney_cyst_left"}, cohort="fakemlx:load_model")
SLEEPER.update(summary="Abdominal CT", labels={7: "left kidney"})
""")
    search = api.list_models("segmentation", "segment", query="CT left kidney")
    assert search["models"][0].get("matched_labels") == {
        "3": "kidney_left", "23": "kidney_cyst_left",
    }
    found = api.list_models("segmentation", "segment", query="CT", output_label="left kidney")
    assert [row["id"] for row in found["models"]] == ["threshold"]
    assert found["models"][0].get("matched_labels") == {"3": "kidney_left"}
    assert _fake_errors(found["discovery_errors"])

    # Invalid providers still make the CLI exit nonzero, even with valid matches.
    assert cli.main(["models", "--query", "ct", "--output-label", "LEFT kidney",
                     "--cohort", "--family", "segment"]) == 1
    assert json.loads(capsys.readouterr().out) == found

    async def body(client: Client) -> None:
        request: dict[str, object] = {
            "family": "segment", "query": "CT", "output_label": "left kidney", "cohort": True,
            "verbose": True,
        }
        page = await _call(client, "list_models", request, ModelListPagePayload)
        assert page["models"] == found["models"]
        assert page["discovery_errors"] == found["discovery_errors"]
        request["cohort"] = False
        other = await _call(client, "list_models", request, ModelListPagePayload)
        assert [row["id"] for row in other["models"]] == ["sleeper"]
        assert other["models"][0].get("matched_labels") == {"7": "left kidney"}

    _with_client(tmp_path, body)


def test_discovery_preserves_input_alternatives_and_runner_options(
    model_site: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["input_requirements"] = [
    {"images": {"image_path": {"modality": "MRI", "sequence": "t1"}}},
    {"images": {"image_path": {"modality": "CT", "units": "HU"}}, "arguments": {"ct": True}},
]
""")
    filtered = api.list_models(family="segment", modality="ct")
    assert [row["id"] for row in filtered["models"]] == ["threshold"]
    assert filtered["models"][0].get("input_requirements") == [
        {"images": {"image_path": {"modality": "CT", "units": "HU"}}, "arguments": {"ct": True}},
    ]
    scans = '[{"modality":"MRI","sequence":"T2"},{"modality":"CT","units":"hu"}]'
    assert cli.main(["models", "--family", "segment", "--available-inputs", scans]) == 1
    assert json.loads(capsys.readouterr().out) == filtered
    with pytest.raises(SystemExit) as invalid:
        cli.main(["models", "--available-inputs", "null"])
    assert invalid.value.code == 2

    async def body(client: Client) -> None:
        result = await _call(client, "list_models", {
            "family": "segment", "available_inputs": json.loads(scans), "verbose": True,
        }, ModelListPagePayload)
        assert result["models"] == filtered["models"]
        assert result["discovery_errors"] == filtered["discovery_errors"]
        typo = await client.call_tool("list_models", {
            "available_inputs": [{"modality": "MRI", "seq": "T2"}],
        })
        assert typo.is_error
        info = await _call(client, "describe_model", {"model_id": "threshold"}, ModelDescription)
        assert len(info.get("input_requirements", [])) == 2

    _with_client(tmp_path, body)
    filtered["models"][0].get("input_requirements", []).clear()
    assert len(api.describe_model("threshold").get("input_requirements", [])) == 2


def test_model_search_distinguishes_mentions_from_declared_outputs(model_site: Path) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD.update(summary="Liver tumor MRI reconstruction",
                 labels={1: "left kidney", 2: "right adrenal gland", 3: "liver"})
""")
    found = api.list_models(family="segment", query="MRI liver tumor")
    assert _fake_ids(found["models"]) == ["threshold"]
    assert found["models"][0].get("matched_labels") == {}
    assert not api.list_models(family="segment", output_label="liver tumor")["models"]
    assert not api.list_models(family="segment", query="right kidney")["models"]
    assert not api.list_models(family="segment", output_label="right kidney")["models"]
    assert not api.list_models(family="segment", query="CT")["models"]
    with pytest.raises(ValueError, match="query"):
        api.list_models(query="  --  ")


def test_runtime_info_shows_families_sub_packages_and_their_models(
    model_site: Path, tmp_path: Path,
) -> None:
    add_distribution(model_site, "loose-mlx", "[medmlx.models]\nloose = fakemlx:LOOSE\n")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + '\nLOOSE = {"id": "loose", "label": "Loose", '
                      '"task": "workflow", "run": "fakemlx:sleep"}\n')

    async def body(client: Client) -> None:
        runtime = await _call(
            client, "runtime_info", {"include_packages": True}, RuntimeToolPayload,
        )
        tree = runtime.get("runtime_packages")
        assert tree is not None
        families = {family["name"]: family["packages"] for family in tree["families"]}
        assert list(families) == ["segment", "generate", "vision", "vlm"]
        assert [(row["name"], row["models"]) for row in families["segment"]] == [
            ("fakemlx", _SERVED)]
        assert [(row["name"], row["version"]) for row in families["generate"]] == [
            ("absent-mlx", None)]
        assert "loose" in tree["other_models"]
        listed = await _call(
            client, "list_models", {"family": "segment", "limit": 200}, ModelListPagePayload,
        )
        assert sorted(model["id"] for model in listed["models"]) == _SERVED
        assert (await client.call_tool("list_models", {"family": "segmnet"})).is_error

    _with_client(tmp_path, body)
    with pytest.raises(SystemExit) as invalid:
        cli.main(["models", "--family", "segmnet"])
    assert invalid.value.code == 2


def test_checkpoint_catalog_does_not_register_or_qualify_research_sources(tmp_path: Path) -> None:
    async def body(client: Client) -> None:
        listed = api.list_checkpoints("nnunet-autopet")
        assert listed["checkpoints"]
        assert all(row["model_id"] == "nnunet-autopet" for row in listed["checkpoints"])
        assert all(row["qualification"] == "not_assessed_by_catalog"
                   for row in listed["checkpoints"])
        models = {
            row["id"]
            for row in (await _call(
                client, "list_models", {"limit": 200}, ModelListPagePayload,
            ))["models"]
        }
        assert not models & {row["id"] for row in listed["checkpoints"]}
        assert await _jobs(client) == []
        assert list(tmp_path.iterdir()) == []

    _with_client(tmp_path, body)


def test_recommendations_distinguish_requested_outputs_from_inputs(model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD.update(summary="Abdominal CT mask", labels={"1": "rib_left_1", "2": "lung_nodule"})
SLEEPER.update(task="report-generation", run="fakemlx:run", summary="CT reporting")
FAILING.update(task="feature-extraction", run="fakemlx:run", summary="Radiomics on a mask")
CRASHING.update(task="detection", run="fakemlx:run", summary="Lung nodule detections on CT")
""")

    def ranked(goal: str) -> list[str]:
        rows = api.recommend_models(goal, limit=25)["recommendations"]
        return [row["id"] for row in rows if row["id"] in _SERVED]

    assert ranked("generate an abdominal CT report")[0] == "sleeper"
    assert ranked("extract radiomics from a mask")[0] == "failing"
    assert ranked("detect lung nodules on CT")[0] == "crashing"
    assert ranked("segment the ribs") == ["threshold"]


def test_label_and_mask_specificity_in_recommendations(model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD.update(labels={str(i): f"rib_right_{i}" for i in range(1, 13)})
SLEEPER.update(task="segmentation", run="fakemlx:run", label="Rib fracture",
               labels={"1": "rib fracture"}, requires_weights=False)
FAILING.update(task="feature-extraction", run="fakemlx:run", summary="Whole-image radiomics")
CRASHING.update(task="feature-extraction", run="fakemlx:run", summary="Radiomics on a mask")
""")
    for goal, first, second in (
        ("segment the ribs", "threshold", "sleeper"),
        ("extract radiomics from a mask", "crashing", "failing"),
    ):
        rows = api.recommend_models(goal, limit=25)["recommendations"]
        ids = [row["id"] for row in rows]
        assert ids.index(first) < ids.index(second)


def test_recommendations_cover_every_named_anatomy_and_finding(
    model_site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from medmlx import cli, registry

    def model(**fields: object) -> str:
        return repr({"task": "segmentation", "run": "fakemlx:run", "requires_weights": False}
                    | fields)

    models = {
        "vessels": {"label": "Hepatic vessels", "labels": {"1": "hepatic vessel"},
                    "summary": "Hepatic vessels on portal venous CT."},
        "pancreas": {"label": "Pancreas", "labels": {"1": "pancreas"},
                     "summary": "Pancreas segmentation on CT."},
        "spine": {"label": "Spine", "labels": {"1": "vertebrae L1"}, "summary": "Spine CT."},
        "ribs": {"label": "Rib fractures", "labels": {"1": "rib fracture"},
                 "summary": "Rib fracture segmentation on chest CT."},
        "cxr": {"label": "Radiograph anatomy", "summary": "Lungs on a chest radiograph."},
        "kidney-old": {"label": "Kidney", "labels": {"1": "kidney"}, "summary": "Kidney CT.",
                       "superseded_by": "kidney-z"},
        "kidney-z": {"label": "Kidney", "labels": {"1": "kidney"}, "summary": "Renal CT."},
        "volumetry": {"label": "Organ volumetry", "task": "workflow",
                      "summary": "Measure the kidney or spleen from a CT."},
        "abdomen-report": {"label": "Abdominal report", "task": "report-generation",
                           "summary": "Draft findings for abdominal CT."},
        "report": {"label": "CT report", "task": "report-generation", "summary": "CT reporting."},
        "atlas": {"label": "Atlas", "summary": "Many structures on CT or MRI.",
                  "labels": {"1": "gallbladder", "2": "left kidney cyst", "3": "prostate"}},
        "stroke": {"label": "Stroke", "labels": {"1": "ischemic stroke lesion"},
                   "summary": "Ischemic stroke lesions on brain MRI."},
        "mets": {"label": "Brain metastases", "labels": {"1": "metastasis"},
                 "summary": "Brain metastases on MRI."},
        "gbm": {"label": "Glioblastoma", "labels": {"1": "enhancing tumor"},
                "summary": "Glioblastoma subregions on MRI."},
        "primary-lung-mets": {"label": "Metastases", "labels": {"1": "tumor"},
                              "summary": "Brain metastasis on MRI."},
        "cervix": {"label": "Cervical cancer", "labels": {"1": "cervical tumor"},
                   "summary": "Cervical tumors on pelvic MRI."},
        "any-tumor": {"label": "Whole-body tumors", "labels": {"1": "tumor"}, "summary": "PET/CT."},
        "liver-tumor": {"label": "Liver tumor", "labels": {"1": "tumor"}, "summary": "Liver CT."},
    }
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        for index, (model_id, fields) in enumerate(models.items()):
            stream.write(f"GOAL_{index} = {model(id=model_id, **fields)}\n")
    add_distribution(model_site, "goals-mlx", "[medmlx.models]\n" + "".join(
        f"{model_id} = fakemlx:GOAL_{index}\n" for index, model_id in enumerate(models)
    ))
    registry.clear_cache()
    discovered = registry.discover().models
    only = registry.Discovery(
        {name: discovered[name] for name in (*models, "compare-scans")}, [],
    )
    monkeypatch.setattr(registry, "discover", lambda: only)

    def ranked(goal: str) -> list[str]:
        return [row["id"] for row in api.recommend_models(goal, limit=25)["recommendations"]]

    # A shared phase or region does not make up for the wrong organ.
    assert ranked("pancreas segmentation portal venous CT") == ["pancreas"]
    assert ranked("fractures of the ribs on CT") == ["ribs"]
    # A volume request starts with the tool that reports one. A replaced model comes last.
    assert ranked("total kidney volume on CT")[:3] == ["volumetry", "kidney-z", "kidney-old"]
    # A question about change starts with the comparison, if some model finds the anatomy.
    assert ranked("has the kidney grown between two CT scans")[0] == "compare-scans"
    assert "compare-scans" not in ranked("aortic aneurysm growth since last CT")
    assert ranked("write a report for a chest CT") == ["report"]
    assert set(ranked("write a report for an abdominal CT")) == {"report", "abdomen-report"}

    # Each model covers half of this request, so neither is recommended.
    fracture = api.recommend_models("vertebral fracture on CT")
    assert fracture["recommendations"] == [] and fracture["total_matches"] == 0
    assert fracture.get("uncovered_terms") == []
    assert {row["id"]: row["missing_terms"] for row in fracture.get("partial_matches", [])} == {
        "ribs": ["vertebral"], "spine": ["fracture"],
    }
    cli.main(["recommend", "pneumothorax on chest x-ray", "--format", "table"])
    assert "Not covered by any candidate: pneumothorax" in capsys.readouterr().out
    # A finding counts only in the organ asked for, and a stroke lesion is not a tumor.
    assert ranked("segment kidney cysts on CT") == ["atlas"]
    for goal in ("segment pancreatic cysts on CT", "segment prostate cancer on MRI",
                 "segment the gallbladder and gallstones on CT"):
        assert ranked(goal) == []
    assert ranked("segment brain metastases on MRI") == ["mets", "primary-lung-mets"]
    # An ID can name the primary tumor, and a region can stand in the description.
    assert ranked("segment lung cancer on MRI") == []
    assert ranked("segment tumors on pelvic MRI") == ["cervix"]
    assert "cervix" not in ranked("segment head tumors on MRI")
    for word in ("hemangiomas", "abscesses"):
        assert ranked(f"segment liver {word} on CT") == []
    # Two sides of one scan are no change over time.
    assert "compare-scans" not in ranked("compare left and right kidney volumes on CT")
    for sides in ("", "left and right "):
        goal = f"compare {sides}kidney volumes between two CT scans"
        assert ranked(goal)[0] == "compare-scans"
    assert ranked("segment stroke lesions on MRI") == ["stroke"]
    # A sequence that only MRI has rules out CT models.
    assert ranked("pancreas on CT") == ["pancreas"] and ranked("pancreas on T2w") == []
    assert ranked("segment head and neck cancer on PET/CT") == ["any-tumor"]
    # Naming the organ as well as a finding that implies it changes nothing.
    assert ranked("glioblastoma MRI") == ranked("brain glioblastoma MRI") == ["gbm"]
    for word in ("emboli", "ascites", "diverticulitis"):
        assert api.recommend_models(f"{word} on CT").get("uncovered_terms") == [word]
    # An unknown word is reported and does not hide a model that fits.
    unknown = api.recommend_models("segment the pancreas quickly on CT")["recommendations"]
    assert [(row["id"], row["unmatched_terms"]) for row in unknown] == [("pancreas", ["quickly"])]


def test_registration_recommendations_require_distinct_scans(model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
SLEEPER.update(task="correspondence", run="fakemlx:run", summary="CT registration",
               input_requirements=[
    {"images": {"moving_path": {"modality": m}, "fixed_path": {"modality": m}}}
    for m in ("CT", "MRI")
])
FAILING.update(task="correspondence", run="fakemlx:run", summary="CT registration",
               input_requirements=[
    {"images": {"moving_path": {"modality": "CT"}, "fixed_path": {"modality": "MRI"}}}
])
""")
    mixed = api.recommend_models("register CT to MRI")
    ids = [row["id"] for row in mixed["recommendations"] if row["id"] in _SERVED]
    assert ids == ["failing"]
    brain = api.recommend_models(
        "register brain MRI", available_inputs=[{"modality": "MRI"}, {"modality": "MRI"}],
    )
    assert [row["id"] for row in brain["recommendations"] if row["id"] in _SERVED] == ["sleeper"]
    for count in (1, 2):
        result = api.recommend_models(
            "register two CT scans", available_inputs=[{"modality": "CT"} for _ in range(count)],
        )
        ids = {row["id"] for row in result["recommendations"]}
        assert ("sleeper" in ids) == (count == 2)


def test_mcp_list_models_pagination_compact_synonyms_filters_and_recommend(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib.metadata import distribution

    from medmlx import memory, registry

    # Installed segmentation models can fill the top five before either test model appears.
    monkeypatch.setattr(registry, "entry_points", distribution("fakemlx").entry_points.select)

    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD.update(
    summary="Radiograph and liver tumor segmentation on CT",
    labels={"1": "liver", "2": "liver_tumor", "3": "kidney_left"},
    peak_memory_gb=2.0,
    requires_weights=False,
    cohort="fakemlx:load_model",
    train="fakemlx:train_model",
)
SLEEPER.update(
    task="generation",
    run="fakemlx:run",
    summary="Synthetic liver tumor CT generator",
    peak_memory_gb=99.0,
)
class _Model:
    def run(self, *, image_path: str) -> dict[str, object]:
        return {"image_path": image_path}
    def close(self) -> None:
        pass
def load_model(*, weights_path: str | None = None, precision: str = "fast-fp32") -> _Model:
    '''Prepare the threshold model.

    Args:
        weights_path: Optional weights directory.
        precision: Numerical precision tier.
    '''
    return _Model()
def train_model(*, dataset_dir: str, epochs: int = 5, progress=None, stop_requested=None) -> dict:
    '''Train threshold model.

    Args:
        dataset_dir: Training dataset directory.
        epochs: Number of epochs.
    '''
    return {}
""")
    monkeypatch.setattr(memory, "available_bytes", lambda: 8_000_000_000)

    async def body(client: Client) -> None:
        # Compact rows drop internal dispatch fields and support limit/offset pagination.
        page1 = await _call(
            client, "list_models", {"family": "segment", "limit": 2, "offset": 0},
            ModelListPagePayload,
        )
        assert page1["total_count"] == 4 and page1["offset"] == 0 and page1["has_more"] is True
        assert len(page1["models"]) == 2
        for item in page1["models"]:
            assert not (set(item) & {"run", "readiness", "entry_point", "package", "version"})
        page2 = await _call(
            client, "list_models", {"family": "segment", "limit": 2, "offset": 2, "verbose": True},
            ModelListPagePayload,
        )
        assert page2["offset"] == 2 and page2["has_more"] is False and len(page2["models"]) == 2
        assert "run" in page2["models"][0] and "package" in page2["models"][0]

        # Clinical synonyms (cxr -> radiograph, renal -> kidney, hcc -> liver tumor) and
        # relevance ranking (segmentation match ranks ahead of synthetic generator).
        for syn in ("cxr", "renal", "hepatic", "hcc"):
            hit = await _call(
                client, "list_models", {"family": "segment", "query": syn}, ModelListPagePayload,
            )
            assert hit["models"] and hit["models"][0]["id"] == "threshold", (syn, hit)

        # fits_memory, cached, trainable filters.
        fit_models = await _call(
            client, "list_models",
            {"family": "segment", "fits_memory": True, "cached": True, "trainable": True},
            ModelListPagePayload,
        )
        assert [row["id"] for row in fit_models["models"]] == ["threshold"]

        # describe_model surfaces preparation_parameters and train_parameters.
        described = await _call(
            client, "describe_model", {"model_id": "threshold"}, ModelDescription,
        )
        prep_params = described["preparation_parameters"]
        train_params = described["train_parameters"]
        assert prep_params is not None and [p["name"] for p in prep_params] == [
            "weights_path", "precision",
        ]
        assert train_params is not None and [p["name"] for p in train_params] == [
            "dataset_dir", "epochs",
        ]

        # recommend_models ranks clinical segmentation ahead of synthetic generator.
        rec = await _call(
            client, "recommend_models", {"goal": "segment HCC on CT", "limit": 5},
            RecommendationPayload,
        )
        ids = [item["id"] for item in rec["recommendations"]]
        assert ids[0] == "threshold"

    _with_client(tmp_path, body)


def test_mcp_list_jobs_summary_and_get_job_progress_notifications(
    model_site: Path, tmp_path: Path,
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
class _ProgModel:
    def run(self, *, image_path: str, output_path: str) -> dict[str, object]:
        time.sleep(0.15)
        return run(image_path, output_path)
    def close(self) -> None:
        pass
def load_model() -> _ProgModel:
    return _ProgModel()
""")
    (tmp_path / "a.json").write_text("[0.2, 0.8]")
    (tmp_path / "b.json").write_text("[0.9, 0.9]")

    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(
        progress: float, total: float | None, message: str | None,
    ) -> None:
        progress_events.append((progress, total, message))

    async def body(client: Client) -> None:
        started = await _call(
            client,
            "run_cohort",
            {
                "model_id": "threshold",
                "cases": [
                    {"image_path": "a.json", "output_path": "out_a.json"},
                    {"image_path": "b.json", "output_path": "out_b.json"},
                ],
            },
            JobPayload,
        )
        raw_done = await client.call_tool(
            "get_job",
            {"job_id": started["job_id"], "wait_seconds": 30},
            progress_callback=on_progress,
        )
        done = tool_json(raw_done, JobPayload)
        assert done["state"] == "completed"
        assert progress_events, "Expected at least one MCP progress notification from get_job"
        assert any(total == 2.0 for _, total, _ in progress_events)

        # list_jobs returns compact summaries omitting result and log_tail.
        summaries = await _jobs(client)
        assert len(summaries) == 1
        summary = summaries[0]
        assert summary["job_id"] == started["job_id"]
        assert summary["has_result"] is True
        assert "progress" in summary and summary["progress"]["completed"] == 2
        assert "result" not in summary and "log_tail" not in summary

    _with_client(tmp_path, body)


@pytest.mark.parametrize("restricted", [False, True])
def test_mcp_stateful_sessions_open_step_close(
    model_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    with provider.open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
class _SessionModel:
    def __init__(self) -> None:
        self.image = None
        self.clicks = []
    def run(self, *, image_path: str, output_path: str) -> dict[str, object]:
        return run(image_path, output_path)
    def set_image(self, *, image_path: str) -> dict[str, object]:
        self.image = json.loads(Path(image_path).read_text())
        self.clicks = []
        return {"loaded": len(self.image)}
    def add_prompt(self, *, index: int, output_path: str) -> dict[str, object]:
        self.clicks.append(index)
        Path(output_path).write_text(json.dumps(self.clicks))
        return {"clicks": list(self.clicks), "output_path": output_path}
    def close(self) -> None:
        pass
def load_model() -> _SessionModel:
    return _SessionModel()
""")
    (tmp_path / "scan.json").write_text("[0.1, 0.8, 0.9]")

    async def body(client: Client) -> None:
        opened = await _call(
            client, "open_session", {"model_id": "threshold", "idle_timeout_seconds": 60},
            SessionPayload,
        )
        session_id = opened["session_id"]
        assert {"run", "set_image", "add_prompt"} <= set(opened["methods"])
        step1 = await _call(
            client, "session_step",
            {"session_id": session_id, "method": "set_image",
             "arguments": {"image_path": "scan.json"}},
            SessionStepPayload,
        )
        assert step1["ok"] is True and step1.get("result") == {"loaded": 3}
        step2 = await _call(
            client, "session_step",
            {"session_id": session_id, "method": "add_prompt",
             "arguments": {"index": 2, "output_path": "clicks.json"}},
            SessionStepPayload,
        )
        assert step2["ok"] is True
        assert step2.get("result") == {"clicks": [2], "output_path": "clicks.json"}
        closed = await _call(
            client, "close_session", {"session_id": session_id}, SessionClosePayload,
        )
        assert closed == {"session_id": session_id, "model_id": "threshold", "closed": True}
        # Closing releases memory so a fresh run succeeds right away.
        assert (await _finish(client, "sleeper", {"seconds": 0.05}))["state"] == "completed"

    _with_client(tmp_path, body, restricted=restricted)
    assert json.loads((tmp_path / "clicks.json").read_text()) == [2]


@pytest.mark.parametrize("closing", [False, True], ids=["step", "close-behind-step"])
def test_disconnect_during_a_session_step_stops_its_worker_promptly(
    model_site: Path, tmp_path: Path, closing: bool,
) -> None:
    import time

    from medmlx import memory

    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
class _SlowModel:
    def run(self, *, seconds: float) -> dict[str, object]:
        time.sleep(seconds)
        return {}
    def close(self) -> None:
        pass
def load_model() -> _SlowModel:
    return _SlowModel()
""")

    async def body(client: Client) -> None:
        opened = await _call(client, "open_session", {"model_id": "threshold"}, SessionPayload)
        step = {"session_id": opened["session_id"], "arguments": {"seconds": 30}}
        async with anyio.create_task_group() as group:
            group.start_soon(client.call_tool, "session_step", step)
            await anyio.sleep(0.5)
            if closing:
                session = {"session_id": opened["session_id"]}
                group.start_soon(client.call_tool, "close_session", session)
                await anyio.sleep(0.5)
            group.cancel_scope.cancel()

    started = time.monotonic()
    _with_client(tmp_path, body)
    # Clients give the server about 2 s after disconnecting; the step would take 30 s.
    assert time.monotonic() - started < 10
    assert memory.active_runs() == []


@pytest.mark.parametrize("disconnect", [True, False], ids=["disconnect", "cancel"])
def test_abandoning_a_loading_session_stops_its_worker(
    model_site: Path, tmp_path: Path, disconnect: bool,
) -> None:
    """The client never learns the session ID, so nothing else would unload the model."""
    import time

    from medmlx import memory

    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
def load_model() -> object:
    time.sleep(20)
    raise RuntimeError("loaded")
""")

    async def body(client: Client) -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(client.call_tool, "open_session", {"model_id": "threshold"})
            while not memory.active_runs():
                await anyio.sleep(0.05)
            group.cancel_scope.cancel()
        if not disconnect:
            with anyio.fail_after(10):
                while (await _jobs(client))[0]["state"] == "running":
                    await anyio.sleep(0.05)
            assert (await _jobs(client))[0]["state"] == "cancelled"

    started = time.monotonic()
    _with_client(tmp_path, body)
    assert time.monotonic() - started < 10
    assert memory.active_runs() == []


def test_mcp_http_server_persists_jobs_across_client_reconnect(
    model_site: Path, tmp_path: Path,
) -> None:
    import socket
    import stat
    import time

    import httpx2
    from mcp.client.streamable_http import streamable_http_client

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    url = f"http://127.0.0.1:{port}/mcp"
    xdg_config = tmp_path / "xdg"
    token_path = xdg_config / "medmlx" / "mcp-http-token"
    proc = subprocess.Popen(
        [sys.executable, "-m", "medmlx", "serve", "--root", str(tmp_path),
         "--http", "--port", str(port)],
        env={**os.environ, "XDG_CONFIG_HOME": str(xdg_config)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            assert proc.poll() is None, proc.stderr.read().decode() if proc.stderr else ""
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        else:
            pytest.fail("HTTP MCP server did not start listening")

        assert stat.S_IMODE(os.lstat(token_path).st_mode) == 0o600
        token = token_path.read_text(encoding="utf-8").strip()
        assert token
        headers = {"Authorization": f"Bearer {token}"}

        async def check_reconnect() -> None:
            async with httpx2.AsyncClient() as unauth:
                denied = await unauth.post(url, json={})
                assert denied.status_code == 401
            async with (
                httpx2.AsyncClient(headers=headers) as first_http,
                Client(streamable_http_client(url, http_client=first_http)) as first_client,
            ):
                started = await _start(first_client, "sleeper", {"seconds": 30})
                job_id = started["job_id"]
            # First client disconnected; reconnect with a brand-new client and find the same job.
            async with (
                httpx2.AsyncClient(headers=headers) as second_http,
                Client(streamable_http_client(url, http_client=second_http)) as second_client,
            ):
                listed = await _jobs(second_client)
                assert [j["job_id"] for j in listed] == [job_id]
                assert listed[0]["state"] == "running"
                cancelled = await _call(
                    second_client, "cancel_job", {"job_id": job_id}, JobPayload,
                )
                assert cancelled["state"] == "cancelled"

        anyio.run(check_reconnect)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_http_serve_rejects_unsafe_token_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    xdg_config = tmp_path / "xdg"
    token_dir = xdg_config / "medmlx"
    token_dir.mkdir(parents=True, mode=0o700)
    token_path = token_dir / "mcp-http-token"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_config))

    token_path.write_text("secret\n", encoding="utf-8")
    token_path.chmod(0o644)
    assert cli.main(["serve", "--root", str(tmp_path), "--http"]) == 1
    err = capsys.readouterr().err
    assert str(token_path) in err and "chmod 600" in err

    target = tmp_path / "real-token"
    target.write_text("secret\n", encoding="utf-8")
    target.chmod(0o600)
    token_path.unlink()
    token_path.symlink_to(target)
    assert cli.main(["serve", "--root", str(tmp_path), "--http"]) == 1
    err = capsys.readouterr().err
    assert str(token_path) in err and "chmod 600" in err

    token_path.unlink()
    token_path.write_text("", encoding="utf-8")
    token_path.chmod(0o600)
    assert cli.main(["serve", "--root", str(tmp_path), "--http"]) == 1
    assert str(token_path) in capsys.readouterr().err

    with pytest.raises(ValueError, match="http_port"):
        build_server(tmp_path, http_token="secret")
    with pytest.raises(ValueError, match="http_token"):
        build_server(tmp_path, http_port=8766)


def test_mcp_restricted_session_persists_inputs_and_cleans_workspace(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    import tempfile
    import time

    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["cohort"] = "fakemlx:load_model"
class _PersistentSessionModel:
    def __init__(self) -> None:
        self.image_path = None
        self.image_stat = None
    def run(self, *, image_path: str, output_path: str) -> dict[str, object]:
        return run(image_path, output_path)
    def set_image(self, *, image_path: str) -> dict[str, object]:
        st = os.stat(image_path)
        self.image_path = image_path
        self.image_stat = (st.st_ino, st.st_mtime_ns)
        return {
            "loaded": json.loads(Path(image_path).read_text()),
            "ino": st.st_ino,
            "mtime_ns": st.st_mtime_ns,
        }
    def refine(self, *, output_path: str, fail: bool = False) -> dict[str, object]:
        assert self.image_path is not None
        st = os.stat(self.image_path)
        same_stage = (st.st_ino, st.st_mtime_ns) == self.image_stat
        data = json.loads(Path(self.image_path).read_text())
        Path(output_path).write_text(json.dumps({"data": data, "same_stage": same_stage}))
        if fail:
            raise RuntimeError("simulated refine failure")
        return {"same_stage": same_stage, "output_path": output_path}
    def reset(self) -> dict[str, object]:
        return {"path": str(Path(self.image_path).resolve())}
    def close(self) -> None:
        pass
def load_model(image_path: str | None = None) -> _PersistentSessionModel:
    model = _PersistentSessionModel()
    if image_path is not None:
        model.set_image(image_path=image_path)
    return model
""")
    root = tmp_path / "server_root"
    root.mkdir()
    (root / "scan.json").write_text("[1, 2, 3]")
    (root / "other.json").write_text("[4, 5]")

    # Like macOS /var/folders, TEMP is a symlinked path outside the restricted root.
    scratch_real = tmp_path / "control_real"
    scratch_real.mkdir()
    scratch_tmp = tmp_path / "control_tmp"
    scratch_tmp.symlink_to(scratch_real)

    async def body(client: Client) -> None:
        checked = await _call(
            client, "check_run",
            {"model_id": "threshold",
             "arguments": {"image_path": "scan.json", "output_path": "checked.json"}},
            RunCheck,
        )
        assert [row["path"] for row in checked["path_checks"]] == [str(root / "scan.json")]

        opened = await _call(
            client, "open_session", {"model_id": "threshold", "idle_timeout_seconds": 60},
            SessionPayload,
        )
        sid = opened["session_id"]
        assert len(list(scratch_tmp.glob("medmlx-*/session-*"))) == 1
        step1 = await _call(
            client, "session_step",
            {"session_id": sid, "method": "set_image", "arguments": {"image_path": "scan.json"}},
            SessionStepPayload,
        )
        step1_res = cast(dict[str, object], step1.get("result"))
        assert step1["ok"] is True and step1_res["loaded"] == [1, 2, 3]

        failed_step = await _call(
            client, "session_step",
            {"session_id": sid, "method": "refine",
             "arguments": {"output_path": "failed_out.json", "fail": True}},
            SessionStepPayload,
        )
        assert failed_step["ok"] is False
        assert not (root / "failed_out.json").exists()

        # Verify step-1 staged file stayed intact across failed step without re-calling set_image.
        refined = await _call(
            client, "session_step",
            {"session_id": sid, "method": "refine",
             "arguments": {"output_path": "refined.json", "fail": False}},
            SessionStepPayload,
        )
        assert refined["ok"] is True
        assert refined.get("result") == {"same_stage": True, "output_path": "refined.json"}

        # Re-calling set_image with unchanged source reuses the cached inode and mtime.
        set_again = await _call(
            client, "session_step",
            {"session_id": sid, "method": "set_image", "arguments": {"image_path": "scan.json"}},
            SessionStepPayload,
        )
        assert set_again["ok"] is True and set_again.get("result") == step1_res

        # reset() returns earlier staged input path, restored without exposing staging temp dir.
        reset_res = await _call(
            client, "session_step",
            {"session_id": sid, "method": "reset", "arguments": {}},
            SessionStepPayload,
        )
        assert reset_res["ok"] is True and reset_res.get("result") == {"path": "scan.json"}

        await _call(client, "close_session", {"session_id": sid}, SessionClosePayload)
        assert list(scratch_tmp.glob("medmlx-*/session-*")) == []

        # Idle timeout also cleans up the session workspace directory before server exit.
        ephemeral = await _call(
            client, "open_session", {"model_id": "threshold", "idle_timeout_seconds": 0.1},
            SessionPayload,
        )
        eid = ephemeral["session_id"]
        assert len(list(scratch_tmp.glob("medmlx-*/session-*"))) == 1
        await _call(
            client, "session_step",
            {"session_id": eid, "method": "set_image", "arguments": {"image_path": "other.json"}},
            SessionStepPayload,
        )
        await anyio.sleep(0.35)
        expired = await client.call_tool(
            "session_step",
            {"session_id": eid, "method": "reset", "arguments": {}},
        )
        assert expired.is_error and "unknown_session" in str(expired.content)
        assert list(scratch_tmp.glob("medmlx-*/session-*")) == []

        # Even if session.close() raises, close_session must clean the session workspace.
        failing = await _call(
            client, "open_session",
            {"model_id": "threshold", "idle_timeout_seconds": 60},
            SessionPayload,
        )
        fid = failing["session_id"]
        assert len(list(scratch_tmp.glob("medmlx-*/session-*"))) == 1
        real_close = api.ModelSession.close

        def raise_on_close(self: api.ModelSession) -> None:
            real_close(self)
            raise RuntimeError("close failure")

        with monkeypatch.context() as patch:
            patch.setattr(api.ModelSession, "close", raise_on_close)
            close_err = await client.call_tool("close_session", {"session_id": fid})
        assert close_err.is_error
        assert list(scratch_tmp.glob("medmlx-*/session-*")) == []

        # Path-valued preparation, such as local weights, loads from the restricted root.
        prepared = await _call(
            client, "open_session",
            {"model_id": "threshold", "preparation": {"image_path": "scan.json"}},
            SessionPayload,
        )
        pid = prepared["session_id"]
        prepared_step = await _call(
            client, "session_step",
            {"session_id": pid, "method": "refine",
             "arguments": {"output_path": "prepared.json"}},
            SessionStepPayload,
        )
        assert prepared_step["ok"] is True
        await _call(client, "close_session", {"session_id": pid}, SessionClosePayload)

        # Preparation that cannot be staged leaves no session workspace behind.
        open_err = await client.call_tool(
            "open_session",
            {"model_id": "threshold", "preparation": {"image_path": "missing.json"}},
        )
        assert open_err.is_error
        assert list(scratch_tmp.glob("medmlx-*/session-*")) == []

    # Isolate TEMP so we can assert no session-* staging folder lingers during session teardown.
    monkeypatch.setenv("TMPDIR", str(scratch_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_tmp))
    try:
        t0 = time.monotonic()
        _with_client(root, body, restricted=True)
        assert time.monotonic() - t0 < 30.0
    finally:
        shutil.rmtree(scratch_real, ignore_errors=True)

    for name in ("refined.json", "prepared.json"):
        assert json.loads((root / name).read_text()) == {
            "data": [1, 2, 3], "same_stage": True,
        }


def test_mcp_resources_compact_rows_readiness_pages_and_default_wait(
    model_site: Path, tmp_path: Path,
) -> None:
    async def body(client: Client) -> None:
        # Compact list_models emits booleans and omits module:attr strings.
        page = await _call(client, "list_models", {"limit": 10}, ModelListPagePayload)
        for item in page["models"]:
            assert isinstance(item.get("cohort_supported"), bool)
            assert isinstance(item.get("trainable"), bool)
            assert not (set(item) & {"run", "readiness", "entry_point", "package", "version",
                                      "cohort", "train"})

        # Default model_readiness paginates + includes summary instead of full dump.
        readiness = await _call(client, "model_readiness", {"limit": 1}, ReadinessPayload)
        assert len(readiness["models"]) == 1
        assert readiness.get("has_more") is True
        summary = readiness.get("summary")
        assert summary is not None and summary["total_models"] >= 2

        prompt_names = {prompt.name for prompt in (await client.list_prompts()).prompts}
        assert {
            "segment-ct", "measure-organ", "prepare-cohort",
            "review-mask", "register-scans", "radiomics-workflow",
        } <= prompt_names
        got_prompt = await client.get_prompt(
            "segment-ct", {"image_path": "ct.nii.gz", "anatomy": "liver"},
        )
        assert "ct.nii.gz" in str(got_prompt.messages[0].content)

        resources = (await client.list_resources()).resources
        assert any(str(r.uri) == "medmlx://models" for r in resources)
        models_res = await client.read_resource("medmlx://models")
        models_content = models_res.contents[0]
        assert isinstance(models_content, TextResourceContents)
        assert "threshold" in models_content.text

        # Default get_job waits up to 30s so short jobs complete without wait_seconds.
        started = await _start(client, "sleeper", {"seconds": 0.15})
        polled = await _call(client, "get_job", {"job_id": started["job_id"]}, JobPayload)
        assert polled["state"] == "completed"
        for uri, code in (
            ("medmlx://models/absent", "unknown_model"), ("medmlx://jobs/absent", "unknown_job"),
        ):
            with pytest.raises(MCPError, match=rf"^{code}: .*\nNext: "):
                await client.read_resource(uri)
        job_res = await client.read_resource(f"medmlx://jobs/{started['job_id']}")
        job_content = job_res.contents[0]
        assert isinstance(job_content, TextResourceContents)
        assert json.loads(job_content.text)["state"] == "completed"

    _with_client(tmp_path, body)


def test_restricted_paths_resolve_dotdot_after_symlinks_and_create_folders_on_publish(
    model_site: Path, tmp_path: Path,
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "child").mkdir(parents=True)
    (tmp_path / "a" / "scan.json").write_text("[0.9]")
    (tmp_path / "b" / "scan.json").write_text("[0.9, 0.9]")
    (tmp_path / "a" / "link").symlink_to("../b/child")

    async def body(client: Client) -> None:
        # As the operating system resolves it, a/link/.. is b, not a.
        arguments: dict[str, object] = {
            "image_path": "a/link/../scan.json", "output_path": "a/link/../new/mask.json",
        }
        job = await _finish(client, "threshold", arguments)
        assert job["state"] == "completed", job["log_tail"]
        assert job.get("result") == {"output_path": "a/link/../new/mask.json", "foreground": 2}
        # A request that fails before publication leaves no new folders in the root.
        failed = await client.call_tool(
            "convert_dicom", {"directory": "missing", "output_path": "fresh/deep/ct.nii.gz"},
        )
        assert failed.is_error

    _with_client(tmp_path, body, restricted=True)
    assert json.loads((tmp_path / "b" / "new" / "mask.json").read_text()) == [True, True]
    assert not (tmp_path / "a" / "new").exists()
    assert not (tmp_path / "fresh").exists()


def test_restricted_cohort_publishes_finished_cases_without_checkpoints(
    model_site: Path, tmp_path: Path,
) -> None:
    provider = model_site / "fakemlx" / "__init__.py"
    provider.write_text(
        provider.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class _CohortModel:\n"
        + "    def run(self, *, image_path, output_path):\n"
        + "        if Path(image_path).read_text() == 'crash':\n"
        + "            os._exit(3)\n"
        + "        return run(image_path, output_path)\n"
        + "    def close(self):\n"
        + "        pass\n"
        + "def load_model():\n"
        + "    return _CohortModel()\n"
    )
    (tmp_path / "a.json").write_text("[0.9]")
    (tmp_path / "b.json").write_text("crash")

    async def body(client: Client) -> None:
        cases: list[dict[str, object]] = [
            {"image_path": "a.json", "output_path": "out/a.json"},
            {"image_path": "b.json", "output_path": "out/b.json"},
        ]
        started = await _call(
            client, "run_cohort", {"model_id": "threshold", "cases": cases}, JobPayload,
        )
        job = await _call(
            client, "get_job", {"job_id": started["job_id"], "wait_seconds": 60}, JobPayload,
        )
        assert job["state"] == "failed" and job["exit_code"] == 3, job

    _with_client(tmp_path, body, restricted=True)
    # As in an unrestricted run, the finished case's output stays; the crashed case has none.
    assert json.loads((tmp_path / "out" / "a.json").read_text()) == [True]
    assert not (tmp_path / "out" / "b.json").exists()
