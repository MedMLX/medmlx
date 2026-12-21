"""Worker subprocesses remain owned and receive only their runtime environment."""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from medmlx import output_runner, probe, registry
from medmlx.jobs import Jobs
from medmlx.payloads import JsonValue
from tests.conftest import BROKEN_MLX, set_mlx

_RUNNER = """
import os
import subprocess
import sys
import time
from pathlib import Path

def run(*, pid_path, outcome):
    ready = Path(pid_path).with_suffix(".ready")
    child = subprocess.Popen([sys.executable, "-c", (
        "import signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(ready)!r}).touch(); time.sleep(60)"
    )])
    deadline = time.monotonic() + 5
    while not ready.exists():
        if time.monotonic() >= deadline:
            child.kill()
            raise RuntimeError("child did not start")
        time.sleep(0.01)
    Path(pid_path).write_text(str(child.pid))
    if outcome == "crash":
        os._exit(3)
    if outcome == "running":
        time.sleep(60)
    return {}

class Prepared:
    def run(self, **case):
        return run(**case)
    def close(self):
        pass

def prepare():
    return Prepared()
"""

_ENVIRONMENT_RUNNER = """
import faulthandler
import os
import sys

def run(*, allowed, denied):
    return {
        "isolated": bool(sys.flags.isolated),
        "fault_handler": faulthandler.is_enabled(),
        "allowed": os.environ.get(allowed),
        "denied_present": denied in os.environ,
        "control_configured": bool(os.environ.get("MEDMLX_WORKER_CONTROL_DIR")),
        "malloc_large_cache": os.environ.get("MallocLargeCache"),
    }

class Prepared:
    def run(self, **case):
        return run(**case)
    def close(self):
        pass

def prepare():
    return Prepared()
"""

_ZOMBIE_SUPERVISOR = """
import os
import subprocess
import sys
import time
from pathlib import Path

os.setpgid(0, 0)
Path(sys.argv[2]).write_text(str(os.getpid()))
group = int(sys.argv[1])
child = subprocess.Popen([sys.executable, "-c", "pass"],
                         preexec_fn=lambda: os.setpgid(0, group))
deadline = time.monotonic() + 5
while True:
    state = subprocess.run(["ps", "-p", str(child.pid), "-o", "stat="],
                           capture_output=True, text=True, check=False).stdout.strip()
    if state.startswith("Z"):
        break
    if time.monotonic() >= deadline:
        raise RuntimeError("child did not become a zombie")
    time.sleep(0.01)
Path(sys.argv[3]).write_text(str(child.pid))
time.sleep(60)
"""

_ZOMBIE_RUNNER = """
import os
import subprocess
import sys
import time
from pathlib import Path

def run(*, supervisor_script, supervisor_pid, zombie_pid):
    subprocess.Popen([sys.executable, supervisor_script, str(os.getpgrp()),
                      supervisor_pid, zombie_pid])
    deadline = time.monotonic() + 5
    while not Path(zombie_pid).exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("zombie child did not start")
        time.sleep(0.01)
    return {}
"""


def _wait(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def _state(pid: int) -> str:
    return subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                          capture_output=True, text=True, check=False, timeout=5).stdout.strip()


def _stopped(pid: int) -> bool:
    state = _state(pid)
    # An orphaned zombie has terminated and awaits the OS reaper.
    return not state or state.startswith("Z")


def _kill(path: Path) -> None:
    if path.exists():
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(path.read_text()), signal.SIGKILL)


def test_restricted_request_pins_its_input_and_output_directory(tmp_path: Path) -> None:
    source = tmp_path / "scan.txt"
    source.write_text("first")
    destination = tmp_path / "reports"
    destination.mkdir()
    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request(
            {"input_path": "scan.txt", "output_path": "reports/summary.txt"}
        ) as request:
            source.write_text("second")
            destination.rename(tmp_path / "original-reports")
            destination.mkdir()
            input_path = request.arguments["input_path"]
            output_path = request.arguments["output_path"]
            assert isinstance(input_path, str) and isinstance(output_path, str)
            Path(output_path).write_text(Path(input_path).read_text())
            request.publish()
        assert (tmp_path / "original-reports/summary.txt").read_text() == "first"
        assert list(destination.iterdir()) == []
    finally:
        jobs.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX launcher")
def test_frozen_app_receives_module_switch_first(
    tmp_path: Path, model_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A frozen app accepts "-m MODULE ..." and dispatches to its embedded Python.
    launcher = tmp_path / "Test App"
    launcher.write_text(
        '#!/bin/sh\n[ "$1" = "-m" ] || exit 64\n'
        f'exec {shlex.quote(sys.executable)} -I "$@"\n'
    )
    launcher.chmod(0o700)
    monkeypatch.setattr(sys, "executable", str(launcher))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    runtime = probe.runtime_info()["mlx"]
    assert runtime["usable"] or "requires macOS arm64" in runtime.get("reason", ""), runtime
    assert "threshold" in registry.discover().models
    with pytest.raises(NotADirectoryError):
        output_runner.list_dicom_series(tmp_path / "absent")
    (model_site / "handler.py").write_text(
        'import faulthandler\ndef run(): return {"enabled": faulthandler.is_enabled()}\n'
    )
    jobs = Jobs(tmp_path)
    try:
        job = jobs.start("handler", "handler:run", {}, holds_memory=False)
        result = jobs.get(job.job_id, wait_seconds=10).to_payload()
        assert result.get("result") == {"enabled": True}, result
    finally:
        jobs.close()


@pytest.mark.parametrize("cohort", [False, True])
def test_worker_receives_runtime_configuration_without_unrelated_secrets(
    model_site: Path, tmp_path: Path, worker_site: Path, monkeypatch: pytest.MonkeyPatch,
    cohort: bool,
) -> None:
    set_mlx(model_site, BROKEN_MLX)
    (worker_site / "environment_runner.py").write_text(_ENVIRONMENT_RUNNER)
    monkeypatch.setenv("MEDMLX_TEST_SETTING", "enabled")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-worker")
    jobs = Jobs(tmp_path)
    try:
        case: dict[str, JsonValue] = {"allowed": "MEDMLX_TEST_SETTING", "denied": "OPENAI_API_KEY"}
        job = (jobs.start("environment-test", "medmlx.cohort:run",
                          {"prepare": "environment_runner:prepare", "operation": "run",
                           "preparation": {}, "cases": [case]})
               if cohort else jobs.start("environment-test", "environment_runner:run", case))
        job.process.wait(timeout=5)
        payload = jobs.get(job.job_id).to_payload()
        assert payload["state"] == "completed", payload["log_tail"]
        result = payload.get("result")
        if cohort:
            assert isinstance(result, dict)
            cases = result["cases"]
            assert isinstance(cases, list) and isinstance(cases[0], dict)
            result = cases[0]["result"]
        # A model held across cases must not keep freed large host blocks dirty.
        assert result == {
            "isolated": True, "fault_handler": True,
            "allowed": "enabled", "denied_present": False, "control_configured": True,
            "malloc_large_cache": "0" if cohort else None,
        }
        assert "measured_peak_memory_gb" not in payload
    finally:
        jobs.close()


def test_invalid_outputs_are_reported_without_changing_a_successful_result(
    tmp_path: Path, worker_site: Path,
) -> None:
    (worker_site / "outputs_runner.py").write_text('''
def run():
    return {"outputs": [{"path": "mask.nii.gz"}], "details": {"voxels": 42}}
''')
    jobs = Jobs(tmp_path)
    try:
        job = jobs.start("outputs-test", "outputs_runner:run", {}, holds_memory=False)
        job.process.wait(timeout=5)
        payload = jobs.get(job.job_id).to_payload()
        assert payload["state"] == "completed", payload["log_tail"]
        assert payload.get("outputs_error") == "outputs must be an object keyed by output role"
        assert payload.get("result") == {
            "outputs": [{"path": "mask.nii.gz"}], "details": {"voxels": 42},
        }
    finally:
        jobs.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group ownership")
@pytest.mark.parametrize(
    ("outcome", "close_session"), [("completed", False), ("crash", False), ("running", True)],
)
@pytest.mark.parametrize("cohort", [False, True])
def test_worker_exit_or_session_close_stops_children(
    tmp_path: Path, worker_site: Path, outcome: str, close_session: bool,
    cohort: bool,
) -> None:
    (worker_site / "child_runner.py").write_text(_RUNNER)
    pid_path = tmp_path / "child.pid"
    jobs = Jobs(tmp_path)
    try:
        case: dict[str, JsonValue] = {"pid_path": str(pid_path), "outcome": outcome}
        job = (jobs.start("child-test", "medmlx.cohort:run",
                          {"prepare": "child_runner:prepare", "operation": "run",
                               "preparation": {}, "cases": [case]})
               if cohort else jobs.start("child-test", "child_runner:run", case))
        assert _wait(pid_path.exists), job.to_payload()
        child_pid = int(pid_path.read_text())
        if close_session:
            jobs.close()
        else:
            job.process.wait(timeout=5)
        assert _wait(lambda: _stopped(child_pid)), "worker child outlived its job or session"
        if not close_session:
            assert _wait(lambda: job.state != "running")
            assert job.state == ("completed" if outcome == "completed" else "failed")
    finally:
        jobs.close()
        _kill(pid_path)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin zombie-only group semantics")
def test_zombie_only_group_finalizes_without_polling(
    tmp_path: Path, worker_site: Path,
) -> None:
    (worker_site / "zombie_runner.py").write_text(_ZOMBIE_RUNNER)
    supervisor_script = tmp_path / "zombie_supervisor.py"
    supervisor_script.write_text(_ZOMBIE_SUPERVISOR)
    supervisor_pid, zombie_pid = tmp_path / "supervisor.pid", tmp_path / "zombie.pid"
    jobs = Jobs(tmp_path)
    try:
        job = jobs.start("zombie-test", "zombie_runner:run", {
            "supervisor_script": str(supervisor_script),
            "supervisor_pid": str(supervisor_pid), "zombie_pid": str(zombie_pid),
        })
        assert _wait(zombie_pid.exists), job.to_payload()
        assert _state(int(zombie_pid.read_text())).startswith("Z")
        assert _wait(lambda: job.state != "running")
        assert job.state == "completed", job.to_payload()
        assert not _stopped(int(supervisor_pid.read_text()))
    finally:
        try:
            jobs.close()
        finally:
            _kill(supervisor_pid)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin group inspection")
def test_group_signal_denial_for_a_live_group_remains_visible(
    tmp_path: Path, worker_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (worker_site / "child_runner.py").write_text(_RUNNER)
    pid_path = tmp_path / "child.pid"
    jobs = Jobs(tmp_path)

    def denied(group: int, sig: int) -> None:
        raise PermissionError("original signal denial")

    try:
        job = jobs.start("child-test", "child_runner:run",
                         {"pid_path": str(pid_path), "outcome": "running"})
        assert _wait(pid_path.exists), job.to_payload()
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", denied)
            with pytest.raises(PermissionError):
                jobs.cancel(job.job_id)
        assert job.process.poll() is None
    finally:
        jobs.close()
        _kill(pid_path)


def test_restricted_directory_publishes_only_changed_files(tmp_path: Path) -> None:
    target = tmp_path / "results"
    target.mkdir()
    notes = target / "notes.txt"
    notes.write_text("original")
    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({"output_dir": "results"}) as request:
            stage = request.arguments["output_dir"]
            assert isinstance(stage, str)
            (Path(stage) / "summary.txt").write_text("result")
            notes.write_text("updated elsewhere")
            request.publish()
        assert notes.read_text() == "updated elsewhere"
        assert (target / "summary.txt").read_text() == "result"
    finally:
        jobs.close()


def test_non_memory_jobs_run_alongside_inference_and_max_runs_scales(
    tmp_path: Path, worker_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (worker_site / "concurrency_runner.py").write_text(
        "import time\n"
        "def run(*, seconds=0.0, tag='ok'):\n"
        "    if seconds:\n"
        "        time.sleep(seconds)\n"
        "    return {'tag': tag}\n"
    )
    jobs = Jobs(tmp_path)
    try:
        active = jobs.start("model-a", "concurrency_runner:run", {"seconds": 30})
        # Setup-like jobs with holds_memory=False run concurrently with active inference.
        setup_job = jobs.start(
            "model-setup", "concurrency_runner:run", {"tag": "setup"}, holds_memory=False,
        )
        setup_job.process.wait(timeout=5)
        assert jobs.get(setup_job.job_id).to_payload()["state"] == "completed"
        with pytest.raises(RuntimeError, match="already has an active"):
            jobs.start("model-b", "concurrency_runner:run", {"seconds": 30})

        monkeypatch.setenv("MEDMLX_MAX_RUNS", "2")
        second = jobs.start("model-b", "concurrency_runner:run", {"seconds": 30})
        with pytest.raises(RuntimeError, match="already has an active"):
            jobs.start("model-c", "concurrency_runner:run", {"seconds": 30})
        assert jobs.cancel(active.job_id).state == "cancelled"
        assert jobs.cancel(second.job_id).state == "cancelled"
    finally:
        jobs.close()


def test_parser_and_staging_slots_queue_then_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from medmlx import jobs as jobs_module
    from medmlx import output_runner

    entered = threading.Event()
    release = threading.Event()
    calls: list[dict[str, JsonValue]] = []

    def slow_invoke(request: dict[str, JsonValue]) -> object:
        calls.append(request)
        if len(calls) == 1:
            entered.set()
            release.wait(timeout=5.0)
        return {"series": []}

    monkeypatch.setattr(output_runner, "_invoke_one", slow_invoke)

    # Queue cleanly when slot is released before _SLOT_WAIT_SECONDS.
    monkeypatch.setattr(output_runner, "_SLOT_WAIT_SECONDS", 2.0)
    holder = threading.Thread(target=output_runner.list_dicom_series, args=(tmp_path,))
    holder.start()
    assert entered.wait(timeout=2.0)
    release_timer = threading.Timer(0.08, release.set)
    release_timer.start()
    try:
        assert output_runner.list_dicom_series(tmp_path) == []
    finally:
        release_timer.cancel()
        release.set()
        holder.join(timeout=2.0)
    assert len(calls) == 2

    # Fail with OutputBusyError once _SLOT_WAIT_SECONDS elapses.
    calls.clear()
    entered.clear()
    release.clear()
    monkeypatch.setattr(output_runner, "_SLOT_WAIT_SECONDS", 0.05)
    holder = threading.Thread(target=output_runner.list_dicom_series, args=(tmp_path,))
    holder.start()
    assert entered.wait(timeout=2.0)
    try:
        with pytest.raises(output_runner.OutputBusyError):
            output_runner.list_dicom_series(tmp_path)
    finally:
        release.set()
        holder.join(timeout=2.0)

    # Restricted staging slot also queues cleanly and times out after _SLOT_WAIT_SECONDS.
    session = Jobs(tmp_path, restrict_paths=True)

    def hold_staging(ready: threading.Event, done: threading.Event) -> None:
        with session.restricted_access():
            ready.set()
            done.wait(timeout=5.0)

    try:
        entered.clear()
        release.clear()
        monkeypatch.setattr(jobs_module, "_SLOT_WAIT_SECONDS", 2.0)
        holder = threading.Thread(target=hold_staging, args=(entered, release))
        holder.start()
        assert entered.wait(timeout=2.0)
        t = threading.Timer(0.08, release.set)
        t.start()
        try:
            with session.restricted_access() as root:
                assert root.root == tmp_path.resolve()
        finally:
            t.cancel()
            release.set()
            holder.join(timeout=2.0)

        entered.clear()
        release.clear()
        monkeypatch.setattr(jobs_module, "_SLOT_WAIT_SECONDS", 0.05)
        holder = threading.Thread(target=hold_staging, args=(entered, release))
        holder.start()
        assert entered.wait(timeout=2.0)
        try:
            with pytest.raises(RuntimeError, match="already running"), session.restricted_access():
                pass
        finally:
            release.set()
            holder.join(timeout=2.0)
    finally:
        session.close()


def test_restricted_clonefile_preserves_isolation_metadata_budget_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from medmlx import restricted

    source = tmp_path / "scan.bin"
    payload = b"apfs-cow-payload" * 128
    source.write_bytes(payload)
    os.chmod(source, 0o444)  # Read-only input must remain stageable and writable in mirror.
    mtime_ns = 1_700_000_000_000_000_000
    os.utime(source, ns=(mtime_ns, mtime_ns))

    root = restricted.RestrictedRoot(tmp_path)
    try:
        # APFS clonefile path (on macOS) preserves CoW isolation, mtime, and mode on publish.
        stage_dir = tmp_path / ".stage-1"
        req = root.prepare({"input_path": "scan.bin", "output_path": "out.bin"}, stage_dir)
        try:
            staged_in = Path(str(req.arguments["input_path"]))
            staged_out = Path(str(req.arguments["output_path"]))
            assert staged_in.stat().st_mtime_ns == mtime_ns
            os.chmod(source, 0o644)
            source.write_bytes(b"mutated-after-stage")
            assert staged_in.read_bytes() == payload
            staged_out.write_bytes(b"published-output")
            os.chmod(staged_out, 0o640)
            out_mtime_ns = 1_710_000_000_000_000_000
            os.utime(staged_out, ns=(out_mtime_ns, out_mtime_ns))
            req.publish()
        finally:
            req.close()
        published = tmp_path / "out.bin"
        assert published.read_bytes() == b"published-output"
        assert published.stat().st_mtime_ns == out_mtime_ns
        assert (published.stat().st_mode & 0o777) == 0o640

        # A clone shares the source's blocks, so it spends none of the byte budget.
        cloned = root.prepare({"input_path": "out.bin"}, tmp_path / ".stage-budget", max_bytes=4)
        cloned.close()

        # Fallback cleanly to streaming copy when fclonefileat reports EXDEV.
        def fake_exdev(_src: int, _dst_dir: int, _name: bytes, _flags: int) -> int:
            import ctypes

            ctypes.set_errno(errno.EXDEV)
            return -1

        monkeypatch.setattr(restricted, "_libc_fclonefileat", lambda: fake_exdev)
        req2 = root.prepare({"input_path": "out.bin", "output_path": "fallback.bin"},
                            tmp_path / ".stage-fallback")
        try:
            staged_in2 = Path(str(req2.arguments["input_path"]))
            staged_out2 = Path(str(req2.arguments["output_path"]))
            assert staged_in2.read_bytes() == b"published-output"
            staged_out2.write_bytes(b"streamed-fallback")
            req2.publish()
        finally:
            req2.close()
        assert (tmp_path / "fallback.bin").read_bytes() == b"streamed-fallback"
        # Streamed copies write new blocks and stay within the byte budget.
        with pytest.raises(restricted.RestrictedPathError, match="free space"):
            root.prepare({"input_path": "out.bin"}, tmp_path / ".stage-copy-budget", max_bytes=4)
    finally:
        root.close()


def test_restricted_directory_suffix_and_symlink_root_alias(
    model_site: Path, tmp_path: Path,
) -> None:
    from medmlx import api, restricted

    (model_site / "fakemlx" / "__init__.py").write_text(
        (model_site / "fakemlx" / "__init__.py").read_text()
        + """
THRESHOLD["example_arguments"] = {"mask_directory": "masks"}
def run(*, mask_directory=None, mask_directories=None, output_dir=None):
    return {"outputs": {}}
"""
    )

    # mask_directory and mask_directories are validated by paths_outside and check_run.
    masks = tmp_path / "masks"
    masks.mkdir()
    outside = api.paths_outside(
        {"mask_directory": "../outside", "mask_directories": [str(masks)]},
        tmp_path,
    )
    assert outside == [str((tmp_path.parent / "outside").resolve())]
    check_ok = api.check_run_arguments(
        "threshold", {"mask_directory": "masks"}, root=tmp_path,
    )
    assert check_ok["arguments_valid"] is True
    assert check_ok["path_checks"] == [
        {"parameter": "mask_directory", "path": str(masks.resolve()), "available": True},
    ]
    check_missing = api.check_run_arguments(
        "threshold", {"mask_directory": "missing_masks"}, root=tmp_path,
    )
    assert check_missing["path_checks"] == [
        {
            "parameter": "mask_directory",
            "path": str((tmp_path / "missing_masks").resolve()),
            "available": False,
        },
    ]

    # macOS /tmp symlink prefix (or arbitrary verified symlink root alias) stages cleanly.
    real_root = tmp_path / "real_root"
    real_root.mkdir()
    (real_root / "masks").mkdir()
    (real_root / "masks" / "seg.txt").write_text("ok")
    alias_root = tmp_path / "alias_root"
    alias_root.symlink_to(real_root)
    pinned = restricted.RestrictedRoot(real_root, aliases=(alias_root,))
    try:
        stage_dir = tmp_path / "stage_alias"
        req = pinned.prepare(
            {"mask_directory": str(alias_root / "masks")}, stage_dir,
        )
        try:
            staged_masks = Path(str(req.arguments["mask_directory"]))
            assert (staged_masks / "seg.txt").read_text() == "ok"
            assert req.restore_result(str(staged_masks)) == str(alias_root / "masks")
        finally:
            req.close()
    finally:
        pinned.close()

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir:
        tmp_case = Path(tmp_dir)
        (tmp_case / "sample.bin").write_bytes(b"123")
        resolved_pinned = restricted.RestrictedRoot(tmp_case.resolve())
        try:
            req_tmp = resolved_pinned.prepare(
                {"input_path": str(tmp_case / "sample.bin")},
                tmp_path / "stage_macos_tmp",
            )
            try:
                assert Path(str(req_tmp.arguments["input_path"])).read_bytes() == b"123"
            finally:
                req_tmp.close()
        finally:
            resolved_pinned.close()


def test_restricted_request_releases_staging_slot_during_execution(tmp_path: Path) -> None:
    jobs = Jobs(tmp_path, restrict_paths=True)
    entered = threading.Event()
    release = threading.Event()
    errors_seen: list[BaseException] = []

    def worker_one() -> None:
        try:
            with jobs.restricted_request({"output_path": "first.bin"}) as req1:
                entered.set()
                assert release.wait(timeout=5.0)
                Path(str(req1.arguments["output_path"])).write_bytes(b"first")
                req1.publish()
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors_seen.append(exc)

    thread = threading.Thread(target=worker_one)
    thread.start()
    try:
        assert entered.wait(timeout=2.0)
        # While request 1 is blocked before publish, request 2 stages and publishes concurrently.
        with jobs.restricted_request({"output_path": "second.bin"}) as req2:
            Path(str(req2.arguments["output_path"])).write_bytes(b"second")
            req2.publish()
        assert (tmp_path / "second.bin").read_bytes() == b"second"
    finally:
        release.set()
        thread.join(timeout=2.0)
        jobs.close()

    assert not errors_seen
    assert (tmp_path / "first.bin").read_bytes() == b"first"


def test_restricted_session_workspace_confinement_cache_budget_and_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import restricted

    # 1. Authority resolution with symlink + '..': a/link -> b/child => root must be b, not a.
    side_a = tmp_path / "side_a"
    side_b = tmp_path / "side_b"
    side_a.mkdir()
    (side_b / "child").mkdir(parents=True)
    (side_a / "secret.txt").write_bytes(b"secret")
    (side_b / "allowed.txt").write_bytes(b"ok")
    (side_a / "link").symlink_to(side_b / "child")
    authority = restricted.RestrictedRoot(side_a / "link" / "..")
    try:
        assert authority.root == side_b.resolve()
        with pytest.raises(restricted.RestrictedPathError):
            authority.prepare({"input_path": str(side_a / "secret.txt")}, tmp_path / "st_a")
        ok_req = authority.prepare({"input_path": "allowed.txt"}, tmp_path / "st_b")
        try:
            assert Path(str(ok_req.arguments["input_path"])).read_bytes() == b"ok"
        finally:
            ok_req.close()
    finally:
        authority.close()

    # 2. Persistent session mirror: parent symlink rejection, cache tamper, budget, & rollback.
    root = tmp_path / "session_root"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "sentinel.txt").write_bytes(b"inside")
    (root / "scan.txt").write_bytes(b"abc")
    (root / "f1.bin").write_bytes(b"1234")
    (root / "f2.bin").write_bytes(b"5678")
    (root / "existing.txt").write_bytes(b"good")
    (root / "existing2.txt").write_bytes(b"four")

    outside = tmp_path / "outside_sibling"
    outside.mkdir()
    external_sentinel = outside / "sentinel.txt"
    external_sentinel.write_bytes(b"untouched")

    jobs = Jobs(root, restrict_paths=True)
    try:
        ws = jobs.new_session_workspace()
        with jobs.restricted_session_step(ws, {"input_path": "nested/sentinel.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"inside"
            req.publish()
        # Replace staged parent directory inside mirror with a symlink to outside sibling.
        staged_nested = ws.mirror / "nested"
        for child in staged_nested.iterdir():
            child.unlink()
        staged_nested.rmdir()
        staged_nested.symlink_to(outside)
        with (
            pytest.raises(restricted.RestrictedPathError),
            jobs.restricted_session_step(ws, {"output_path": "nested/sentinel.txt"}),
        ):
            pass
        with (
            pytest.raises(restricted.RestrictedPathError),
            jobs.restricted_session_step(ws, {"input_path": "nested/sentinel.txt"}),
        ):
            pass
        assert external_sentinel.read_bytes() == b"untouched"
        staged_nested.unlink()

        # Worker mutating cached input bytes is detected and re-staged from root.
        with jobs.restricted_session_step(ws, {"input_path": "scan.txt"}) as req:
            staged_scan = Path(str(req.arguments["input_path"]))
            assert staged_scan.read_bytes() == b"abc"
            req.publish()
            staged_scan.write_bytes(b"xyz")
        with jobs.restricted_session_step(ws, {"input_path": "scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()

        # Existing output modified by a failed step (unpublished) is removed before next step.
        with jobs.restricted_session_step(ws, {"output_path": "existing.txt"}) as req:
            staged_out = Path(str(req.arguments["output_path"]))
            assert staged_out.read_bytes() == b"good"
            staged_out.write_bytes(b"bad-uncommitted")
        assert (root / "existing.txt").read_bytes() == b"good"
        assert not (ws.mirror / "existing.txt").exists()
        with jobs.restricted_session_step(ws, {"input_path": "existing.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"good"
            req.publish()

        # Overlapping output on a previously retained input restores original input bytes & inode.
        with jobs.restricted_session_step(ws, {"input_path": "scan.txt"}) as req:
            retained_scan = Path(str(req.arguments["input_path"]))
            retained_ino = retained_scan.lstat().st_ino
            req.publish()
        with jobs.restricted_session_step(ws, {"output_path": "scan.txt"}) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"corrupt")
        assert (root / "scan.txt").read_bytes() == b"abc"
        assert retained_scan.read_bytes() == b"abc"
        assert retained_scan.lstat().st_ino != retained_ino
        with jobs.restricted_session_step(ws, {"input_path": "scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()

        # Failed step re-staging an updated input restores prior retained input bytes & inode.
        ver_src = root / "ver.txt"
        ver_src.write_bytes(b"[1]")
        with jobs.restricted_session_step(ws, {"input_path": "ver.txt"}) as req:
            retained_ver = Path(str(req.arguments["input_path"]))
            ver_ino = retained_ver.lstat().st_ino
            assert retained_ver.read_bytes() == b"[1]"
            req.publish()
        ver_src.write_bytes(b"[2]")
        with jobs.restricted_session_step(ws, {"input_path": "ver.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"[2]"
        with jobs.restricted_session_step(ws, {"output_path": "ver_noop.txt"}) as req:
            assert retained_ver.read_bytes() == b"[1]"
            assert retained_ver.lstat().st_ino != ver_ino

        # In-place same-size source rewrite with restored mtime invalidates cache via ctime_ns.
        rewrite_src = root / "rewrite.txt"
        rewrite_src.write_bytes(b"abc")
        orig_stat = rewrite_src.stat()
        with jobs.restricted_session_step(ws, {"input_path": "rewrite.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()
        rewrite_src.write_bytes(b"xyz")
        os.utime(rewrite_src, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        with jobs.restricted_session_step(ws, {"input_path": "rewrite.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"xyz"
            req.publish()

        # Hard-linked output file, nested dir hard link, and multi-target partial publish reject.
        ext_hard = outside / "hard_secret.txt"
        ext_hard.write_bytes(b"external-secret")
        with jobs.restricted_session_step(ws, {"output_path": "hard_out.txt"}) as req:
            os.link(ext_hard, str(req.arguments["output_path"]))
            with pytest.raises(restricted.RestrictedPathError, match="hard-linked"):
                req.publish()
        assert not (root / "hard_out.txt").exists()
        with jobs.restricted_session_step(ws, {"output_dir": "hard_dir"}) as req:
            hard_dir = Path(str(req.arguments["output_dir"]))
            hard_dir.mkdir(parents=True, exist_ok=True)
            os.link(ext_hard, hard_dir / "nested.txt")
            with pytest.raises(restricted.RestrictedPathError, match="hard-linked"):
                req.publish()
        assert not (root / "hard_dir").exists()
        with jobs.restricted_session_step(
            ws, {"output_path": "valid_multi.txt", "output_file": "hard_multi.txt"},
        ) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"valid-first")
            os.link(ext_hard, str(req.arguments["output_file"]))
            with pytest.raises(restricted.RestrictedPathError, match="hard-linked"):
                req.publish()
        assert not (root / "valid_multi.txt").exists()
        assert not (root / "hard_multi.txt").exists()

        # Rollback failure preserves backups and rejects subsequent steps on the corrupted session.
        (root / "perm.txt").write_bytes(b"keep")
        ws_perm = jobs.new_session_workspace()
        try:
            with jobs.restricted_session_step(ws_perm, {"input_path": "perm.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"keep"
                req.publish()
            with (
                pytest.raises(restricted.RestrictedPathError, match="roll back"),
                jobs.restricted_session_step(ws_perm, {"output_path": "perm.txt"}) as req,
            ):
                Path(str(req.arguments["output_path"])).write_bytes(b"dirty")
                os.chmod(ws_perm.mirror, 0o500)
            os.chmod(ws_perm.mirror, 0o700)
            preserved = [
                path for path in ws_perm.workspace.glob(".rollback-*/*") if path.is_file()
            ]
            assert preserved and preserved[0].read_bytes() == b"keep"
            with (
                pytest.raises(restricted.RestrictedPathError, match="failed rollback"),
                jobs.restricted_session_step(ws_perm, {"input_path": "perm.txt"}),
            ):
                pass
        finally:
            if ws_perm.mirror.exists():
                os.chmod(ws_perm.mirror, 0o700)
            ws_perm.close()

        # Cache hits count as entries; failed prep rolls back root '.', partial dirs & outputs.
        (root / "partial_dir").mkdir()
        (root / "partial_dir" / "a.bin").write_bytes(b"1234")
        (root / "partial_dir" / "b.bin").write_bytes(b"5678")
        pinned = restricted.RestrictedRoot(root)
        try:
            b_ws = restricted.RestrictedSessionWorkspace(tmp_path / "budget_ws")
            try:
                for name in ("f1.bin", "f2.bin"):
                    r_ok = b_ws.prepare_step(pinned, {"input_path": name}, max_entries=1)
                    r_ok.publish()
                    r_ok.close()
                with pytest.raises(restricted.RestrictedPathError, match="entry limit"):
                    b_ws.prepare_step(
                        pinned, {"input_path": "f1.bin", "mask_path": "f2.bin"}, max_entries=1,
                    )
                r_root_pre = b_ws.prepare_step(pinned, {"input_path": "scan.txt"})
                r_root_pre.publish()
                r_root_pre.close()
                retained_scan_path = b_ws.mirror / "scan.txt"
                retained_scan_ino = retained_scan_path.lstat().st_ino
                with pytest.raises(restricted.RestrictedPathError, match="entry limit"):
                    b_ws.prepare_step(pinned, {"input_dir": "."}, max_entries=2)
                assert retained_scan_path.read_bytes() == b"abc"
                assert retained_scan_path.lstat().st_ino != retained_scan_ino
            finally:
                b_ws.close()

            # Interrupted root '.' backup recovers all previously moved files & preserves inodes;
            # double fault marks workspace corrupt and preserves backup.
            ws_root_err = restricted.RestrictedSessionWorkspace(tmp_path / "root_err_ws")
            try:
                for name in ("scan.txt", "f1.bin"):
                    r_init = ws_root_err.prepare_step(pinned, {"output_path": name})
                    r_init.publish()
                    r_init.close()
                orig_scan_ino = (ws_root_err.mirror / "scan.txt").lstat().st_ino
                orig_f1_ino = (ws_root_err.mirror / "f1.bin").lstat().st_ino
                real_rename = os.rename
                forward_calls = 0

                def fail_second_rename(
                    src: str | os.PathLike[str],
                    dst: str | os.PathLike[str],
                    *,
                    src_dir_fd: int | None = None,
                    dst_dir_fd: int | None = None,
                ) -> None:
                    nonlocal forward_calls
                    if src_dir_fd is not None and dst_dir_fd is not None:
                        forward_calls += 1
                        if forward_calls == 2:
                            raise PermissionError("simulated 2nd root rename failure")
                    real_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

                with monkeypatch.context() as patch:
                    patch.setattr(restricted.os, "rename", fail_second_rename)
                    with pytest.raises(PermissionError, match="simulated 2nd root rename failure"):
                        ws_root_err.prepare_step(pinned, {"input_dir": "."})
                assert (ws_root_err.mirror / "scan.txt").read_bytes() == b"abc"
                assert (ws_root_err.mirror / "f1.bin").read_bytes() == b"1234"
                assert (ws_root_err.mirror / "scan.txt").lstat().st_ino == orig_scan_ino
                assert (ws_root_err.mirror / "f1.bin").lstat().st_ino == orig_f1_ino

                forward_calls = 0

                def fail_second_and_undo_rename(
                    src: str | os.PathLike[str],
                    dst: str | os.PathLike[str],
                    *,
                    src_dir_fd: int | None = None,
                    dst_dir_fd: int | None = None,
                ) -> None:
                    nonlocal forward_calls
                    if src_dir_fd is not None and dst_dir_fd is not None:
                        forward_calls += 1
                        if forward_calls == 2:
                            raise PermissionError("simulated 2nd root rename failure")
                        if forward_calls >= 3:
                            raise PermissionError("simulated undo failure")
                    real_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

                with monkeypatch.context() as patch:
                    patch.setattr(restricted.os, "rename", fail_second_and_undo_rename)
                    with pytest.raises(
                        restricted.RestrictedPathError, match="interrupted root backup",
                    ):
                        ws_root_err.prepare_step(pinned, {"input_dir": "."})
                preserved_root = list(ws_root_err.workspace.glob(".rollback-*/*/*"))
                assert preserved_root
                with pytest.raises(restricted.RestrictedPathError, match="failed rollback"):
                    ws_root_err.prepare_step(pinned, {"input_path": "scan.txt"})
            finally:
                ws_root_err.close()

            fail_ws = restricted.RestrictedSessionWorkspace(tmp_path / "fail_prep_ws")
            try:
                with pytest.raises(restricted.RestrictedPathError, match="entry limit"):
                    fail_ws.prepare_step(
                        pinned, {"output_path": "existing.txt", "output_file": "existing2.txt"},
                        max_entries=1,
                    )
                assert not (fail_ws.mirror / "existing.txt").exists()
                assert not (fail_ws.mirror / "existing2.txt").exists()
                with pytest.raises(restricted.RestrictedPathError, match="entry limit"):
                    fail_ws.prepare_step(pinned, {"input_dir": "partial_dir"}, max_entries=2)
                assert not (fail_ws.mirror / "partial_dir").exists()
            finally:
                fail_ws.close()
        finally:
            pinned.close()

        # Worker modifying a cache-hit input in a failed step is rolled back before later reads.
        (root / "ret_hit.txt").write_bytes(b"[1]")
        with jobs.restricted_session_step(ws, {"input_path": "ret_hit.txt"}) as req:
            retained_hit = Path(str(req.arguments["input_path"]))
            assert retained_hit.read_bytes() == b"[1]"
            req.publish()
        with jobs.restricted_session_step(ws, {"input_path": "ret_hit.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"[1]"
            Path(str(req.arguments["input_path"])).write_bytes(b"[2]")
        with jobs.restricted_session_step(ws, {"output_path": "ret_hit_out.txt"}) as req:
            assert retained_hit.read_bytes() == b"[1]"

        # Conflicting destination for second output aborts publication cleanly with first absent.
        with jobs.restricted_session_step(
            ws, {"output_path": "first_clean.txt", "output_dir": "conflict_dir"},
        ) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"first-clean")
            c_dir = Path(str(req.arguments["output_dir"]))
            c_dir.mkdir(parents=True, exist_ok=True)
            (c_dir / "nested.txt").write_bytes(b"inside")
            (root / "conflict_dir").write_bytes(b"blocking-regular-file")
            with pytest.raises(FileExistsError):
                req.publish()
        assert not (root / "first_clean.txt").exists()
        (root / "conflict_dir").unlink()

        # Existing destination dir vanished before publish aborts cleanly with first absent.
        (root / "vanished_dir").mkdir()
        with jobs.restricted_session_step(
            ws, {"output_path": "new_first.txt", "output_dir": "vanished_dir"},
        ) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"first")
            v_dir = Path(str(req.arguments["output_dir"]))
            (v_dir / "nested.txt").write_bytes(b"inside")
            (root / "vanished_dir").rmdir()
            with pytest.raises(FileNotFoundError):
                req.publish()
        assert not (root / "new_first.txt").exists()

        # Un-submitted retained cached input altered in failed output-only step is rolled back.
        (root / "out_only_ret.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_path": "out_only_ret.txt"}) as req:
            retained_out_only = Path(str(req.arguments["input_path"]))
            assert retained_out_only.read_bytes() == b"abc"
            req.publish()
        with jobs.restricted_session_step(ws, {"output_path": "out_only_res.txt"}):
            retained_out_only.write_bytes(b"xyz")
        assert retained_out_only.read_bytes() == b"abc"
        with jobs.restricted_session_step(ws, {"output_path": "out_only_res2.txt"}):
            assert retained_out_only.read_bytes() == b"abc"

        # Permission error inspecting cache-hit entry preserves backups and marks workspace corrupt.
        ws_inspect = restricted.RestrictedSessionWorkspace(tmp_path / "inspect_err_ws")
        try:
            (root / "inspect.txt").write_bytes(b"orig")
            with jobs.restricted_session_step(ws_inspect, {"input_path": "inspect.txt"}) as req:
                inspect_staged = Path(str(req.arguments["input_path"]))
                req.publish()
            with (
                pytest.raises(restricted.RestrictedPathError, match="roll back"),
                jobs.restricted_session_step(ws_inspect, {"input_path": "inspect.txt"}),
            ):
                inspect_staged.write_bytes(b"dirty")
                os.chmod(ws_inspect.mirror, 0o000)
            os.chmod(ws_inspect.mirror, 0o700)
            preserved_inspect = list(ws_inspect.workspace.glob(".rollback-*/*"))
            assert any(path.read_bytes() == b"orig" for path in preserved_inspect)
            with (
                pytest.raises(restricted.RestrictedPathError, match="failed rollback"),
                jobs.restricted_session_step(ws_inspect, {"input_path": "inspect.txt"}),
            ):
                pass
        finally:
            os.chmod(ws_inspect.mirror, 0o700)
            ws_inspect.close()

        # Post-rename rollback refreshes cached identity so later output-only steps still protect.
        (root / "scan_ren.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_path": "scan_ren.txt"}) as req:
            retained_ren = Path(str(req.arguments["input_path"]))
            assert retained_ren.read_bytes() == b"abc"
            req.publish()
        with jobs.restricted_session_step(ws, {"output_path": "scan_ren.txt"}) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"overwritten")
        assert retained_ren.read_bytes() == b"abc"
        with jobs.restricted_session_step(ws, {"output_path": "res_ren.txt"}):
            retained_ren.write_bytes(b"xyz")
        assert retained_ren.read_bytes() == b"abc"
        with jobs.restricted_session_step(ws, {"output_path": "res_ren2.txt"}):
            retained_ren.write_bytes(b"zzz")
        assert retained_ren.read_bytes() == b"abc"

        # Retained directory inputs roll back mutations, deletions, and additions on failed steps.
        (root / "ret_images").mkdir()
        (root / "ret_images" / "scan.txt").write_bytes(b"abc")
        (root / "ret_images" / "keep.txt").write_bytes(b"keep")
        with jobs.restricted_session_step(ws, {"input_dir": "ret_images"}) as req:
            retained_dir = Path(str(req.arguments["input_dir"]))
            assert (retained_dir / "scan.txt").read_bytes() == b"abc"
            req.publish()
        untouched_dir_ino = (retained_dir / "scan.txt").lstat().st_ino
        with jobs.restricted_session_step(ws, {"output_path": "ret_dir_noop.txt"}):
            pass
        assert (retained_dir / "scan.txt").lstat().st_ino == untouched_dir_ino

        with jobs.restricted_session_step(ws, {"output_path": "ret_dir_out1.txt"}):
            (retained_dir / "scan.txt").write_bytes(b"xyz")
            (retained_dir / "keep.txt").unlink()
            (retained_dir / "extra.txt").write_bytes(b"extra")
            (retained_dir / "extra_dir").mkdir()
            (retained_dir / "extra_dir" / "junk.txt").write_bytes(b"junk")
        assert (retained_dir / "scan.txt").read_bytes() == b"abc"
        assert (retained_dir / "keep.txt").read_bytes() == b"keep"
        assert not (retained_dir / "extra.txt").exists()
        assert not (retained_dir / "extra_dir").exists()

        with jobs.restricted_session_step(ws, {"output_path": "ret_dir_out2.txt"}):
            (retained_dir / "scan.txt").write_bytes(b"zzz")
        assert (retained_dir / "scan.txt").read_bytes() == b"abc"

        (root / "ret_masks" / "nested").mkdir(parents=True)
        (root / "ret_masks" / "nested" / "deep.txt").write_bytes(b"deep")
        with jobs.restricted_session_step(ws, {"mask_directory": "ret_masks"}) as req:
            retained_masks = Path(str(req.arguments["mask_directory"]))
            assert (retained_masks / "nested" / "deep.txt").read_bytes() == b"deep"
            req.publish()
        with jobs.restricted_session_step(ws, {"output_path": "ret_mask_out.txt"}):
            (retained_masks / "nested" / "deep.txt").write_bytes(b"corrupt")
            (retained_masks / "nested" / "extra.txt").write_bytes(b"junk")
        assert (retained_masks / "nested" / "deep.txt").read_bytes() == b"deep"
        assert not (retained_masks / "nested" / "extra.txt").exists()

        ws_dir_perm = restricted.RestrictedSessionWorkspace(tmp_path / "dir_perm_ws")
        try:
            with jobs.restricted_session_step(ws_dir_perm, {"input_dir": "ret_images"}) as req:
                perm_dir = Path(str(req.arguments["input_dir"]))
                req.publish()
            with (
                pytest.raises(restricted.RestrictedPathError, match="roll back"),
                jobs.restricted_session_step(ws_dir_perm, {"output_path": "perm_dir_out.txt"}),
            ):
                (perm_dir / "scan.txt").write_bytes(b"dirty")
                os.chmod(ws_dir_perm.mirror, 0o000)
            os.chmod(ws_dir_perm.mirror, 0o700)
            preserved_dir = list(ws_dir_perm.workspace.glob(".rollback-*/*/*"))
            assert any(
                path.is_file() and path.read_bytes() == b"abc" for path in preserved_dir
            )
            with (
                pytest.raises(restricted.RestrictedPathError, match="failed rollback"),
                jobs.restricted_session_step(ws_dir_perm, {"output_path": "perm_dir_after.txt"}),
            ):
                pass
        finally:
            os.chmod(ws_dir_perm.mirror, 0o700)
            ws_dir_perm.close()

        # Externally modified staged input is never legitimized into serving stale bytes.
        (root / "corrupt_src.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_path": "corrupt_src.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()
        (ws.mirror / "corrupt_src.txt").write_bytes(b"xyz")
        with jobs.restricted_session_step(ws, {"output_path": "corrupt_src.txt"}) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"tmp")
        with jobs.restricted_session_step(ws, {"input_path": "corrupt_src.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()
        corrupt_staged = ws.mirror / "corrupt_src.txt"
        corrupt_staged.write_bytes(b"xyz")
        with jobs.restricted_session_step(ws, {"input_path": "corrupt_src.txt"}):
            assert corrupt_staged.read_bytes() == b"abc"
        assert corrupt_staged.read_bytes() == b"abc"

        (root / "corrupt_dir" / "nested").mkdir(parents=True)
        (root / "corrupt_dir" / "scan.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_dir": "corrupt_dir"}) as req:
            req.publish()
        with jobs.restricted_session_step(ws, {"input_path": "corrupt_dir/scan.txt"}) as req:
            req.publish()
        (ws.mirror / "corrupt_dir" / "scan.txt").write_bytes(b"xyz")
        with jobs.restricted_session_step(ws, {"output_path": "corrupt_dir/nested/out.txt"}) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"tmp")
        with jobs.restricted_session_step(ws, {"input_path": "corrupt_dir/scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()
        corrupt_dir_staged = ws.mirror / "corrupt_dir" / "scan.txt"
        corrupt_dir_staged.write_bytes(b"xyz")
        with jobs.restricted_session_step(ws, {"output_path": "corrupt_dir_out.txt"}):
            assert corrupt_dir_staged.read_bytes() == b"abc"
        assert corrupt_dir_staged.read_bytes() == b"abc"

        # Newly created parent directories inside retained directory inputs are removed on rollback.
        (root / "flat_ret_imgs" / "nested").mkdir(parents=True)
        (root / "flat_ret_imgs" / "scan.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_dir": "flat_ret_imgs"}) as req:
            retained_flat = Path(str(req.arguments["input_dir"]))
            assert not (retained_flat / "nested").exists()
            req.publish()
        with jobs.restricted_session_step(
            ws, {"output_path": "flat_ret_imgs/nested/result.txt"},
        ) as req:
            Path(str(req.arguments["output_path"])).write_bytes(b"out")
        assert not (retained_flat / "nested").exists()
        assert (retained_flat / "scan.txt").read_bytes() == b"abc"

        # Held writable file descriptor to a staged input cannot corrupt its rollback snapshot.
        (root / "fd_scan.txt").write_bytes(b"abc")
        with jobs.restricted_session_step(ws, {"input_path": "fd_scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()
        with (
            (ws.mirror / "fd_scan.txt").open("r+b") as retained_fd,
            jobs.restricted_session_step(ws, {"output_path": "fd_scan.txt"}),
        ):
            retained_fd.seek(0)
            retained_fd.write(b"xyz")
            retained_fd.flush()
        assert (ws.mirror / "fd_scan.txt").read_bytes() == b"abc"
        with jobs.restricted_session_step(ws, {"input_path": "fd_scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()

        with (
            (ws.mirror / "fd_scan.txt").open("r+b") as retained_fd,
            jobs.restricted_session_step(ws, {"input_dir": "."}),
        ):
            retained_fd.seek(0)
            retained_fd.write(b"xyz")
            retained_fd.flush()
        assert (ws.mirror / "fd_scan.txt").read_bytes() == b"abc"
        with jobs.restricted_session_step(ws, {"input_path": "fd_scan.txt"}) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            req.publish()

        # Concurrent write between cache-hit check and snapshot rejects tainted backup/cache.
        (root / "race_scan.txt").write_bytes(b"abc")
        ws_race = jobs.new_session_workspace()
        try:
            with jobs.restricted_session_step(ws_race, {"input_path": "race_scan.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
                req.publish()
            real_snapshot = cast(
                Callable[[int, os.stat_result, Path], str],
                vars(restricted)["_snapshot_staged_file"],
            )

            def snapshot_after_write(fd_num: int) -> Callable[[int, os.stat_result, Path], str]:
                injected = False

                def wrapped(src_fd: int, info: os.stat_result, backup_dir: Path) -> str:
                    nonlocal injected
                    if not injected:
                        injected = True
                        os.pwrite(fd_num, b"xyz", 0)
                    return real_snapshot(src_fd, info, backup_dir)

                return wrapped

            with (
                (ws_race.mirror / "race_scan.txt").open("r+b") as race_fd,
                monkeypatch.context() as patch,
            ):
                patch.setattr(
                    restricted, "_snapshot_staged_file", snapshot_after_write(race_fd.fileno()),
                )
                with jobs.restricted_session_step(
                    ws_race, {"input_path": "race_scan.txt"},
                ) as req:
                    assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
            assert (ws_race.mirror / "race_scan.txt").read_bytes() == b"abc"
            with jobs.restricted_session_step(ws_race, {"input_path": "race_scan.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
                req.publish()

            with (
                (ws_race.mirror / "race_scan.txt").open("r+b") as race_fd,
                monkeypatch.context() as patch,
            ):
                patch.setattr(
                    restricted, "_snapshot_staged_file", snapshot_after_write(race_fd.fileno()),
                )
                with jobs.restricted_session_step(ws_race, {"output_path": "race_out.txt"}):
                    assert (ws_race.mirror / "race_scan.txt").read_bytes() == b"abc"
            assert (ws_race.mirror / "race_scan.txt").read_bytes() == b"abc"
            with jobs.restricted_session_step(ws_race, {"input_path": "race_scan.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
        finally:
            ws_race.close()

        (root / "race_unrec.txt").write_bytes(b"abc")
        ws_race_fail = jobs.new_session_workspace()
        try:
            with jobs.restricted_session_step(
                ws_race_fail, {"input_path": "race_unrec.txt"},
            ) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
                req.publish()
            with (
                (ws_race_fail.mirror / "race_unrec.txt").open("r+b") as unrec_fd,
                monkeypatch.context() as patch,
            ):
                (root / "race_unrec.txt").write_bytes(b"changed")
                patch.setattr(
                    restricted, "_snapshot_staged_file", snapshot_after_write(unrec_fd.fileno()),
                )
                with (
                    pytest.raises(restricted.RestrictedPathError, match="cannot be recovered"),
                    jobs.restricted_session_step(ws_race_fail, {"output_path": "unrec_out.txt"}),
                ):
                    pass
            with (
                pytest.raises(restricted.RestrictedPathError, match="failed rollback"),
                jobs.restricted_session_step(ws_race_fail, {"output_path": "unrec_after.txt"}),
            ):
                pass
        finally:
            ws_race_fail.close()

        (root / "race_one.txt").write_bytes(b"abc")
        (root / "race_two.txt").write_bytes(b"abc")
        ws_race_two = jobs.new_session_workspace()
        try:
            with jobs.restricted_session_step(ws_race_two, {"input_path": "race_one.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
                req.publish()
            with jobs.restricted_session_step(ws_race_two, {"input_path": "race_two.txt"}) as req:
                assert Path(str(req.arguments["input_path"])).read_bytes() == b"abc"
                req.publish()
            with (
                (ws_race_two.mirror / "race_one.txt").open("r+b") as fd_one,
                monkeypatch.context() as patch,
            ):
                snap_calls = 0

                def corrupt_first_on_second_snapshot(
                    src_fd: int, info: os.stat_result, backup_dir: Path,
                ) -> str:
                    nonlocal snap_calls
                    snap_calls += 1
                    if snap_calls == 2:
                        os.pwrite(fd_one.fileno(), b"xyz", 0)
                    return real_snapshot(src_fd, info, backup_dir)

                patch.setattr(
                    restricted, "_snapshot_staged_file", corrupt_first_on_second_snapshot,
                )
                with jobs.restricted_session_step(
                    ws_race_two, {"output_path": "race_two_out.txt"},
                ):
                    assert (ws_race_two.mirror / "race_one.txt").read_bytes() == b"abc"
                    assert (ws_race_two.mirror / "race_two.txt").read_bytes() == b"abc"
            assert (ws_race_two.mirror / "race_one.txt").read_bytes() == b"abc"
            assert (ws_race_two.mirror / "race_two.txt").read_bytes() == b"abc"
        finally:
            ws_race_two.close()

        # 3. Same-session steps serialize while independent session workspaces run concurrently.
        real_lock_cls = threading.Lock
        created_locks: list[_TrackedLock] = []
        waiter_thread: threading.Thread | None = None
        a2_acquiring = threading.Event()

        class _TrackedLock:
            def __init__(self) -> None:
                self._inner = real_lock_cls()

            def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
                if (
                    waiter_thread is not None
                    and threading.current_thread() is waiter_thread
                    and blocking
                ):
                    a2_acquiring.set()
                return self._inner.acquire(blocking, timeout)

            def release(self) -> None:
                self._inner.release()

            def __enter__(self) -> bool:
                return self.acquire()

            def __exit__(self, *_exc: object) -> None:
                self.release()

        def make_tracked_lock() -> _TrackedLock:
            lock = _TrackedLock()
            created_locks.append(lock)
            return lock

        with monkeypatch.context() as lock_patch:
            lock_patch.setattr(restricted.threading, "Lock", make_tracked_lock)
            ws_a = jobs.new_session_workspace()
        step_lock = created_locks[0]
        ws_b = jobs.new_session_workspace()
        a_ready = threading.Event()
        release_a = threading.Event()
        a2_entered = threading.Event()
        errors_thread: list[BaseException] = []

        def step_a1() -> None:
            try:
                with jobs.restricted_session_step(ws_a, {"output_path": "shared.txt"}) as req:
                    Path(str(req.arguments["output_path"])).write_bytes(b"step-a1")
                    a_ready.set()
                    assert release_a.wait(timeout=5.0)
                    assert not a2_entered.is_set()
                    req.publish()
            except BaseException as exc:  # pragma: no cover
                errors_thread.append(exc)

        def step_a2() -> None:
            try:
                assert a_ready.wait(timeout=2.0)
                with jobs.restricted_session_step(ws_a, {"output_path": "shared.txt"}) as req:
                    a2_entered.set()
                    assert release_a.is_set()
                    assert Path(str(req.arguments["output_path"])).read_bytes() == b"step-a1"
                    Path(str(req.arguments["output_path"])).write_bytes(b"step-a2")
                    req.publish()
            except BaseException as exc:  # pragma: no cover
                errors_thread.append(exc)

        t1 = threading.Thread(target=step_a1)
        t2 = threading.Thread(target=step_a2)
        waiter_thread = t2
        t1.start()
        t2.start()
        try:
            assert a_ready.wait(timeout=2.0)
            assert step_lock.acquire(blocking=False) is False
            assert a2_acquiring.wait(timeout=2.0)
            with jobs.restricted_session_step(ws_b, {"output_path": "independent.txt"}) as req_b:
                Path(str(req_b.arguments["output_path"])).write_bytes(b"ws-b")
                req_b.publish()
            assert (root / "independent.txt").read_bytes() == b"ws-b"
            assert not a2_entered.is_set()
        finally:
            release_a.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            ws_a.close()
            ws_b.close()
        assert step_lock.acquire(blocking=False)
        step_lock.release()
        assert not errors_thread
        assert a2_entered.is_set()
        assert (root / "shared.txt").read_bytes() == b"step-a2"
    finally:
        jobs.close()
