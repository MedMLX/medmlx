"""Worker subprocesses remain owned and receive only their runtime environment."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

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
import os

def run(*, allowed, denied):
    return {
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

        # Exceeding byte budget is still rejected under clonefile.
        with pytest.raises(restricted.RestrictedPathError, match="byte limit"):
            root.prepare({"input_path": "out.bin"}, tmp_path / ".stage-budget", max_bytes=4)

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
    finally:
        root.close()
