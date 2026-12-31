"""Worker subprocesses remain owned and receive only their runtime environment."""

from __future__ import annotations

import contextlib
import errno
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from contextlib import closing
from pathlib import Path
from typing import IO

import pytest

from medmlx import diagnostics, memory, output_runner, probe, registry, restricted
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
        "itk_permissive": os.environ.get("ITK_NIFTI_SFORM_PERMISSIVE"),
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
    health = diagnostics.doctor("threshold")["models"]
    assert health is not None and health["total"] == 1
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
    monkeypatch.setenv("ITK_NIFTI_SFORM_PERMISSIVE", "YES")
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
            "itk_permissive": "YES",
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
        assert _wait(lambda: pid_path.exists() and pid_path.stat().st_size > 0), job.to_payload()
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


_SUPERVISOR = """
import sys
import time
from pathlib import Path

from medmlx.jobs import Jobs

job = Jobs(Path(sys.argv[1])).start(
    "orphan-test", "child_runner:run", {"pid_path": sys.argv[2], "outcome": "running"})
print(job.process.pid, flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group ownership")
def test_killed_supervisor_takes_its_worker_and_memory_claim_with_it(
    tmp_path: Path, worker_site: Path,
) -> None:
    (worker_site / "child_runner.py").write_text(_RUNNER)
    pid_path = tmp_path / "child.pid"
    supervisor = subprocess.Popen(
        [sys.executable, "-c", _SUPERVISOR, str(tmp_path), str(pid_path)],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "TMPDIR": str(tmp_path)},
    )
    worker_pid: int | None = None
    try:
        assert supervisor.stdout is not None
        worker = worker_pid = int(supervisor.stdout.readline())
        assert _wait(lambda: pid_path.exists() and pid_path.stat().st_size > 0)
        child = int(pid_path.read_text())
        assert [run["pid"] for run in memory.active_runs()] == [worker]
        supervisor.kill()
        supervisor.wait(timeout=5)
        assert _wait(lambda: _stopped(worker) and _stopped(child))
        assert memory.active_runs() == []
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=5)
        if worker_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(worker_pid, signal.SIGKILL)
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
        assert _wait(lambda: pid_path.exists() and pid_path.stat().st_size > 0), job.to_payload()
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
    nested = target / "optional"
    nested.mkdir()
    stale = nested / "seg.dcm"
    stale.write_text("old scan")
    keep = nested / "keep.txt"
    keep.write_text("unrelated")
    replaced = target / "other.txt"
    replaced.write_text("old")
    (target / "linked").symlink_to(nested)
    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({"output_dir": "results"}) as request:
            stage = request.arguments["output_dir"]
            assert isinstance(stage, str)
            (Path(stage) / "summary.txt").write_text("result")
            (Path(stage) / "optional" / "seg.dcm").unlink()
            (Path(stage) / "linked" / "keep.txt").unlink()
            (Path(stage) / "other.txt").unlink()
            replaced.write_text("new owner's file")
            notes.write_text("updated elsewhere")
            request.publish()
        assert not stale.exists()
        assert keep.read_text() == "unrelated"
        assert (target / "linked").is_symlink()
        assert replaced.read_text() == "new owner's file"
        assert notes.read_text() == "updated elsewhere"
        assert (target / "summary.txt").read_text() == "result"
    finally:
        jobs.close()


def test_restricted_directory_rejects_new_empty_dir_under_symlink(tmp_path: Path) -> None:
    from medmlx import restricted

    out = tmp_path / "out"
    (out / "run1" / "existing_empty").mkdir(parents=True)
    (out / "latest").symlink_to("run1")
    (out / "note.txt").write_text("keep")
    (out / "note_link").symlink_to("note.txt")
    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({"output_dir": "out"}) as req:
            stage = Path(str(req.arguments["output_dir"]))
            (stage / "summary.txt").write_text("done")
            req.publish()
        assert (out / "summary.txt").read_text() == "done"

        with jobs.restricted_request({"output_dir": "out"}) as req:
            stage = Path(str(req.arguments["output_dir"]))
            (stage / "latest" / "new_subdir").mkdir()
            with pytest.raises(restricted.RestrictedPathError, match="symlink"):
                req.publish()
        assert not (out / "run1" / "new_subdir").exists()

        with jobs.restricted_request({"output_dir": "out"}) as req:
            stage = Path(str(req.arguments["output_dir"]))
            (stage / "note_link").unlink()
            (stage / "note_link").mkdir()
            with pytest.raises(restricted.RestrictedPathError, match="symlink"):
                req.publish()
        assert (out / "note_link").is_symlink()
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


def test_restricted_publish_new_file_hard_link_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from medmlx import restricted

    real_link = os.link
    link_calls = 0

    def race_before_link(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal link_calls
        link_calls += 1
        (tmp_path / "raced.txt").write_bytes(b"keep")
        real_link(
            src,
            dst,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def no_hard_links(
        _src: str | os.PathLike[str],
        _dst: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        raise OSError(errno.ENOTSUP, "hard links unsupported")

    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(restricted.os, "link", race_before_link)
            with jobs.restricted_request({"output_path": "raced.txt"}) as req:
                Path(str(req.arguments["output_path"])).write_bytes(b"overwrite")
                with pytest.raises(FileExistsError):
                    req.publish()
        assert link_calls == 1
        assert (tmp_path / "raced.txt").read_bytes() == b"keep"

        with monkeypatch.context() as patch:
            patch.setattr(restricted.os, "link", no_hard_links)
            with jobs.restricted_request({"output_path": "exfat.txt"}) as req:
                Path(str(req.arguments["output_path"])).write_bytes(b"fallback-content")
                req.publish()
        assert (tmp_path / "exfat.txt").read_bytes() == b"fallback-content"
    finally:
        jobs.close()


def test_restricted_publish_keeps_earlier_outputs_when_a_later_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Results on another volume are copied, which can fill that volume partway."""
    (tmp_path / "report.json").write_text("old report")
    results = tmp_path / "results"
    (results / "sub").mkdir(parents=True)
    (results / "a.txt").write_text("old a")
    (results / "sub" / "b.txt").write_text("old b")
    (results / "stale.txt").write_text("stale")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    folders = {path for path in tmp_path.rglob("*") if path.is_dir()}
    real_copy = shutil.copyfileobj
    copies = allowed = 0

    def copy(source: IO[bytes], target: IO[bytes]) -> None:
        nonlocal copies
        copies += 1
        if copies > allowed:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_copy(source, target)

    def no_clone(*_args: object) -> bool:
        return False

    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({
            "output_path": "report.json", "output_file": "new/deep/case.json",
            "output_dir": "results",
        }) as request:
            stage = Path(str(request.arguments["output_dir"]))
            Path(str(request.arguments["output_path"])).write_text("new report")
            Path(str(request.arguments["output_file"])).write_text("new case")
            (stage / "a.txt").write_text("new a")
            (stage / "sub" / "b.txt").write_text("new b")
            (stage / "fresh").mkdir()
            (stage / "fresh" / "c.txt").write_text("new c")
            (stage / "stale.txt").unlink()
            monkeypatch.setattr(restricted, "_clone_fd_to_dir", no_clone)
            monkeypatch.setattr(restricted.shutil, "copyfileobj", copy)
            for count in range(5):
                copies, allowed = 0, count
                with pytest.raises(OSError, match="No space left"):
                    request.publish()
                assert {
                    path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
                } == before
                assert {path for path in tmp_path.rglob("*") if path.is_dir()} == folders
            copies, allowed = 0, 5
            request.publish()
        assert {
            path.relative_to(tmp_path).as_posix(): path.read_text()
            for path in tmp_path.rglob("*") if path.is_file()
        } == {
            "report.json": "new report", "new/deep/case.json": "new case",
            "results/a.txt": "new a", "results/sub/b.txt": "new b",
            "results/fresh/c.txt": "new c",
        }
    finally:
        jobs.close()


def test_restricted_publish_copies_beside_each_file_and_cleans_up_a_failed_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nested folder can be another volume, or writable inside a read-only one."""
    results = tmp_path / "results"
    (results / "sub").mkdir(parents=True)
    (results / "sub" / "a.txt").write_text("old")
    real_replace = os.replace

    def fail_replace(*_args: object, **_options: object) -> None:
        raise OSError(errno.EIO, "move failed")

    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({"output_dir": "results"}) as request:
            stage = Path(str(request.arguments["output_dir"])) / "sub"
            (stage / "a.txt").write_text("new")
            (stage / "Fresh").mkdir()
            (stage / "Fresh" / "b.txt").write_text("b")
            (stage / "z.txt").write_text("z")
            results.chmod(0o555)
            monkeypatch.setattr(restricted.os, "replace", fail_replace)
            with pytest.raises(OSError, match="move failed"):
                request.publish()
            assert not list(tmp_path.rglob(".medmlx-*"))
            assert (results / "sub" / "a.txt").read_text() == "old"
        monkeypatch.setattr(restricted.os, "replace", real_replace)
        shutil.rmtree(results / "sub" / "Fresh")
        with jobs.restricted_request({"output_dir": "results"}) as request:
            stage = Path(str(request.arguments["output_dir"])) / "sub"
            (stage / "a.txt").write_text("new")
            request.publish()
        assert (results / "sub" / "a.txt").read_text() == "new"
        assert not list(tmp_path.rglob(".medmlx-*"))
    finally:
        results.chmod(0o755)
        jobs.close()


def test_restricted_publish_validates_all_targets_before_creating_parents(
    tmp_path: Path,
) -> None:
    from medmlx import restricted

    (tmp_path / "out" / "sub" / "deep").mkdir(parents=True)
    target_b = tmp_path / "out" / "sub" / "deep" / "b.json"
    target_b.write_text("{}")
    other = tmp_path / "other.json"
    other.write_text("{}")

    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request(
            {"output_path": "fresh/deep/a.json", "output_file": "out/sub/deep/b.json"},
        ) as req:
            Path(str(req.arguments["output_path"])).write_text('{"a": 1}')
            Path(str(req.arguments["output_file"])).write_text('{"b": 2}')
            target_b.unlink()
            target_b.symlink_to(other)
            with pytest.raises(restricted.RestrictedPathError, match="symlink"):
                req.publish()
        assert not (tmp_path / "fresh").exists()
    finally:
        jobs.close()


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


def test_restricted_output_symlink_ending_in_parent_traversal(tmp_path: Path) -> None:
    from medmlx import restricted

    (tmp_path / "a" / "sub").mkdir(parents=True)
    (tmp_path / "c" / "d").mkdir(parents=True)
    # A link to its own ancestor would be a directory cycle, which staging refuses.
    (tmp_path / "a" / "sub" / "out").symlink_to("../../c/d/..")
    (tmp_path / "a" / "to_root").symlink_to("..")
    (tmp_path / "b" / "child").mkdir(parents=True)
    (tmp_path / "a" / "link").symlink_to("../b/child")
    (tmp_path / "a" / "sub" / "via_link").symlink_to("../link/..")

    jobs = Jobs(tmp_path, restrict_paths=True)
    try:
        with jobs.restricted_request({"output_dir": "a/sub/out"}) as req:
            assert req.canonical_arguments["output_dir"] == (tmp_path.resolve() / "c").as_posix()
            stage = Path(str(req.arguments["output_dir"]))
            (stage / "result.txt").write_text("ok")
            req.publish()
        assert (tmp_path / "c" / "result.txt").read_text() == "ok"

        with jobs.restricted_request({"output_dir": "a/sub/via_link"}) as req:
            assert req.canonical_arguments["output_dir"] == (tmp_path.resolve() / "b").as_posix()

        with (
            pytest.raises(restricted.RestrictedPathError, match="restricted root"),
            jobs.restricted_request({"output_dir": "a/to_root"}),
        ):
            pass
    finally:
        jobs.close()


def test_restricted_check_stages_weight_metadata_and_series(tmp_path: Path) -> None:
    weights = tmp_path / "weights" / "fold"
    weights.mkdir(parents=True)
    (weights / "config.json").write_text('{"width": 8}')
    (weights / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "scan").mkdir()
    (tmp_path / "scan" / "slice").write_bytes(b"dicom")
    volume = tmp_path / "test.nii.gz"
    volume.write_bytes(b"x" * 70000)
    with closing(Jobs(tmp_path, restrict_paths=True)) as jobs, jobs.restricted_request(
        {"weights_path": "weights", "image_paths": ["scan", volume.name]}, stage_outputs=False,
    ) as request:
        staged = Path(str(request.arguments["weights_path"])) / "fold"
        assert (staged / "config.json").read_text() == '{"width": 8}'
        assert (staged / "model.safetensors").read_bytes() == b"weights"
        paths = request.arguments["image_paths"]
        assert isinstance(paths, list)
        assert (Path(str(paths[0])) / "slice").read_bytes() == b"dicom"
        assert Path(str(paths[1])).read_bytes() == volume.read_bytes()


def test_restricted_job_rewrites_error_and_rejects_result_after_crash(
    tmp_path: Path, worker_site: Path,
) -> None:
    (worker_site / "finish_runner.py").write_text("""
import atexit
import os
from pathlib import Path

def run(*, output_path, crash):
    if not crash:
        raise ValueError(f"Cannot write to {output_path}")
    Path(output_path).touch()
    atexit.register(os._exit, 17)
    return {"path": output_path}
""")
    with closing(Jobs(tmp_path, restrict_paths=True)) as jobs:
        for crash in (False, True):
            job = jobs.start("finish", "finish_runner:run",
                             {"output_path": "test.txt", "crash": crash}, holds_memory=False)
            payload = jobs.get(job.job_id, wait_seconds=10).to_payload()
            assert payload["state"] == "failed" and "result" not in payload
            error = payload.get("error")
            assert error is not None
            if crash:
                assert payload["exit_code"] == 17 and error["type"] == "WorkerExited"
            else:
                assert error["message"] == f"Cannot write to {tmp_path.resolve() / 'test.txt'}"
                assert str(tmp_path.resolve() / "test.txt") in payload["log_tail"]
            assert not (tmp_path / "test.txt").exists()


def test_restricted_check_run_matches_output_path_resolution(tmp_path: Path) -> None:
    from medmlx import restricted

    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "child").mkdir(parents=True)
    (tmp_path / "a" / "link").symlink_to("../b/child")

    root = restricted.RestrictedRoot(tmp_path)
    try:
        with pytest.raises(restricted.RestrictedPathError, match=r"\.\."):
            root.prepare(
                {"output_path": "a/.."},
                tmp_path / ".stage-parent-dotdot",
                stage_outputs=False,
            )

        req = root.prepare(
            {"output_path": "a/link/../new/mask.json"},
            tmp_path / ".stage-link-dotdot",
            stage_outputs=False,
        )
        try:
            expected = (tmp_path.resolve() / "b" / "new" / "mask.json").as_posix()
            assert req.canonical_arguments["output_path"] == expected
            assert req.arguments["output_path"] == (
                req.workspace_root / "b" / "new" / "mask.json"
            ).as_posix()
        finally:
            req.close()
        assert not (tmp_path / "b" / "new").exists()
    finally:
        root.close()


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


def test_restricted_root_resolves_symlink_before_parent(tmp_path: Path) -> None:
    side_a = tmp_path / "side_a"
    side_b = tmp_path / "side_b"
    side_a.mkdir()
    (side_b / "child").mkdir(parents=True)
    (side_a / "secret.txt").write_bytes(b"secret")
    (side_b / "allowed.txt").write_bytes(b"ok")
    (side_a / "link").symlink_to(side_b / "child")
    # a/link -> b/child, so a/link/.. is b, not a.
    with closing(restricted.RestrictedRoot(side_a / "link" / "..")) as authority:
        assert authority.root == side_b.resolve()
        with pytest.raises(restricted.RestrictedPathError):
            authority.prepare({"input_path": str(side_a / "secret.txt")}, tmp_path / "st_a")
        with closing(authority.prepare({"input_path": "allowed.txt"}, tmp_path / "st_b")) as req:
            assert Path(str(req.arguments["input_path"])).read_bytes() == b"ok"


@pytest.fixture
def staging(tmp_path: Path) -> Generator[tuple[Jobs, restricted.RestrictedSessionWorkspace]]:
    """A restricted session over a small root, with the staging mirror it keeps."""
    root = tmp_path / "root"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "sentinel.txt").write_bytes(b"inside")
    (root / "scan.txt").write_bytes(b"abc")
    (root / "existing.txt").write_bytes(b"good")
    jobs = Jobs(root, restrict_paths=True)
    try:
        yield jobs, jobs.new_session_workspace()
    finally:
        jobs.close()


def _stage(
    jobs: Jobs, session: restricted.RestrictedSessionWorkspace, key: str, path: str,
) -> Path:
    """Publish one step that only reads ``path`` and return its staged copy."""
    with jobs.restricted_session_step(session, {key: path}) as request:
        request.publish()
        return Path(str(request.arguments[key]))


def test_restricted_session_reuses_unchanged_inputs(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace],
) -> None:
    jobs, session = staging
    source = jobs.root / "scan.txt"
    staged = _stage(jobs, session, "input_path", "scan.txt")
    first = staged.stat()
    assert _stage(jobs, session, "input_path", "scan.txt") == staged
    assert staged.stat() == first

    # A changed staged copy is replaced from the source.
    staged.write_bytes(b"xyz")
    _stage(jobs, session, "input_path", "scan.txt")
    assert staged.read_bytes() == b"abc"

    # A same-size rewrite with its old mtime still invalidates the staged copy.
    before = source.stat()
    source.write_bytes(b"new")
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    _stage(jobs, session, "input_path", "scan.txt")
    assert staged.read_bytes() == b"new"


def test_restricted_session_failed_step_restores_replaced_files(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace],
) -> None:
    jobs, session = staging
    retained = _stage(jobs, session, "input_path", "scan.txt")
    inode = retained.stat().st_ino

    # The output has the retained input's path, so a model's overwrite check sees the overlap.
    with jobs.restricted_session_step(session, {"output_path": "scan.txt"}) as request:
        assert Path(str(request.arguments["output_path"])) == retained
        retained.write_bytes(b"partial")
    assert (jobs.root / "scan.txt").read_bytes() == b"abc"
    assert (retained.read_bytes(), retained.stat().st_ino) == (b"abc", inode)

    # A failed step that staged a newer source returns the version the model already holds.
    (jobs.root / "scan.txt").write_bytes(b"new")
    with jobs.restricted_session_step(session, {"input_path": "scan.txt"}):
        assert retained.read_bytes() == b"new"
    assert (retained.read_bytes(), retained.stat().st_ino) == (b"abc", inode)
    _stage(jobs, session, "input_path", "scan.txt")
    assert retained.read_bytes() == b"new"

    # Output left by a failed step is not visible to the next one.
    with jobs.restricted_session_step(session, {"output_path": "existing.txt"}) as request:
        staged_output = Path(str(request.arguments["output_path"]))
        assert staged_output.read_bytes() == b"good"
        staged_output.write_bytes(b"partial")
    assert (jobs.root / "existing.txt").read_bytes() == b"good"
    assert not staged_output.exists()


def test_restricted_session_failed_step_restores_folders(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace],
) -> None:
    jobs, session = staging
    images = jobs.root / "images"
    (images / "series").mkdir(parents=True)
    (images / "scan.txt").write_bytes(b"abc")
    retained = _stage(jobs, session, "input_dir", "images")
    assert sorted(path.name for path in retained.iterdir()) == ["scan.txt"]
    inode = (retained / "scan.txt").stat().st_ino

    # Folders created for a nested output go away with it.
    with jobs.restricted_session_step(
        session, {"output_path": "images/series/new/out.txt", "output_file": "images/series/b.txt"},
    ) as request:
        Path(str(request.arguments["output_path"])).write_bytes(b"out")
        Path(str(request.arguments["output_file"])).write_bytes(b"out")
    assert sorted(path.name for path in retained.iterdir()) == ["scan.txt"]

    # Staging the folder again, or the whole root, restores the earlier copy on failure.
    (images / "extra.txt").write_bytes(b"extra")
    for folder in ("images", "."):
        with jobs.restricted_session_step(session, {"input_dir": folder}) as request:
            assert Path(str(request.arguments["input_dir"])).is_dir()
        assert [path.name for path in session.mirror.iterdir()] == ["images"]
        assert sorted(path.name for path in retained.iterdir()) == ["scan.txt"]
        assert (retained / "scan.txt").stat().st_ino == inode


def test_restricted_session_failed_preparation_restores_mirror(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace],
) -> None:
    jobs, session = staging
    retained = _stage(jobs, session, "input_path", "scan.txt")
    inode = retained.stat().st_ino
    with closing(restricted.RestrictedRoot(jobs.root)) as authority:
        for arguments, limit in (
            ({"input_dir": "."}, 2),
            ({"input_dir": "nested"}, 1),
            ({"output_path": "scan.txt", "output_file": "existing.txt"}, 1),
        ):
            with pytest.raises(restricted.RestrictedPathError, match="entry limit"):
                session.prepare_step(authority, dict(arguments), max_entries=limit)
            assert [path.name for path in session.mirror.iterdir()] == ["scan.txt"]
            assert (retained.read_bytes(), retained.stat().st_ino) == (b"abc", inode)
    assert [path.name for path in session.workspace.iterdir()] == ["root"]


def test_restricted_session_rejects_later_steps_after_failed_rollback(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace],
) -> None:
    jobs, session = staging
    _stage(jobs, session, "input_path", "scan.txt")
    try:
        with (
            pytest.raises(restricted.RestrictedPathError, match="roll back"),
            jobs.restricted_session_step(session, {"output_path": "scan.txt"}),
        ):
            session.mirror.chmod(0o500)
    finally:
        session.mirror.chmod(0o700)
    with (
        pytest.raises(restricted.RestrictedPathError, match="failed rollback"),
        jobs.restricted_session_step(session, {"input_path": "scan.txt"}),
    ):
        pass
    assert (jobs.root / "scan.txt").read_bytes() == b"abc"


def test_restricted_session_never_follows_links_in_its_mirror(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace], tmp_path: Path,
) -> None:
    jobs, session = staging
    outside = tmp_path / "outside"
    outside.mkdir()
    external = outside / "sentinel.txt"
    external.write_bytes(b"untouched")

    staged = _stage(jobs, session, "input_path", "nested/sentinel.txt")
    staged.unlink()
    staged.parent.rmdir()
    staged.parent.symlink_to(outside)
    for key in ("output_path", "input_path"):
        with (
            pytest.raises(restricted.RestrictedPathError),
            jobs.restricted_session_step(session, {key: "nested/sentinel.txt"}),
        ):
            pass
    # Restaging the folder replaces the link itself, and undoing that removes only the copy.
    with jobs.restricted_session_step(session, {"input_dir": "nested"}):
        assert not staged.parent.is_symlink()
        assert staged.read_bytes() == b"inside"
    assert _stage(jobs, session, "input_dir", "nested") == staged.parent
    assert staged.read_bytes() == b"inside"
    assert external.read_bytes() == b"untouched"


def test_restricted_publication_validates_every_output_first(
    staging: tuple[Jobs, restricted.RestrictedSessionWorkspace], tmp_path: Path,
) -> None:
    jobs, session = staging
    root = jobs.root
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"external-secret")
    with jobs.restricted_session_step(
        session, {"output_path": "first.txt", "output_file": "linked.txt"},
    ) as request:
        Path(str(request.arguments["output_path"])).write_bytes(b"first")
        os.link(secret, str(request.arguments["output_file"]))
        with pytest.raises(restricted.RestrictedPathError, match="hard-linked"):
            request.publish()

    (root / "vanished").mkdir()
    # A hard link inside a folder, a file blocking a new folder, and a folder that disappeared.
    for folder, error in (
        ("linked", restricted.RestrictedPathError),
        ("blocked", FileExistsError),
        ("vanished", FileNotFoundError),
    ):
        with jobs.restricted_session_step(
            session, {"output_path": "first.txt", "output_dir": folder},
        ) as request:
            Path(str(request.arguments["output_path"])).write_bytes(b"first")
            staged = Path(str(request.arguments["output_dir"]))
            staged.mkdir(exist_ok=True)
            if folder == "linked":
                os.link(secret, staged / "nested.txt")
            else:
                (staged / "nested.txt").write_bytes(b"inside")
            if folder == "blocked":
                (root / "blocked").write_bytes(b"regular file")
            elif folder == "vanished":
                (root / "vanished").rmdir()
            with pytest.raises(error):
                request.publish()
        assert not (root / "first.txt").exists()
    assert not (root / "linked.txt").exists()
    assert not (root / "linked").exists()


def test_restricted_session_steps_serialize_within_a_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    jobs = Jobs(root, restrict_paths=True)
    try:
        # Same-session steps serialize while independent session workspaces run concurrently.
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
