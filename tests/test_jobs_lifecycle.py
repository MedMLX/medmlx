"""Session shutdown owns workers that are still being registered."""

from __future__ import annotations

import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from medmlx import jobs as jobs_module
from medmlx.jobs import Job, Jobs
from medmlx.restricted import RestrictedRequest

_RUNNER = """
import time
from pathlib import Path

def run(*, ready_path):
    Path(ready_path).touch()
    time.sleep(60)
    return {}
"""

_STAGING_RUNNER = """
import tempfile
import time
from pathlib import Path

def run(*, output_dir, ready_path):
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=output_dir) as staging:
        (Path(staging) / "partial.bin").write_bytes(b"partial")
        Path(ready_path).touch()
        time.sleep(60)
    return {}
"""


def test_closed_session_rejects_new_workers(tmp_path: Path) -> None:
    jobs = Jobs(tmp_path)
    jobs.close()
    with pytest.raises(RuntimeError):
        jobs.start("sleeper", "session_runner:run", {})


def test_close_waits_for_starting_worker_and_stops_it(
    tmp_path: Path, worker_site: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause registration after a real worker starts, then close the session."""
    (worker_site / "session_runner.py").write_text(_RUNNER, encoding="utf-8")
    ready = tmp_path / "ready"
    registered, release, closing, closed = (threading.Event() for _ in range(4))
    observed: list[Job] = []
    jobs = Jobs(tmp_path)

    def paused_job(*, job_id: str, model_id: str, control_dir: Path,
                   process: subprocess.Popen[bytes], started_at: str,
                   version: str | None = None, is_cohort: bool = False,
                   holds_memory: bool = True,
                   restricted_request: RestrictedRequest | None = None) -> Job:
        job = Job(job_id, model_id, control_dir, process, started_at, version=version,
                  is_cohort=is_cohort, holds_memory=holds_memory,
                  restricted_request=restricted_request)
        observed.append(job)
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), job.to_payload()
        registered.set()
        assert release.wait(timeout=5), "registration was not released"
        return job

    def close_session() -> None:
        closing.set()
        jobs.close()
        closed.set()

    monkeypatch.setattr(jobs_module, "Job", paused_job)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            started = executor.submit(
                jobs.start, "sleeper", "session_runner:run", {"ready_path": str(ready)})
            try:
                assert registered.wait(timeout=5), "worker did not start"
                finished = executor.submit(close_session)
                assert closing.wait(timeout=5), "shutdown did not start"
                assert not closed.wait(timeout=0.1), "shutdown lost a starting worker"
            finally:
                release.set()
            job = started.result(timeout=5)
            finished.result(timeout=10)
            assert job.process.poll() is not None
            assert job.state == "cancelled"
            assert not job.control_dir.exists()
    finally:
        release.set()
        for job in observed:
            if job.process.poll() is None:
                job.process.kill()
            job.process.wait(timeout=5)
        jobs.close()


def test_cancel_unwinds_worker_staging_directory(
    tmp_path: Path, worker_site: Path,
) -> None:
    """Cancelling a running worker unwinds context managers and removes staging folders."""
    (worker_site / "staging_runner.py").write_text(_STAGING_RUNNER, encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    ready = tmp_path / "ready"
    jobs = Jobs(tmp_path)
    try:
        job = jobs.start(
            "sleeper",
            "staging_runner:run",
            {"output_dir": str(output_dir), "ready_path": str(ready)},
        )
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), job.to_payload()
        staged = list(output_dir.glob(".staging-*"))
        assert len(staged) == 1
        assert (staged[0] / "partial.bin").is_file()
        cancelled = jobs.cancel(job.job_id)
        assert cancelled.state == "cancelled"
        assert cancelled.exit_code == 128 + signal.SIGTERM
        assert cancelled.response is None
        assert "error" not in cancelled.to_payload()
        assert not staged[0].exists()
        assert list(output_dir.iterdir()) == []
    finally:
        jobs.close()
