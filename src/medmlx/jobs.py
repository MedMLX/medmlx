"""Model runs in supervised worker processes, owned by one action or MCP session."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from uuid import uuid4

from medmlx_core.outputs import validate_outputs

from medmlx import memory
from medmlx.dicom_run import SeriesUid
from medmlx.payloads import (
    CohortProgress,
    JobPayload,
    JobState,
    JobSummaryPayload,
    JsonValue,
    WorkerResponse,
)
from medmlx.restricted import RestrictedRequest, RestrictedRoot, RestrictedSessionWorkspace

_TERMINATE_GRACE_SECONDS = 5.0
_LOG_TAIL_BYTES = 4000
_SLOT_WAIT_SECONDS = 30.0

# Workers execute third-party model packages. Preserve only the process, cache,
# network, and runtime settings those packages need instead of exposing every
# ambient credential from the MCP server. This narrows credential exposure; it
# is not a filesystem or network sandbox.
_WORKER_ENVIRONMENT_NAMES = frozenset({
    "ALL_PROXY",
    "CONDA_DEFAULT_ENV",
    "CONDA_PREFIX",
    "CURL_CA_BUNDLE",
    "HOME",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "LANG",
    "LOGNAME",
    "LOG_LEVEL",
    "NO_COLOR",
    "NO_PROXY",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONHASHSEED",
    "PYTHONIOENCODING",
    "PYTHONNOUSERSITE",
    "PYTHONPYCACHEPREFIX",
    "PYTHONUTF8",
    "PYTHONWARNINGS",
    "RANK",
    "REQUESTS_CA_BUNDLE",
    "SHELL",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "TEMP",
    "TERM",
    "TMP",
    "TMPDIR",
    "TOKENIZERS_PARALLELISM",
    "TZ",
    "USER",
    "VECLIB_MAXIMUM_THREADS",
    "VIRTUAL_ENV",
    "WORLD_SIZE",
    "all_proxy",
    "http_proxy",
    "https_proxy",
    "no_proxy",
})
_WORKER_ENVIRONMENT_PREFIXES = (
    "HF_",
    "HUGGING_FACE_",
    "LC_",
    "LESIONDIFFUSION_",
    "MEDMLX_",
    "MLX_",
    "TRANSFORMERS_",
    "XDG_",
)


def worker_environment(*, control_dir: Path, cwd: Path) -> dict[str, str]:
    """Build the supported environment boundary for a model subprocess."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name in _WORKER_ENVIRONMENT_NAMES
        or name.startswith(_WORKER_ENVIRONMENT_PREFIXES)
    }
    environment.update({
        "MEDMLX_WORKER_CONTROL_DIR": str(control_dir),
        "PWD": str(cwd),
        "PYTHONFAULTHANDLER": "1",
    })
    return environment


_worker_environment = worker_environment

# Workers that keep one model loaded across cases. libmalloc otherwise keeps freed
# large host blocks dirty for reuse, so the footprint grows with each case and ends
# above a one-shot run of the cohort's largest case.
_RESIDENT_RUNS = frozenset({"medmlx.cohort:run", "medmlx.cohort:serve"})


@dataclass
class Job:
    """One worker process and what is known about its outcome."""

    job_id: str
    model_id: str
    control_dir: Path
    process: subprocess.Popen[bytes]
    started_at: str
    state: JobState = "running"
    exit_code: int | None = None
    finished_at: str | None = None
    response: WorkerResponse | None = None
    cancel_requested: bool = False
    version: str | None = None
    outputs_error: str | None = None
    is_cohort: bool = False
    holds_memory: bool = True
    restricted_request: RestrictedRequest | None = field(default=None, repr=False, compare=False)
    watcher_done: threading.Event = field(default_factory=threading.Event, init=False,
                                          repr=False, compare=False)

    def to_payload(self) -> JobPayload:
        """Return the JSON-serializable job record sent to API and MCP clients.

        ``log_tail`` is the end of the worker's combined stdout and stderr (at
        most 4000 bytes). Once a worker has stopped, its response supplies either
        ``result`` or ``error``. Both are absent while running and after a
        cancellation that left no response; a cancelled job can still carry a
        response written before it stopped.
        Successful responses include ``measured_peak_memory_gb`` when MLX was
        loaded in the worker; this measures MLX allocations only. Separate
        ``memory_metrics`` report worker/descendant RSS and named MLX counters.
        ``outputs_error`` reports invalid output metadata without changing the
        result or failing the run.
        """
        # Finalization publishes terminal state last; use one state snapshot so
        # a concurrent completion cannot expose a response on a running job.
        state = self.state
        payload: JobPayload = {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "state": state,
            "pid": self.process.pid,
            "started_at": self.started_at,
            "finished_at": self.finished_at if state != "running" else None,
            "exit_code": self.exit_code if state != "running" else None,
            "log_tail": _tail(self.control_dir / "worker.log"),
        }
        # Cohort events are bounded numeric records. Ignore incomplete or corrupted lines.
        if self.is_cohort:
            progress = _latest_cohort_progress(self.control_dir)
            if progress is not None:
                payload["progress"] = progress
        if state != "running" and self.response is not None:
            if self.response.get("ok"):
                payload["result"] = self.response.get("result")
                if "measured_peak_memory_gb" in self.response:
                    payload["measured_peak_memory_gb"] = self.response["measured_peak_memory_gb"]
                if "stage_seconds" in self.response:
                    payload["stage_seconds"] = self.response["stage_seconds"]
                if "memory_metrics" in self.response:
                    payload["memory_metrics"] = self.response["memory_metrics"]
                if self.outputs_error is not None:
                    payload["outputs_error"] = self.outputs_error
            else:
                payload["error"] = self.response.get("error")
        return payload

    def to_summary_payload(self) -> JobSummaryPayload:
        """Compact job record for MCP list_jobs without full result bodies or 4 KB log_tail."""
        state = self.state
        has_result = (
            state != "running" and self.response is not None and bool(self.response.get("ok"))
        )
        payload: JobSummaryPayload = {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "state": state,
            "pid": self.process.pid,
            "started_at": self.started_at,
            "finished_at": self.finished_at if state != "running" else None,
            "exit_code": self.exit_code if state != "running" else None,
            "has_result": has_result,
        }
        if self.is_cohort:
            progress = _latest_cohort_progress(self.control_dir)
            if progress is not None:
                payload["progress"] = progress
        if state != "running" and self.response is not None:
            if self.response.get("ok"):
                if "measured_peak_memory_gb" in self.response:
                    payload["measured_peak_memory_gb"] = self.response["measured_peak_memory_gb"]
            else:
                payload["error"] = self.response.get("error")
        return payload


class Jobs:
    """Start, observe, and stop worker processes for one action or server session.

    Each run executes in ``python -m medmlx.worker``. Ordinary sessions use the
    server root as the working directory. Restricted sessions use a private
    mirror populated through pinned root descriptors. At most one worker runs
    at a time so concurrent model loads cannot exhaust Apple unified memory.
    Jobs belong to this session; ``close`` cancels active workers and removes
    their control files.
    """

    def __init__(
        self,
        root: Path,
        *,
        restrict_paths: bool = False,
        root_aliases: Sequence[Path] = (),
    ) -> None:
        """Create an empty session rooted at the server directory."""

        self.root = root
        self._control = TemporaryDirectory(prefix="medmlx-")
        self._restricted = (
            RestrictedRoot(root, aliases=root_aliases) if restrict_paths else None
        )
        self._staging_slot = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._closed = False

    def new_session_workspace(self) -> RestrictedSessionWorkspace:
        """Allocate a private staging workspace tied to one interactive session's lifetime."""
        if self._restricted is None:
            raise RuntimeError("This job session does not restrict paths")
        # Resolve macOS /var so result paths that models resolve still match the mirror.
        control = Path(self._control.name).resolve()
        return RestrictedSessionWorkspace(control / f"session-{uuid4().hex}")

    @contextmanager
    def restricted_session_step(
        self,
        workspace: RestrictedSessionWorkspace,
        arguments: dict[str, JsonValue],
    ) -> Generator[RestrictedRequest]:
        """Stage one interactive session step, holding the staging slot only for I/O boundaries."""
        # Hold the session step lock across prep, execution, publish, and cleanup
        # while taking the staging slot only for short I/O boundaries.
        with workspace.lock_step():
            with self.restricted_access() as root:
                request = workspace.prepare_step(
                    root, arguments, publish_gate=self.restricted_access,
                )
            try:
                yield request
            finally:
                request.close()

    @contextmanager
    def restricted_access(self) -> Generator[RestrictedRoot]:
        """Hold the session's staging slot across one request or a series of flat snapshots."""
        if self._restricted is None:
            raise RuntimeError("This job session does not restrict paths")
        if not self._staging_slot.acquire(timeout=max(0.0, _SLOT_WAIT_SECONDS)):
            raise RuntimeError("A restricted medical output request is already running")
        try:
            yield self._restricted
        finally:
            self._staging_slot.release()

    @contextmanager
    def restricted_request(
        self,
        arguments: dict[str, JsonValue],
        *,
        stage_outputs: bool = True,
        exclusive_outputs: bool = False,
    ) -> Generator[RestrictedRequest]:
        """Stage one synchronous operation when this is a restricted MCP session."""
        workspace = Path(self._control.name).resolve() / f"request-{uuid4().hex}"
        with self.restricted_access() as root:
            request = root.prepare(
                arguments, workspace, stage_outputs=stage_outputs,
                exclusive_outputs=exclusive_outputs,
                max_bytes=2 * 1024**3, max_entries=4098,
                flat_inputs=stage_outputs and "input_dir" in arguments,
                publish_gate=self.restricted_access,
            )
        try:
            yield request
        finally:
            request.close()

    def start(
        self, model_id: str, run: str, arguments: dict[str, JsonValue], *,
        holds_memory: bool = True, peak_memory_gb: float | None = None,
        version: str | None = None, channel_fd: int | None = None,
        series_uid: SeriesUid = None, dicom_wrap: bool = False,
    ) -> Job:
        """Start a worker for one run call and return without waiting.

        The caller owns argument and runtime validation. Worker exit is finalized
        automatically, even if the client never polls.
        The job may finish before the caller observes it. A closed session or
        an existing active run rejects new work before creating files or processes.
        MEDMLX_WORKER_CONTROL_DIR gives adapters a job-owned location for helper
        control files, which remains removable when a worker is killed.
        A run that ``holds_memory`` (every model run) must also be admitted
        machine-wide by ``medmlx.memory``, which refuses it while another
        session's model holds memory.
        ``version`` identifies the declaring package version for peak measurements.
        """

        # Shutdown must see every launched worker before removing its files.
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot start a worker in a closed session")
            if holds_memory:
                active = [
                    job for job in self._jobs.values()
                    if job.state == "running" and job.holds_memory
                ]
                if len(active) >= memory.max_runs():
                    ids = ", ".join(job.job_id for job in active)
                    raise RuntimeError(
                        f"MedMLX already has an active model run ({ids}); "
                        "wait for it to finish or cancel it before starting another."
                    )
            return self._start(
                model_id, run, arguments, holds_memory, peak_memory_gb, version, channel_fd,
                series_uid=series_uid, dicom_wrap=dicom_wrap,
            )

    def _start(
        self, model_id: str, run: str, arguments: dict[str, JsonValue], holds_memory: bool,
        peak_memory_gb: float | None, version: str | None, channel_fd: int | None,
        *, series_uid: SeriesUid = None, dicom_wrap: bool = False,
    ) -> Job:
        """Launch and register a worker while the session lock is held."""

        job_id = uuid4().hex[:12]
        if not holds_memory:
            job = self._launch(
                job_id, model_id, run, arguments, None, None, channel_fd,
                holds_memory=False, start_watcher=False,
                series_uid=series_uid, dicom_wrap=dicom_wrap,
            )
            threading.Thread(target=self._wait, args=(job,), daemon=True).start()
            return job
        with memory.admit(job_id, model_id, peak_memory_gb, version=version) as lock:
            job = self._launch(
                job_id, model_id, run, arguments, lock, version, channel_fd,
                holds_memory=True, start_watcher=False,
                series_uid=series_uid, dicom_wrap=dicom_wrap,
            )
            memory.record_pid(job_id, job.process.pid)
        threading.Thread(target=self._wait, args=(job,), daemon=True).start()
        return job

    def _launch(
        self, job_id: str, model_id: str, run: str, arguments: dict[str, JsonValue],
        lock: int | None, version: str | None, channel_fd: int | None,
        *, holds_memory: bool = True, start_watcher: bool = True,
        series_uid: SeriesUid = None, dicom_wrap: bool = False,
    ) -> Job:
        """Start the worker; it inherits ``lock`` so the run's memory claim ends with it."""

        control_dir = Path(self._control.name) / job_id
        control_dir.mkdir()
        restricted_request: RestrictedRequest | None = None
        launch_arguments = arguments
        cwd = self.root
        is_cohort = run == "medmlx.cohort:run"
        if self._restricted is not None:
            restricted_request = self._restricted.prepare(
                arguments, control_dir.resolve() / "paths",
            )
            launch_arguments = restricted_request.arguments
            cwd = restricted_request.workspace_root
            if is_cohort:
                launch_arguments = {**launch_arguments, "restricted": True}
        request_path = control_dir / "request.json"
        environment = _worker_environment(control_dir=control_dir, cwd=cwd)
        if run in _RESIDENT_RUNS:
            environment["MallocLargeCache"] = "0"
        try:
            payload: dict[str, object] = {"run": run, "arguments": launch_arguments}
            if dicom_wrap:
                payload["dicom_wrap"] = True
                payload["model_id"] = model_id
                if series_uid is not None:
                    payload["series_uid"] = series_uid
            request_path.write_text(
                json.dumps(payload, allow_nan=False),
                encoding="utf-8",
            )
            with (control_dir / "worker.log").open("wb") as log:
                # The worker must never touch the server's stdio: it carries the MCP wire.
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "medmlx.worker",
                        str(request_path),
                        str(control_dir / "response.json"),
                    ],
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    # A native crash in MLX or a model then leaves a traceback in worker.log.
                    env=environment,
                    start_new_session=os.name != "nt",
                    pass_fds=tuple(fd for fd in (lock, channel_fd) if fd is not None),
                )
        except BaseException:
            if restricted_request is not None:
                restricted_request.close()
            raise
        job = Job(
            job_id=job_id,
            model_id=model_id,
            control_dir=control_dir,
            process=process,
            started_at=_now(),
            version=version,
            is_cohort=is_cohort,
            holds_memory=holds_memory,
            restricted_request=restricted_request,
        )
        self._jobs[job_id] = job
        if start_watcher:
            threading.Thread(target=self._wait, args=(job,), daemon=True).start()
        return job

    def _wait(self, job: Job) -> None:
        """Finalize worker exit even when the client never polls the job."""
        try:
            self._finalize(job, job.process.wait())
        finally:
            job.watcher_done.set()

    def get(self, job_id: str, *, wait_seconds: float | None = 0) -> Job:
        """Return a job, optionally waiting up to the given time (None waits to completion)."""

        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise LookupError(f"Unknown job_id {job_id!r}; jobs last only for this MCP session")
        if wait_seconds != 0 and job.state == "running":
            timeout = None if wait_seconds is None else min(threading.TIMEOUT_MAX, wait_seconds)
            job.watcher_done.wait(timeout)
        if job.state == "running" and (code := job.process.poll()) is not None:
            self._finalize(job, code)
        return job

    def all(self) -> list[Job]:
        """Return every job started in this session, oldest first."""

        with self._lock:
            job_ids = list(self._jobs)
        return [self.get(job_id) for job_id in job_ids]

    def cancel(self, job_id: str) -> Job:
        """Terminate a running worker, escalating to a kill if it does not stop."""

        job = self.get(job_id)
        # Finalization and cancellation must agree on the terminal state and
        # signal only a group that still belongs to an unfinished job.
        with self._lock:
            if job.state != "running":
                return job
            job.cancel_requested = True
            stop_worker_group(job.process, kill=False)
        try:
            code = job.process.wait(timeout=_TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            with self._lock:
                if job.state == "running":
                    stop_worker_group(job.process, kill=True)
            code = job.process.wait()
        self._finalize(job, code)
        return job

    def close(self) -> None:
        """Cancel running workers and remove session control files."""

        with self._lock:
            self._closed = True
        for job in self.all():
            self.cancel(job.job_id)
        if self._restricted is not None:
            self._restricted.close()
        self._control.cleanup()

    def _finalize(self, job: Job, code: int) -> None:
        with self._lock:
            if job.state != "running":
                return
            # The leader can exit while its descendants still own resources or
            # output files. No subprocess may outlive this session's job, even
            # when it ignored SIGTERM or the worker crashed before reporting.
            stop_worker_group(job.process, kill=True)
            if job.holds_memory:
                memory.release(job.job_id)
            response_path = job.control_dir / "response.json"
            if response_path.is_file():
                # The worker owns this packet's serialization and schema; a corrupt
                # packet must fail the job rather than stranding it in running state.
                try:
                    loaded: object = json.loads(response_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    loaded = None
                if isinstance(loaded, dict):
                    job.response = cast(WorkerResponse, loaded)
            job.exit_code = code
            job.finished_at = _now()
            if job.is_cohort and job.restricted_request is not None and (
                job.cancel_requested or code != 0 or not (job.response and job.response.get("ok"))
            ):
                try:
                    job.restricted_request.publish_completed(job.control_dir / "cohort.jsonl")
                except (OSError, ValueError) as error:
                    job.response = {
                        "ok": False,
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
            if job.cancel_requested:
                job.state = "cancelled"
            elif code == 0 and job.response is not None and job.response.get("ok"):
                result = job.response.get("result")
                publication_error: OSError | None = None
                if job.restricted_request is not None:
                    try:
                        job.restricted_request.publish()
                        job.response["result"] = job.restricted_request.restore_result(result)
                        result = job.response["result"]
                    except OSError as error:
                        publication_error = error
                if publication_error is not None:
                    job.response = {
                        "ok": False,
                        "error": {
                            "type": type(publication_error).__name__,
                            "message": str(publication_error) or type(publication_error).__name__,
                        },
                    }
                    job.state = "failed"
                elif isinstance(result, dict):
                    try:
                        validate_outputs(result)
                    except ValueError as error:
                        job.outputs_error = str(error)
                if publication_error is None:
                    measured = job.response.get("measured_peak_memory_gb")
                    if measured is not None:
                        # An unwritable measurement cache must not strand a successful job.
                        with suppress(OSError):
                            memory.record_peak(job.model_id, job.version, measured)
                    job.state = "completed"
            else:
                if job.response is None:
                    job.response = {
                        "ok": False,
                        "error": {
                            "type": "WorkerExited",
                            "message": f"Worker exited with code {code} before reporting",
                        },
                    }
                job.state = "failed"
            if job.restricted_request is not None:
                job.restricted_request.close()


def stop_worker_group(process: subprocess.Popen[bytes], *, kill: bool) -> None:
    """Signal the worker's process group so subprocesses it started stop with it."""

    try:
        if os.name == "nt":
            process.kill() if kill else process.terminate()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL if kill else signal.SIGTERM)
            except PermissionError:
                # Darwin's killpg returns EPERM when a group contains only zombies:
                # https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_sig.c
                if sys.platform != "darwin" or not _group_stopped(process.pid):
                    raise
    except ProcessLookupError:
        return


def _group_stopped(group: int) -> bool:
    """Confirm a Darwin process group is absent or contains only zombies."""
    try:
        result = subprocess.run(
            ["/bin/ps", "-g", str(group), "-o", "stat="],
            capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.stderr.strip():
        return False
    states = result.stdout.split()
    if not states:
        return result.returncode == 1
    return result.returncode == 0 and all(state.startswith("Z") for state in states)


def _latest_cohort_progress(control_dir: Path) -> CohortProgress | None:
    """Return the newest complete JSON record from ``cohort.jsonl``, or None."""
    tail = _tail(control_dir / "cohort.jsonl", limit=65536)
    for line in reversed(tail.split("\n")[:-1]):
        if not line.strip():
            continue
        try:
            progress: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(progress, dict):
            return cast(CohortProgress, progress)
    return None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def latest_job_progress(control_dir: Path) -> tuple[float, float | None, str | None] | None:
    """Extract ``(progress, total, message)`` from cohort, training or setup logs."""
    cohort_event = _latest_cohort_progress(control_dir)
    if cohort_event is not None:
        completed = _finite_number(cohort_event.get("completed"))
        total = _finite_number(cohort_event.get("total"))
        if completed is not None:
            succeeded = cohort_event.get("succeeded", 0)
            failed = cohort_event.get("failed", 0)
            total_text = str(int(total)) if total is not None else "?"
            msg = f"Cohort {int(completed)}/{total_text} ({succeeded} ok, {failed} failed)"
            return completed, total, msg

    progress_tail = _tail(control_dir / "progress.jsonl", limit=65536)
    if progress_tail:
        lines = [line for line in progress_tail.split("\n")[:-1] if line.strip()]
        for line in reversed(lines):
            try:
                raw: object = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict):
                continue
            event = cast(dict[str, object], raw)
            raw_message = event.get("message")
            message: str | None = raw_message if isinstance(raw_message, str) else None
            if message is None and isinstance(event.get("stage"), str):
                message = str(event["stage"])
            for current_key, total_keys in (
                ("completed", ("total",)),
                ("step", ("total_steps", "steps", "total")),
                ("epoch", ("total_epochs", "epochs", "total")),
            ):
                current = _finite_number(event.get(current_key))
                if current is not None:
                    total_val: float | None = None
                    for key in total_keys:
                        total_val = _finite_number(event.get(key))
                        if total_val is not None:
                            break
                    if message is None:
                        suffix = f"/{int(total_val)}" if total_val is not None else ""
                        message = f"{current_key} {int(current)}{suffix}"
                    return current, total_val, message
            percent = _finite_number(event.get("percent"))
            if percent is not None:
                return percent, 100.0, message or f"{percent:.1f}%"
            return float(len(lines)), None, message or json.dumps(event, sort_keys=True)

    log_tail = _tail(control_dir / "worker.log", limit=16384)
    if log_tail:
        for line in reversed(log_tail.splitlines()):
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                raw_log: object = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw_log, dict):
                continue
            log_event = cast(dict[str, object], raw_log)
            downloaded = _finite_number(log_event.get("bytes"))
            if downloaded is not None:
                total_bytes = _finite_number(log_event.get("total_bytes"))
                raw_msg = log_event.get("message")
                msg = raw_msg if isinstance(raw_msg, str) else None
                return downloaded, total_bytes, msg
    return None


def _tail(path: Path, *, limit: int = _LOG_TAIL_BYTES) -> str:
    """Return the last ``limit`` bytes of a log (invalid UTF-8 replaced); empty if absent."""
    try:
        with path.open("rb") as log:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - limit))
            return log.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
