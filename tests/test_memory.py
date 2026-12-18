"""One model holds unified memory at a time across every MedMLX session on a Mac."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import medmlx
from medmlx import memory
from medmlx._worker_memory import WorkerMemory, capture_case_peak
from tests.conftest import add_distribution

_HUGE = '''
HUGE = {"id": "huge", "label": "Huge", "task": "workflow", "run": "fakemlx:sleep",
        "requires_weights": False, "peak_memory_gb": 1000000}
'''

_MEASURED = '''
MEASURED = {"id": "measured", "label": "Measured", "task": "workflow", "run": "fakemlx:measure",
            "requires_weights": False, "peak_memory_gb": 8}
RESIDENT = {"id": "resident", "label": "Resident", "task": "workflow", "run": "fakemlx:resident",
            "requires_weights": False}


def measure(peak_bytes: int, *, fail: bool = False, seconds: float = 0) -> dict[str, object]:
    import mlx.core as mx
    mx.peak_bytes = peak_bytes
    mx.get_active_memory = lambda: peak_bytes // 2
    mx.get_cache_memory = lambda: peak_bytes // 4
    time.sleep(seconds)
    if fail:
        raise ValueError("measurement run failed")
    return {"done": True}


def resident(*, owner: str, allocation_bytes: int) -> dict[str, object]:
    import subprocess
    import sys
    import mlx.core as mx
    mx.peak_bytes = 0
    if owner == "worker":
        data = bytearray(allocation_bytes)
        for offset in range(0, len(data), 4096):
            data[offset] = 1
        time.sleep(0.3)
        del data
    else:
        # A bridge starts another process, like an adapter delegating inference.
        # Both descendants exit before the runner returns, so final RSS misses it.
        leaf = (
            f"data = bytearray({allocation_bytes}); "
            "data[::4096] = b'x' * len(data[::4096]); "
            "print('ready', flush=True); input()"
        )
        bridge = (
            "import subprocess, sys; "
            f"child = subprocess.Popen([sys.executable, '-c', {leaf!r}], "
            "stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); "
            "print(child.stdout.readline().strip(), flush=True); input(); "
            "child.communicate('done' + chr(10), timeout=5)"
        )
        with subprocess.Popen([sys.executable, "-c", bridge], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            try:
                if child.stdout.readline().strip() != "ready":
                    raise RuntimeError("bridge did not become ready")
                time.sleep(0.3)
                child.communicate("done\\n", timeout=5)
                if child.returncode:
                    raise RuntimeError("bridge failed")
            finally:
                if child.poll() is None:
                    child.kill()
    return {"done": True}
'''


@pytest.fixture
def measured_model(model_site: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    add_distribution(model_site, "measured-mlx", "[medmlx.models]\n"
                     "measured = fakemlx:MEASURED\nresident = fakemlx:RESIDENT\n")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _MEASURED)
    monkeypatch.setattr(memory, "available_bytes", lambda: 10_000_000_000)
    return model_site / "measured_mlx-1.2.3.dist-info" / "METADATA"


def test_successful_workers_record_the_highest_mlx_peak(
    measured_model: Path, tmp_path: Path, peak_store: Path,
) -> None:
    for peak_bytes, measured, highest in [
        (2_500_000_000, 2.5, 2.5), (1_000_000_000, 1.0, 2.5), (3_000_000_000, 3.0, 3.0),
    ]:
        job = medmlx.run("measured", peak_bytes=peak_bytes, root=tmp_path).job
        assert job.get("measured_peak_memory_gb") == measured
        metrics = job.get("memory_metrics")
        assert metrics is not None
        assert metrics.get("mlx_peak_bytes") == peak_bytes
        assert metrics.get("mlx_active_bytes") == peak_bytes // 2
        assert metrics.get("mlx_cache_bytes") == peak_bytes // 4
        assert job.get("result") == {"done": True}
        assert medmlx.describe_model("measured")["measured_peak_memory_gb"] == highest
    with pytest.raises(RuntimeError, match="measurement run failed"):
        medmlx.run("measured", peak_bytes=9_000_000_000, fail=True, root=tmp_path)
    assert json.loads(peak_store.read_text()) == {"measured": {"1.2.3": 3.0}}


@pytest.mark.parametrize("owner", ["worker", "bridge"])
def test_worker_reports_host_and_exited_bridge_allocations_separately_from_mlx(
    measured_model: Path, tmp_path: Path, peak_store: Path, owner: str,
) -> None:
    allocation_bytes = 64 * 1024**2
    job = medmlx.run("resident", owner=owner, allocation_bytes=allocation_bytes,
                     root=tmp_path).job
    metrics = job.get("memory_metrics")
    assert metrics is not None
    assert job.get("result") == {"done": True}
    assert job.get("measured_peak_memory_gb") == 0
    assert metrics.get("mlx_peak_bytes") == 0
    assert metrics["scope"] == "runner_import_through_return"
    assert metrics["sample_count"] >= 3
    # This small host workload also detects Darwin-bytes/Linux-KiB unit errors.
    assert 0 < metrics["worker_peak_rss_bytes"] < 2 * 1024**3
    if owner == "worker":
        assert metrics["worker_peak_rss_bytes"] >= allocation_bytes
        worker_peak = metrics["sampled_worker_rss_peak_bytes"]
        assert worker_peak is not None and worker_peak >= allocation_bytes
    else:
        descendant_peak = metrics["sampled_descendants_rss_sum_peak_bytes"]
        assert descendant_peak is not None and descendant_peak >= allocation_bytes
        assert metrics["sampled_process_count_peak"] >= 3
    # Host residency must not change the historical MLX-only admission cache.
    assert json.loads(peak_store.read_text()) == {"resident": {"1.2.3": 0.0}}


def test_peak_updates_preserve_maxima_across_processes(peak_store: Path) -> None:
    script = """
import sys
from medmlx.memory import record_peak
print("ready", flush=True)
sys.stdin.readline()
for value in range(20):
    record_peak("shared", "1.0", float(value))
    record_peak(sys.argv[1], "2.0", float(value))
"""
    writers = [subprocess.Popen(
        [sys.executable, "-c", script, model_id], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) for model_id in ("first", "second", "third")]
    try:
        for writer in writers:
            assert writer.stdout is not None and writer.stdout.readline() == "ready\n"
        for writer in writers:
            assert writer.stdin is not None
            writer.stdin.write("go\n")
            writer.stdin.flush()
        for writer in writers:
            _, error = writer.communicate(timeout=10)
            assert writer.returncode == 0, error
    finally:
        for writer in writers:
            if writer.poll() is None:
                writer.kill()
            writer.communicate(timeout=5)
    assert json.loads(peak_store.read_text()) == {
        "shared": {"1.0": 19.0}, "first": {"2.0": 19.0},
        "second": {"2.0": 19.0}, "third": {"2.0": 19.0},
    }


def test_guard_uses_measurements_only_for_the_current_package_version(
    measured_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory.record_peak("measured", "1.2.3", 3.0)
    expected = {
        "peak_memory_gb": 8.0, "measured_peak_memory_gb": 3.0,
        "effective_peak_memory_gb": 8.0, "peak_memory_source": "declared",
    }
    description = medmlx.describe_model("measured")
    assert {key: value for key, value in description.items() if key in expected} == expected
    row = medmlx.check_run("measured", peak_bytes=0)
    assert row["memory"] == {**expected, "available_gb": 10.0, "fits": True, "other_runs": []}
    assert row["run_ready"] is True
    with medmlx.start("measured", peak_bytes=0, seconds=30, root=tmp_path):
        active = medmlx.memory_status()["active_runs"][0]
        assert {key: value for key, value in active.items() if key in expected} == expected

    memory.record_peak("measured", "1.2.3", 9.0)
    monkeypatch.setattr(memory, "available_bytes", lambda: 8_500_000_000)
    row = medmlx.check_run("measured", peak_bytes=0)
    assert row["memory"]["fits"] is False
    assert "Needs about 9.0 GB at peak" in str(row["reason"])
    # Memory is reported, not enforced: the run is neither marked blocked nor refused.
    assert row["run_ready"] is True
    assert medmlx.run("measured", peak_bytes=0, root=tmp_path).job["state"] == (
        "completed")

    measured_model.write_text(
        measured_model.read_text().replace("Version: 1.2.3", "Version: 1.2.4"))
    description = medmlx.describe_model("measured")
    assert description["version"] == "1.2.4"
    assert description["measured_peak_memory_gb"] is None
    assert description["effective_peak_memory_gb"] == 8.0
    assert description["peak_memory_source"] == "declared"
    job = medmlx.run("measured", peak_bytes=0, root=tmp_path).job
    assert job["state"] == "completed"
    assert medmlx.describe_model("measured")["measured_peak_memory_gb"] == 0.0


@pytest.mark.parametrize("contents", [b"{broken", b'{"measured": []}', b"\xff"])
def test_corrupt_peak_store_falls_back_and_can_be_replaced(
    measured_model: Path, peak_store: Path, contents: bytes,
) -> None:
    peak_store.write_bytes(contents)
    description = medmlx.describe_model("measured")
    assert description["measured_peak_memory_gb"] is None
    assert description["effective_peak_memory_gb"] == 8.0
    assert description["peak_memory_source"] == "declared"
    memory.record_peak("measured", "1.2.3", 3.0)
    assert json.loads(peak_store.read_text()) == {"measured": {"1.2.3": 3.0}}


def test_one_model_holds_memory_per_machine(
    model_site: Path, tmp_path: Path, run_registry: Path,
) -> None:
    add_distribution(model_site, "huge-mlx", "[medmlx.models]\nhuge = fakemlx:HUGE\n")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _HUGE)
    first = medmlx.start("sleeper", seconds=30, root=tmp_path)
    assert [run["model_id"] for run in medmlx.memory_status()["active_runs"]] == ["sleeper"]
    # A second session sees the first one's run and is refused before loading anything.
    with pytest.raises(RuntimeError, match="already running on this Mac"):
        medmlx.start("sleeper", seconds=0, root=tmp_path)
    first.cancel()
    assert medmlx.memory_status()["active_runs"] == []
    # A record whose worker died without cleanup no longer holds memory.
    (run_registry / "dead.lock").touch()
    (run_registry / "dead.json").write_text('{"model_id": "dead"}')
    assert medmlx.memory_status()["active_runs"] == []
    assert not (run_registry / "dead.json").exists()
    assert medmlx.start("sleeper", seconds=0, root=tmp_path).wait().job["state"] == (
        "completed")

    row = medmlx.check_run("huge", seconds=0, root=tmp_path)
    assert row["memory"]["fits"] is False and "GB at peak" in str(row["reason"])
    assert row["run_ready"] is not False
    assert medmlx.start("huge", seconds=0, root=tmp_path).wait().job["state"] == (
        "completed")


def test_active_runs_never_miss_a_run_while_its_pid_is_recorded(run_registry: Path) -> None:
    script = """
import sys
from medmlx.memory import record_pid
print("ready", flush=True)
sys.stdin.readline()
for pid in range(2000):
    record_pid("busy", pid)
"""
    with memory.admit("busy", "sleeper", None):
        writer = subprocess.Popen(
            [sys.executable, "-c", script], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert writer.stdout is not None and writer.stdout.readline() == "ready\n"
            assert writer.stdin is not None
            writer.stdin.write("go\n")
            writer.stdin.flush()
            reads = 0
            while writer.poll() is None:
                assert [run["job_id"] for run in memory.active_runs()] == ["busy"]
                reads += 1
            _, error = writer.communicate(timeout=10)
            assert writer.returncode == 0, error
            assert reads > 0
        finally:
            if writer.poll() is None:
                writer.kill()
                writer.communicate(timeout=5)
        assert memory.active_runs()[0]["pid"] == 1999


_MULTICASE = '''
MULTICASE = {"id": "multicase", "label": "Multicase", "task": "workflow",
             "run": "fakemlx:multicase", "requires_weights": False}


def multicase(
    peaks: list[int], *, loader_peak: int = 0, fail_index: int | None = None,
) -> dict[str, object]:
    import mlx.core as mx
    from medmlx._worker_memory import capture_case_peak
    mx.peak_bytes = loader_peak
    capture_case_peak()
    for idx, peak in enumerate(peaks):
        mx.peak_bytes = 0
        try:
            mx.peak_bytes = peak
            if idx == fail_index:
                raise ValueError("case failed")
        except ValueError:
            pass
        finally:
            capture_case_peak()
    return {"cases": len(peaks)}
'''


class _FakeMlx(ModuleType):
    def __init__(self) -> None:
        super().__init__("mlx.core")
        self.peak = 0
        self.active = 0
        self.cache = 0

    def get_peak_memory(self) -> int:
        return self.peak

    def get_active_memory(self) -> int:
        return self.active

    def get_cache_memory(self) -> int:
        return self.cache

    def reset_peak_memory(self) -> None:
        self.peak = 0


@pytest.mark.parametrize(
    ("loader_peak", "case_peaks", "expected_peak"),
    [
        (1_000_000_000, (8_000_000_000, 2_000_000_000), 8_000_000_000),
        (1_000_000_000, (2_000_000_000, 8_000_000_000), 8_000_000_000),
        (7_000_000_000, (2_000_000_000, 3_000_000_000), 7_000_000_000),
        (1_000_000_000, (5_000_000_000, 0), 5_000_000_000),
    ],
)
def test_worker_memory_high_water_mark_is_order_independent_across_case_resets(
    monkeypatch: pytest.MonkeyPatch,
    loader_peak: int,
    case_peaks: tuple[int, ...],
    expected_peak: int,
) -> None:
    fake_mlx = _FakeMlx()
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx)
    measurements = WorkerMemory()
    measurements.start()
    try:
        fake_mlx.peak = loader_peak
        assert capture_case_peak() == loader_peak
        for case_peak in case_peaks:
            fake_mlx.reset_peak_memory()
            fake_mlx.peak = case_peak
            fake_mlx.active = case_peak // 2
            fake_mlx.cache = case_peak // 4
            assert capture_case_peak() == case_peak
    finally:
        metrics = measurements.finish()
    assert metrics.get("mlx_peak_bytes") == expected_peak
    assert metrics.get("mlx_active_bytes") == case_peaks[-1] // 2
    assert metrics.get("mlx_cache_bytes") == case_peaks[-1] // 4
    assert metrics["worker_peak_rss_bytes"] > 0


def test_worker_memory_does_not_leak_peaks_or_import_mlx_across_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    assert capture_case_peak() is None
    assert "mlx.core" not in sys.modules

    no_mlx = WorkerMemory()
    no_mlx.start()
    try:
        assert capture_case_peak() is None
    finally:
        no_mlx_metrics = no_mlx.finish()
    assert "mlx.core" not in sys.modules
    assert "mlx_peak_bytes" not in no_mlx_metrics
    assert no_mlx_metrics["worker_peak_rss_bytes"] > 0
    assert no_mlx_metrics["sampled_worker_rss_peak_bytes"] is not None

    fake_mlx = _FakeMlx()
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx)
    # Capturing outside an active worker must not seed a later run.
    fake_mlx.peak = 9_000_000_000
    assert capture_case_peak() == 9_000_000_000

    first = WorkerMemory()
    first.start()
    try:
        fake_mlx.peak = 6_000_000_000
        assert capture_case_peak() == 6_000_000_000
        fake_mlx.reset_peak_memory()
        fake_mlx.peak = 1_000_000_000
        assert capture_case_peak() == 1_000_000_000
    finally:
        first_metrics = first.finish()
    assert first_metrics.get("mlx_peak_bytes") == 6_000_000_000

    second = WorkerMemory()
    second.start()
    try:
        fake_mlx.reset_peak_memory()
        fake_mlx.peak = 1_500_000_000
        assert capture_case_peak() == 1_500_000_000
    finally:
        second_metrics = second.finish()
    assert second_metrics.get("mlx_peak_bytes") == 1_500_000_000

    monkeypatch.delitem(sys.modules, "mlx.core")
    third = WorkerMemory()
    third.start()
    try:
        assert capture_case_peak() is None
    finally:
        third_metrics = third.finish()
    assert "mlx_peak_bytes" not in third_metrics


def test_fresh_worker_reports_order_independent_mlx_high_water_mark(
    model_site: Path, tmp_path: Path, peak_store: Path,
) -> None:
    add_distribution(
        model_site, "multicase-mlx", "[medmlx.models]\nmulticase = fakemlx:MULTICASE\n",
    )
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _MULTICASE)

    high_first = medmlx.run(
        "multicase", peaks=[6_000_000_000, 1_500_000_000], fail_index=0, root=tmp_path,
    ).job
    low_first = medmlx.run(
        "multicase", peaks=[1_500_000_000, 6_000_000_000], fail_index=1, root=tmp_path,
    ).job
    smaller_run = medmlx.run(
        "multicase", peaks=[1_000_000_000], loader_peak=2_000_000_000, root=tmp_path,
    ).job

    for job in (high_first, low_first):
        assert job.get("measured_peak_memory_gb") == 6.0
        metrics = job.get("memory_metrics")
        assert metrics is not None
        assert metrics.get("mlx_peak_bytes") == 6_000_000_000
    assert smaller_run.get("measured_peak_memory_gb") == 2.0
    smaller_metrics = smaller_run.get("memory_metrics")
    assert smaller_metrics is not None
    assert smaller_metrics.get("mlx_peak_bytes") == 2_000_000_000
    assert json.loads(peak_store.read_text()) == {"multicase": {"1.2.3": 6.0}}


def test_readiness_apply_estimate_respects_measured_peak_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory.record_peak("high-measured", "1.0", 9.0)
    memory.record_peak("mid-measured", "1.0", 6.0)
    memory.record_peak("low-measured", "1.0", 4.0)
    monkeypatch.setattr(memory, "available_bytes", lambda: 8_500_000_000)
    readiness = memory.ReadinessMemory()

    # Measured MLX peak (9.0 GB) exceeds estimate (3.0 GB) and available (8.5 GB).
    high_row = readiness.check("high-measured", "1.0", declared=8.0)
    readiness.apply_estimate(high_row, 3_000_000_000)
    assert high_row.get("estimated_peak_memory_gb") == 3.0
    assert high_row["measured_peak_memory_gb"] == 9.0
    assert high_row["effective_peak_memory_gb"] == 9.0
    assert high_row["peak_memory_source"] == "measured"
    assert high_row["fits"] is False

    # Measured floor still beats a smaller estimate even when declared is higher.
    monkeypatch.setattr(memory, "available_bytes", lambda: 5_000_000_000)
    tight_readiness = memory.ReadinessMemory()
    mid_row = tight_readiness.check("mid-measured", "1.0", declared=8.0)
    tight_readiness.apply_estimate(mid_row, 3_000_000_000)
    assert mid_row.get("estimated_peak_memory_gb") == 3.0
    assert mid_row["effective_peak_memory_gb"] == 6.0
    assert mid_row["peak_memory_source"] == "measured"
    assert mid_row["fits"] is False

    # Estimate strictly above measured peak wins and sets input_estimate source.
    low_row = readiness.check("low-measured", "1.0", declared=8.0)
    readiness.apply_estimate(low_row, 9_500_000_000)
    assert low_row.get("estimated_peak_memory_gb") == 9.5
    assert low_row["effective_peak_memory_gb"] == 9.5
    assert low_row["peak_memory_source"] == "input_estimate"
    assert low_row["fits"] is False

    # Equal estimate and measured peak keeps the measured source.
    tied_row = readiness.check("mid-measured", "1.0", declared=8.0)
    readiness.apply_estimate(tied_row, 6_000_000_000)
    assert tied_row.get("estimated_peak_memory_gb") == 6.0
    assert tied_row["effective_peak_memory_gb"] == 6.0
    assert tied_row["peak_memory_source"] == "measured"
    assert tied_row["fits"] is True

    # Without a measured peak, a smaller input estimate can lower declared peak.
    unmeasured_row = tight_readiness.check("unmeasured", "1.0", declared=8.0)
    tight_readiness.apply_estimate(unmeasured_row, 3_000_000_000)
    assert unmeasured_row.get("estimated_peak_memory_gb") == 3.0
    assert unmeasured_row["measured_peak_memory_gb"] is None
    assert unmeasured_row["effective_peak_memory_gb"] == 3.0
    assert unmeasured_row["peak_memory_source"] == "input_estimate"
    assert unmeasured_row["fits"] is True

    # Unknown host availability preserves fits=None while still exposing both peaks.
    monkeypatch.setattr(memory, "available_bytes", lambda: None)
    unknown_readiness = memory.ReadinessMemory()
    unknown_row = unknown_readiness.check("high-measured", "1.0", declared=8.0)
    unknown_readiness.apply_estimate(unknown_row, 3_000_000_000)
    assert unknown_row.get("estimated_peak_memory_gb") == 3.0
    assert unknown_row["effective_peak_memory_gb"] == 9.0
    assert unknown_row["peak_memory_source"] == "measured"
    assert unknown_row["fits"] is None


def test_stage_peaks_survive_resets_and_only_capture_matching_mlx_bytes(
    model_site: Path, tmp_path: Path, peak_store: Path,
) -> None:
    module = model_site / "staged.py"
    module.write_text("""
import mlx.core as mx

MODEL = dict(id="siam-v4", label="Staged", task="segmentation", cohort="staged:load_model",
             requires_weights=False)

def run(*, first, last, fail=False, maximum=None):
    mx.peak_bytes = first
    stages = [{"peak_memory_bytes": mx.peak_bytes}]
    mx.peak_bytes = last
    if fail:
        raise ValueError("failed stage")
    stages.append({"peak_memory_bytes": mx.peak_bytes})
    peak = max(first, last) if maximum is None else maximum
    return {"details": {"metrics": {"peak_memory_bytes": peak}, "stages": stages}}

class Model:
    run = staticmethod(run)
    def close(self):
        pass

def load_model():
    return Model()
""")
    add_distribution(model_site, "nnunet-mlx", "[medmlx.models]\nsiam-v4 = staged:MODEL\n")
    low, high = 2_000_000_000, 9_000_000_000
    for first, last in [(high, low), (low, high)]:
        job = medmlx.run("siam-v4", first=first, last=last, root=tmp_path).job
        assert job.get("measured_peak_memory_gb") == 9
        cohort = medmlx.start_cohort("siam-v4", root=tmp_path, cases=[
            {"first": first, "last": low}, {"first": last, "last": low},
            {"first": low, "last": low, "fail": True},
        ]).wait()
        assert [case.ok for case in cohort.cases] == [True, True, False]
        assert cohort.job.get("measured_peak_memory_gb") == 9
    for invalid in [True, "9", -1, 99_000_000_000]:
        job = medmlx.run(
            "siam-v4", first=low, last=low, maximum=invalid, root=tmp_path,
        ).job
        assert job.get("measured_peak_memory_gb") == 2
    assert json.loads(peak_store.read_text()) == {"siam-v4": {"1.2.3": 9}}


def test_failed_stage_reset_survives_a_later_session_case(
    model_site: Path, tmp_path: Path, peak_store: Path,
) -> None:
    (model_site / "observed.py").write_text("""
from contextlib import contextmanager
import mlx.core as mx

MODEL = dict(id="observed", label="Stages", task="segmentation",
             cohort="observed:load_model", requires_weights=False)

@contextmanager
def observe_memory_resets(callback):
    global before_reset
    before_reset = callback
    try:
        yield
    finally:
        before_reset = None

def run(*, fail=False):
    mx.peak_bytes = 9_000_000_000 if fail else 2_000_000_000
    before_reset()
    mx.peak_bytes = 2_000_000_000
    if fail:
        raise ValueError("failed second stage")
    return {}

class Model:
    run = staticmethod(run)
    def close(self):
        pass

def load_model() -> Model:
    return Model()
""")
    add_distribution(model_site, "observed", "[medmlx.models]\nobserved = observed:MODEL\n")
    with medmlx.open_session("observed", root=tmp_path) as session:
        failed = session.submit(fail=True)
        assert not failed.ok and failed.error and "second stage" in str(failed.error)
        assert session.submit().ok
    assert json.loads(peak_store.read_text()) == {"observed": {"1.2.3": 9}}
    small = medmlx.run("observed", root=tmp_path)
    assert small.job.get("measured_peak_memory_gb") == 2
