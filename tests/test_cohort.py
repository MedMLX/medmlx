"""Prepared cohorts preserve isolated results and supervised model ownership."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Timer
from time import monotonic, sleep

import pytest

import medmlx
from medmlx import cli, memory
from medmlx.cohort_files import input_state
from medmlx.payloads import JsonValue

_PROVIDER = '''
import weakref

THRESHOLD["cohort"] = "fakemlx:load_model"

class Prepared:
    def __init__(self, level, close_path, weights_path):
        self.level = level
        self.close_path = Path(close_path)
        self.weights = json.loads(Path(weights_path).read_text())
        self.closed = False
        self.failed_case = None

    def run(self, *, image_path, output_path, seconds=0):
        if self.failed_case is not None and self.failed_case() is not None:
            raise RuntimeError("Failed case is still retained")
        if image_path == "crash":
            os._exit(3)
        if image_path == "missing-output":
            return {"outputs": {"mask": output_path}}
        if image_path == "bad-outputs":
            return {"outputs": {"mask": 42}}
        if image_path == "invalid-result":
            class TensorOwner:
                pass
            owner = TensorOwner()
            self.failed_case = weakref.ref(owner)
            return {"tensor": owner}
        if seconds:
            Path(output_path + ".started").touch()
        time.sleep(seconds)
        if Path(image_path).resolve() == Path(output_path).resolve():
            raise ValueError("Input/output alias")
        if output_path.endswith(".study"):
            folder = Path(output_path).resolve()
            folder.mkdir(exist_ok=True)
            outputs = {"mask": str(folder / "mask.json"), "aux": str(folder / "aux.json")}
            result = run(image_path, outputs["mask"], level=self.level + self.weights)
            Path(outputs["aux"]).write_text("[]")
            return {"outputs": outputs, "details": {
                "metrics": {"count": result["foreground"], "labels": [0, 1]},
                "description": "scan, axial",
            }}
        return run(image_path, output_path, level=self.level + self.weights)

    def close(self):
        self.closed = True
        self.close_path.touch()

def load_model(*, level=0.5, close_path, weights_path):
    return Prepared(level, close_path, weights_path)
'''


def _provider(site: Path) -> None:
    path = site / "fakemlx" / "__init__.py"
    path.write_text(path.read_text() + _PROVIDER)


def test_cohort_reuses_preparation_reports_case_errors_and_closes(
    model_site: Path, tmp_path: Path,
) -> None:
    """The public worker API matches isolated cases and does not leak failed-case state."""
    _provider(model_site)
    source, weights, closed = (tmp_path / name for name in ("image.json", "weights.json", "closed"))
    source.write_text("[0.1, 0.7, 0.8]")
    weights.write_text("0.1")
    reference = medmlx.run(
        "threshold", root=tmp_path,
        image_path="image.json", output_path="reference.json", level=0.6,
    )
    cases: list[dict[str, JsonValue]] = [
        {"image_path": "image.json", "output_path": "a.json"},
        {"image_path": "image.json", "output_path": "image.json"},
        {"image_path": "invalid-result", "output_path": "invalid.json"},
        {"image_path": "image.json", "output_path": "b.json"},
    ]
    result = medmlx.start_cohort("threshold", preparation={
        "close_path": str(closed), "weights_path": str(weights),
    }, cases=cases, root=tmp_path).wait(timeout=10)
    assert result.result == {"succeeded": 2, "failed": 2, "cases": [
        {"index": 0, "ok": True, "result": {"output_path": "a.json", "foreground": 2}},
        {"index": 1, "ok": False, "error": {"type": "ValueError", "message": "Input/output alias"}},
        {"index": 2, "ok": False, "error": {
            "type": "TypeError", "message": "Object of type TensorOwner is not JSON serializable"}},
        {"index": 3, "ok": True, "result": {"output_path": "b.json", "foreground": 2}},
    ]}
    assert reference.job["state"] == "completed"
    assert reference.cases == []
    assert [(case.index, case.ok) for case in result.cases] == [
        (0, True), (1, False), (2, False), (3, True)]
    assert result.cases[0].result == {"output_path": "a.json", "foreground": 2}
    assert result.cases[0].error is None
    assert result.cases[1].error == {"type": "ValueError", "message": "Input/output alias"}
    assert result.cases[1].outputs == {} and result.cases[1].artifacts == {}
    assert result.cases[2].error is not None and result.cases[2].error["type"] == "TypeError"
    assert json.loads((tmp_path / "a.json").read_text()) == json.loads(
        (tmp_path / "reference.json").read_text()) == json.loads((tmp_path / "b.json").read_text())
    assert json.loads(source.read_text()) == [0.1, 0.7, 0.8]
    assert closed.exists()
    assert memory.active_runs() == []


def test_cohort_admission_is_held_until_cancel_and_new_weights_are_prepared(
    model_site: Path, tmp_path: Path,
) -> None:
    """A resident cohort excludes other model jobs; new cohorts observe changed preparation."""
    _provider(model_site)
    weights = tmp_path / "weights.json"
    weights.write_text("0")
    (tmp_path / "image.json").write_text("[0.1,0.7,0.8]")
    preparation: dict[str, JsonValue] = {
        "close_path": str(tmp_path / "closed"), "weights_path": str(weights),
    }
    with medmlx.start_cohort("threshold", preparation=preparation, root=tmp_path, cases=[{
        "image_path": "image.json", "output_path": "pending.json", "seconds": 60,
    }]) as running:
        with pytest.raises(RuntimeError):
            medmlx.start(
                "threshold", root=tmp_path, image_path="image.json", output_path="denied.json",
            )
        assert running.cancel()["state"] == "cancelled"
    assert memory.active_runs() == []
    weights.write_text("0.4")
    result = medmlx.start_cohort("threshold", preparation=preparation, cases=[{
        "image_path": "image.json", "output_path": "changed.json",
    }], root=tmp_path).wait(timeout=10)
    assert result.job["state"] == "completed"
    assert json.loads((tmp_path / "changed.json").read_text()) == [False, False, False]


def test_cohort_rejects_invalid_batches_and_case_configuration_before_output(
    model_site: Path, tmp_path: Path,
) -> None:
    """Cases cannot override preparation and malformed batches leave no partial output."""
    _provider(model_site)
    for size in (0, 257):
        with pytest.raises(ValueError, match="batch_size"):
            medmlx.start_cohort("threshold", cases=[{}], batch_size=size, root=tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        medmlx.start_cohort("threshold", cases=[], root=tmp_path)
    with pytest.raises(ValueError, match="checkpoint_dir"):
        medmlx.start_cohort("threshold", cases=[{}], resume=True, root=tmp_path)
    with pytest.raises(ValueError, match="unique"):
        medmlx.start_cohort("threshold", cases=[{"case_id": "A"}] * 2, root=tmp_path)
    weights = tmp_path / "weights.json"
    weights.write_text("0")
    closed = tmp_path / "closed"
    with pytest.raises(RuntimeError, match="level"):
        medmlx.start_cohort("threshold", preparation={
            "close_path": str(closed), "weights_path": str(weights),
        }, cases=[{"image_path": "unused", "output_path": "partial.json"},
                  {"image_path": "unused", "output_path": "other.json", "level": 1}],
            batch_size=1, checkpoint_dir="state", root=tmp_path).wait(timeout=10)
    assert not (tmp_path / "partial.json").exists()
    assert not (tmp_path / "state").exists()
    assert closed.exists()
    assert memory.active_runs() == []


def test_session_accepts_later_cases_and_releases_reservation(
    model_site: Path, tmp_path: Path,
) -> None:
    _provider(model_site)
    weights = tmp_path / "weights.json"
    closed = tmp_path / "closed"
    preparation = {"weights_path": weights.name, "close_path": closed.name}
    weights.write_text("0.1")
    with medmlx.open_session("threshold", root=tmp_path, preparation=preparation) as session:
        assert session.load_seconds > 0
        weights.unlink()
        bad = session.submit(image_path="absent.json", output_path="missing.json")
        assert not bad.ok and bad.error and bad.error["type"] == "FileNotFoundError"
        with pytest.raises(RuntimeError):
            medmlx.open_session("threshold", root=tmp_path, preparation=preparation)
        (tmp_path / "new.json").write_text("[0.2, 0.7]")
        good = session.submit(image_path="new.json", output_path="mask.json")
        assert good.ok and good.index == 1
        assert json.loads((tmp_path / "mask.json").read_text()) == [False, True]
    assert closed.exists()
    assert memory.active_runs() == []
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.submit()
    with pytest.raises(medmlx.ModelRunError, match=r"weights\.json"):
        medmlx.open_session("threshold", root=tmp_path, preparation=preparation)
    assert memory.active_runs() == []


@pytest.mark.parametrize("declared", [False, True])
def test_session_passes_case_id_only_to_operations_that_declare_it(
    model_site: Path, tmp_path: Path, declared: bool,
) -> None:
    """A cohort case works unchanged in a session; other session methods stay strict."""
    path = model_site / "fakemlx" / "__init__.py"
    parameter = ", case_id=None" if declared else ""
    path.write_text(
        path.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class Model:\n"
        + f"    def run(self, *, value{parameter}):\n"
        + f"        return {{'value': value, 'seen': {'case_id' if declared else None}}}\n"
        + "    def refine(self, *, label):\n"
        + "        return {'label': label}\n"
        + "    def close(self):\n"
        + "        pass\n"
        + "def load_model():\n"
        + "    return Model()\n"
    )
    with medmlx.open_session("threshold", root=tmp_path) as session:
        case = session.submit(case_id="scan-1", value=3)
        assert case.ok, case.error
        assert case.result == {"value": 3, "seen": "scan-1" if declared else None}
        refined = session.step("refine", case_id="scan-1", label=1)
        assert not refined.ok and refined.error and refined.error["type"] == "TypeError"


def test_session_worker_crash_releases_model(model_site: Path, tmp_path: Path) -> None:
    _provider(model_site)
    (tmp_path / "weights").write_text("0")
    with medmlx.open_session("threshold", root=tmp_path, preparation={
        "close_path": "closed", "weights_path": "weights",
    }) as session, pytest.raises(medmlx.ModelRunError) as error:
        session.submit(image_path="crash", output_path="unused")
    assert error.value.job["exit_code"] == 3
    assert memory.active_runs() == []


def test_session_cancellation_interrupts_a_submission(model_site: Path, tmp_path: Path) -> None:
    _provider(model_site)
    (tmp_path / "weights").write_text("0")
    with medmlx.open_session("threshold", root=tmp_path, preparation={
        "close_path": "closed", "weights_path": "weights",
    }) as session, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(session.submit, image_path="case", output_path="unused", seconds=60)
        deadline = monotonic() + 5
        while not (tmp_path / "unused.started").exists():
            if monotonic() >= deadline:
                session.cancel()
                pytest.fail("Worker did not start the submitted case")
            sleep(0.01)
        session.cancel()
        with pytest.raises(medmlx.ModelRunError) as error:
            pending.result(timeout=5)
        assert error.value.state == "cancelled"
    assert memory.active_runs() == []
    assert not (tmp_path / "unused").exists()


@pytest.fixture
def prepared(model_site: Path, tmp_path: Path) -> dict[str, JsonValue]:
    _provider(model_site)
    (tmp_path / "weights.json").write_text("0")
    (tmp_path / "in.json").write_text("[0.1,0.9]")
    return {"weights_path": "weights.json", "close_path": "closed"}


def test_cohort_automatic_batches_keep_global_order(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    cases: list[dict[str, JsonValue]] = [
        {"image_path": "in.json", "output_path": f"out{i}.json"} for i in range(257)
    ]
    with medmlx.start_cohort("threshold", cases=cases, preparation=prepared, root=tmp_path) as run:
        events = list(run.progress())
        result = run.wait(timeout=10)
    assert [case.index for case in result.cases] == list(range(257))
    assert all(case.ok for case in result.cases)
    assert events[0]["completed"] == 0
    assert events[256]["batch"] == 1
    assert events[257]["batch"] == events[257]["batches"] == 2
    assert events[257]["percent"] == 100 and events[257]["eta_seconds"] == 0
    assert result.job.get("progress") == events[-1]


def test_interrupted_cohort_continues_after_last_saved_case(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    cases: list[dict[str, JsonValue]] = [
        {"case_id": "A", "image_path": "in.json", "output_path": "a.json"},
        {"case_id": "B", "image_path": "in.json", "output_path": "b.json", "seconds": 0.8},
    ]
    with medmlx.start_cohort(
        "threshold", root=tmp_path, preparation=prepared, cases=cases, checkpoint_dir="records",
    ) as run:
        events = run.progress()
        assert next(events)["total"] == 2
        assert next(events)["completed"] == 1
        status = run.status()
        assert "progress" in status and status["progress"]["eta_seconds"] is not None
        del events
        assert run.cancel()["state"] == "cancelled"
    first = tmp_path / "a.json"
    stamp = first.stat().st_mtime_ns
    assert not (tmp_path / "b.json").exists()
    result = medmlx.start_cohort(
        "threshold", root=tmp_path, preparation=prepared, cases=cases, checkpoint_dir="records",
        resume=True, batch_size=1,
    ).wait(timeout=10)
    assert [case.case_id for case in result.cases] == ["A", "B"]
    assert "progress" in result.job and result.job["progress"]["skipped"] == 1
    assert first.stat().st_mtime_ns == stamp
    assert json.loads((tmp_path / "b.json").read_text()) == [False, True]


def test_cli_cohort_retry_keeps_success_and_replaces_summary(
    prepared: dict[str, JsonValue], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    prep, cases = tmp_path / "prep.json", tmp_path / "cases.json"
    prep.write_text(json.dumps(prepared))
    cases.write_text(json.dumps([
        {"case_id": "A,1", "image_path": "in.json", "output_path": "a.json"},
        {"case_id": "=1+2", "image_path": "missing.json", "output_path": "b.json"},
    ]))
    command = [
        "cohort", "threshold", "--cases", str(cases), "--root", str(tmp_path),
        "--preparation", str(prep), "--checkpoint-dir", "records", "--batch-size", "1",
        "--progress", "--csv", "results.csv",
    ]
    assert cli.main(command) == 1
    out, err = capsys.readouterr()
    assert json.loads(out)["result"]["failed"] == 1
    assert [json.loads(line)["completed"] for line in err.splitlines()] == [0, 1, 2]
    table = tmp_path / "results.csv"
    before = list(csv.DictReader(table.read_text().splitlines()))
    assert [row["case_id"] for row in before] == ["A,1", "'=1+2"]
    assert before[0]["result.foreground"] == "1"
    assert before[1]["error.type"] == "FileNotFoundError"
    assert before[1]["status"] == "failed"
    (tmp_path / "missing.json").write_text("[0.9,0.7]")
    stamp = (tmp_path / "a.json").stat().st_mtime_ns
    assert cli.main([*command, "--resume"]) == 1
    assert json.loads(capsys.readouterr().out)["progress"]["skipped"] == 2
    assert cli.main([*command, "--retry-failed"]) == 0
    job = json.loads(capsys.readouterr().out)
    assert job["progress"]["skipped"] == 1
    assert job["result"]["succeeded"] == 2
    assert (tmp_path / "a.json").stat().st_mtime_ns == stamp
    after = list(csv.DictReader(table.read_text().splitlines()))
    assert after[0] == before[0]
    assert after[1]["result.foreground"] == "2"
    assert after[1]["attempts"] == "2"
    assert after[1]["seconds"] and after[1]["error.type"] == ""
    table.write_text("user edits")
    assert cli.main([*command, "--resume"]) == 1
    assert "CSV already exists" in capsys.readouterr().err
    assert table.read_text() == "user edits"


def test_resume_checks_configuration_and_file_changes(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    case: dict[str, JsonValue] = {"image_path": "in.json", "output_path": "out.json"}

    def run(resume: bool) -> medmlx.RunResult:
        return medmlx.start_cohort(
            "threshold", root=tmp_path, cases=[case], preparation=prepared,
            checkpoint_dir="saved", resume=resume,
        ).wait(timeout=10)

    # Opening the new checkpoint folder in Finder leaves only its metadata there.
    (tmp_path / "saved").mkdir()
    (tmp_path / "saved" / ".DS_Store").write_bytes(b"Bud1")
    assert run(False).cases[0].ok
    with pytest.raises(medmlx.ModelRunError, match="empty checkpoint"):
        run(False)
    output = tmp_path / "out.json"
    output.unlink()
    job = run(True).job
    assert "progress" in job and job["progress"]["skipped"] == 0
    assert json.loads((tmp_path / "saved" / "case-000000.json").read_text())["attempts"] == 2
    assert json.loads(output.read_text()) == [False, True]
    output.write_text("changed")
    with pytest.raises(medmlx.ModelRunError, match="Outputs changed"):
        run(True)
    (tmp_path / "in.json").write_text("[0.2,0.7]")
    with pytest.raises(medmlx.ModelRunError, match="Inputs changed"):
        run(True)
    case["output_path"] = "other.json"
    with pytest.raises(medmlx.ModelRunError, match="mismatch in cases"):
        run(True)
    case["output_path"] = "out.json"
    (tmp_path / "weights.json").write_text("1")
    with pytest.raises(medmlx.ModelRunError, match="mismatch in weights"):
        run(True)
    assert output.read_text() == "changed"


def test_folder_inputs_ignore_finder_metadata_on_resume(tmp_path: Path) -> None:
    """A DICOM folder opened in Finder or copied to exFAT still matches its saved state."""
    series = tmp_path / "series"
    series.mkdir()
    (series / "IM0001.dcm").write_bytes(b"slice")
    case: dict[str, JsonValue] = {"image_path": str(series)}
    saved = input_state(case)
    (series / ".DS_Store").write_bytes(b"Bud1")
    (series / "._IM0001.dcm").write_bytes(b"AppleDouble")
    assert input_state(case) == saved
    (series / "IM0002.dcm").write_bytes(b"slice")
    assert input_state(case) != saved


def test_checkpoint_refuses_finder_named_subdirectory(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    sub = tmp_path / "saved" / "._sub"
    sub.mkdir(parents=True)
    (sub / "data.txt").write_text("keep")
    with pytest.raises(medmlx.ModelRunError, match="empty checkpoint"):
        medmlx.start_cohort(
            "threshold",
            root=tmp_path,
            cases=[{"image_path": "in.json", "output_path": "out.json"}],
            preparation=prepared,
            checkpoint_dir="saved",
            resume=False,
        ).wait(timeout=10)
    assert not (tmp_path / "saved" / "manifest.json").exists()
    assert not (tmp_path / "out.json").exists()


def test_csv_preserves_nested_measurements_and_checks_all_output_roles(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    def run(*, resume: bool = False) -> medmlx.RunResult:
        return medmlx.start_cohort(
            "threshold", root=tmp_path, preparation=prepared,
            cases=[{"image_path": "in.json", "output_path": "ct.study"}],
            checkpoint_dir="state", csv_path="table.csv", resume=resume,
        ).wait(timeout=10)

    original = run()
    table = tmp_path / "table.csv"
    first = table.read_bytes()
    with table.open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["case_id"] == "0"
    assert row["details.metrics.count"] == "1"
    assert row["details.description"] == "scan, axial"
    assert json.loads(row["details.metrics.labels"]) == [0, 1]
    assert row["outputs.mask"] == original.cases[0].outputs["mask"]
    assert run(resume=True).cases == original.cases
    assert first == table.read_bytes()
    Path(row["outputs.aux"]).unlink()
    Path(row["outputs.mask"]).write_text("edited")
    with pytest.raises(medmlx.ModelRunError, match="Outputs changed"):
        run(resume=True)
    assert Path(row["outputs.mask"]).read_text() == "edited"
    assert first == table.read_bytes()


def test_checkpoint_refuses_output_collisions_and_corrupt_receipts(
    prepared: dict[str, JsonValue], tmp_path: Path,
) -> None:
    case: dict[str, JsonValue] = {"image_path": "in.json", "output_path": "ct.json"}
    with pytest.raises(medmlx.ModelRunError, match="Repeated cohort output"):
        medmlx.start_cohort(
            "threshold", root=tmp_path, cases=[case, case], preparation=prepared,
            checkpoint_dir="state",
        ).wait(timeout=10)
    with pytest.raises(medmlx.ModelRunError, match="separate from cohort inputs"):
        medmlx.start_cohort(
            "threshold", root=tmp_path, preparation=prepared, checkpoint_dir="state",
            cases=[case, {"image_path": "ct.json", "output_path": "out.json"}],
        ).wait(timeout=10)
    with pytest.raises(medmlx.ModelRunError, match="overlap"):
        medmlx.start_cohort(
            "threshold", root=tmp_path, preparation=prepared,
            cases=[{"image_path": "in.json", "output_path": "state/output.json"}],
            checkpoint_dir="state",
        ).wait(timeout=10)
    assert not (tmp_path / "ct.json").exists()
    assert not (tmp_path / "state").exists()
    medmlx.start_cohort(
        "threshold", root=tmp_path, cases=[case], preparation=prepared, checkpoint_dir="state",
    ).wait(timeout=10)
    receipt = tmp_path / "state" / "case-000000.json"
    record = json.loads(receipt.read_text())
    record["entry"]["index"] = 99
    receipt.write_text(json.dumps(record))
    with pytest.raises(medmlx.ModelRunError, match="Invalid cohort record"):
        medmlx.start_cohort(
            "threshold", root=tmp_path, cases=[case], preparation=prepared,
            checkpoint_dir="state", resume=True,
        ).wait(timeout=10)


def test_cohort_prevalidates_typed_case_signatures_before_loading_weights(
    model_site: Path, tmp_path: Path,
) -> None:
    loaded_marker = tmp_path / "weights_loaded"
    path = model_site / "fakemlx" / "__init__.py"
    path.write_text(
        path.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class TypedPrepared:\n"
        + "    def run(self, *, image_path: str, output_path: str) -> dict[str, object]:\n"
        + "        return {'image_path': image_path, 'output_path': output_path}\n"
        + "    def close(self) -> None:\n"
        + "        pass\n"
        + "def load_model(*, marker_path: str) -> TypedPrepared:\n"
        + "    Path(marker_path).touch()\n"
        + "    return TypedPrepared()\n"
    )
    with pytest.raises(ValueError, match="bogus_arg"):
        medmlx.start_cohort(
            "threshold",
            preparation={"marker_path": str(loaded_marker)},
            cases=[{"image_path": "a.json", "output_path": "b.json", "bogus_arg": 1}],
            root=tmp_path,
        )
    assert not loaded_marker.exists()


def test_session_dispatches_named_methods_and_auto_unloads_on_idle(
    model_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    callbacks: list[Callable[[], None]] = []

    def record_timer(interval: float, callback: Callable[[], None]) -> Timer:
        callbacks.append(callback)
        return Timer(interval, callback)

    monkeypatch.setattr("medmlx.sessions.Timer", record_timer)
    closed_marker = tmp_path / "idle_closed"
    path = model_site / "fakemlx" / "__init__.py"
    path.write_text(
        path.read_text()
        + '\nTHRESHOLD["cohort"] = "fakemlx:load_model"\n'
        + "class InteractiveModel:\n"
        + "    def __init__(self, close_path: str) -> None:\n"
        + "        self.close_path = Path(close_path)\n"
        + "        self.image = None\n"
        + "        self.prompts = []\n"
        + "    def run(self, *, value: int = 0) -> dict[str, object]:\n"
        + "        return {'value': value, 'image': self.image}\n"
        + "    def set_image(self, *, image_path: str) -> dict[str, object]:\n"
        + "        self.image = image_path\n"
        + "        self.prompts = []\n"
        + "        return {'image': self.image}\n"
        + "    def add_prompt(self, *, point: list[int]) -> dict[str, object]:\n"
        + "        self.prompts.append(point)\n"
        + "        return {'count': len(self.prompts), 'image': self.image}\n"
        + "    def refine(self, *, label: int) -> dict[str, object]:\n"
        + "        return {'refined': label, 'prompts': len(self.prompts)}\n"
        + "    def propagate(self) -> dict[str, object]:\n"
        + "        return {'propagated': True}\n"
        + "    def chat(self, *, message: str) -> dict[str, object]:\n"
        + "        return {'reply': message.upper()}\n"
        + "    def reset(self) -> None:\n"
        + "        self.image = None\n"
        + "        self.prompts = []\n"
        + "    def close(self) -> None:\n"
        + "        self.close_path.touch()\n"
        + "def load_model(*, close_path: str) -> InteractiveModel:\n"
        + "    return InteractiveModel(close_path)\n"
    )
    session = medmlx.open_session(
        "threshold",
        preparation={"close_path": str(closed_marker)},
        root=tmp_path,
        idle_timeout_seconds=0.35,
    )
    try:
        assert set(session.methods) == {
            "add_prompt", "chat", "propagate", "refine", "reset", "run", "set_image",
        }
        assert session.step("set_image", image_path="ct.nii.gz").result == {"image": "ct.nii.gz"}
        # Simulate a timer that started firing before the step acquired its lock.
        callbacks[0]()
        assert not session.closed
        assert session.step("add_prompt", point=[1, 2, 3]).result == {
            "count": 1, "image": "ct.nii.gz",
        }
        assert session.step("refine", label=1).result == {"refined": 1, "prompts": 1}
        assert session.step("propagate").result == {"propagated": True}
        assert session.step("chat", message="hi").result == {"reply": "HI"}
        reset_res = session.step("reset")
        assert reset_res.ok and reset_res.result == {}
        with pytest.raises(ValueError, match="Unsupported session method"):
            session.step("arbitrary_method")

        # Wait past idle_timeout_seconds and confirm auto-unload releases memory lock.
        deadline = monotonic() + 5.0
        while not session.closed and monotonic() < deadline:
            sleep(0.02)
        assert session.closed and session.closed_reason == "idle timeout"
        assert closed_marker.exists()
        assert memory.active_runs() == []
        with pytest.raises(RuntimeError, match="idle timeout"):
            session.step("run")
    finally:
        session.close()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_invalid_metadata_fails_case_with_or_without_checkpoint(
    model_site: Path, tmp_path: Path, checkpoint: bool,
) -> None:
    _provider(model_site)
    (tmp_path / "weights.json").write_text("0")
    for resume in ([False, True] if checkpoint else [False]):
        with medmlx.start_cohort(
            "threshold", root=tmp_path, checkpoint_dir="saved" if checkpoint else None,
            preparation={"close_path": "closed", "weights_path": "weights.json"},
            cases=[{"image_path": "bad-outputs", "output_path": "out.json", "case_id": "a"}],
            resume=resume,
        ) as job:
            result = job.wait()
        assert isinstance(result.result, dict)
        assert result.result["failed"] == 1 and result.result["succeeded"] == 0
        case, = result.cases
        assert not case.ok and case.error and case.error["type"] == "InvalidOutput"
        assert case.outputs_error and "outputs.mask" in case.outputs_error
        assert case.outputs == {} and case.case_id == "a"


@pytest.mark.parametrize("checkpoint", [True, False])
def test_missing_output_is_invalid_with_or_without_checkpoint(
    model_site: Path, tmp_path: Path, checkpoint: bool,
) -> None:
    _provider(model_site)
    weights = tmp_path / "weights"
    weights.write_text("0.1")
    result = medmlx.start_cohort(
        "threshold", root=tmp_path,
        preparation={"close_path": str(tmp_path / "closed"), "weights_path": str(weights)},
        cases=[{"image_path": "missing-output", "output_path": "absent.json", "case_id": "a"}],
        checkpoint_dir=tmp_path / "receipts" if checkpoint else None,
    ).wait()
    assert not result.cases[0].ok
    error = result.cases[0].error
    assert error and error["type"] == "InvalidOutput"
