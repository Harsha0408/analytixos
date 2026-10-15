from pathlib import Path

from app.services.observability.run_control import RunCancellationRequested, RunControlRegistry, run_control_context, run_stage_context


class FakeCursor:
    def __init__(self):
        self.cancelled = False
    def cancel(self):
        self.cancelled = True


def test_progress_records_are_monotonic_and_do_not_capture_sql(tmp_path):
    registry = RunControlRegistry(tmp_path)
    registry.record("run-1", status="running", stage="kpi", progress=0.8)
    registry.record("run-1", status="running", stage="repair", progress=0.5)
    snapshot = registry.snapshot("run-1")
    assert snapshot["progress"] == 0.8
    raw = (Path(tmp_path) / "run-1.jsonl").read_text()
    assert "SELECT" not in raw
    assert "result rows" not in raw


def test_cancel_requests_native_cursor_cancel_and_checkpoint_raises(tmp_path):
    registry = RunControlRegistry(tmp_path)
    registry.record("run-2", status="running", stage="query", progress=0.4)
    cursor = FakeCursor()
    registry.register_cursor("run-2", cursor)
    outcome = registry.cancel("run-2")
    assert outcome["accepted"] is True
    assert outcome["query_cancel_requested"] is True
    assert cursor.cancelled is True
    try:
        registry.check_cancelled("run-2")
    except RunCancellationRequested:
        pass
    else:
        raise AssertionError("Cancellation should stop execution at the next safe checkpoint")


def test_run_control_context_marks_failure_and_completion(tmp_path, monkeypatch):
    from app.services.observability import run_control as module
    local = RunControlRegistry(tmp_path)
    monkeypatch.setattr(module, "RUN_CONTROL", local)
    with run_control_context("run-3"):
        with run_stage_context("visualization", progress=0.9):
            pass
    assert local.snapshot("run-3")["status"] == "completed"
    assert local.snapshot("run-3")["progress"] == 1.0


def test_run_control_context_does_not_overwrite_explicit_terminal_state(tmp_path, monkeypatch):
    from app.services.observability import run_control as module
    local = RunControlRegistry(tmp_path)
    monkeypatch.setattr(module, "RUN_CONTROL", local)
    with run_control_context("run-failed"):
        local.record("run-failed", status="failed", stage="evaluation")
    assert local.snapshot("run-failed")["status"] == "failed"
    assert local.snapshot("run-failed")["stage"] == "evaluation"

    with run_control_context("run-approval"):
        local.record("run-approval", status="waiting_for_approval", stage="kpi_selection")
    assert local.snapshot("run-approval")["status"] == "waiting_for_approval"
