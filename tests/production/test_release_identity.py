from __future__ import annotations
import json

from app.release_info import RELEASE_VERSION, recorded_run_release_version
from app.services.observability.run_trace import RunTrace
from app.state.platform_state import PlatformFactoryState
from app.services.observability.stage_handoff import PipelineIntegrityValidator


def test_new_trace_records_release_version_and_run_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    state = PlatformFactoryState(project_name="release-identity-test")
    state.correlation_id = "release-identity-test-run"
    tracer = RunTrace(directory=tmp_path / "observability")
    event = tracer.emit(state, stage="bootstrap", status="success", event="stage_complete")

    assert RELEASE_VERSION == "v51.6"
    assert event["release_version"] == RELEASE_VERSION
    manifest = json.loads((tmp_path / "runs" / "release-identity-test-run" / "run.json").read_text())
    assert manifest["created_with_release_version"] == RELEASE_VERSION
    assert manifest["last_seen_release_version"] == RELEASE_VERSION


def test_old_run_origin_is_not_misidentified_by_later_v47_events():
    events = [
        {"stage": "bootstrap", "event": "stage_complete", "run_id": "legacy-run"},
        {"stage": "workflow", "event": "workflow_runtime_summary", "run_id": "legacy-run", "release_version": RELEASE_VERSION},
    ]
    assert recorded_run_release_version(events, "legacy-run") is None
    fresh = [{"stage": "bootstrap", "event": "stage_complete", "run_id": "fresh-run", "release_version": RELEASE_VERSION}]
    assert recorded_run_release_version(fresh, "fresh-run") == RELEASE_VERSION


def test_repair_is_not_an_unconditionally_required_stage():
    assert "repair" not in PipelineIntegrityValidator.REQUIRED_STAGES


def test_clean_validation_run_passes_integrity_without_repair_stage(monkeypatch):
    from types import SimpleNamespace
    from app.services.observability.stage_handoff import StageHandoffValidator

    events = []
    for stage in PipelineIntegrityValidator.REQUIRED_STAGES:
        events.append({
            "stage": stage,
            "status": "partial" if stage == "visualization" else "success",
            "event": "approval_decided" if stage == "kpi_approval" else "stage_complete",
            "release_version": RELEASE_VERSION,
        })
    state = SimpleNamespace(
        correlation_id="clean-validation-run",
        observability_events=events,
        kpi_selected_portfolio=[],
        kpi_execution_results=[],
        validation_report=SimpleNamespace(failed_checks=0, overall_status="passed"),
        retry_count=0,
        kpi_discovery_diagnostics={},
    )
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))
    result = PipelineIntegrityValidator.validate_completed_run(state)

    assert result["status"] == "passed"
    assert result["missing_stages"] == []
    assert "repair" not in result["stage_order"]
    assert result["repair_branch"]["decision"] == "not_required"
    assert result["release_version"] == RELEASE_VERSION
