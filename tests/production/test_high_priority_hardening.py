from __future__ import annotations

from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner
from app.services.analytics.data_quality_gate import DataQualityGate
from app.services.observability.stage_handoff import PipelineIntegrityValidator, StageHandoffValidator
from app.state.platform_state import PlatformFactoryState


def test_kpi_candidate_diversification_has_no_capability_specific_quota():
    candidates = [
        {"capability":"sum","name":"s1"},
        {"capability":"sum","name":"s2"},
        {"capability":"text_ai","name":"t1"},
        {"capability":"count","name":"c1"},
    ]
    out = CortexKPIReasoner._diversify_candidates(candidates, 3)
    assert [x["name"] for x in out] == ["s1", "t1", "c1"]


def test_primary_key_nulls_are_always_fatal():
    state=PlatformFactoryState(project_name="x")
    result=DataQualityGate().assess(state=state, dmf_results=[
        {"metric":"NULL_PERCENT","value":1.0,"status":"success","object":"T","column":"ID","is_primary_key":True,"required_measurement":True},
    ])
    assert result["status"] == "failed"


def test_terminal_integrity_reports_missing_stage():
    state=PlatformFactoryState(project_name="x")
    try:
        PipelineIntegrityValidator.validate_completed_run(state)
    except Exception as exc:
        assert "missing_stages" in str(exc)
    else:
        raise AssertionError("Incomplete run unexpectedly passed terminal integrity")


def test_offline_full_pipeline_script_reaches_governance(tmp_path):
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "scripts/run_offline_e2e.py", "--trace-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=".",
        check=False,
    )
    assert result.returncode == 0, result.stderr + "\n" + result.stdout
    assert '"status": "passed"' in result.stdout
    trace_file = tmp_path / "offline-e2e.jsonl"
    assert trace_file.exists()
    assert '"stage":"governance"' in trace_file.read_text(encoding="utf-8")


def test_governance_integrity_does_not_require_itself_to_have_already_completed(monkeypatch):
    from types import SimpleNamespace
    from app.services.observability.stage_handoff import StageHandoffValidator

    stages = list(PipelineIntegrityValidator.REQUIRED_STAGES)
    events = [
        {
            "stage": stage,
            "status": "partial" if stage == "visualization" else "success",
            "event": "stage_complete" if stage != "kpi_approval" else "approval_decided",
        }
        for stage in stages
    ]
    state = SimpleNamespace(
        observability_events=events,
        kpi_selected_portfolio=[],
        kpi_execution_results=[],
        validation_report=SimpleNamespace(failed_checks=0, overall_status="passed"),
        retry_count=0,
    )
    # This test targets the terminal-stage contract; individual artifact contracts
    # have separate tests. Governance cannot require a success event for itself
    # before its validator is allowed to emit one.
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))
    result = PipelineIntegrityValidator.validate_completed_run(state)
    assert result["status"] == "passed"
    assert "governance" not in PipelineIntegrityValidator.REQUIRED_STAGES
    assert "visualization" in result["stage_order"]


def _integrity_state_with_stage_events(*, repair_event=None, failed_checks=0, retry_count=0):
    from types import SimpleNamespace

    events = []
    for stage in PipelineIntegrityValidator.REQUIRED_STAGES:
        events.append({
            "stage": stage,
            "status": "partial" if stage == "visualization" else "success",
            "event": "stage_complete" if stage != "kpi_approval" else "approval_decided",
        })
        if stage == "validation" and repair_event is not None:
            events.append(repair_event)
    # A legitimate repair decision is recorded after validation and before mart.
    return SimpleNamespace(
        observability_events=events,
        kpi_selected_portfolio=[],
        kpi_execution_results=[],
        validation_report=SimpleNamespace(failed_checks=failed_checks, overall_status="passed" if failed_checks == 0 else "failed"),
        retry_count=retry_count,
    )


def test_governance_accepts_explicit_repair_skip_only_after_clean_validation(monkeypatch):
    from app.services.observability.stage_handoff import StageHandoffValidator

    skip_event = {
        "stage": "repair",
        "status": "skipped",
        "event": "stage_skipped",
        "details": {
            "reason": "validation_passed_no_repairs_needed",
            "conditional_stage": True,
            "validation_failed_checks": 0,
            "validation_status": "passed",
            "retry_count": 0,
        },
    }
    state = _integrity_state_with_stage_events(repair_event=skip_event)
    # Ensure the validation event precedes the explicit repair-skip event.
    validation_idx = next(i for i, e in enumerate(state.observability_events) if e["stage"] == "validation")
    repair_idx = next(i for i, e in enumerate(state.observability_events) if e["stage"] == "repair")
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))

    result = PipelineIntegrityValidator.validate_completed_run(state)

    assert result["status"] == "passed"
    assert validation_idx < repair_idx
    assert "repair" not in result["stage_order"]  # conditional branch, not unconditional stage


def test_governance_rejects_repair_skip_when_validation_failed(monkeypatch):
    from app.services.observability.stage_handoff import StageHandoffValidator

    skip_event = {
        "stage": "repair",
        "status": "skipped",
        "event": "stage_skipped",
        "details": {
            "reason": "validation_passed_no_repairs_needed",
            "conditional_stage": True,
            "validation_failed_checks": 0,
            "validation_status": "passed",
            "retry_count": 0,
        },
    }
    state = _integrity_state_with_stage_events(repair_event=skip_event, failed_checks=2)
    # The trace claims a clean skip, but the actual validation artifact disagrees.
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))

    try:
        PipelineIntegrityValidator.validate_completed_run(state)
    except Exception as exc:
        assert "handoff_errors=" in str(exc)
        assert "validation" in str(exc).lower()
    else:
        raise AssertionError("Governance accepted a repair skip despite failed validation")


def test_governance_rejects_repair_skip_after_retry(monkeypatch):
    from app.services.observability.stage_handoff import StageHandoffValidator

    skip_event = {
        "stage": "repair",
        "status": "skipped",
        "event": "stage_skipped",
        "details": {
            "reason": "validation_passed_no_repairs_needed",
            "conditional_stage": True,
            "validation_failed_checks": 0,
            "validation_status": "passed",
            "retry_count": 0,
        },
    }
    state = _integrity_state_with_stage_events(repair_event=skip_event, retry_count=1)
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))

    try:
        PipelineIntegrityValidator.validate_completed_run(state)
    except Exception as exc:
        assert "handoff_errors=" in str(exc)
        assert "repair" in str(exc).lower()
    else:
        raise AssertionError("Governance accepted a repair skip after a retry")



def test_governance_accepts_clean_first_pass_without_repair_event(monkeypatch):
    """Repair is conditional: a clean first validation must not need a fake stage."""
    from app.services.observability.stage_handoff import StageHandoffValidator

    state = _integrity_state_with_stage_events(repair_event=None, failed_checks=0, retry_count=0)
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))
    result = PipelineIntegrityValidator.validate_completed_run(state)
    assert result["status"] == "passed"
    assert "repair" not in result["stage_order"]


def test_governance_requires_revalidation_after_actual_repair(monkeypatch):
    from app.services.observability.stage_handoff import StageHandoffValidator

    state = _integrity_state_with_stage_events(repair_event={
        "stage": "repair", "status": "success", "event": "stage_complete", "details": {"repair_attempt": 1}
    }, failed_checks=0, retry_count=1)
    # The post-repair validation is deliberately absent in this first attempt.
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))
    try:
        PipelineIntegrityValidator.validate_completed_run(state)
    except Exception as exc:
        assert "validation stage_complete event after the last repair" in str(exc)
    else:
        raise AssertionError("Governance accepted a repair branch without revalidation")

    repair_index = next(i for i, event in enumerate(state.observability_events) if event.get("stage") == "repair")
    state.observability_events.insert(repair_index + 1, {
        "stage": "validation", "status": "success", "event": "stage_complete", "details": {"revalidation_after_repair": True}
    })
    result = PipelineIntegrityValidator.validate_completed_run(state)
    assert result["status"] == "passed"



def test_governance_rejects_unjustified_repair_skip_event(monkeypatch):
    from app.services.observability.stage_handoff import StageHandoffValidator

    invalid_skip = {
        "stage": "repair", "status": "skipped", "event": "stage_skipped",
        "details": {
            "reason": "not_needed", "conditional_stage": True,
            "validation_failed_checks": 0, "validation_status": "passed", "retry_count": 0,
        },
    }
    state = _integrity_state_with_stage_events(repair_event=invalid_skip)
    monkeypatch.setattr(StageHandoffValidator, "validate", staticmethod(lambda state, stage: {"stage": stage, "status": "passed"}))
    try:
        PipelineIntegrityValidator.validate_completed_run(state)
    except Exception as exc:
        assert "repair skip event is not justified" in str(exc)
    else:
        raise AssertionError("Governance accepted a skip marker with an invalid reason")
