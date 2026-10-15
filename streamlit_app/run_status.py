"""Single source of truth for run/release status rendered across Streamlit views."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def value_of(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def enum_text(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    value = getattr(value, "value", value)
    return str(value).strip().lower().replace(" ", "_") or default


def _stage_details(record: Any) -> tuple[str, str]:
    name = value_of(record, "stage", value_of(record, "name", "Unknown stage"))
    status = value_of(record, "status", value_of(record, "stage_status", ""))
    return str(getattr(name, "value", name)), enum_text(status, "")


@dataclass(frozen=True)
class RunPresentationStatus:
    status: str
    label: str
    tone: str
    failed_stages: tuple[str, ...]
    evaluation_passed: bool
    workflow_failed: bool
    pending_approval: bool
    publication_ready: bool
    message: str
    partial_stages: tuple[str, ...] = ()


def _governance_publication_passed(state: Any) -> bool:
    """Recognize the completed governance decision required before publication."""
    events = value_of(state, "observability_events", []) or []
    for event in events:
        if not isinstance(event, dict):
            continue
        details = event.get("details") if isinstance(event.get("details"), dict) else {}
        if (
            str(event.get("stage", "")).casefold() == "governance"
            and str(event.get("event", "")).casefold() == "stage_complete"
            and str(event.get("status", "")).casefold() in {"success", "passed"}
            and details.get("completed") is True
            and (details.get("integrity") or {}).get("status") == "passed"
        ):
            return True
    return False


def derive_run_status(state: Any, workflow_view: dict | None = None) -> RunPresentationStatus:
    """Derive one conservative status for all UI surfaces.

    Failures take precedence over successful evaluation. An evaluation pass does
    not by itself mean the workflow completed or the product was published.
    """
    workflow_view = workflow_view or {}
    state_workflow = enum_text(value_of(state, "workflow_status"), "unknown")
    view_workflow = enum_text(workflow_view.get("status"), state_workflow)
    stage_results = value_of(state, "stage_results", []) or []
    failed_stages = []
    partial_stages = []
    failure_reasons: list[str] = []
    for record in stage_results:
        name, status = _stage_details(record)
        if status in {"partial", "partial_success", "succeeded_with_warnings", "degraded"}:
            partial_label = name.replace("_", " ").title()
            if partial_label not in partial_stages:
                partial_stages.append(partial_label)
        if status in {"failed", "failure", "error", "errored", "stage_failed"}:
            failed_stages.append(name.replace("_", " ").title())
            reason = value_of(record, "failure_reason", None) or value_of(record, "reason", None) or value_of(record, "error", None)
            if not reason and str(name).lower() == "visualization":
                planned = value_of(record, "planned", None)
                attempted = value_of(record, "attempted", None)
                succeeded = value_of(record, "succeeded", None)
                if planned is not None:
                    reason = f"{succeeded or 0} of {planned} planned charts produced usable results ({attempted or 0} unique executions attempted)."
            if reason:
                message = f"{name.replace('_', ' ').title()}: {str(reason).strip()}"
                if message not in failure_reasons:
                    failure_reasons.append(message)
    failed_stages = list(dict.fromkeys(failed_stages))

    evaluation = value_of(state, "evaluation_report")
    eval_status = enum_text(value_of(evaluation, "evaluation_status"), "unknown")
    metrics = value_of(evaluation, "metrics", []) or []
    metric_failures = [
        metric for metric in metrics
        if enum_text(value_of(metric, "status"), "unknown") not in {"passed", "pass", "success"}
    ]
    evaluation_passed = eval_status in {"passed", "pass", "success"} and not metric_failures
    # KPI card selection is persisted as a dashboard preference. Only an actual
    # legacy LangGraph interrupt in the runtime checkpoint counts as pending.
    pending_payload = workflow_view.get("pending_approval")
    pending_type = enum_text(value_of(pending_payload, "type"), "") if pending_payload else ""
    retired_approval_pending = bool(pending_payload) and pending_type not in {"kpi_approval", ""}
    pending_approval = pending_type == "kpi_approval"
    explicit_failure = state_workflow in {"failed", "failure", "error"} or view_workflow in {"failed", "failure", "error"}
    workflow_failed = explicit_failure or bool(failed_stages)

    if workflow_failed:
        fallback_stage = value_of(state, "current_stage", workflow_view.get("stage", "workflow"))
        fallback_stage = str(getattr(fallback_stage, "value", fallback_stage)).replace("_", " ").title()
        label_parts = failed_stages or [fallback_stage]
        return RunPresentationStatus(
            status="failed", label="Workflow failed", tone="error",
            failed_stages=tuple(failed_stages), evaluation_passed=evaluation_passed,
            workflow_failed=True, pending_approval=pending_approval,
            publication_ready=False,
            partial_stages=tuple(partial_stages),
            message=(
                "Analysis is incomplete because "
                + ("; ".join(failure_reasons) if failure_reasons else (", ".join(label_parts) + " failed" if label_parts else "a required workflow stage failed"))
                + ". Available results remain available for review. This run is not released."
            ),
        )
    if retired_approval_pending:
        return RunPresentationStatus(
            status="legacy_approval_checkpoint", label="Restart required", tone="warning",
            failed_stages=tuple(), evaluation_passed=evaluation_passed, workflow_failed=False,
            pending_approval=False, publication_ready=False,
            message="This run has an obsolete workflow checkpoint. Start a fresh analysis; KPI selection is the only interactive approval.",
            partial_stages=tuple(partial_stages),
        )
    if not evaluation_passed:
        return RunPresentationStatus(
            status="evaluation_failed" if eval_status in {"failed", "failure"} or metric_failures else "evaluating",
            label="Preview · not released" if eval_status in {"failed", "failure"} or metric_failures else "Evaluation pending",
            tone="warning", failed_stages=tuple(), evaluation_passed=False,
            workflow_failed=False, pending_approval=pending_approval, publication_ready=False,
            partial_stages=tuple(partial_stages),
            message=(
                ("Mandatory evaluation checks have not passed. Publishing is blocked." if eval_status in {"failed", "failure"} or metric_failures else "Evaluation has not completed. This workspace is a preview.")
                + (" Partial results are available from: " + ", ".join(partial_stages) + "." if partial_stages else "")
            ),
        )
    if pending_approval and _governance_publication_passed(state):
        return RunPresentationStatus(
            status="published_waiting_for_personalization", label="Published · choose metrics", tone="success",
            failed_stages=tuple(), evaluation_passed=True, workflow_failed=False,
            pending_approval=True, publication_ready=True,
            message="Your analytical workspace is published and ready to explore. Choosing metrics only personalizes your Overview; you can explore the available results now.",
            partial_stages=tuple(partial_stages),
        )
    if pending_approval:
        return RunPresentationStatus(
            status="waiting_for_approval", label="Awaiting approval", tone="warning",
            failed_stages=tuple(), evaluation_passed=True, workflow_failed=False,
            pending_approval=True, publication_ready=False,
            message="Analysis is still being prepared. KPI selection becomes available after governance publishes the workspace.",
            partial_stages=tuple(partial_stages),
        )
    if view_workflow not in {"completed", "complete", "success", "succeeded"} and state_workflow not in {"completed", "complete", "success", "succeeded"}:
        return RunPresentationStatus(
            status="incomplete", label="Run incomplete", tone="warning", failed_stages=tuple(),
            evaluation_passed=True, workflow_failed=False, pending_approval=False,
            publication_ready=False, message="Evaluation passed, but workflow completion is not confirmed. This run is not yet released.",
            partial_stages=tuple(partial_stages),
        )
    if partial_stages and not _governance_publication_passed(state):
        return RunPresentationStatus(
            status="completed_partial", label="Partial results · release blocked", tone="warning",
            failed_stages=tuple(), evaluation_passed=True, workflow_failed=False,
            pending_approval=False, publication_ready=False,
            message=("The workflow and evaluation completed, but some outputs are partial: "
                     + ", ".join(partial_stages)
                     + ". Review the available results and rerun/repair the incomplete stage before release."),
            partial_stages=tuple(partial_stages),
        )
    if not _governance_publication_passed(state):
        return RunPresentationStatus(
            status="publication_pending", label="Publication pending", tone="warning",
            failed_stages=tuple(), evaluation_passed=True, workflow_failed=False,
            pending_approval=False, publication_ready=False,
            message="Analysis and evaluation completed, but the required governance publication record is missing. This workspace is not released yet.",
            partial_stages=tuple(partial_stages),
        )
    return RunPresentationStatus(
        status="published", label="Published · ready to explore", tone="success",
        failed_stages=tuple(), evaluation_passed=True, workflow_failed=False,
        pending_approval=False, publication_ready=True,
        message="Your workspace is published. Explore KPI cards, charts, insights, and Ask Your Data.",
        partial_stages=tuple(partial_stages),
    )
