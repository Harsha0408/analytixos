"""Customer-safe result contract separated from engineering diagnostics.

The contract exposes only a coarse public state, available result categories,
and an actionable next step. Internal stage names, exception text, SQL, query
IDs, release gates, and build identity deliberately remain outside this model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _status(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().casefold()


def _count_successful_kpis(state: Any) -> int:
    items = _get(state, "kpi_execution_results", []) or []
    return sum(1 for item in items if _status(_get(item, "status")) in {"success", "passed"})


def _count_usable_charts(state: Any) -> int:
    from app.services.analytics.visualization_contract import visualization_result_is_usable
    return sum(1 for item in (_get(state, "visualization_execution_results", []) or []) if visualization_result_is_usable(item))


@dataclass(frozen=True)
class CustomerResultContract:
    """Public presentation state; never embeds internal failure diagnostics."""

    status: str
    headline: str
    message: str
    tone: str
    available_results: tuple[str, ...]
    suggested_action: str
    can_explore: bool
    can_share: bool
    partial: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["available_results"] = list(self.available_results)
        return payload


def build_customer_result_contract(state: Any, run_status: Any) -> CustomerResultContract:
    """Translate a rich internal run status into a minimal customer contract."""
    outputs: list[str] = []
    if _count_successful_kpis(state):
        outputs.append("business_metrics")
    if _count_usable_charts(state):
        outputs.append("visualizations")
    insights = _get(_get(state, "insight_portfolio"), "insights", []) or []
    if insights:
        outputs.append("insights")
    if _get(state, "semantic_model") is not None:
        outputs.append("ask_your_data")

    pending = bool(_get(run_status, "pending_approval", False))
    ready = bool(_get(run_status, "publication_ready", False))
    failed = bool(_get(run_status, "workflow_failed", False)) or _status(_get(run_status, "status")) in {
        "failed", "evaluation_failed", "approval_rejected", "legacy_approval_checkpoint"
    }
    partial = bool(_get(run_status, "partial_stages", ())) or _status(_get(run_status, "status")) == "completed_partial"
    any_results = bool(outputs)

    # Only the fully published workspace is explorable. Partial artifacts are
    # retained in the run for retry/diagnostics, but the customer should not be
    # routed into a half-built product after uploading new source files.
    if ready:
        return CustomerResultContract(
            status="ready", headline="Your analysis is ready",
            message="Your workspace is published. Explore your KPI cards, trends, and AI insights; customize the metrics shown on Overview at any time.", tone="success",
            available_results=tuple(outputs), suggested_action="Customize your KPIs" if pending else "Explore your results",
            can_explore=True, can_share=True, partial=False,
        )
    if failed:
        return CustomerResultContract(
            status="attention", headline="We couldn’t finish this analysis",
            message=("The workspace was not published because the analysis did not complete successfully. Retry the analysis or upload your source files again. Any intermediate results have been retained only within this run.") if any_results else "We couldn’t finish this analysis. Retry the analysis or upload your source files again. Your original files have not been changed.",
            tone="warning", available_results=tuple(outputs), suggested_action="Try analysis again",
            can_explore=False, can_share=False, partial=any_results,
        )
    if partial:
        return CustomerResultContract(
            status="attention", headline="Your workspace isn’t ready yet",
            message="The analysis produced partial outputs and did not publish the workspace. Retry the analysis after reviewing the source data.",
            tone="warning", available_results=tuple(outputs), suggested_action="Retry analysis",
            can_explore=False, can_share=False, partial=True,
        )
    if pending:
        return CustomerResultContract(
            status="attention", headline="Your workspace isn’t ready yet",
            message="This saved run is waiting at an older workflow checkpoint. Start a fresh analysis to finish publication; KPI card selection is now an optional dashboard preference.",
            tone="warning", available_results=tuple(outputs), suggested_action="Try analysis again",
            can_explore=False, can_share=False, partial=any_results,
        )
    return CustomerResultContract(
        status="processing", headline="Preparing your results",
        message="AnalytixOS is checking your data and preparing metrics and visualizations. This workspace will update when results are ready.",
        tone="info", available_results=tuple(), suggested_action="Refresh results",
        can_explore=False, can_share=False, partial=False,
    )
