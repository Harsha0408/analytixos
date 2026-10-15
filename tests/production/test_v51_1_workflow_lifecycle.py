from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
from types import SimpleNamespace

from app.services.observability.stage_handoff import PipelineIntegrityValidator

ROOT = Path(__file__).resolve().parents[2]


def test_full_workflow_ends_after_governance_without_kpi_selection_interrupt():
    stages = list(PipelineIntegrityValidator.REQUIRED_STAGES)
    ordered = [
        "kpi", "kpi_execution", "insights", "visualization", "semantic",
        "evaluation", "product",
    ]
    positions = [stages.index(name) for name in ordered]
    assert positions == sorted(positions)
    assert "kpi_approval" not in stages

    source = (ROOT / "app/workflows/langgraph_workflow.py").read_text(encoding="utf-8")
    graph_edges = [
        "builder.add_edge(\"kpi\", \"kpi_execution\")",
        "builder.add_edge(\"kpi_execution\", \"insights\")",
        "builder.add_edge(\"insights\", \"visualization\")",
        "builder.add_edge(\"visualization\", \"semantic\")",
        "builder.add_edge(\"semantic\", \"evaluation\")",
        "builder.add_conditional_edges(\n            \"product\",",
        "builder.add_conditional_edges(\n            \"governance\",",
    ]
    offsets = [source.index(edge) for edge in graph_edges]
    assert offsets == sorted(offsets)
    assert 'builder.add_node(\n            \"kpi_approval\"' not in source
    assert 'builder.add_node(\n            \"kpi_selection_audit\"' not in source
    assert 'builder.add_conditional_edges(\n            \"governance\",\n            self._route_governance' in source
    assert 'return END' in source[source.index('def _route_governance'):source.index('def _route_kpi_approval')]
    assert "publication_blocked" in source


def test_overview_exposes_optional_kpi_preferences_and_keeps_ai_breakdown_last(monkeypatch):
    # The validation container doesn't bundle Streamlit. Stub only the UI calls
    # needed by render_overview; this tests the real workspace routing function.
    fake_streamlit = types.ModuleType("streamlit")
    for name in ("markdown", "caption", "divider", "info", "warning"):
        setattr(fake_streamlit, name, lambda *args, **kwargs: None)
    from contextlib import nullcontext
    fake_streamlit.expander = lambda *args, **kwargs: nullcontext()
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)

    for module_name in ("streamlit_app.views.overview", "streamlit_app.views.ai_insights"):
        sys.modules.pop(module_name, None)
    overview = importlib.import_module("streamlit_app.views.overview")

    events = []
    monkeypatch.setattr(overview, "render_ai_insights", lambda *args, **kwargs: events.append("ai_insights"))
    state = SimpleNamespace(
        project_name="draft-run",
        workflow_status="waiting_for_approval",
        approvals=SimpleNamespace(kpi="pending"),
        stage_results=[],
        evaluation_report=None,
        raw_source_profile=None,
        source_profile=None,
        batch=None,
        kpi_execution_results=[],
        visualization_execution_results=[],
        insight_portfolio=None,
        semantic_model=None,
        kpi_catalog=SimpleNamespace(kpis=[]),
    )
    runtime = SimpleNamespace(get_status=lambda _: {
        "status": "completed",
    })

    overview.render_overview(
        state,
        runtime,
        frames={},
        render_dashboard=lambda *args, **kwargs: events.append("dashboard"),
        render_kpi_preferences=lambda *args, **kwargs: events.append("approval"),
    )

    assert events == ["approval", "dashboard", "ai_insights"]

    # Do not leave modules bound to the Streamlit stub for any following tests.
    sys.modules.pop("streamlit_app.views.overview", None)
    sys.modules.pop("streamlit_app.views.ai_insights", None)


def test_draft_execution_handoff_checks_full_pool_not_only_recommended_subset():
    from app.services.observability.stage_handoff import StageHandoffError, StageHandoffValidator

    state = SimpleNamespace(
        approvals=SimpleNamespace(kpi="pending"),
        kpi_selected_portfolio=["Recommended metric"],
        kpi_draft_execution_pool=["Recommended metric", "Additional metric"],
        kpi_execution_results=[SimpleNamespace(kpi_name="Recommended metric", status="success")],
    )
    try:
        StageHandoffValidator.validate(state, "kpi_execution")
    except StageHandoffError as exc:
        assert "additional metric" in str(exc).casefold()
    else:
        raise AssertionError("Draft execution handoff must check every KPI in the draft pool")
