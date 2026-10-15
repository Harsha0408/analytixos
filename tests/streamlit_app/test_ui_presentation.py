from types import SimpleNamespace

import pandas as pd

from streamlit_app.chart_quality import choose_display_chart_type, format_category_label
from streamlit_app.response_format import normalize_markdown_response, natural_chart_title
from streamlit_app.run_status import derive_run_status


def _metric(status="passed"):
    return SimpleNamespace(status=status)


def _evaluation(status="passed", metrics=None):
    return SimpleNamespace(evaluation_status=status, metrics=metrics or [_metric()])


def test_failed_workflow_overrides_green_evaluation_everywhere():
    state = SimpleNamespace(
        workflow_status="failed",
        current_stage="governance",
        stage_results=[{"stage": "Governance", "status": "failed"}],
        evaluation_report=_evaluation("passed"),
    )
    result = derive_run_status(state, {"status": "completed"})
    assert result.workflow_failed is True
    assert result.publication_ready is False
    assert result.tone == "error"
    assert result.label == "Workflow failed"


def test_failed_metric_blocks_even_if_top_level_evaluation_says_passed():
    state = SimpleNamespace(
        workflow_status="completed",
        stage_results=[],
        evaluation_report=_evaluation("passed", [_metric("passed"), _metric("failed")]),
    )
    result = derive_run_status(state, {"status": "completed"})
    assert result.evaluation_passed is False
    assert result.publication_ready is False
    assert result.status == "evaluation_failed"


def test_only_kpi_approval_is_an_interactive_gate():
    state = SimpleNamespace(workflow_status="running", stage_results=[], evaluation_report=_evaluation("passed"))
    kpi = derive_run_status(state, {"status": "waiting_for_approval", "pending_approval": {"type": "kpi_approval"}})
    assert kpi.pending_approval is True
    assert kpi.publication_ready is False
    retired = derive_run_status(state, {"status": "waiting_for_approval", "pending_approval": {"type": "semantic_approval"}})
    assert retired.status == "legacy_approval_checkpoint"
    assert retired.pending_approval is False
    assert retired.publication_ready is False


def test_escaped_markdown_is_renderable():
    source = r'"## Summary\\n\\nThere were 4 records.\\tNext steps."'
    result = normalize_markdown_response(source)
    assert result.startswith("## Summary")
    assert "\\n" not in result
    assert "\n\nThere were" in result


def test_small_line_chart_falls_back_to_bar_and_explains_why():
    frame = pd.DataFrame({"DIMENSION": ["A", "B", "C"], "VALUE": [2, 4, 3]})
    chart_type, reason = choose_display_chart_type("line", frame)
    assert chart_type == "bar"
    assert "only 3 distinct points" in reason


def test_pie_chart_falls_back_when_category_count_is_too_high():
    frame = pd.DataFrame({"DIMENSION": [f"Group {i}" for i in range(12)], "VALUE": list(range(12))})
    chart_type, reason = choose_display_chart_type("pie", frame)
    assert chart_type == "bar"
    assert "12 categories" in reason


def test_long_axis_labels_wrap_for_readability():
    label = format_category_label("an_extremely_long_business_category_label")
    assert "<br>" in label


def test_retired_semantic_and_deployment_approval_fields_do_not_block_governed_publication():
    state = SimpleNamespace(
        workflow_status="completed", stage_results=[], evaluation_report=_evaluation("passed"),
        approvals=SimpleNamespace(kpi="not_required", semantic="rejected", deployment="rejected"),
        observability_events=[{
            "stage": "governance", "status": "success", "event": "stage_complete",
            "details": {"completed": True, "integrity": {"status": "passed"}},
        }],
    )
    result = derive_run_status(state, {"status": "completed"})
    assert result.status == "published"
    assert result.publication_ready is True


def test_daily_line_with_only_one_calendar_day_falls_back_to_bar():
    frame = pd.DataFrame({
        "DIMENSION": ["2026-01-01 09:00:00", "2026-01-01 10:00:00", "2026-01-01 11:00:00", "2026-01-01 12:00:00"],
        "VALUE": [1, 3, 2, 4],
    })
    chart_type, reason = choose_display_chart_type("line", frame, grain="daily")
    assert chart_type == "bar"
    assert "daily grain spans only 1 distinct periods" in reason


def test_workflow_view_failure_overrides_completed_state():
    state = SimpleNamespace(workflow_status="completed", stage_results=[], evaluation_report=_evaluation("passed"))
    result = derive_run_status(state, {"status": "failed", "stage": "governance"})
    assert result.workflow_failed is True
    assert result.publication_ready is False


def test_waiting_for_unclassified_or_retired_approval_is_not_a_pending_approval():
    state = SimpleNamespace(
        workflow_status="running", stage_results=[], evaluation_report=_evaluation("passed"),
        approvals=SimpleNamespace(kpi="approved"),
    )
    result = derive_run_status(state, {"status": "waiting_for_approval"})
    assert result.pending_approval is False
    assert result.status != "waiting_for_approval"



def test_governed_publication_remains_ready_while_optional_kpi_selection_is_pending():
    state = SimpleNamespace(
        workflow_status="waiting_for_approval", stage_results=[], evaluation_report=_evaluation("passed"),
        approvals=SimpleNamespace(kpi="pending"),
        observability_events=[{
            "stage": "governance", "status": "success", "event": "stage_complete",
            "details": {"completed": True, "integrity": {"status": "passed"}},
        }],
    )
    result = derive_run_status(
        state,
        {"status": "waiting_for_approval", "pending_approval": {"type": "kpi_approval"}},
    )
    assert result.publication_ready is True
    assert result.pending_approval is True
    assert result.status == "published_waiting_for_personalization"
    assert "ready to explore" in result.message


def test_kpi_selection_rejection_does_not_revoke_published_workspace():
    state = SimpleNamespace(
        workflow_status="completed", stage_results=[], evaluation_report=_evaluation("passed"),
        approvals=SimpleNamespace(kpi="rejected"),
        observability_events=[{
            "stage": "governance", "status": "success", "event": "stage_complete",
            "details": {"completed": True, "integrity": {"status": "passed"}},
        }],
    )
    result = derive_run_status(state, {"status": "completed"})
    assert result.publication_ready is True
    assert result.workflow_failed is False


def test_natural_chart_title_rewrites_request_into_readable_title():
    assert natural_chart_title("need product and its average unit price") == "Average unit price by product"
    assert natural_chart_title("show me total_sales by product_category") == "Total sales by product category"
    assert natural_chart_title("   ") == "Analysis"
