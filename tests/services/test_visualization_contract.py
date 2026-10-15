from app.artifacts.visualization import VisualizationExecutionResult, VisualizationType
from app.services.analytics.visualization_contract import visualization_result_is_usable


def result(kind, rows, status="success", quality="passed"):
    return VisualizationExecutionResult(
        title="test", visualization_type=kind, rows=rows, status=status,
        quality_status=quality,
    )


def test_grouped_chart_requires_dimension_and_value_rows():
    assert visualization_result_is_usable(result(VisualizationType.BAR, [{"DIMENSION": "A", "VALUE": 3}]))
    assert not visualization_result_is_usable(result(VisualizationType.BAR, [{"VALUE": 3}]))




def test_grouped_bar_requires_two_numeric_series_and_a_dimension():
    good = result(VisualizationType.GROUPED_BAR, [
        {"DIMENSION": "A", "SERIES_1": 10, "SERIES_2": -2},
        {"DIMENSION": "B", "SERIES_1": 4, "SERIES_2": 3},
    ])
    bad = result(VisualizationType.GROUPED_BAR, [
        {"DIMENSION": "A", "SERIES_1": 10},
    ])
    assert visualization_result_is_usable(good)
    assert not visualization_result_is_usable(bad)


def test_histogram_kpi_and_table_use_type_specific_output_contracts():
    assert visualization_result_is_usable(result(VisualizationType.HISTOGRAM, [{"VALUE": 1}, {"VALUE": 2}]))
    assert visualization_result_is_usable(result(VisualizationType.KPI, [{"VALUE": 42}]))
    assert visualization_result_is_usable(result(VisualizationType.TABLE, [{"SOURCE_COLUMN": "x"}]))


def test_empty_failed_and_quality_rejected_results_do_not_count_as_delivered():
    assert not visualization_result_is_usable(result(VisualizationType.BAR, [], status="success"))
    assert not visualization_result_is_usable(result(VisualizationType.BAR, [{"DIMENSION": "A", "VALUE": 3}], status="failed"))
    assert not visualization_result_is_usable(result(VisualizationType.BAR, [{"DIMENSION": "A", "VALUE": 3}], quality="failed"))


def test_same_chart_failure_is_not_double_counted_across_result_and_stage_detail():
    from app.services.analytics.visualization_contract import (
        unique_visualization_failure_count, unique_stage_failure_details,
    )
    failed = VisualizationExecutionResult(
        title="Value by category", visualization_type=VisualizationType.BAR, status="failed",
        rows=[], error="SQL compilation failed", chart_id="stable-chart-id",
        source_table="FACT", source_fields=["CATEGORY", "VALUE"], aggregation="sum",
    )
    detail = {"kind": "chart_result", "chart_id": "stable-chart-id", "title": "Value by category", "error": "SQL compilation failed"}
    assert unique_visualization_failure_count([failed], [detail]) == 1
    assert unique_stage_failure_details([failed], [detail]) == []


def test_distinct_chart_failures_are_counted_separately():
    from app.services.analytics.visualization_contract import unique_visualization_failure_count
    first = VisualizationExecutionResult(title="A", visualization_type=VisualizationType.BAR, status="failed", rows=[], chart_id="a", error="failed")
    second = VisualizationExecutionResult(title="B", visualization_type=VisualizationType.LINE, status="failed", rows=[], chart_id="b", error="failed")
    assert unique_visualization_failure_count([first, second], []) == 2
