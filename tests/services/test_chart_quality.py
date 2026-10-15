from app.artifacts.visualization import VisualizationType
from app.services.analytics.chart_quality import assess_executed_chart


def test_empty_chart_result_is_not_counted_as_success():
    chart, quality, reason = assess_executed_chart(VisualizationType.BAR, [])
    assert chart == VisualizationType.BAR
    assert quality == "failed"
    assert "zero rows" in reason.lower()


def test_sparse_timestamp_series_falls_back_to_category_comparison():
    rows = [
        {"DIMENSION": f"2026-01-0{day} 00:00:00", "VALUE": day * 10}
        for day in (1, 2, 3)
    ]
    chart, quality, reason = assess_executed_chart(VisualizationType.LINE, rows)
    assert chart == VisualizationType.BAR
    assert quality == "adjusted"
    assert "fewer than 4 distinct time points" in reason.lower()


def test_pie_with_many_categories_falls_back_to_bar():
    rows = [{"DIMENSION": f"Category {n}", "VALUE": n + 1} for n in range(10)]
    chart, quality, reason = assess_executed_chart(VisualizationType.PIE, rows)
    assert chart == VisualizationType.BAR
    assert quality == "adjusted"
    assert "readability limit" in reason.lower()


def test_pie_with_negative_values_falls_back_to_bar():
    rows = [{"DIMENSION": "A", "VALUE": 10}, {"DIMENSION": "B", "VALUE": -3}]
    chart, quality, reason = assess_executed_chart(VisualizationType.PIE, rows)
    assert chart == VisualizationType.BAR
    assert quality == "adjusted"
    assert "negative values" in reason.lower()


def test_invalid_dimension_value_shape_falls_back_to_table():
    rows = [{"RESULT": "A", "VALUE": 2}]
    chart, quality, reason = assess_executed_chart(VisualizationType.BAR, rows)
    assert chart == VisualizationType.TABLE
    assert quality == "adjusted"
    assert "expected dimension/value shape" in reason.lower()
