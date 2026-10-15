from app.artifacts.visualization import VisualizationPlan, VisualizationPlanItem, VisualizationType
from app.services.analytics.visualization_executor import VisualizationExecutor


def item(kind, *, x="dimension", y="measure", aggregation="sum"):
    return VisualizationPlanItem(
        title="test chart", visualization_type=kind,
        database="DB", schema_name="SCHEMA", table="FACT",
        x_column=x, y_column=y, aggregation=aggregation,
        reason="test reason",
    )


def test_visualization_executor_compiles_general_chart_catalog():
    executor = VisualizationExecutor(connection=object())
    assert "DATE_TRUNC" in executor.compile_sql(item(VisualizationType.AREA))
    pie_sql = executor.compile_sql(item(VisualizationType.PIE))
    assert "GROUP BY 1" in pie_sql
    assert "ORDER BY 2 DESC" in pie_sql
    assert "ORDER BY VALUE DESC" not in pie_sql
    assert "LIMIT" in executor.compile_sql(item(VisualizationType.SCATTER, aggregation="none"))
    assert 'SELECT "dimension", "measure"' in executor.compile_sql(item(VisualizationType.TABLE))
    assert "COUNT(DISTINCT" in executor.compile_sql(item(VisualizationType.KPI, aggregation="count_distinct", x=None))


def test_visualization_executor_records_success_and_failure_diagnostics():
    class Result:
        rows = [("A", 2), ("B", 3)]
        columns = ["DIMENSION", "VALUE"]
        query_id = "query-1"

    class Gateway:
        def execute(self, sql, **kwargs):
            if '"BAD"' in sql:
                error = ValueError("invalid identifier")
                error.query_id = "query-bad"
                raise error
            return Result()

    plan = VisualizationPlan(items=[
        item(VisualizationType.BAR),
        item(VisualizationType.BAR, x="BAD"),
    ])
    results = VisualizationExecutor(connection=object(), gateway=Gateway()).execute(plan)
    assert results[0].status == "success" and results[0].query_id == "query-1"
    assert results[0].quality_status == "passed"
    assert results[1].status == "failed" and results[1].query_id == "query-bad"
    assert results[1].sql and results[1].error == "invalid identifier"
