from types import SimpleNamespace

from app.artifacts.visualization import VisualizationPlan, VisualizationPlanItem, VisualizationType
from app.services.analytics.visualization_executor import VisualizationExecutor


class NeverCalledGateway:
    def __init__(self):
        self.calls = 0
    def execute(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("A semantically mismatched chart must not execute SQL")


class FakeGateway:
    def __init__(self, columns, rows):
        self.columns = columns
        self.rows = rows
        self.calls = 0
    def execute(self, *args, **kwargs):
        self.calls += 1
        return SimpleNamespace(columns=self.columns, rows=self.rows, query_id="q-result-schema", rowcount=len(self.rows), duration_ms=1.0)


def _item(**overrides):
    values = dict(
        title="Daily dispute exposure trend", visualization_type=VisualizationType.LINE,
        database="DB", schema_name="SCHEMA", table="DISPUTES",
        x_column="DISPUTE_DATE", y_column="DISPUTE_COUNT", aggregation="sum",
        grain="day", reason="Daily trend of financial exposure", priority=5,
    )
    values.update(overrides)
    return VisualizationPlanItem(**values)


def test_semantic_mismatch_stops_before_snowflake_query():
    gateway = NeverCalledGateway()
    result = VisualizationExecutor(object(), gateway=gateway).execute(VisualizationPlan(items=[_item()]))[0]
    assert gateway.calls == 0
    assert result.status == "failed"
    assert result.failure_phase == "semantic_contract"
    assert result.semantic_contract_status == "failed"
    assert "financial exposure" in result.error


def test_executed_result_schema_must_match_visualization_contract():
    gateway = FakeGateway(columns=["WRONG_COLUMN"], rows=[(123,), (456,)])
    item = _item(title="Daily dispute count", y_column="DISPUTE_COUNT", aggregation="count", visualization_type=VisualizationType.BAR, reason="Compare dispute count by channel", x_column="CHANNEL")
    # Query compilation is allowed, but mismatched returned columns invalidate the chart.
    result = VisualizationExecutor(object(), gateway=gateway).execute(VisualizationPlan(items=[item]))[0]
    assert gateway.calls == 1
    assert result.status == "failed"
    assert result.failure_phase == "result_contract"
    assert result.semantic_contract_status == "failed"
    assert "query schema" in (result.error or "").casefold() or "result contract" in (result.error or "").casefold()


def test_correct_financial_chart_executes_and_records_contract_metadata():
    gateway = FakeGateway(columns=["DIMENSION", "VALUE"], rows=[("2026-01-01", 100), ("2026-01-02", 200), ("2026-01-03", 300), ("2026-01-04", 400)])
    item = _item(y_column="TOTAL_DISPUTED_AMOUNT", aggregation="sum")
    result = VisualizationExecutor(object(), gateway=gateway).execute(VisualizationPlan(items=[item]))[0]
    assert result.status == "success"
    assert result.semantic_contract_status == "passed"
    assert result.result_schema == ["DIMENSION", "VALUE"]
    assert result.row_count == 4


def test_grouped_bar_compiles_and_executes_multiple_compatible_measure_series():
    gateway = FakeGateway(
        columns=["DIMENSION", "SERIES_1", "SERIES_2"],
        rows=[("A", 120.0, 24.0), ("B", 80.0, -5.0)],
    )
    item = _item(
        title="Gross Amount and Net Amount by Region",
        visualization_type=VisualizationType.GROUPED_BAR,
        x_column="REGION", y_column="GROSS_AMOUNT",
        y_columns=["GROSS_AMOUNT", "NET_AMOUNT"],
        aggregation="sum", series_aggregations=["sum", "sum"],
        reason="Compare compatible monetary measures by an observed category.",
    )
    result = VisualizationExecutor(object(), gateway=gateway).execute(VisualizationPlan(items=[item]))[0]
    assert gateway.calls == 1
    assert result.status == "success"
    assert result.visualization_type == VisualizationType.GROUPED_BAR
    assert result.y_columns == ["GROSS_AMOUNT", "NET_AMOUNT"]
    assert result.result_schema == ["DIMENSION", "SERIES_1", "SERIES_2"]
    assert 'SUM("GROSS_AMOUNT") AS SERIES_1' in result.sql
    assert 'SUM("NET_AMOUNT") AS SERIES_2' in result.sql
