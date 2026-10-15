from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.visualization import VisualizationExecutionResult, VisualizationPlanItem, VisualizationType
from app.services.observability.result_provenance import (
    attach_kpi_result_provenance,
    attach_visualization_result_provenance,
)


def _definition():
    return KPIDefinition(
        name="Total Amount", description="Sum of observed amounts", formula="SUM(orders.amount)",
        required_fields=["orders.amount"], capability=KPICapability.SUM,
        status=KPIStatus.APPROVED, confidence=0.99, computable=True,
    )


def test_kpi_result_provenance_binds_run_approval_definition_and_result():
    definition = _definition()
    result = KPIExecutionResult(
        kpi_name=definition.name, status=KPIExecutionStatus.SUCCESS,
        value=123.5, sql='SELECT SUM("amount") FROM "DB"."CURATED"."ORDERS"',
        query_id="sfqid-1", result_schema=["TOTAL_AMOUNT"],
    )
    traced = attach_kpi_result_provenance(result, run_id="run-abc", definition=definition, approved=True)
    assert traced.run_id == "run-abc"
    assert traced.approval_status == "approved"
    assert traced.definition_fingerprint
    assert traced.result_fingerprint
    assert result.run_id is None  # helper returns an immutable copy


def test_changed_kpi_result_changes_result_fingerprint():
    definition = _definition()
    base = KPIExecutionResult(
        kpi_name=definition.name, status=KPIExecutionStatus.SUCCESS,
        value=123.5, sql="SELECT 123.5", query_id="q1",
    )
    first = attach_kpi_result_provenance(base, run_id="run-abc", definition=definition)
    second = attach_kpi_result_provenance(base.model_copy(update={"value": 456.0}), run_id="run-abc", definition=definition)
    assert first.definition_fingerprint == second.definition_fingerprint
    assert first.result_fingerprint != second.result_fingerprint


def test_visualization_provenance_binds_exact_plan_and_result():
    plan = VisualizationPlanItem(
        title="Amount by Month", visualization_type=VisualizationType.LINE,
        database="DB", schema_name="CURATED", table="ORDERS",
        x_column="ORDER_MONTH", y_column="AMOUNT", aggregation="sum",
        reason="Observed date and amount fields support a monthly trend.", chart_id="chart-1",
    )
    result = VisualizationExecutionResult(
        title=plan.title, visualization_type=plan.visualization_type, status="success",
        rows=[{"ORDER_MONTH": "2026-01", "AMOUNT": 25}], sql="SELECT ...", query_id="q2",
        quality_status="passed", chart_id=plan.chart_id, row_count=1,
        result_schema=["ORDER_MONTH", "AMOUNT"],
    )
    traced = attach_visualization_result_provenance(result, run_id="run-abc", plan_item=plan)
    assert traced.run_id == "run-abc"
    assert traced.plan_fingerprint
    assert traced.result_fingerprint
