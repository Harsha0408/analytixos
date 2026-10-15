from __future__ import annotations

from types import SimpleNamespace

from app.artifacts.data_preparation import DataPreparationReport
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.analytics.kpi_reconciliation import build_kpi_reconciliation_report


def _definition(name: str) -> KPIDefinition:
    return KPIDefinition(
        name=name,
        description="Sum of a numeric field for reconciliation testing.",
        formula="SUM(Events.amount)",
        required_fields=["Events.amount"],
        entity="Events",
        capability=KPICapability.SUM,
        status=KPIStatus.APPROVED,
        confidence=0.95,
        computable=True,
        metric_type="currency",
    )


def _result(name: str, value: int) -> KPIExecutionResult:
    return KPIExecutionResult(
        kpi_name=name,
        status=KPIExecutionStatus.SUCCESS,
        value=value,
        sql='SELECT SUM("Events"."amount") AS "value" FROM "events"',
        query_id=f"query-{name.lower().replace(' ', '-')}",
        definition_fingerprint=f"definition-{name}",
        result_fingerprint=f"result-{name}",
        run_id="run-123",
        approval_status="approved",
        formula="SUM(Events.amount)",
        capability="sum",
    )


def _state(results):
    source_profile = SourceProfile(
        source_type="csv",
        tables=[TableProfile(
            name="events.csv",
            row_count=3,
            columns=[ColumnProfile(name="amount", data_type="NUMBER", nullable=False, null_count=0, distinct_count=3)],
        )],
    )
    prep_report = DataPreparationReport(
        tables_processed=1,
        rows_processed=3,
        rows_after_cleaning=3,
        source_audit_summary={
            "events.csv": {
                "rows": 3,
                "numeric_summaries": [{
                    "column": "amount", "non_null_count": 3,
                    "sum": "60", "average": "20", "minimum": "10", "maximum": "30",
                }],
            },
        },
    )
    definitions = [_definition(result.kpi_name) for result in results]
    return SimpleNamespace(
        correlation_id="run-123",
        workflow_run=None,
        data_preparation_report=prep_report,
        raw_source_profile=source_profile,
        source_profile=None,
        mart_plan=MartPlan(
            schema_name="CURATED",
            objects=[MartObject(
                name="Events",
                physical_name="FACT_EVENTS",
                object_type=MartObjectType.TABLE,
                source_table="events.csv",
                columns=[MartColumn(name="amount", source_column="amount", data_type="NUMBER", nullable=False)],
                primary_keys=["event_id"],
                confidence=0.99,
            )],
            relationships=[],
        ),
        kpi_catalog=SimpleNamespace(kpis=definitions),
        kpi_execution_results=results,
    )


def test_source_reconciliation_matches_independent_aggregate_control():
    report = build_kpi_reconciliation_report(_state([_result("Total Amount", 60)]))
    assert report["counts"] == {"matched": 1, "mismatch": 0, "not_comparable": 0}
    row = report["results"][0]
    assert row["expected_source_value"] == "60"
    assert row["actual_value"] == 60
    assert row["delta"] == "0"
    assert row["source_table"] == "events.csv"


def test_source_reconciliation_flags_arithmetic_mismatch_without_claiming_root_cause():
    report = build_kpi_reconciliation_report(_state([_result("Total Amount", 62)]))
    assert report["counts"] == {"matched": 0, "mismatch": 1, "not_comparable": 0}
    row = report["results"][0]
    assert row["expected_source_value"] == "60"
    assert row["delta"] == "2"
    assert "transformations, filters, grain and joins" in row["reason"]


def test_source_reconciliation_refuses_to_guess_for_multi_field_formula():
    result = _result("Total Amount", 60)
    result.formula = "SUM(Events.amount) + SUM(Events.tax)"
    report = build_kpi_reconciliation_report(_state([result]))
    assert report["counts"] == {"matched": 0, "mismatch": 0, "not_comparable": 1}
