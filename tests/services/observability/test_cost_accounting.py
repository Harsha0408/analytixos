from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.observability.cost_accounting import (
    CostLedger,
    CostTrackingGateway,
    cost_run_context,
    cost_stage_context,
)
from scripts.cost_accounting_reconciler import reconcile_run_cost


class DummyResult:
    def __init__(self, query_id="QID_12345678", duration_ms=23.0, rowcount=1, rows=None):
        self.query_id = query_id
        self.duration_ms = duration_ms
        self.rowcount = rowcount
        self.rows = rows or [(1,)]
        self.columns = ["VALUE"]


class DummyGateway:
    def __init__(self, result=None, error=None):
        self.result = result or DummyResult()
        self.error = error
        self.calls = []

    def execute(self, sql, *args, **kwargs):
        self.calls.append((sql, args, kwargs))
        if self.error:
            raise self.error
        return self.result


class ReconcileCursor:
    def __init__(self):
        self.query = ""
        self.params = ()
        self.closed = False

    def execute(self, query, params=()):
        self.query = query
        self.params = params

    def fetchall(self):
        if "QUERY_ATTRIBUTION_HISTORY" in self.query:
            return [("QID_12345678", 0.25, 0.01), ("QID_87654321", 0.10, 0.00)]
        if "CORTEX_AI_FUNCTIONS_USAGE_HISTORY" in self.query:
            return [("QID_87654321", 0.15)]
        return []

    def close(self):
        self.closed = True


class ReconcileConnection:
    def __init__(self):
        self.cursors = []

    def cursor(self):
        cursor = ReconcileCursor()
        self.cursors.append(cursor)
        return cursor


def test_tracking_gateway_is_transparent_and_does_not_persist_sql(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    base = DummyGateway()
    tracked = CostTrackingGateway(base, ledger=ledger)
    sql = "SELECT sensitive_column FROM private_table WHERE id = %s"
    params = ("secret-value",)

    with cost_run_context("run-1", ledger=ledger):
        with cost_stage_context("kpi_execution"):
            result = tracked.execute(sql, params=params, allowed_tables={"DB.SCHEMA.TABLE"})

    assert result is base.result
    assert base.calls == [(sql, (), {"params": params, "allowed_tables": {"DB.SCHEMA.TABLE"}})]
    events = ledger.read_events("run-1")
    query = next(event for event in events if event["event"] == "query_observed")
    assert query["query_id"] == "QID_12345678"
    assert query["stage"] == "kpi_execution"
    assert query["operation"] == "sql"
    assert query["status"] == "success"
    raw = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert sql not in raw
    assert "secret-value" not in raw


def test_tracking_gateway_preserves_original_exception(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    original = RuntimeError("query failed")
    tracked = CostTrackingGateway(DummyGateway(error=original), ledger=ledger, run_id="run-2")

    with pytest.raises(RuntimeError) as raised:
        tracked.execute("SELECT 1")

    assert raised.value is original
    query = ledger.query_events("run-2")[0]
    assert query["status"] == "failed"
    assert query["query_id"] is None


def test_gateway_classifies_cortex_without_persisting_prompt_sql(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    tracked = CostTrackingGateway(DummyGateway(DummyResult("QID_87654321")), ledger=ledger, run_id="run-ai")
    tracked.execute("SELECT AI_COMPLETE(%s, %s)", params=("model-name", "private prompt"))
    query = ledger.query_events("run-ai")[0]
    assert query["operation"] == "cortex_ai"
    raw = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert "private prompt" not in raw
    assert "AI_COMPLETE" not in raw


def test_summary_marks_estimate_as_approximate_and_writes_run_artifact(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    tracked = CostTrackingGateway(DummyGateway(DummyResult(duration_ms=3600_000)), ledger=ledger, run_id="run-estimate")
    tracked.execute("SELECT 1")

    report = ledger.summarize("run-estimate", credit_price_usd=3.0, warehouse_credits_per_hour=2.0)
    assert report["estimated_warehouse_compute_credits"] == pytest.approx(2.0)
    assert report["estimated_warehouse_compute_cost_usd"] == pytest.approx(6.0)
    assert report["reconciliation_status"] == "not_reconciled"
    assert "rough estimate" in report["estimate_method"]
    assert (tmp_path / "runs" / "run-estimate" / "cost.json").exists()


def test_reconcile_uses_query_ids_and_computes_total_credits(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    ledger.record("query_observed", run_id="run-cost", query_id="QID_12345678", operation="sql", status="success", duration_ms=10)
    ledger.record("query_observed", run_id="run-cost", query_id="QID_87654321", operation="cortex_ai", status="success", duration_ms=10)
    connection = ReconcileConnection()

    result = reconcile_run_cost(connection, "run-cost", ledger=ledger, credit_price_usd=4.0, min_reconciliation_age_hours=0)

    assert result["reconciliation_status"] == "reconciled"
    assert result["warehouse_compute_credits"] == pytest.approx(0.35)
    assert result["query_acceleration_credits"] == pytest.approx(0.01)
    assert result["cortex_ai_credits"] == pytest.approx(0.15)
    assert result["total_snowflake_credits"] == pytest.approx(0.51)
    assert result["total_snowflake_cost_usd"] == pytest.approx(2.04)
    assert all(cursor.closed for cursor in connection.cursors)
    assert (tmp_path / "runs" / "run-cost" / "cost_reconciliation.json").exists()
    summary = ledger.summarize("run-cost", credit_price_usd=4.0)
    assert summary["actual_cost"]["total_snowflake_credits"] == pytest.approx(0.51)


def test_no_query_ids_are_not_misreported_as_zero_cost(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    result = reconcile_run_cost(object(), "run-empty", ledger=ledger)
    assert result["reconciliation_status"] == "no_tracked_query_ids"
    assert result["total_snowflake_credits"] is None
    assert result["total_snowflake_cost_usd"] is None


def test_ledger_recovers_from_invalid_json_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text("not-json\n" + json.dumps({"run_id": "run-1", "event": "run_started"}) + "\n", encoding="utf-8")
    events = CostLedger(path, tmp_path / "runs").read_events()
    assert len(events) == 1
    assert events[0]["run_id"] == "run-1"


def test_untracked_query_id_prevents_false_full_reconciliation(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    ledger.record("query_observed", run_id="run-missing-id", query_id="QID_12345678", operation="sql", status="success", duration_ms=10)
    ledger.record("query_observed", run_id="run-missing-id", query_id=None, operation="sql", status="failed", duration_ms=10)
    result = reconcile_run_cost(
        ReconcileConnection(), "run-missing-id", ledger=ledger, credit_price_usd=4.0, min_reconciliation_age_hours=0
    )
    assert result["reconciliation_status"] == "partial_or_unavailable_attribution"
    assert result["query_events_without_query_id"] == 1
    assert result["total_snowflake_credits"] is None
    assert result["total_snowflake_cost_usd"] is None


class UnknownAttributionCursor(ReconcileCursor):
    def fetchall(self):
        if "QUERY_ATTRIBUTION_HISTORY" in self.query:
            return [("QID_12345678", None, None), ("QID_87654321", 0.10, 0.0)]
        if "CORTEX_AI_FUNCTIONS_USAGE_HISTORY" in self.query:
            return [("QID_87654321", None)]
        return []


class UnknownAttributionConnection(ReconcileConnection):
    def cursor(self):
        cursor = UnknownAttributionCursor()
        self.cursors.append(cursor)
        return cursor


def test_null_account_usage_attribution_is_not_coerced_to_zero_cost(tmp_path):
    ledger = CostLedger(tmp_path / "ledger.jsonl", tmp_path / "runs")
    ledger.record("query_observed", run_id="run-null-credit", query_id="QID_12345678", operation="sql", status="success", duration_ms=10)
    ledger.record("query_observed", run_id="run-null-credit", query_id="QID_87654321", operation="cortex_ai", status="success", duration_ms=10)
    result = reconcile_run_cost(
        UnknownAttributionConnection(), "run-null-credit", ledger=ledger, credit_price_usd=4.0,
        min_reconciliation_age_hours=0,
    )
    assert result["reconciliation_status"] == "partial_or_unavailable_attribution"
    assert result["unknown_compute_attribution_query_ids"] == ["QID_12345678"]
    assert result["unknown_cortex_credit_query_ids"] == ["QID_87654321"]
    assert result["warehouse_compute_credits"] is None
    assert result["cortex_ai_credits"] is None
    assert result["total_snowflake_credits"] is None
    assert result["total_snowflake_cost_usd"] is None
