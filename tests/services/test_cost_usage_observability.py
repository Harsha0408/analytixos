import json

from app.services.observability.cost_accounting import CostLedger


def test_run_summary_attributes_queries_by_stage_and_marks_cost_unreconciled(tmp_path):
    ledger = CostLedger(path=tmp_path / "cost.jsonl", runs_dir=tmp_path / "runs")
    ledger.record("query_observed", run_id="run-1", stage="kpi_execution", query_id="q-1", operation="sql", statement_type="SELECT", status="success", duration_ms=240, rowcount=1)
    ledger.record("query_observed", run_id="run-1", stage="text_intelligence", query_id="q-2", operation="cortex_ai", statement_type="SELECT", status="success", duration_ms=500, rowcount=5)
    ledger.record("query_observed", run_id="run-1", stage="visualization", operation="sql", statement_type="SELECT", status="failed", duration_ms=100)
    summary = ledger.summarize("run-1")
    assert summary["query_count"] == 3
    assert summary["cortex_query_count"] == 1
    assert summary["stage_breakdown"]["kpi_execution"]["successful_queries"] == 1
    assert summary["stage_breakdown"]["visualization"]["failed_queries"] == 1
    assert summary["unreconciled_cost"]["status"] == "unreconciled"
    assert "not billed charges" in summary["unreconciled_cost"]["message"]
    written = tmp_path / "runs" / "run-1" / "cost.json"
    payload = json.loads(written.read_text())
    assert payload["query_count"] == 3
    assert payload["stage_breakdown"]["text_intelligence"]["cortex_queries"] == 1


def test_cortex_client_records_token_usage_when_service_returns_it(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from app.services.cortex.cortex_ai_client import CortexAIClient
    from app.services.observability.run_control import run_control_context, run_stage_context

    ledger_path = tmp_path / "usage.jsonl"
    monkeypatch.setenv("ANALYTIXOS_COST_LEDGER", str(ledger_path))
    monkeypatch.setenv("ANALYTIXOS_COST_ACCOUNTING_ENABLED", "1")
    class FakeGateway:
        def execute(self, *args, **kwargs):
            return SimpleNamespace(
                query_id="cortex-q-1", duration_ms=15.0,
                rows=[({"details": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}, "value": {"answer": "ok"}},)],
            )
    client = CortexAIClient(connection=object(), model="mock-model", gateway=FakeGateway())
    with run_control_context("run-cortex"):
        with run_stage_context("kpi_execution", progress=0.8):
            assert client.complete("safe prompt", {"type": "object", "properties": {"answer": {"type": "string"}}}) == {"answer": "ok"}
    records = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    usage = next(record for record in records if record["event"] == "cortex_usage_observed")
    assert usage["run_id"] == "run-cortex"
    assert usage["stage"] == "kpi_execution"
    assert usage["query_id"] == "cortex-q-1"
    assert usage["total_tokens"] == 18
