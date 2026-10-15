from types import SimpleNamespace

from app.artifacts.data_scope import DataScope
from app.services.natural_language_query import (
    NaturalLanguageQueryService,
    clear_natural_language_query_cache,
)


class ScopedState:
    def __init__(self, tenant_id="tenant-a", project_id="project-a", run_id="run-a"):
        self.data_scope = DataScope(tenant_id=tenant_id, project_id=project_id, dataset_ids=["dataset-a"])
        self.correlation_id = run_id
        self.kpi_execution_results = []
        self.semantic_model = SimpleNamespace(metrics=[])
        self.kpi_catalog = None
    def require_data_scope(self):
        return self.data_scope


def test_deterministic_narrative_fallback_uses_only_returned_result_metadata():
    fallback = NaturalLanguageQueryService._deterministic_summary(
        "Find the most expensive transaction",
        [{"TXN_ID": "T-01", "CHANNEL": "NEFT", "TOTAL_AMOUNT": 1250}],
        ["TXN_ID", "CHANNEL", "TOTAL_AMOUNT"],
    )
    assert "one result" in fallback
    assert "T-01" in fallback
    assert "1,250" in fallback
    assert "could not be verified" not in fallback
    assert "caused" not in fallback.casefold()


def test_deterministic_fallback_handles_empty_and_many_rows():
    empty = NaturalLanguageQueryService._deterministic_summary("Find outliers", [], ["ID"])
    assert "No matching records" in empty
    multiple = NaturalLanguageQueryService._deterministic_summary(
        "Compare values", [{"CHANNEL": "NEFT", "VALUE": 10}, {"CHANNEL": "UPI", "VALUE": 20}], ["CHANNEL", "VALUE"]
    )
    assert "2 rows" in multiple
    assert "CHANNEL, VALUE" in multiple


def test_short_lived_cache_is_scoped_and_returns_defensive_copies(monkeypatch):
    clear_natural_language_query_cache()
    monkeypatch.setenv("NL_QUERY_CACHE_TTL_SECONDS", "30")
    monkeypatch.setenv("ANALYTIXOS_COST_ACCOUNTING_ENABLED", "0")
    service = NaturalLanguageQueryService(None)
    calls = {"count": 0}
    def fake_answer(**kwargs):
        calls["count"] += 1
        return {"rows": [{"VALUE": 10}], "columns": ["VALUE"], "answer": "Grounded."}
    service._answer_uncached = fake_answer
    state = ScopedState()
    result1 = service.answer("Total value", state=state, database="DB", schema="SCHEMA")
    result1["rows"][0]["VALUE"] = 999
    result2 = service.answer("Total value", state=state, database="DB", schema="SCHEMA")
    assert calls["count"] == 1
    assert result2["rows"][0]["VALUE"] == 10
    service.answer("Total value", state=ScopedState(tenant_id="tenant-b"), database="DB", schema="SCHEMA")
    assert calls["count"] == 2
    clear_natural_language_query_cache()


def test_cache_is_not_used_without_explicit_tenant_project_and_run(monkeypatch):
    clear_natural_language_query_cache()
    monkeypatch.setenv("NL_QUERY_CACHE_TTL_SECONDS", "30")
    monkeypatch.setenv("ANALYTIXOS_COST_ACCOUNTING_ENABLED", "0")
    service = NaturalLanguageQueryService(None)
    calls = {"count": 0}
    service._answer_uncached = lambda **kwargs: calls.update(count=calls["count"] + 1) or {"rows": [], "columns": []}
    state = SimpleNamespace(correlation_id=None, require_data_scope=lambda: (_ for _ in ()).throw(ValueError("no scope")))
    service.answer("q", state=state)
    service.answer("q", state=state)
    assert calls["count"] == 2
    clear_natural_language_query_cache()


def test_query_shape_marks_aggregate_and_never_guesses_unknown_as_raw():
    grouped = NaturalLanguageQueryService._query_shape(
        "SELECT channel, SUM(amount) AS total_amount FROM transactions GROUP BY channel"
    )
    assert grouped["is_aggregated"] is True
    assert grouped["classification"] == "aggregated_query"
    row_level = NaturalLanguageQueryService._query_shape("SELECT txn_id, amount FROM transactions")
    assert row_level["is_aggregated"] in {False, None}
    assert row_level["classification"] in {"row_level_query", "unknown"}
    assert NaturalLanguageQueryService._query_shape(None)["is_aggregated"] is None
