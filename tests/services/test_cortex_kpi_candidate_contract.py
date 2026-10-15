import pytest

from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner


def test_candidate_prompt_declares_required_candidates_envelope():
    reasoner = CortexKPIReasoner(connection=None)

    prompt = reasoner._build_candidate_prompt(
        evidence={"mart_objects": [{"name": "ExampleObject", "columns": ["metric_value"]}]}
    )
    schema = reasoner._candidate_schema()

    assert 'root MUST contain exactly one key named "candidates"' in prompt
    assert '"candidates"' in prompt
    assert schema["schema"]["required"] == ["candidates"]
    assert "Return a flat object" not in prompt


def test_missing_candidates_json_contract_uses_fast_schema_fallback(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    calls = []
    responses = [
        {
            "error": (
                'json mode output validation error: '
                'root level "candidates" value is required'
            )
        },
        {
            "candidates": [
                {
                    "name": "Record count",
                    "description": "Count of records in an evidenced object.",
                    "capability": "count",
                    "primary_field": "ExampleObject.record_id",
                    "group_by": [],
                }
            ]
        },
    ]

    def fake_execute(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(reasoner, "_execute_cortex", fake_execute)
    candidates = reasoner._discover_candidates(
        evidence={"mart_objects": [{"name": "ExampleObject", "columns": ["record_id"]}]}
    )

    assert len(candidates) == 1
    assert candidates[0]["primary_field"] == "ExampleObject.record_id"
    assert len(calls) == 1, "a schema-contract failure should avoid another serial Cortex call when fallback evidence exists"
    assert calls[0]["request_name"] == "candidate_discovery"
    assert calls[0]["response_format"] is not None
    assert reasoner.last_discovery_diagnostics["fallback_used"] is True
    assert reasoner.last_discovery_diagnostics["fallback_strategy"] == "fast_schema_fallback_after_contract_error"


def test_unrelated_cortex_error_does_not_trigger_retry(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    calls = []

    def fake_execute(**kwargs):
        calls.append(kwargs)
        return {"error": "SQL access control error: insufficient privileges"}

    monkeypatch.setattr(reasoner, "_execute_cortex", fake_execute)

    with pytest.raises(ValueError, match="insufficient privileges"):
        reasoner._discover_candidates(evidence={"mart_objects": []})

    assert len(calls) == 1


def test_candidate_prompt_prefers_simple_aggregates_and_uses_complex_sql_only_when_needed():
    reasoner = CortexKPIReasoner(connection=None)
    prompt = reasoner._build_candidate_prompt(
        evidence={"mart_objects": [{"name": "ExampleObject", "columns": ["metric_value"]}]}
    )
    assert "ordinary aggregates" in prompt
    assert "Do NOT introduce window functions" in prompt
    assert "only when the analytical question genuinely requires" in prompt
    assert "Use Cortex AI text functions when profiled narrative fields" in prompt



def test_missing_candidates_contract_uses_schema_grounded_fallback_without_retry(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    calls = []
    responses = [
        {"error": 'json mode output validation error: root level "candidates" value is required'},
        {"error": 'json mode output validation error: root level "candidates" value is required'},
    ]

    def fake_execute(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(reasoner, "_execute_cortex", fake_execute)
    candidates = reasoner._discover_candidates(evidence={
        "mart_objects": [{
            "name": "ObservedObject",
            "primary_keys": ["record_key"],
            "columns": [{"name": "record_key", "data_type": "VARCHAR", "nullable": False}],
        }]
    })

    assert candidates
    assert candidates[0]["primary_field"] == "ObservedObject.record_key"
    assert candidates[0]["capability"] == "count_distinct"
    assert reasoner.last_discovery_diagnostics["fallback_used"] is True
    assert reasoner.last_discovery_diagnostics["mode"] == "deterministic_schema_fallback"
    assert len(calls) == 1
    assert calls[0]["response_format"] is not None


def test_operational_error_on_first_attempt_is_not_hidden_by_schema_fallback(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    calls = []
    def fail_operationally(**kwargs):
        calls.append(kwargs)
        return {"error": "SQL access control error: insufficient privileges"}
    monkeypatch.setattr(reasoner, "_execute_cortex", fail_operationally)

    with pytest.raises(ValueError, match="insufficient privileges"):
        reasoner._discover_candidates(evidence={
            "mart_objects": [{"name": "ObservedObject", "primary_keys": ["id"],
                              "columns": [{"name": "id", "data_type": "NUMBER", "nullable": False}]}]
        })
    assert len(calls) == 1


@pytest.mark.parametrize("payload", [
    {"value": '{"candidates": []}'},
    {"structured_output": '{"candidates": []}'},
    {"value": {"structured_output": {"raw_message": '{"candidates": []}'}}},
])
def test_candidate_parser_accepts_nested_json_envelopes(payload):
    parsed = CortexKPIReasoner._parse_response(payload)
    assert parsed == {"candidates": []}


def test_invalid_json_candidate_response_uses_fast_schema_fallback(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    calls = []
    responses = [
        'Cortex choices.messages contains invalid JSON',
        {"candidates": [{
            "name": "Total amount", "description": "Sum the observed amount field.",
            "capability": "sum", "primary_field": "Orders.amount", "group_by": [],
        }]},
    ]

    def fake_execute(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(reasoner, "_execute_cortex", fake_execute)
    result = reasoner._discover_candidates(evidence={"mart_objects": [{"name": "Orders", "columns": ["amount"]}]})
    assert len(result) == 1
    assert len(calls) == 1
    assert reasoner.last_discovery_diagnostics["fallback_used"] is True


def test_enrichment_contract_failure_gets_one_unconstrained_retry(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    reasoner.last_discovery_diagnostics = {"attempt_events": [], "execution_attempts": []}
    calls = []
    responses = [
        "{not valid json",
        {"kpi": {
            "name": "Total amount", "description": "Sum the observed amount field.",
            "formula": "SUM(Orders.amount)", "required_fields": ["Orders.amount"],
            "group_by": [], "capability": "sum", "status": "candidate",
            "confidence": 0.9, "computable": True,
        }},
    ]

    def fake_execute(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(reasoner, "_execute_cortex", fake_execute)
    result = reasoner._enrich_candidate(
        candidate={"name": "Total amount", "description": "Sum amount", "capability": "sum", "primary_field": "Orders.amount", "required_fields": ["Orders.amount"], "group_by": []},
        evidence={"mart_objects": [{"name": "Orders", "columns": ["amount"]}]},
    )
    assert result["name"] == "Total amount"
    assert len(calls) == 2
    assert calls[0]["response_format"] is not None
    assert calls[1]["response_format"] is None
    assert reasoner.last_discovery_diagnostics["attempt_events"][-1]["status"] == "success"


def test_window_candidate_preserves_order_and_partition_fields_as_dependencies():
    reasoner = CortexKPIReasoner(connection=None)
    candidate = reasoner._normalize_candidate({
        "name": "Previous amount", "description": "Previous transaction amount.",
        "capability": "window", "primary_field": "Transactions.amount",
        "required_fields": ["Transactions.amount"], "group_by": [],
        "window_function": "lag", "partition_by": ["Transactions.customer_id"],
        "order_by": ["Transactions.transaction_date"], "order_directions": ["asc"],
        "window_offset": 1,
    }, allowed_capabilities=("window",))
    assert candidate is not None
    assert set(candidate["required_fields"]) == {
        "Transactions.amount", "Transactions.customer_id", "Transactions.transaction_date",
    }


def test_text_ai_candidate_schema_requires_explicit_operation():
    schema = CortexKPIReasoner._candidate_schema(("text_ai",))["schema"]
    item_schema = schema["properties"]["candidates"]["items"]
    assert "text_ai_operation" in item_schema["required"]
    assert set(item_schema["properties"]["text_ai_operation"]["enum"]) == {
        "sentiment", "classification", "translation", "extraction", "summarization", "generation",
    }


def test_text_ai_candidate_preserves_operation_parameters_through_enrichment(monkeypatch):
    reasoner = CortexKPIReasoner(connection=None)
    reasoner.last_discovery_diagnostics = {"attempt_events": [], "execution_attempts": []}
    candidate = {
        "name": "Translate feedback",
        "description": "Translate observed feedback to a configured target language.",
        "capability": "text_ai",
        "primary_field": "Feedback.body",
        "required_fields": ["Feedback.body"],
        "group_by": [],
        "text_ai_operation": "translation",
        "source_language": "en",
        "target_language": "fr",
        "text_prompt": None,
        "extraction_schema": None,
    }
    monkeypatch.setattr(reasoner, "_execute_cortex", lambda **kwargs: {"kpi": {
        "name": "Translate feedback",
        "description": "Translate observed feedback to a configured target language.",
        "formula": "AI_TRANSLATE(Feedback.body)",
        "required_fields": ["Feedback.body"],
        "group_by": [], "capability": "text_ai", "status": "candidate",
        "confidence": 0.9, "computable": True,
    }})
    enriched = reasoner._enrich_candidate(candidate=candidate, evidence={"mart_objects": []})
    assert enriched["text_ai_operation"] == "translation"
    assert enriched["source_language"] == "en"
    assert enriched["target_language"] == "fr"
