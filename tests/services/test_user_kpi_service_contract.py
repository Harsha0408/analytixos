from app.services.kpi.user_kpi import UserKPIService
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, prompt, schema, max_tokens=1000):
        self.calls.append((prompt, schema, max_tokens))
        return {"value": self.response}


def service_with_client(response):
    service = UserKPIService.__new__(UserKPIService)
    service.client = FakeClient(response)
    return service


def test_user_kpi_intent_parser_returns_structured_domain_agnostic_intent():
    intent = {
        "business_question": "How much did each customer spend?",
        "measure_concept": "spend",
        "aggregation": "sum",
        "dimensions": ["customer"],
        "filters": [],
        "time_grain": None,
    }
    service = service_with_client(intent)
    parsed = service.parse_intent("spend by customer")
    assert parsed == intent
    assert service.client.calls
    assert "USER REQUEST" in service.client.calls[0][0]


def test_user_kpi_intent_parser_rejects_non_structured_response():
    service = service_with_client("not-json")
    try:
        service.parse_intent("customer churn")
    except ValueError as exc:
        assert "invalid JSON" in str(exc)
    else:
        raise AssertionError("invalid model response should be rejected")


def test_user_kpi_existing_lookup_handles_missing_catalog():
    service = UserKPIService.__new__(UserKPIService)
    assert service.find_existing("customer churn", None) is None


def test_existing_kpi_lookup_does_not_match_a_different_aggregation_by_substring():
    count_kpi = KPIDefinition(
        name="Failed Transaction Count", description="Number of failed transactions.",
        formula="COUNT(Transaction.transaction_id)", required_fields=["Transaction.transaction_id"],
        capability=KPICapability.COUNT, status=KPIStatus.CANDIDATE, confidence=0.9, computable=True,
    )
    amount_kpi = KPIDefinition(
        name="Failed Transaction Amount", description="Total amount for failed transactions.",
        formula="SUM(Transaction.amount)", required_fields=["Transaction.amount"],
        capability=KPICapability.SUM, status=KPIStatus.CANDIDATE, confidence=0.9, computable=True,
    )
    service = UserKPIService.__new__(UserKPIService)
    catalog = KPICatalog(kpis=[count_kpi, amount_kpi])
    assert service.find_existing("failed transaction amount", catalog).name == "Failed Transaction Amount"
    assert service.find_existing("failed transaction", catalog) is None


class Dumpable:
    def model_dump(self, mode="json"):
        return {}


def test_invalid_cortex_business_label_capability_is_inferred_from_explicit_formula():
    response = {
        "name": "Total Disputes",
        "description": "Count each dispute once.",
        "formula": "COUNT(dispute_id)",
        "required_fields": ["Dispute.dispute_id"],
        "entity": "Dispute",
        "related_entities": [],
        "dimensions": [],
        "analytical_type": "descriptive",
        "diagnostic_dimensions": [],
        "group_by": [],
        # Simulates Cortex incorrectly putting a KPI label in the capability field.
        "capability": "Dispute Filing",
        "confidence": 0.9,
    }
    service = service_with_client(response)

    generated = service.generate(
        "total disputes",
        business_ontology=Dumpable(),
        entity_blueprint=Dumpable(),
        mart_plan=Dumpable(),
    )

    assert generated.capability == KPICapability.COUNT
    schema = service.client.calls[0][1]
    assert schema["properties"]["capability"]["enum"] == [item.value for item in KPICapability]


def test_invalid_capability_without_supported_formula_fails_closed():
    try:
        UserKPIService._resolve_capability("Dispute Filing", "DISPUTE FILING")
    except ValueError as exc:
        assert "unsupported KPI capability" in str(exc)
    else:
        raise AssertionError("unsupported capability without formula evidence must fail closed")


def test_capability_resolver_supports_conditional_sum_as_execution_operation():
    from app.services.kpi.user_kpi import UserKPIService
    from app.artifacts.kpi_capability import KPICapability
    resolved = UserKPIService._resolve_capability(
        "business_label", "SUM_IF(order.amount, order.status = 'FAILED')"
    )
    assert resolved == KPICapability.CONDITIONAL_SUM
