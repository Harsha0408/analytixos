import pytest

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.services.cortex.cortex_kpi_reasoner import (
    CortexKPIReasoner,
)


def business_ontology():
    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="restaurant",
                description="Restaurant business entity.",
                confidence=0.99,
            ),
            BusinessConcept(
                name="customer review",
                description="Customer feedback.",
                confidence=0.98,
            ),
        ],
        processes=[
            BusinessProcess(
                name="review submission",
                description="Customers submit reviews.",
                involved_entities=[
                    "restaurant",
                    "customer review",
                ],
                confidence=0.96,
            )
        ],
    )


def entity_blueprint():
    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["restaurant_id"],
                confidence=0.99,
            ),
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["review_id"],
                confidence=0.98,
            ),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="restaurant",
                target_entity="review",
                relationship_type=RelationshipType.ONE_TO_MANY,
                confidence=0.97,
            )
        ],
    )


def mart_plan():
    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="restaurant",
                object_type=MartObjectType.TABLE,
                source_table="restaurants",
                columns=[
                    MartColumn(
                        name="restaurant_id",
                        source_column="restaurant_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="name",
                        source_column="name",
                        data_type="TEXT",
                        nullable=True,
                    ),
                ],
                primary_keys=["restaurant_id"],
                confidence=0.99,
            ),
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="reviews",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="review_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="restaurant_id",
                        source_column="restaurant_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["review_id"],
                confidence=0.98,
            ),
        ],
        relationships=[
            MartRelationship(
                source_object="restaurant",
                target_object="review",
                relationship_type="one_to_many",
                source_key=["restaurant_id"],
                target_key=["restaurant_id"],
                confidence=0.97,
            )
        ],
    )


class FakeCursor:

    def __init__(self, response):
        self.response = response
        self.executed = None

    def execute(self, sql, params):
        self.executed = (sql, params)

    def fetchone(self):
        return (self.response,)

    def close(self):
        pass


class FakeConnection:

    def __init__(self, response):
        self.cursor_instance = FakeCursor(response)

    def cursor(self):
        return self.cursor_instance


def test_reasoner_returns_kpi_catalog():

    response = {
        "structured_output": {
            "kpis": [
                {
                    "name": "average_review_rating",
                    "description": (
                        "Average rating across customer reviews."
                    ),
                    "formula": "AVG(review.rating)",
                    "required_fields": [
                        "review.rating"
                    ],
                    "capability": "avg",
                    "status": "candidate",
                    "confidence": 0.96,
                    "computable": True,
                }
            ]
        }
    }

    reasoner = CortexKPIReasoner(
        FakeConnection(response)
    )

    result = reasoner.infer_kpi_catalog(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
    )

    assert len(result.kpis) == 1
    assert (
        result.kpis[0].name
        == "average_review_rating"
    )
    assert result.kpis[0].computable is True


def test_reasoner_uses_structured_response():

    response = {
        "structured_output": {
            "kpis": [
                {
                    "name": "review_volume",
                    "description": (
                        "Number of customer reviews."
                    ),
                    "formula": "COUNT(review.review_id)",
                    "required_fields": [
                        "review.review_id"
                    ],
                    "capability": "count",
                    "status": "candidate",
                    "confidence": 0.94,
                    "computable": True,
                }
            ]
        }
    }

    connection = FakeConnection(response)

    reasoner = CortexKPIReasoner(connection)

    reasoner.infer_kpi_catalog(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
    )

    executed = (
        connection.cursor_instance.executed
    )

    assert executed is not None

    sql, params = executed

    assert "AI_COMPLETE" in sql
    assert "response_format => PARSE_JSON(%s)" in sql
    assert "model_parameters => PARSE_JSON(%s)" in sql
    assert "return_error_details => TRUE" in sql
    assert params[0] == "claude-sonnet-4-6"
    model_parameters = __import__("json").loads(params[2])
    assert model_parameters == {"temperature": 0, "max_tokens": 4096}
    assert __import__("json").loads(params[3])["type"] == "json"


def test_reasoner_recovers_from_invalid_response_with_schema_grounded_candidates():
    response = {"unexpected": "value"}
    reasoner = CortexKPIReasoner(FakeConnection(response))

    catalog = reasoner.infer_kpi_catalog(
        business_ontology(), entity_blueprint(), mart_plan(),
    )

    assert catalog.kpis
    assert reasoner.last_discovery_diagnostics["fallback_used"] is True
    assert reasoner.last_discovery_diagnostics["mode"] == "deterministic_schema_fallback"
    assert all(kpi.required_fields for kpi in catalog.kpis)


def test_cortex_execution_retries_transient_failures_with_bounded_backoff(monkeypatch):
    from types import SimpleNamespace

    class FlakyGateway:
        def __init__(self):
            self.calls = 0

        def execute(self, sql, *, params, allowed_statement_types):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("request timed out")
            return SimpleNamespace(rows=[('{"candidates": []}',)])

    sleeps = []
    monkeypatch.setenv("KPI_CORTEX_EXECUTION_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("KPI_CORTEX_RETRY_BASE_SECONDS", "0")
    monkeypatch.setenv("KPI_CORTEX_RETRY_MAX_SECONDS", "0")
    monkeypatch.setattr("app.services.cortex.cortex_kpi_reasoner.time.sleep", lambda seconds: sleeps.append(seconds))
    gateway = FlakyGateway()
    reasoner = CortexKPIReasoner(connection=object(), gateway=gateway)

    response = reasoner._execute_cortex(
        prompt="return a JSON contract", response_format={"type": "json"}, max_tokens=128,
        request_name="test_transient_retry",
    )

    assert response == '{"candidates": []}'
    assert gateway.calls == 2
    assert sleeps == [0]
    assert [item["status"] for item in reasoner.last_discovery_diagnostics["execution_attempts"]] == [
        "retryable_failure", "success",
    ]


def test_cortex_execution_does_not_retry_privilege_failures(monkeypatch):
    class ForbiddenGateway:
        calls = 0

        def execute(self, sql, *, params, allowed_statement_types):
            self.calls += 1
            raise RuntimeError("SQL access control error: insufficient privileges")

    monkeypatch.setenv("KPI_CORTEX_EXECUTION_MAX_ATTEMPTS", "4")
    gateway = ForbiddenGateway()
    reasoner = CortexKPIReasoner(connection=object(), gateway=gateway)
    with pytest.raises(RuntimeError, match="after 1 attempt"):
        reasoner._execute_cortex(
            prompt="return a JSON contract", response_format=None, max_tokens=128,
            request_name="test_permission_failure",
        )
    assert gateway.calls == 1
    assert len(reasoner.last_discovery_diagnostics["execution_attempts"]) == 1


def test_infer_kpi_catalog_uses_the_exact_caller_evidence_payload(monkeypatch):
    from app.artifacts.kpi_capability import KPICapability
    from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus

    reasoner = CortexKPIReasoner(connection=None)
    supplied_evidence = {
        "business_concepts": [{"name": "custom-evidence-marker"}],
        "business_processes": [], "entities": [], "relationships": [],
        "mart_objects": [{"name": "Fact", "columns": [{"name": "amount", "data_type": "NUMBER"}]}],
    }
    observed = {}

    def no_rebuild(**kwargs):
        raise AssertionError("the supplied evidence payload should be reused, not rebuilt")

    def discover(*, evidence, capability_assessment=None):
        observed["evidence"] = evidence
        reasoner.last_discovery_diagnostics.update({"mode": "cortex", "fallback_used": False})
        return [{"name": "Average amount", "description": "Mean amount", "capability": "avg",
                 "primary_field": "Fact.amount", "group_by": []}]

    def enrich(*, candidate, evidence):
        observed["enrichment_evidence"] = evidence
        return KPIDefinition(
            name="Average amount", description="Mean amount", formula="AVG(Fact.amount)",
            required_fields=["Fact.amount"], capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE, confidence=0.9, computable=True,
        )

    monkeypatch.setattr(reasoner, "_build_compact_evidence", no_rebuild)
    monkeypatch.setattr(reasoner, "_discover_candidates", discover)
    monkeypatch.setattr(reasoner, "_enrich_candidate", enrich)
    catalog = reasoner.infer_kpi_catalog(
        business_ontology=business_ontology(), entity_blueprint=entity_blueprint(), mart_plan=mart_plan(),
        evidence_payload=supplied_evidence,
    )

    assert catalog.kpis[0].name == "Average amount"
    assert observed["evidence"] is supplied_evidence
    assert observed["enrichment_evidence"] is supplied_evidence
    assert reasoner.last_discovery_diagnostics["evidence_fingerprint"]
