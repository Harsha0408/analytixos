import pytest

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
)
from app.artifacts.kpi_capability import (
    KPICapability,
)
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
    KPIStatus,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.artifacts.semantic_model import (
    SemanticModel,
)
from app.services.cortex.cortex_semantic_reasoner import (
    CortexSemanticReasoner,
)


# ==========================================================
# FAKE SNOWFLAKE CURSOR
# ==========================================================


class FakeCursor:

    def __init__(self, response):
        self.response = response
        self.executed_sql = None
        self.executed_params = None
        self.closed = False

    def execute(self, sql, params):
        self.executed_sql = sql
        self.executed_params = params

    def fetchone(self):
        return (self.response,)

    def close(self):
        self.closed = True


class FakeConnection:

    def __init__(self, response):
        self.cursor_instance = FakeCursor(
            response
        )

    def cursor(self):
        return self.cursor_instance


# ==========================================================
# BUSINESS ONTOLOGY
# ==========================================================


def make_business_ontology():

    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="review",
                description="Customer review.",
                confidence=0.99,
            )
        ],
        processes=[
            BusinessProcess(
                name="review_submission",
                description=(
                    "Customer submits a review."
                ),
                involved_entities=[
                    "review"
                ],
                confidence=0.95,
            )
        ],
    )


# ==========================================================
# ENTITY BLUEPRINT
# ==========================================================


def make_entity_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="customer_review",
                primary_keys=[
                    "review_id"
                ],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


# ==========================================================
# MART PLAN
# ==========================================================


def make_mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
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
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=[
                    "review_id"
                ],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


# ==========================================================
# KPI CATALOG
# ==========================================================


def make_kpi_catalog():

    return KPICatalog(
        kpis=[
            KPIDefinition(
                name="average_review_rating",
                description=(
                    "Average rating across customer reviews."
                ),
                formula="AVG(review.rating)",
                required_fields=[
                    "review.rating"
                ],
                capability=KPICapability.AVG,
                status=KPIStatus.APPROVED,
                confidence=0.98,
                computable=True,
            )
        ]
    )


# ==========================================================
# VALID CORTEX RESPONSE
# ==========================================================


def make_semantic_response():

    return {
        "structured_output": {
            "name": "review_analytics",
            "description": (
                "Semantic model for review analytics."
            ),
            "entities": [
                {
                    "name": "review",
                    "table": "review",
                    "dimensions": [
                        {
                            "name": "review_id",
                            "column": "review_id",
                        },
                        {
                            "name": "rating",
                            "column": "rating",
                        },
                    ],
                }
            ],
            "metrics": [
                {
                    "name": "average_review_rating",
                    "description": (
                        "Average customer review rating."
                    ),
                    "expression": (
                        "AVG(review.rating)"
                    ),
                }
            ],
            "relationships": [],
        }
    }


# ==========================================================
# VALID RESPONSE
# ==========================================================


def test_semantic_reasoner_returns_semantic_model():

    connection = FakeConnection(
        make_semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    result = reasoner.infer_semantic_model(
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )

    assert isinstance(
        result,
        SemanticModel,
    )

    assert (
        result.name
        == "review_analytics"
    )

    assert len(
        result.entities
    ) == 1

    assert (
        result.entities[0].name
        == "review"
    )

    assert (
        result.entities[0].table
        == "review"
    )

    assert len(
        result.entities[0].dimensions
    ) == 2

    assert len(
        result.metrics
    ) == 1

    assert (
        result.metrics[0].name
        == "average_review_rating"
    )

    assert (
        result.metrics[0].expression
        == "AVG(review.rating)"
    )


# ==========================================================
# CORTEX EXECUTION CONTRACT
# ==========================================================


def test_semantic_reasoner_executes_ai_complete():

    connection = FakeConnection(
        make_semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    reasoner.infer_semantic_model(
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )

    cursor = connection.cursor_instance

    assert cursor.executed_sql is not None

    assert (
        "AI_COMPLETE"
        in cursor.executed_sql
    )

    assert (
        cursor.executed_params
        is not None
    )

    assert (
        cursor.executed_params[0]
        == "claude-sonnet-4-6"
    )


# ==========================================================
# REQUIRED EVIDENCE IN PROMPT
# ==========================================================


def test_semantic_reasoner_prompt_contains_required_evidence():

    connection = FakeConnection(
        make_semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    reasoner.infer_semantic_model(
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )

    prompt = (
        connection
        .cursor_instance
        .executed_params[1]
    )

    assert (
        "BUSINESS ONTOLOGY"
        in prompt
    )

    assert (
        "ENTITY BLUEPRINT"
        in prompt
    )

    assert (
        "MART PLAN"
        in prompt
    )

    assert (
        "KPI CATALOG"
        in prompt
    )

    assert (
        "average_review_rating"
        in prompt
    )


# ==========================================================
# RESPONSE FORMAT CONTRACT
# ==========================================================


def test_semantic_reasoner_sends_response_format():

    connection = FakeConnection(
        make_semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    reasoner.infer_semantic_model(
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )

    params = (
        connection
        .cursor_instance
        .executed_params
    )

    response_format = params[3]

    assert (
        "name"
        in response_format
    )

    assert (
        "entities"
        in response_format
    )

    assert (
        "metrics"
        in response_format
    )

    assert (
        "relationships"
        in response_format
    )


# ==========================================================
# REQUIRED INPUT CONTRACTS
# ==========================================================


def test_semantic_reasoner_requires_business_ontology():

    reasoner = CortexSemanticReasoner(
        connection=None
    )

    with pytest.raises(
        ValueError,
        match="business ontology",
    ):
        reasoner.infer_semantic_model(
            business_ontology=None,
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


def test_semantic_reasoner_requires_entity_blueprint():

    reasoner = CortexSemanticReasoner(
        connection=None
    )

    with pytest.raises(
        ValueError,
        match="entity blueprint",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=None,
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


def test_semantic_reasoner_requires_mart_plan():

    reasoner = CortexSemanticReasoner(
        connection=None
    )

    with pytest.raises(
        ValueError,
        match="mart plan",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=None,
            kpi_catalog=make_kpi_catalog(),
        )


def test_semantic_reasoner_requires_kpi_catalog():

    reasoner = CortexSemanticReasoner(
        connection=None
    )

    with pytest.raises(
        ValueError,
        match="KPI catalog",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=None,
        )


# ==========================================================
# NO RESPONSE
# ==========================================================


def test_semantic_reasoner_rejects_missing_response():

    connection = FakeConnection(
        None
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="must be a dictionary|returned NULL",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )
# ==========================================================
# INVALID RESPONSE TYPE
# ==========================================================


def test_semantic_reasoner_rejects_non_dictionary_response():

    connection = FakeConnection(
        []
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="must be a dictionary|returned NULL",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


# ==========================================================
# MISSING STRUCTURED OUTPUT
# ==========================================================


def test_semantic_reasoner_rejects_missing_structured_output():

    connection = FakeConnection(
        {}
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="structured_output",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


# ==========================================================
# INVALID STRUCTURED OUTPUT
# ==========================================================


def test_semantic_reasoner_rejects_invalid_structured_output():

    connection = FakeConnection(
        {
            "structured_output": []
        }
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="structured output must be an object",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


# ==========================================================
# INVALID SEMANTIC MODEL
# ==========================================================


def test_semantic_reasoner_rejects_invalid_semantic_model():

    connection = FakeConnection(
        {
            "structured_output": {
                "name": "invalid"
            }
        }
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="Invalid semantic model",
    ):
        reasoner.infer_semantic_model(
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            mart_plan=make_mart_plan(),
            kpi_catalog=make_kpi_catalog(),
        )


# ==========================================================
# CURSOR CLEANUP
# ==========================================================


def test_semantic_reasoner_closes_cursor():

    connection = FakeConnection(
        make_semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection=connection
    )

    reasoner.infer_semantic_model(
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )

    assert (
        connection.cursor_instance.closed
        is True
    )