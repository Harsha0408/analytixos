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
from app.artifacts.kpi_catalog import (
    KPICatalog,
    KPIDefinition,
    KPIStatus,
)
from app.artifacts.kpi_capability import (
    KPICapability,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.artifacts.semantic_model import (
    SemanticModel,
)
from app.services.cortex.cortex_semantic_reasoner import (
    CortexSemanticReasoner,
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


def kpi_catalog():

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
                confidence=0.96,
                computable=True,
            )
        ]
    )


class FakeCursor:

    def __init__(self, response):

        self.response = response
        self.executed = None

    def execute(self, sql, params):

        self.executed = (
            sql,
            params,
        )

    def fetchone(self):

        return (
            self.response,
        )

    def close(self):

        pass


class FakeConnection:

    def __init__(self, response):

        self.cursor_instance = FakeCursor(
            response
        )

    def cursor(self):

        return self.cursor_instance


def semantic_response():

    return {
        "structured_output": {
            "name": "restaurant_analytics",
            "description": (
                "Semantic model for restaurant "
                "and customer review analytics."
            ),
            "entities": [
                {
                    "name": "restaurant",
                    "table": "restaurant",
                    "dimensions": [
                        {
                            "name": "restaurant_id",
                            "column": "restaurant_id",
                        },
                        {
                            "name": "restaurant_name",
                            "column": "name",
                        },
                    ],
                },
                {
                    "name": "review",
                    "table": "review",
                    "dimensions": [
                        {
                            "name": "review_id",
                            "column": "review_id",
                        },
                        {
                            "name": "restaurant_id",
                            "column": "restaurant_id",
                        },
                    ],
                },
            ],
            "metrics": [
                {
                    "name": "average_review_rating",
                    "description": (
                        "Average rating across customer reviews."
                    ),
                    "expression": "AVG(review.rating)",
                }
            ],
            "relationships": [
                {
                    "left_entity": "restaurant",
                    "right_entity": "review",
                    "join_expression": (
                        "restaurant.restaurant_id = "
                        "review.restaurant_id"
                    ),
                }
            ],
        }
    }


def test_reasoner_returns_semantic_model():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            semantic_response()
        )
    )

    result = reasoner.infer_semantic_model(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
        kpi_catalog(),
    )

    assert isinstance(
        result,
        SemanticModel,
    )

    assert result.name == (
        "restaurant_analytics"
    )

    assert len(result.entities) == 2
    assert len(result.metrics) == 1
    assert len(result.relationships) == 1


def test_reasoner_preserves_semantic_entities():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            semantic_response()
        )
    )

    result = reasoner.infer_semantic_model(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
        kpi_catalog(),
    )

    restaurant = result.entities[0]

    assert restaurant.name == "restaurant"
    assert restaurant.table == "restaurant"

    assert (
        restaurant.dimensions[0].column
        == "restaurant_id"
    )

    assert (
        restaurant.dimensions[1].column
        == "name"
    )


def test_reasoner_preserves_metrics():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            semantic_response()
        )
    )

    result = reasoner.infer_semantic_model(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
        kpi_catalog(),
    )

    metric = result.metrics[0]

    assert (
        metric.name
        == "average_review_rating"
    )

    assert (
        metric.expression
        == "AVG(review.rating)"
    )


def test_reasoner_preserves_relationships():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            semantic_response()
        )
    )

    result = reasoner.infer_semantic_model(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
        kpi_catalog(),
    )

    relationship = (
        result.relationships[0]
    )

    assert (
        relationship.left_entity
        == "restaurant"
    )

    assert (
        relationship.right_entity
        == "review"
    )

    assert (
        "restaurant.restaurant_id"
        in relationship.join_expression
    )

    assert (
        "review.restaurant_id"
        in relationship.join_expression
    )


def test_reasoner_uses_structured_response():

    connection = FakeConnection(
        semantic_response()
    )

    reasoner = CortexSemanticReasoner(
        connection
    )

    reasoner.infer_semantic_model(
        business_ontology(),
        entity_blueprint(),
        mart_plan(),
        kpi_catalog(),
    )

    executed = (
        connection.cursor_instance.executed
    )

    assert executed is not None

    sql, params = executed

    assert "AI_COMPLETE" in sql
    assert "response_format" in sql
    assert params[0] == "claude-sonnet-4-6"


def test_reasoner_rejects_missing_ontology():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            semantic_response()
        )
    )

    with pytest.raises(ValueError):

        reasoner.infer_semantic_model(
            None,
            entity_blueprint(),
            mart_plan(),
            kpi_catalog(),
        )


def test_reasoner_rejects_invalid_response():

    reasoner = CortexSemanticReasoner(
        FakeConnection(
            {
                "unexpected": "value"
            }
        )
    )

    with pytest.raises(ValueError):

        reasoner.infer_semantic_model(
            business_ontology(),
            entity_blueprint(),
            mart_plan(),
            kpi_catalog(),
        )