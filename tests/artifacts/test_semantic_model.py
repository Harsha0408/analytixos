import pytest
from pydantic import ValidationError

from app.artifacts.semantic_model import (
    SemanticDimension,
    SemanticEntity,
    SemanticMetric,
    SemanticModel,
    SemanticRelationship,
)


def valid_entity():
    return SemanticEntity(
        name="customer",
        table="CURATED_DB.GOLD.CUSTOMER",
        dimensions=[
            SemanticDimension(
                name="customer_id",
                column="customer_id",
            )
        ],
    )


def valid_metric():
    return SemanticMetric(
        name="revenue",
        description="Total customer revenue.",
        expression="SUM(revenue)",
    )


def valid_relationship():
    return SemanticRelationship(
        left_entity="customer",
        right_entity="order",
        join_expression="customer.customer_id = order.customer_id",
    )


def valid_model():
    return SemanticModel(
        name="customer_intelligence",
        description="Governed customer intelligence semantic model.",
        entities=[valid_entity()],
        metrics=[valid_metric()],
        relationships=[valid_relationship()],
    )


def test_valid_semantic_model():
    model = valid_model()

    assert model.name == "customer_intelligence"
    assert len(model.entities) == 1
    assert len(model.metrics) == 1


def test_empty_entities_rejected():
    with pytest.raises(ValidationError):
        SemanticModel(
            name="model",
            description="Semantic model.",
            entities=[],
            metrics=[valid_metric()],
            relationships=[],
        )


def test_empty_metrics_rejected():
    with pytest.raises(ValidationError):
        SemanticModel(
            name="model",
            description="Semantic model.",
            entities=[valid_entity()],
            metrics=[],
            relationships=[],
        )


def test_empty_dimension_name_rejected():
    with pytest.raises(ValidationError):
        SemanticDimension(
            name="",
            column="customer_id",
        )


def test_empty_table_name_rejected():
    with pytest.raises(ValidationError):
        SemanticEntity(
            name="customer",
            table="",
            dimensions=[],
        )


def test_empty_metric_expression_rejected():
    with pytest.raises(ValidationError):
        SemanticMetric(
            name="revenue",
            description="Revenue.",
            expression="",
        )


def test_empty_join_expression_rejected():
    with pytest.raises(ValidationError):
        SemanticRelationship(
            left_entity="customer",
            right_entity="order",
            join_expression="",
        )


def test_empty_model_name_rejected():
    with pytest.raises(ValidationError):
        SemanticModel(
            name="",
            description="Semantic model.",
            entities=[valid_entity()],
            metrics=[valid_metric()],
            relationships=[],
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        SemanticMetric(
            name="revenue",
            description="Revenue.",
            expression="SUM(revenue)",
            hallucinated_field="bad",
        )


def test_multiple_dimensions_supported():
    entity = SemanticEntity(
        name="customer",
        table="CURATED_DB.GOLD.CUSTOMER",
        dimensions=[
            SemanticDimension(name="customer_id", column="customer_id"),
            SemanticDimension(name="country", column="country"),
            SemanticDimension(name="segment", column="segment"),
        ],
    )

    assert len(entity.dimensions) == 3


def test_multiple_metrics_supported():
    model = SemanticModel(
        name="customer_intelligence",
        description="Semantic model.",
        entities=[valid_entity()],
        metrics=[
            valid_metric(),
            SemanticMetric(
                name="order_count",
                description="Number of orders.",
                expression="COUNT(order_id)",
            ),
        ],
        relationships=[],
    )

    assert len(model.metrics) == 2


def test_multiple_relationships_supported():
    model = SemanticModel(
        name="customer_intelligence",
        description="Semantic model.",
        entities=[valid_entity()],
        metrics=[valid_metric()],
        relationships=[
            valid_relationship(),
            SemanticRelationship(
                left_entity="order",
                right_entity="payment",
                join_expression="order.order_id = payment.order_id",
            ),
        ],
    )

    assert len(model.relationships) == 2


def test_empty_relationships_allowed():
    model = SemanticModel(
        name="standalone_model",
        description="Semantic model without relationships.",
        entities=[valid_entity()],
        metrics=[valid_metric()],
        relationships=[],
    )

    assert model.relationships == []
