import pytest
from pydantic import ValidationError

from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)


def valid_column():
    return MartColumn(
        name="restaurant_id",
        source_column="restaurant_id",
        data_type="NUMBER",
        nullable=False,
    )


def valid_object():
    return MartObject(
        name="restaurant",
        object_type=MartObjectType.TABLE,
        source_table="RESTAURANTS_BATCH_001",
        columns=[valid_column()],
        primary_keys=["restaurant_id"],
        confidence=0.99,
    )


def valid_relationship():
    return MartRelationship(
        source_object="restaurant",
        target_object="review",
        relationship_type="one_to_many",
        source_key=["restaurant_id"],
        target_key=["restaurant_id"],
        confidence=0.95,
    )


def valid_plan():
    return MartPlan(
        schema_name="CURATED",
        objects=[valid_object()],
        relationships=[valid_relationship()],
    )


def test_valid_mart_plan():
    plan = valid_plan()

    assert plan.schema_name == "CURATED"
    assert len(plan.objects) == 1
    assert len(plan.relationships) == 1


def test_empty_objects_rejected():
    with pytest.raises(ValidationError):
        MartPlan(
            schema_name="CURATED",
            objects=[],
            relationships=[],
        )


def test_empty_schema_name_rejected():
    with pytest.raises(ValidationError):
        MartPlan(
            schema_name="",
            objects=[valid_object()],
            relationships=[],
        )


def test_empty_object_name_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=0.9,
        )


def test_empty_source_table_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=0.9,
        )


def test_empty_columns_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[],
            primary_keys=["restaurant_id"],
            confidence=0.9,
        )


def test_empty_primary_keys_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=[],
            confidence=0.9,
        )


def test_invalid_object_type_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type="invalid",
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=0.9,
        )


def test_invalid_confidence_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=1.5,
        )


def test_negative_confidence_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=-0.1,
        )


def test_empty_relationship_keys_rejected():
    with pytest.raises(ValidationError):
        MartRelationship(
            source_object="restaurant",
            target_object="review",
            relationship_type="one_to_many",
            source_key=[],
            target_key=["restaurant_id"],
            confidence=0.95,
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        MartObject(
            name="restaurant",
            object_type=MartObjectType.TABLE,
            source_table="restaurants",
            columns=[valid_column()],
            primary_keys=["restaurant_id"],
            confidence=0.9,
            hallucinated_field="bad",
        )


def test_composite_primary_key_supported():
    obj = MartObject(
        name="order_item",
        object_type=MartObjectType.TABLE,
        source_table="order_items",
        columns=[
            MartColumn(
                name="order_id",
                source_column="order_id",
                data_type="NUMBER",
                nullable=False,
            ),
            MartColumn(
                name="product_id",
                source_column="product_id",
                data_type="NUMBER",
                nullable=False,
            ),
        ],
        primary_keys=["order_id", "product_id"],
        confidence=0.88,
    )

    assert len(obj.primary_keys) == 2


def test_zero_confidence_allowed():
    obj = MartObject(
        name="unknown",
        object_type=MartObjectType.TABLE,
        source_table="unknown_table",
        columns=[valid_column()],
        primary_keys=["restaurant_id"],
        confidence=0.0,
    )

    assert obj.confidence == 0.0


def test_confidence_boundary_allowed():
    obj = MartObject(
        name="restaurant",
        object_type=MartObjectType.TABLE,
        source_table="restaurants",
        columns=[valid_column()],
        primary_keys=["restaurant_id"],
        confidence=1.0,
    )

    assert obj.confidence == 1.0


def test_unknown_relationship_field_rejected():
    with pytest.raises(ValidationError):
        MartRelationship(
            source_object="restaurant",
            target_object="review",
            relationship_type="one_to_many",
            source_key=["restaurant_id"],
            target_key=["restaurant_id"],
            confidence=0.95,
            hallucinated_field="bad",
        )
