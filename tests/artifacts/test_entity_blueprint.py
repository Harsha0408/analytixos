import pytest
from pydantic import ValidationError

from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
)


def customer_entity():
    return EntityDefinition(
        name="customer",
        source_table="customers",
        entity_type="customer",
        primary_keys=["customer_id"],
        confidence=0.97,
    )


def order_entity():
    return EntityDefinition(
        name="order",
        source_table="orders",
        entity_type="order",
        primary_keys=["order_id"],
        confidence=0.95,
    )


def test_valid_entity_blueprint():
    blueprint = EntityBlueprint(
        entities=[
            customer_entity(),
            order_entity(),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="customer",
                target_entity="order",
                relationship_type=RelationshipType.ONE_TO_MANY,
                confidence=0.94,
            )
        ],
    )

    assert len(blueprint.entities) == 2
    assert (
        blueprint.relationships[0].relationship_type
        == RelationshipType.ONE_TO_MANY
    )


def test_empty_entities_rejected():
    with pytest.raises(ValidationError):
        EntityBlueprint(
            entities=[],
            relationships=[],
        )


def test_empty_entity_name_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="",
            source_table="customers",
            entity_type="customer",
            primary_keys=["customer_id"],
            confidence=0.9,
        )


def test_empty_source_table_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="",
            entity_type="customer",
            primary_keys=["customer_id"],
            confidence=0.9,
        )


def test_empty_entity_type_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="customers",
            entity_type="",
            primary_keys=["customer_id"],
            confidence=0.9,
        )


def test_empty_primary_keys_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="customers",
            entity_type="customer",
            primary_keys=[],
            confidence=0.9,
        )


def test_invalid_confidence_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="customers",
            entity_type="customer",
            primary_keys=["customer_id"],
            confidence=1.5,
        )


def test_negative_confidence_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="customers",
            entity_type="customer",
            primary_keys=["customer_id"],
            confidence=-0.1,
        )


def test_invalid_relationship_type_rejected():
    with pytest.raises(ValidationError):
        RelationshipDefinition(
            source_entity="customer",
            target_entity="order",
            relationship_type="invalid",
            confidence=0.9,
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        EntityDefinition(
            name="customer",
            source_table="customers",
            entity_type="customer",
            primary_keys=["customer_id"],
            confidence=0.9,
            hallucinated_field="bad",
        )


def test_composite_primary_key_supported():
    entity = EntityDefinition(
        name="order_item",
        source_table="order_items",
        entity_type="order_item",
        primary_keys=[
            "order_id",
            "product_id",
        ],
        confidence=0.88,
    )

    assert len(entity.primary_keys) == 2


def test_zero_confidence_allowed():
    entity = EntityDefinition(
        name="unknown_entity",
        source_table="unknown_table",
        entity_type="unknown",
        primary_keys=["id"],
        confidence=0.0,
    )

    assert entity.confidence == 0.0


def test_confidence_boundary_allowed():
    entity = EntityDefinition(
        name="customer",
        source_table="customers",
        entity_type="customer",
        primary_keys=["customer_id"],
        confidence=1.0,
    )

    assert entity.confidence == 1.0


def test_arbitrary_domain_entity_type_supported():
    entity = EntityDefinition(
        name="restaurant",
        source_table="restaurants",
        entity_type="restaurant",
        primary_keys=["restaurant_id"],
        confidence=0.99,
    )

    assert entity.entity_type == "restaurant"


def test_non_ecommerce_entity_type_supported():
    entity = EntityDefinition(
        name="reservation",
        source_table="reservations",
        entity_type="reservation",
        primary_keys=["reservation_id"],
        confidence=0.98,
    )

    assert entity.entity_type == "reservation"


def test_multiple_arbitrary_domain_entities_supported():
    blueprint = EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["restaurant_id"],
                confidence=0.99,
            ),
            EntityDefinition(
                name="reservation",
                source_table="reservations",
                entity_type="reservation",
                primary_keys=["reservation_id"],
                confidence=0.98,
            ),
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["review_id"],
                confidence=0.97,
            ),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="restaurant",
                target_entity="reservation",
                relationship_type=RelationshipType.ONE_TO_MANY,
                confidence=0.96,
            ),
            RelationshipDefinition(
                source_entity="restaurant",
                target_entity="review",
                relationship_type=RelationshipType.ONE_TO_MANY,
                confidence=0.95,
            ),
        ],
    )

    assert len(blueprint.entities) == 3
    assert len(blueprint.relationships) == 2
    assert blueprint.entities[0].entity_type == "restaurant"