import pytest

from pydantic import ValidationError

from app.artifacts.product_definition import (
    ProductDefinition,
    ProductType,
)


def test_product_definition_creation():

    product = ProductDefinition(
        name="restaurant_analytics",
        description=(
            "Analytical product for restaurant "
            "performance."
        ),
        product_type=ProductType.DASHBOARD,
        semantic_model_name="restaurant_semantic_model",
        exposed_metrics=[
            "average_review_rating",
            "review_volume",
        ],
        status="ready",
    )

    assert (
        product.name
        == "restaurant_analytics"
    )

    assert (
        product.product_type
        == ProductType.DASHBOARD
    )

    assert (
        product.semantic_model_name
        == "restaurant_semantic_model"
    )

    assert len(product.exposed_metrics) == 2


def test_product_definition_requires_metrics():

    with pytest.raises(ValidationError):

        ProductDefinition(
            name="restaurant_analytics",
            description="Test product.",
            product_type=ProductType.DASHBOARD,
            semantic_model_name="semantic_model",
            exposed_metrics=[],
            status="ready",
        )


def test_product_definition_rejects_extra_fields():

    with pytest.raises(ValidationError):

        ProductDefinition(
            name="restaurant_analytics",
            description="Test product.",
            product_type=ProductType.DASHBOARD,
            semantic_model_name="semantic_model",
            exposed_metrics=[
                "review_volume"
            ],
            status="ready",
            unexpected_field="bad",
        )


def test_product_types_are_supported():

    assert ProductType.DASHBOARD.value == "dashboard"
    assert ProductType.API.value == "api"
    assert (
        ProductType.SEMANTIC_APP.value
        == "semantic_app"
    )