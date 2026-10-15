import pytest

from app.services.merge_plan_builder import (
    MergePlanBuilder,
)


def test_build_merge_plan():

    builder = MergePlanBuilder()

    plan = builder.build(
        target_table="CUSTOMERS",
        source_table="CUSTOMERS_BATCH_002",
        business_keys=["CUSTOMER_ID"],
        columns=[
            "CUSTOMER_ID",
            "NAME",
            "CITY",
            "ROW_HASH",
        ],
    )

    assert plan.target_table == "CUSTOMERS"
    assert plan.source_table == "CUSTOMERS_BATCH_002"

    assert plan.business_keys == [
        "CUSTOMER_ID"
    ]

    assert plan.columns == [
        "CUSTOMER_ID",
        "NAME",
        "CITY",
        "ROW_HASH",
    ]

    assert plan.hash_column == "ROW_HASH"


def test_build_merge_plan_supports_composite_business_keys():

    builder = MergePlanBuilder()

    plan = builder.build(
        target_table="ORDER_ITEMS",
        source_table="ORDER_ITEMS_BATCH_002",
        business_keys=[
            "ORDER_ID",
            "PRODUCT_ID",
        ],
        columns=[
            "ORDER_ID",
            "PRODUCT_ID",
            "QUANTITY",
            "ROW_HASH",
        ],
    )

    assert plan.business_keys == [
        "ORDER_ID",
        "PRODUCT_ID",
    ]


def test_missing_business_key_rejected():

    builder = MergePlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            target_table="CUSTOMERS",
            source_table="CUSTOMERS_BATCH_002",
            business_keys=["CUSTOMER_ID"],
            columns=[
                "NAME",
                "CITY",
                "ROW_HASH",
            ],
        )


def test_missing_hash_column_rejected():

    builder = MergePlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            target_table="CUSTOMERS",
            source_table="CUSTOMERS_BATCH_002",
            business_keys=["CUSTOMER_ID"],
            columns=[
                "CUSTOMER_ID",
                "NAME",
                "CITY",
            ],
        )


def test_empty_business_keys_rejected():

    builder = MergePlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            target_table="CUSTOMERS",
            source_table="CUSTOMERS_BATCH_002",
            business_keys=[],
            columns=[
                "CUSTOMER_ID",
                "NAME",
                "ROW_HASH",
            ],
        )