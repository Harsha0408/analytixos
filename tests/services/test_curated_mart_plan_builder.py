import pytest

from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.services.curated_mart_plan_builder import (
    CuratedMartPlanBuilder,
)


def make_mart_plan():
    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="REVIEWS",
                columns=[
                    MartColumn(
                        name="REVIEW_ID",
                        source_column="REVIEW_ID",
                        data_type="VARCHAR",
                        nullable=False,
                    ),
                    MartColumn(
                        name="RATING",
                        source_column="RATING",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["REVIEW_ID"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def test_build_creates_physical_source_and_target():
    builder = CuratedMartPlanBuilder()

    plan = builder.build(
        mart_plan=make_mart_plan(),
        project_id="project_test",
        batch_id="BATCH_001",
        database="AUTO_ANALYTICS_DB",
        bronze_schema="BRONZE",
    )

    assert len(plan.objects) == 1

    obj = plan.objects[0]

    assert obj.logical_name == "review"

    assert obj.source_database == "AUTO_ANALYTICS_DB"
    assert obj.source_schema == "BRONZE"
    assert obj.source_table == (
        "PROJECT_TEST_REVIEWS_BATCH_001"
    )

    assert obj.target_database == "AUTO_ANALYTICS_DB"
    assert obj.target_schema == "CURATED"
    assert obj.target_table == "PROJECT_TEST_REVIEW"

    assert obj.columns == [
        "REVIEW_ID",
        "RATING",
    ]


def test_build_preserves_all_mart_objects():
    mart_plan = MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="customer",
                object_type=MartObjectType.TABLE,
                source_table="CUSTOMERS",
                columns=[
                    MartColumn(
                        name="CUSTOMER_ID",
                        source_column="CUSTOMER_ID",
                        data_type="VARCHAR",
                        nullable=False,
                    )
                ],
                primary_keys=["CUSTOMER_ID"],
                confidence=0.99,
            ),
            MartObject(
                name="order",
                object_type=MartObjectType.TABLE,
                source_table="ORDERS",
                columns=[
                    MartColumn(
                        name="ORDER_ID",
                        source_column="ORDER_ID",
                        data_type="VARCHAR",
                        nullable=False,
                    )
                ],
                primary_keys=["ORDER_ID"],
                confidence=0.98,
            ),
        ],
        relationships=[],
    )

    builder = CuratedMartPlanBuilder()

    plan = builder.build(
        mart_plan=mart_plan,
        project_id="project_test",
        batch_id="BATCH_002",
        database="AUTO_ANALYTICS_DB",
        bronze_schema="BRONZE",
    )

    assert len(plan.objects) == 2

    assert plan.objects[0].source_table == (
        "PROJECT_TEST_CUSTOMERS_BATCH_002"
    )

    assert plan.objects[0].target_table == "PROJECT_TEST_CUSTOMER"

    assert plan.objects[1].source_table == (
        "PROJECT_TEST_ORDERS_BATCH_002"
    )

    assert plan.objects[1].target_table == "PROJECT_TEST_ORDER"


def test_build_is_project_isolated():
    builder = CuratedMartPlanBuilder()

    plan_a = builder.build(
        mart_plan=make_mart_plan(),
        project_id="project_a",
        batch_id="BATCH_001",
        database="AUTO_ANALYTICS_DB",
        bronze_schema="BRONZE",
    )

    plan_b = builder.build(
        mart_plan=make_mart_plan(),
        project_id="project_b",
        batch_id="BATCH_001",
        database="AUTO_ANALYTICS_DB",
        bronze_schema="BRONZE",
    )

    assert plan_a.objects[0].source_table == (
        "PROJECT_A_REVIEWS_BATCH_001"
    )

    assert plan_b.objects[0].source_table == (
        "PROJECT_B_REVIEWS_BATCH_001"
    )

    assert (
        plan_a.objects[0].source_table
        != plan_b.objects[0].source_table
    )


def test_build_requires_mart_plan():
    builder = CuratedMartPlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            mart_plan=None,
            project_id="project_test",
            batch_id="BATCH_001",
            database="AUTO_ANALYTICS_DB",
            bronze_schema="BRONZE",
        )


def test_build_requires_project_id():
    builder = CuratedMartPlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            mart_plan=make_mart_plan(),
            project_id="",
            batch_id="BATCH_001",
            database="AUTO_ANALYTICS_DB",
            bronze_schema="BRONZE",
        )


def test_build_requires_batch_id():
    builder = CuratedMartPlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            mart_plan=make_mart_plan(),
            project_id="project_test",
            batch_id="",
            database="AUTO_ANALYTICS_DB",
            bronze_schema="BRONZE",
        )


def test_build_requires_database():
    builder = CuratedMartPlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            mart_plan=make_mart_plan(),
            project_id="project_test",
            batch_id="BATCH_001",
            database="",
            bronze_schema="BRONZE",
        )


def test_build_requires_bronze_schema():
    builder = CuratedMartPlanBuilder()

    with pytest.raises(ValueError):
        builder.build(
            mart_plan=make_mart_plan(),
            project_id="project_test",
            batch_id="BATCH_001",
            database="AUTO_ANALYTICS_DB",
            bronze_schema="",
        )