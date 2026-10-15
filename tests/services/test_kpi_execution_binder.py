import pytest

from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
    KPIExecutionStep,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.services.kpi.kpi_execution_binder import (
    KPIExecutionBinder,
)


def mart_plan():
    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="REVIEWS",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="REVIEW_ID",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="RATING",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["review_id"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def plan():
    return KPIExecutionPlan(
        kpi_name="average_rating",
        capability=KPIExecutionOperation.AVG,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.AVG,
                fields=["review.rating"],
            )
        ],
        formula="AVG(review.rating)",
        computable=True,
    )


def test_binds_logical_field():

    result = KPIExecutionBinder().bind(
        plan(),
        mart_plan(),
        "AUTO_ANALYTICS_DB",
        "CURATED",
    )

    binding = result.fields[0]

    assert binding.logical_field == "review.rating"
    assert binding.database == "AUTO_ANALYTICS_DB"
    assert binding.schema == "CURATED"
    assert binding.table == "review"
    assert binding.column == "rating"


def test_missing_object_rejected():

    execution_plan = KPIExecutionPlan(
        kpi_name="bad_kpi",
        capability=KPIExecutionOperation.AVG,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.AVG,
                fields=["customer.rating"],
            )
        ],
        formula="AVG(customer.rating)",
        computable=True,
    )

    with pytest.raises(ValueError) as exc:

        KPIExecutionBinder().bind(
            execution_plan,
            mart_plan(),
            "AUTO_ANALYTICS_DB",
            "CURATED",
        )

    assert "does not exist" in str(exc.value)


def test_missing_column_rejected():

    execution_plan = KPIExecutionPlan(
        kpi_name="bad_kpi",
        capability=KPIExecutionOperation.AVG,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.AVG,
                fields=["review.score"],
            )
        ],
        formula="AVG(review.score)",
        computable=True,
    )

    with pytest.raises(ValueError) as exc:

        KPIExecutionBinder().bind(
            execution_plan,
            mart_plan(),
            "AUTO_ANALYTICS_DB",
            "CURATED",
        )

    assert "does not exist" in str(exc.value)


def test_multiple_fields_are_bound():

    execution_plan = KPIExecutionPlan(
        kpi_name="review_ratio",
        capability=KPIExecutionOperation.RATIO,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.SUM,
                fields=["review.rating"],
            ),
            KPIExecutionStep(
                operation=KPIExecutionOperation.COUNT,
                fields=["review.review_id"],
            ),
        ],
        formula=(
            "SUM(review.rating) / "
            "COUNT(review.review_id)"
        ),
        computable=True,
    )

    result = KPIExecutionBinder().bind(
        execution_plan,
        mart_plan(),
        "AUTO_ANALYTICS_DB",
        "CURATED",
    )

    assert len(result.fields) == 2

    assert result.fields[0].logical_field == (
        "review.rating"
    )

    assert result.fields[1].logical_field == (
        "review.review_id"
    )
