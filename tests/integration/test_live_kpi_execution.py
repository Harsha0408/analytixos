import pytest

from app.artifacts.kpi_capability import KPICapability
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
from app.config.settings import load_config
from app.services.kpi.kpi_execution_binder import (
    KPIExecutionBinder,
)
from app.services.kpi.kpi_executor import KPIExecutor
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)


@pytest.mark.integration
def test_live_kpi_execution_against_snowflake():
    """
    End-to-end verification of the controlled KPI execution path.

    Verifies:

        KPIExecutionPlan
            ↓
        KPIExecutionBinder
            ↓
        physical Snowflake field binding
            ↓
        KPIExecutor
            ↓
        generated SQL
            ↓
        REAL Snowflake execution
            ↓
        KPIExecutionResult
    """

    config = load_config()

    connection_factory = SnowflakeConnectionFactory(
        config.snowflake
    )

    connection = connection_factory.connect()

    test_table = "review"
    test_database = config.snowflake.database
    test_schema = config.snowflake.schema_name

    try:
        cursor = connection.cursor()

        # ======================================================
        # 1. CREATE ISOLATED TEST TABLE
        # ======================================================

        cursor.execute(
            f"""
            CREATE OR REPLACE TABLE "{test_table}" (
                "review_id" VARCHAR,
                "rating" NUMBER
            )
            """
        )

        # ======================================================
        # 2. SEED TEST DATA
        # ======================================================

        cursor.execute(
            f"""
            INSERT INTO "{test_table}"
            (
                "review_id",
                "rating"
            )
            VALUES
                ('REVIEW_001', 5),
                ('REVIEW_002', 4),
                ('REVIEW_003', 5)
            """
        )

        # ======================================================
        # 3. BUILD KPI EXECUTION PLAN
        # ======================================================

        plan = KPIExecutionPlan(
            kpi_name="average_review_rating",
            capability=KPICapability.AVG,
            steps=[
                KPIExecutionStep(
                    operation=KPIExecutionOperation.AVG,
                    fields=[
                        "review.rating",
                    ],
                )
            ],
            formula="AVG(review.rating)",
            computable=True,
        )

        # ======================================================
        # 4. BUILD PHYSICAL MART CONTRACT
        #
        # The KPI uses the logical field:
        #
        #     review.rating
        #
        # The MartPlan establishes that this field physically
        # exists as:
        #
        #     DATABASE.SCHEMA.review.rating
        #
        # The binder resolves that logical field into a physical
        # execution binding.
        # ======================================================

        mart_plan = MartPlan(
            schema_name=test_schema,
            objects=[
                MartObject(
                    name="review",
                    object_type=MartObjectType.TABLE,
                    source_table="review",
                    columns=[
                        MartColumn(
                            name="review_id",
                            source_column="review_id",
                            data_type="VARCHAR",
                            nullable=True,
                        ),
                        MartColumn(
                            name="rating",
                            source_column="rating",
                            data_type="NUMBER",
                            nullable=True,
                        ),
                    ],
                    primary_keys=["review_id"],
                    confidence=1.0,
                )
            ],
            relationships=[],
        )

        # ======================================================
        # 5. RESOLVE LOGICAL → PHYSICAL FIELD
        # ======================================================

        binding = KPIExecutionBinder().bind(
            plan=plan,
            mart_plan=mart_plan,
            database=test_database,
            schema=test_schema,
        )

        # ======================================================
        # 6. VERIFY BINDING
        # ======================================================

        assert binding.kpi_name == (
            "average_review_rating"
        )

        assert len(binding.fields) == 1

        field_binding = binding.fields[0]

        assert field_binding.logical_field == (
            "review.rating"
        )

        assert field_binding.database == (
            test_database
        )

        assert field_binding.schema_name == (
            test_schema
        )

        assert field_binding.table == "review"

        assert field_binding.column == "rating"

        # ======================================================
        # 7. EXECUTE AGAINST REAL SNOWFLAKE
        # ======================================================

        executor = KPIExecutor(
            connection=connection
        )

        result = executor.execute(
            plan=plan,
            database=test_database,
            schema=test_schema,
            binding=binding,
        )

        # ======================================================
        # 8. VERIFY EXECUTION RESULT
        # ======================================================

        assert result.kpi_name == (
            "average_review_rating"
        )

        assert result.status.value == "success", (
            f"KPI execution failed:"
            f"{result.error_message}\n"
            f"SQL:\n{result.sql}"
        )

        assert float(result.value) == pytest.approx(
            14 / 3
        )

        assert result.query_id is not None

        assert result.sql is not None

        assert "AVG(" in result.sql

        assert '"review"."rating"' in result.sql

        assert result.error_message is None

    finally:
        # ======================================================
        # 9. CLEANUP
        # ======================================================

        cursor = connection.cursor()

        try:
            cursor.execute(
                f"""
                DROP TABLE IF EXISTS "{test_table}"
                """
            )
        finally:
            cursor.close()

        connection.close()