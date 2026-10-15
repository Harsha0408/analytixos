import pytest

from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.config.settings import load_config
from app.services.curated_mart_executor import (
    CuratedMartExecutor,
)
from app.services.curated_mart_plan_builder import (
    CuratedMartPlanBuilder,
)
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)


@pytest.mark.integration
def test_live_curated_mart_materialization():
    """
    REAL Snowflake integration test.

    Pipeline:

        BRONZE batch
            ↓
        MartPlan
            ↓
        CuratedMartPlanBuilder
            ↓
        MartExecutionPlan
            ↓
        CuratedMartExecutor
            ↓
        REAL CURATED table
    """

    config = load_config()

    connection_factory = SnowflakeConnectionFactory(
        config.snowflake
    )

    connection = connection_factory.connect()

    database = "AUTO_ANALYTICS_DB"
    bronze_schema = "BRONZE"
    curated_schema = "CURATED"

    project_id = "project_test"

    source_table = (
        "PROJECT_TEST_LIVE_TEST_REVIEWS_BATCH_001"
    )

    target_table = "LIVE_TEST_REVIEW"

    cursor = connection.cursor()

    try:
        # ======================================================
        # 1. CREATE REAL BRONZE SOURCE TABLE
        # ======================================================

        cursor.execute(
            f"""
            CREATE OR REPLACE TABLE
            "{database}"."{bronze_schema}"."{source_table}"
            (
                "REVIEW_ID" VARCHAR,
                "RATING" NUMBER,
                "COMMENT_TEXT" VARCHAR
            )
            """
        )

        # ======================================================
        # 2. INSERT TEST BRONZE DATA
        # ======================================================

        cursor.execute(
            f"""
            INSERT INTO
            "{database}"."{bronze_schema}"."{source_table}"
            (
                "REVIEW_ID",
                "RATING",
                "COMMENT_TEXT"
            )
            VALUES
                ('TEST_REVIEW_001', 5, 'Excellent'),
                ('TEST_REVIEW_002', 3, 'Average'),
                ('TEST_REVIEW_003', 1, 'Poor')
            """
        )

        # ======================================================
        # 3. BUILD LOGICAL MART PLAN
        # ======================================================

        mart_plan = MartPlan(
            schema_name=curated_schema,
            objects=[
                MartObject(
                    name="review",
                    object_type=MartObjectType.TABLE,
                    source_table="LIVE_TEST_REVIEWS",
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
                        MartColumn(
                            name="COMMENT_TEXT",
                            source_column="COMMENT_TEXT",
                            data_type="VARCHAR",
                            nullable=True,
                        ),
                    ],
                    primary_keys=["REVIEW_ID"],
                    confidence=1.0,
                )
            ],
            relationships=[],
        )

        # ======================================================
        # 4. BUILD PHYSICAL CURATED EXECUTION PLAN
        # ======================================================

        builder = CuratedMartPlanBuilder()

        execution_plan = builder.build(
            mart_plan=mart_plan,
            project_id=project_id,
            batch_id="BATCH_001",
            database=database,
            bronze_schema=bronze_schema,
        )

        execution_object = execution_plan.objects[0]

        assert (
            execution_object.source_table
            == source_table
        )

        assert (
            execution_object.target_table
            == target_table
            or execution_object.target_table
            == "review"
        )

        # ======================================================
        # 5. OVERRIDE TARGET ONLY FOR ISOLATED LIVE TEST
        # ======================================================
        #
        # The logical mart name is normally "review".
        # For this integration test we deliberately use a
        # temporary physical CURATED table so we don't touch
        # application tables.
        #

        execution_object.target_table = target_table

        # ======================================================
        # 6. EXECUTE AGAINST REAL SNOWFLAKE
        # ======================================================

        executor = CuratedMartExecutor(
            connection=connection
        )

        results = executor.execute(
            execution_plan
        )

        assert len(results) == 1

        assert (
            results[0]["logical_name"]
            == "review"
        )

        assert (
            results[0]["source_table"]
            == source_table
        )

        assert (
            results[0]["target_table"]
            == target_table
        )

        assert (
            results[0]["query_id"] is not None
        )

        # ======================================================
        # 7. VERIFY CURATED TABLE EXISTS
        # ======================================================

        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM "{database}"."{curated_schema}"."{target_table}"
            """
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] == 3

        # ======================================================
        # 8. VERIFY ACTUAL CURATED DATA
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                "REVIEW_ID",
                "RATING",
                "COMMENT_TEXT"
            FROM
                "{database}"."{curated_schema}"."{target_table}"
            ORDER BY "REVIEW_ID"
            """
        )

        rows = cursor.fetchall()

        assert rows == [
            (
                "TEST_REVIEW_001",
                5,
                "Excellent",
            ),
            (
                "TEST_REVIEW_002",
                3,
                "Average",
            ),
            (
                "TEST_REVIEW_003",
                1,
                "Poor",
            ),
        ]

    finally:
        # ======================================================
        # 9. CLEANUP
        # ======================================================

        cursor.execute(
            f"""
            DROP TABLE IF EXISTS
            "{database}"."{curated_schema}"."{target_table}"
            """
        )

        cursor.execute(
            f"""
            DROP TABLE IF EXISTS
            "{database}"."{bronze_schema}"."{source_table}"
            """
        )

        cursor.close()
        connection.close()