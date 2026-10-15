import pytest

from app.artifacts.merge_plan import MergePlan
from app.config.settings import load_config
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)
from app.services.snowflake_executor import SnowflakeExecutor


@pytest.mark.integration
def test_live_snowflake_merge_insert_and_update():
    """
    End-to-end verification of the controlled Snowflake MERGE path.

    Verifies:

        MergePlan
            ↓
        SnowflakeExecutor
            ↓
        generate_merge_sql()
            ↓
        REAL Snowflake MERGE
            ↓
        INSERT
            ↓
        UPDATE
            ↓
        query-back verification

    The test creates isolated temporary tables and removes them
    in the finally block.
    """

    config = load_config()

    connection_factory = SnowflakeConnectionFactory(
        config.snowflake
    )

    connection = connection_factory.connect()

    target_table = "LIVE_TEST_MERGE_TARGET"
    source_table = "LIVE_TEST_MERGE_SOURCE"

    try:
        cursor = connection.cursor()

        # ======================================================
        # 1. CREATE ISOLATED TEST TABLES
        # ======================================================

        cursor.execute(
            f"""
            CREATE OR REPLACE TABLE "{target_table}" (
                "CUSTOMER_ID" VARCHAR,
                "NAME" VARCHAR,
                "CITY" VARCHAR,
                "ROW_HASH" VARCHAR
            )
            """
        )

        cursor.execute(
            f"""
            CREATE OR REPLACE TABLE "{source_table}" (
                "CUSTOMER_ID" VARCHAR,
                "NAME" VARCHAR,
                "CITY" VARCHAR,
                "ROW_HASH" VARCHAR
            )
            """
        )

        # ======================================================
        # 2. SEED INITIAL TARGET STATE
        # ======================================================

        cursor.execute(
            f"""
            INSERT INTO "{target_table}"
            (
                "CUSTOMER_ID",
                "NAME",
                "CITY",
                "ROW_HASH"
            )
            VALUES
                ('CUSTOMER_001', 'Alice', 'Delhi', 'HASH_A'),
                ('CUSTOMER_002', 'Bob', 'Mumbai', 'HASH_B')
            """
        )

        # ======================================================
        # 3. INITIAL SOURCE STATE
        #
        # CUSTOMER_001:
        #     unchanged
        #
        # CUSTOMER_002:
        #     changed CITY
        #
        # CUSTOMER_003:
        #     new record
        # ======================================================

        cursor.execute(
            f"""
            INSERT INTO "{source_table}"
            (
                "CUSTOMER_ID",
                "NAME",
                "CITY",
                "ROW_HASH"
            )
            VALUES
                ('CUSTOMER_001', 'Alice', 'Delhi', 'HASH_A'),
                ('CUSTOMER_002', 'Bob', 'Bangalore', 'HASH_B_UPDATED'),
                ('CUSTOMER_003', 'Charlie', 'Pune', 'HASH_C')
            """
        )

        # ======================================================
        # 4. BUILD THE SAME MergePlan CONTRACT USED BY UNIT
        #    TESTS
        # ======================================================

        plan = MergePlan(
            target_table=target_table,
            source_table=source_table,
            business_keys=["CUSTOMER_ID"],
            columns=[
                "CUSTOMER_ID",
                "NAME",
                "CITY",
                "ROW_HASH",
            ],
            hash_column="ROW_HASH",
        )

        # ======================================================
        # 5. EXECUTE REAL SNOWFLAKE MERGE
        # ======================================================

        executor = SnowflakeExecutor(
            connection=connection
        )

        result = executor.execute_merge(
            plan
        )

        assert result.status.value == "success"

        # Snowflake should provide a query ID.
        assert result.query_id is not None

        # ======================================================
        # 6. VERIFY FINAL TARGET ROW COUNT
        #
        # Existing:
        #   CUSTOMER_001
        #   CUSTOMER_002
        #
        # New:
        #   CUSTOMER_003
        #
        # Total = 3
        # ======================================================

        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM "{target_table}"
            """
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] == 3

        # ======================================================
        # 7. VERIFY UNCHANGED ROW
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                "NAME",
                "CITY",
                "ROW_HASH"
            FROM "{target_table}"
            WHERE "CUSTOMER_ID" = 'CUSTOMER_001'
            """
        )

        row = cursor.fetchone()

        assert row == (
            "Alice",
            "Delhi",
            "HASH_A",
        )

        # ======================================================
        # 8. VERIFY UPDATED ROW
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                "NAME",
                "CITY",
                "ROW_HASH"
            FROM "{target_table}"
            WHERE "CUSTOMER_ID" = 'CUSTOMER_002'
            """
        )

        row = cursor.fetchone()

        assert row == (
            "Bob",
            "Bangalore",
            "HASH_B_UPDATED",
        )

        # ======================================================
        # 9. VERIFY INSERTED ROW
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                "NAME",
                "CITY",
                "ROW_HASH"
            FROM "{target_table}"
            WHERE "CUSTOMER_ID" = 'CUSTOMER_003'
            """
        )

        row = cursor.fetchone()

        assert row == (
            "Charlie",
            "Pune",
            "HASH_C",
        )

    finally:
        # ======================================================
        # 10. CLEANUP
        # ======================================================

        cursor = connection.cursor()

        try:
            cursor.execute(
                f'DROP TABLE IF EXISTS "{target_table}"'
            )

            cursor.execute(
                f'DROP TABLE IF EXISTS "{source_table}"'
            )

        finally:
            cursor.close()
            connection.close()