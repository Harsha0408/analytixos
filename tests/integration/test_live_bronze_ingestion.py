from pathlib import Path

import pandas as pd
import pytest

from app.config.settings import load_config
from app.services.bronze_ingestion import BronzeIngestionService
from app.services.snowflake_bronze_writer import SnowflakeBronzeWriter
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)


@pytest.mark.integration
def test_live_csv_to_snowflake_bronze(tmp_path):
    """
    End-to-end integration test:

        CSV
          ↓
        BronzeIngestionService
          ↓
        pandas DataFrame
          ↓
        SnowflakeBronzeWriter
          ↓
        REAL Snowflake
          ↓
        SELECT verification
          ↓
        cleanup

    This intentionally uses a temporary test table and does not
    touch production application tables.
    """

    config = load_config()

    connection_factory = SnowflakeConnectionFactory(
        config.snowflake
    )

    connection = connection_factory.connect()

    table_name = "LIVE_TEST_CUSTOMERS"
    batch_id = "INTEGRATION_TEST_001"

    try:
        # ======================================================
        # 1. CREATE TEST INPUT
        # ======================================================

        csv_path = tmp_path / "customers.csv"

        dataframe = pd.DataFrame(
            {
                "CUSTOMER_ID": [
                    "TEST_CUST_001",
                    "TEST_CUST_002",
                    "TEST_CUST_003",
                ],
                "NAME": [
                    "Alice",
                    "Bob",
                    "Charlie",
                ],
                "CITY": [
                    "Delhi",
                    "Mumbai",
                    "Bangalore",
                ],
            }
        )

        dataframe.to_csv(
            csv_path,
            index=False,
        )

        # ======================================================
        # 2. CSV → DATAFRAME
        # ======================================================

        ingestion = BronzeIngestionService()

        loaded = ingestion.read_file(
            Path(csv_path)
        )

        assert len(loaded) == 3

        assert list(loaded.columns) == [
            "CUSTOMER_ID",
            "NAME",
            "CITY",
        ]

        # ======================================================
        # 3. DATAFRAME → SNOWFLAKE BRONZE
        # ======================================================

        writer = SnowflakeBronzeWriter()

        result = writer.write(
            connection=connection,
            dataframe=loaded,
            table_name=table_name,
            batch_id=batch_id,
        )

        assert result["success"] is True
        assert result["table_name"] == table_name
        assert result["rows_written"] == 3

        # ======================================================
        # 4. VERIFY TABLE EXISTS
        # ======================================================

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM "{table_name}"
            """
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] == 3

        # ======================================================
        # 5. VERIFY INGESTION METADATA
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                COUNT(*)
            FROM "{table_name}"
            WHERE "_BATCH_ID" = %s
            """,
            (batch_id,),
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] == 3

        # ======================================================
        # 6. VERIFY ACTUAL DATA
        # ======================================================

        cursor.execute(
            f"""
            SELECT
                "CUSTOMER_ID",
                "NAME",
                "CITY"
            FROM "{table_name}"
            ORDER BY "CUSTOMER_ID"
            """
        )

        rows = cursor.fetchall()

        assert rows == [
            (
                "TEST_CUST_001",
                "Alice",
                "Delhi",
            ),
            (
                "TEST_CUST_002",
                "Bob",
                "Mumbai",
            ),
            (
                "TEST_CUST_003",
                "Charlie",
                "Bangalore",
            ),
        ]

        # ======================================================
        # 7. VERIFY _INGESTED_AT
        # ======================================================

        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM "{table_name}"
            WHERE "_INGESTED_AT" IS NOT NULL
            """
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] == 3

    finally:
        # ======================================================
        # CLEANUP
        # ======================================================

        cursor = connection.cursor()

        try:
            cursor.execute(
                f'DROP TABLE IF EXISTS "{table_name}"'
            )
        finally:
            cursor.close()

        connection.close()

def test_csv_date_formats_are_parsed(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,08-24-2026\n"
        "2,2026-08-25\n"
        "3,25-08-2026\n"
    )

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df["DATE"].iloc[0], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[1], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[2], pd.Timestamp)


def test_csv_slash_date_formats_are_parsed(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,08/24/2026\n"
        "2,2026/08/25\n"
        "3,25/08/2026\n"
    )

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df["DATE"].iloc[0], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[1], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[2], pd.Timestamp)

