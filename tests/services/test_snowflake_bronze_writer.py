from unittest.mock import patch

import pandas as pd

from app.services.snowflake_bronze_writer import SnowflakeBronzeWriter


def test_batch_table_name():
    writer = SnowflakeBronzeWriter()

    assert (
        writer.build_table_name("project_test", "CUSTOMERS", "batch_001")
        == "PROJECT_TEST_CUSTOMERS_BATCH_001"
    )


def test_prepare_batch_adds_metadata():
    writer = SnowflakeBronzeWriter()

    dataframe = pd.DataFrame(
        {
            "customer_id": ["C001", "C002"],
            "name": ["Harsh", "Amit"],
        }
    )

    result = writer.prepare_batch(
        dataframe,
        batch_id="batch_001",
    )

    assert list(result.columns) == [
        "customer_id",
        "name",
        "ROW_HASH",
        "_BATCH_ID",
        "_INGESTED_AT",
    ]

    assert result["_BATCH_ID"].tolist() == [
        "batch_001",
        "batch_001",
    ]

    assert len(result) == 2
    assert result["ROW_HASH"].notna().all()


def test_empty_dataframe_rejected():
    writer = SnowflakeBronzeWriter()

    dataframe = pd.DataFrame(
        columns=["customer_id", "name"]
    )

    try:
        writer.prepare_batch(
            dataframe,
            batch_id="batch_001",
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_invalid_batch_id_rejected():
    writer = SnowflakeBronzeWriter()

    dataframe = pd.DataFrame(
        {
            "customer_id": ["C001"],
        }
    )

    try:
        writer.prepare_batch(
            dataframe,
            batch_id="batch;DROP TABLE USERS",
        )
        assert False, "Expected ValueError"
    except ValueError:
        pass


@patch(
    "app.services.snowflake_bronze_writer.write_pandas"
)
def test_write_calls_write_pandas(mock_write_pandas):
    writer = SnowflakeBronzeWriter()

    dataframe = pd.DataFrame(
        {
            "customer_id": ["C001"],
            "name": ["Harsh"],
        }
    )

    mock_write_pandas.return_value = (
        True,
        1,
        1,
        [],
    )

    connection = object()

    result = writer.write(
        connection=connection,
        dataframe=dataframe,
        table_name="PROJECT_TEST_CUSTOMERS_BATCH_001",
        batch_id="batch_001",
    )

    mock_write_pandas.assert_called_once()

    assert result["success"] is True
    assert result["rows_written"] == 1


def test_build_table_name_is_project_isolated():
    writer = SnowflakeBronzeWriter()

    assert writer.build_table_name(
        "project_a", "DISPUTES", "batch_001"
    ) == "PROJECT_A_DISPUTES_BATCH_001"

    assert writer.build_table_name(
        "project_b", "DISPUTES", "batch_001"
    ) == "PROJECT_B_DISPUTES_BATCH_001"


def test_build_table_name_preserves_batch_sequence_per_project():
    writer = SnowflakeBronzeWriter()

    assert writer.build_table_name(
        "project_a", "CUSTOMERS", "batch_001"
    ) != writer.build_table_name(
        "project_a", "CUSTOMERS", "batch_002"
    )
