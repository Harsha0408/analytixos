from unittest.mock import Mock

import os

from app.services.ingestion_batch_registry import (
    IngestionBatchRegistry,
)


PROJECT_ID = "project_test"

os.environ.setdefault("INGESTION_REGISTRY_DATABASE", "TEST_DB")
DATASET_ID = "dataset_customers"
TARGET_TABLE = "CUSTOMERS"
SOURCE_FILENAME = "customers.csv"


def test_registry_stores_connection():
    connection = Mock()

    registry = IngestionBatchRegistry(connection)

    assert registry.connection is connection


def test_registry_table_name_is_configuration_driven():
    registry = IngestionBatchRegistry(Mock(), database="TENANT_ANALYTICS", schema="OPS")
    assert registry.registry_table == '"TENANT_ANALYTICS"."OPS"."_INGESTION_BATCHES"'
    assert not hasattr(IngestionBatchRegistry, "REGISTRY_TABLE")


def test_ensure_table_executes_create_table():
    connection = Mock()
    cursor = connection.cursor.return_value

    registry = IngestionBatchRegistry(connection)

    registry.ensure_table()

    cursor.execute.assert_called_once()

    sql = cursor.execute.call_args[0][0]

    assert "CREATE TABLE IF NOT EXISTS" in sql
    assert "_INGESTION_BATCHES" in sql

    assert "PROJECT_ID VARCHAR" in sql
    assert "DATASET_ID VARCHAR" in sql
    assert "TARGET_TABLE VARCHAR" in sql
    assert "BATCH_ID VARCHAR" in sql
    assert "SOURCE_FILENAME VARCHAR" in sql
    assert "INGESTION_MODE VARCHAR" in sql
    assert "RECORDS_RECEIVED NUMBER" in sql
    assert "CREATED_AT TIMESTAMP_TZ" in sql

    cursor.close.assert_called_once()


def test_next_batch_id_returns_batch_001_for_empty_registry():
    connection = Mock()

    cursor = connection.cursor.return_value
    cursor.fetchone.return_value = (0,)

    registry = IngestionBatchRegistry(connection)

    result = registry.next_batch_id(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table=TARGET_TABLE,
        source_filename=SOURCE_FILENAME,
        ingestion_mode="initial_batch",
    )

    assert result == "batch_001"

    assert cursor.execute.call_count == 2

    cursor.close.assert_called()


def test_next_batch_id_increments_existing_batch():
    connection = Mock()

    cursor = connection.cursor.return_value
    cursor.fetchone.return_value = (7,)

    registry = IngestionBatchRegistry(connection)

    result = registry.next_batch_id(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table=TARGET_TABLE,
        source_filename=SOURCE_FILENAME,
        ingestion_mode="incremental_batch",
    )

    assert result == "batch_008"


def test_next_batch_id_scopes_query_to_project_dataset_table():
    connection = Mock()

    cursor = connection.cursor.return_value
    cursor.fetchone.return_value = (2,)

    registry = IngestionBatchRegistry(connection)

    registry.next_batch_id(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table="customers",
        source_filename=SOURCE_FILENAME,
        ingestion_mode="incremental_batch",
    )

    query_call = cursor.execute.call_args_list[1]

    parameters = query_call[0][1]

    assert parameters == (
        PROJECT_ID,
        DATASET_ID,
        "CUSTOMERS",
    )


def test_register_inserts_batch_metadata():
    connection = Mock()
    cursor = connection.cursor.return_value

    registry = IngestionBatchRegistry(connection)

    registry.register(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table="customers",
        batch_id="batch_001",
        source_filename=SOURCE_FILENAME,
        ingestion_mode="initial_batch",
        records_received=100,
    )

    assert cursor.execute.call_count == 2

    insert_call = cursor.execute.call_args_list[1]

    sql = insert_call[0][0]
    parameters = insert_call[0][1]

    assert "INSERT INTO" in sql
    assert "_INGESTION_BATCHES" in sql

    assert parameters[0] == PROJECT_ID
    assert parameters[1] == DATASET_ID
    assert parameters[2] == "CUSTOMERS"
    assert parameters[3] == "batch_001"
    assert parameters[4] == SOURCE_FILENAME
    assert parameters[5] is None  # FILE_HASH is optional in this unit test.
    assert parameters[7] == "initial_batch"
    assert parameters[8] == 100

    # Registry persistence is deliberately routed through the gateway; the
    # gateway owns the cursor lifecycle, so the test only asserts SQL/params.
    cursor.close.assert_called()


def test_register_does_not_commit_if_insert_fails():
    connection = Mock()

    cursor = connection.cursor.return_value

    cursor.execute.side_effect = [
        None,
        RuntimeError("database error"),
    ]

    registry = IngestionBatchRegistry(connection)

    try:
        registry.register(
            project_id=PROJECT_ID,
            dataset_id=DATASET_ID,
            target_table=TARGET_TABLE,
            batch_id="batch_001",
            source_filename=SOURCE_FILENAME,
            ingestion_mode="initial_batch",
            records_received=100,
        )
    except RuntimeError:
        pass

    connection.commit.assert_not_called()

    assert cursor.close.call_count == 2


def test_latest_batch_id_returns_none_for_empty_registry():
    connection = Mock()

    cursor = connection.cursor.return_value
    cursor.fetchone.return_value = None

    registry = IngestionBatchRegistry(connection)

    result = registry.latest_batch_id(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table=TARGET_TABLE,
    )

    assert result is None

    assert cursor.execute.call_count == 2

    cursor.close.assert_called()


def test_latest_batch_id_returns_latest_batch():
    connection = Mock()

    cursor = connection.cursor.return_value
    cursor.fetchone.return_value = (
        "batch_007",
    )

    registry = IngestionBatchRegistry(connection)

    result = registry.latest_batch_id(
        project_id=PROJECT_ID,
        dataset_id=DATASET_ID,
        target_table=TARGET_TABLE,
    )

    assert result == "batch_007"

    query_call = cursor.execute.call_args_list[1]

    parameters = query_call[0][1]

    assert parameters == (
        PROJECT_ID,
        DATASET_ID,
        TARGET_TABLE,
    )

    cursor.close.assert_called()