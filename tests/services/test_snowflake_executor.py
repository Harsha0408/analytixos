import pytest

from app.artifacts.execution_result import (
    ExecutionResult,
    ExecutionStatus,
)
from app.artifacts.merge_plan import MergePlan
from app.services.snowflake_executor import SnowflakeExecutor


def valid_plan():
    return MergePlan(
        target_table="CUSTOMERS",
        source_table="CUSTOMERS_BATCH",
        business_keys=["CUSTOMER_ID"],
        columns=[
            "CUSTOMER_ID",
            "NAME",
            "ROW_HASH",
        ],
        hash_column="ROW_HASH",
    )


class FakeCursor:
    sfqid = "fake-query-id"

    def execute(self, sql):
        assert sql.startswith("MERGE INTO")


class FakeConnection:
    def cursor(self):
        return FakeCursor()


class FailingCursor:
    sfqid = None

    def execute(self, sql):
        raise RuntimeError("simulated Snowflake failure")


class FailingConnection:
    def cursor(self):
        return FailingCursor()


def test_missing_connection_rejected():
    executor = SnowflakeExecutor()

    with pytest.raises(RuntimeError, match="connection"):
        executor.execute_merge(valid_plan())


def test_successful_merge_execution():
    executor = SnowflakeExecutor(
        connection=FakeConnection()
    )

    result = executor.execute_merge(valid_plan())

    assert isinstance(result, ExecutionResult)
    assert result.status == ExecutionStatus.SUCCESS
    assert result.statement_type == "MERGE"
    assert result.query_id == "fake-query-id"


def test_failed_merge_returns_failure_result():
    executor = SnowflakeExecutor(
        connection=FailingConnection()
    )

    result = executor.execute_merge(valid_plan())

    assert result.status == ExecutionStatus.FAILED
    assert result.statement_type == "MERGE"
    assert "simulated Snowflake failure" in result.error_message


def test_unknown_execution_result_field_rejected():
    with pytest.raises(Exception):
        ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            statement_type="MERGE",
            hallucinated_field="bad",
        )


def test_negative_insert_count_rejected():
    with pytest.raises(Exception):
        ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            statement_type="MERGE",
            rows_inserted=-1,
        )


def test_negative_update_count_rejected():
    with pytest.raises(Exception):
        ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            statement_type="MERGE",
            rows_updated=-1,
        )

def test_successful_merge_closes_cursor():
    class ClosableCursor(FakeCursor):
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    cursor = ClosableCursor()

    class Connection:
        def cursor(self):
            return cursor

    executor = SnowflakeExecutor(
        connection=Connection()
    )

    result = executor.execute_merge(valid_plan())

    assert result.status == ExecutionStatus.SUCCESS
    assert cursor.closed is True


def test_merge_counts_are_captured():
    class CountingCursor:
        sfqid = "merge-query-id"

        def execute(self, sql):
            assert sql.startswith("MERGE INTO")

        def fetchone(self):
            return (3, 2)

        def close(self):
            pass

    class Connection:
        def cursor(self):
            return CountingCursor()

    executor = SnowflakeExecutor(
        connection=Connection()
    )

    result = executor.execute_merge(valid_plan())

    assert result.status == ExecutionStatus.SUCCESS
    assert result.rows_inserted == 3
    assert result.rows_updated == 2


def test_missing_merge_statistics_do_not_fail_success():
    class NoStatsCursor:
        sfqid = "merge-query-id"

        def execute(self, sql):
            assert sql.startswith("MERGE INTO")

        def fetchone(self):
            return None

        def close(self):
            pass

    class Connection:
        def cursor(self):
            return NoStatsCursor()

    executor = SnowflakeExecutor(
        connection=Connection()
    )

    result = executor.execute_merge(valid_plan())

    assert result.status == ExecutionStatus.SUCCESS
    assert result.rows_inserted == 0
    assert result.rows_updated == 0