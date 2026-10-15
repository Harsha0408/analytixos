import pytest

from app.artifacts.mart_execution_plan import (
    MartExecutionObject,
    MartExecutionPlan,
)
from app.services.curated_mart_executor import (
    CuratedMartExecutor,
)


def make_execution_object():
    return MartExecutionObject(
        logical_name="review",
        source_database="AUTO_ANALYTICS_DB",
        source_schema="BRONZE",
        source_table="REVIEWS_BATCH_001",
        target_database="AUTO_ANALYTICS_DB",
        target_schema="CURATED",
        target_table="review",
        columns=[
            "REVIEW_ID",
            "RATING",
        ],
    )


def make_execution_plan():
    return MartExecutionPlan(
        objects=[
            make_execution_object()
        ]
    )


def test_compile_sql_creates_expected_create_table_as_select():
    executor = CuratedMartExecutor()

    sql = executor.compile_sql(
        make_execution_object()
    )

    assert sql == """
CREATE OR REPLACE TABLE "AUTO_ANALYTICS_DB"."CURATED"."review"
AS
SELECT
    "REVIEW_ID", "RATING"
FROM "AUTO_ANALYTICS_DB"."BRONZE"."REVIEWS_BATCH_001"
""".strip()


def test_compile_sql_contains_source_table():
    executor = CuratedMartExecutor()

    sql = executor.compile_sql(
        make_execution_object()
    )

    assert (
        '"AUTO_ANALYTICS_DB"."BRONZE"."REVIEWS_BATCH_001"'
        in sql
    )


def test_compile_sql_contains_target_table():
    executor = CuratedMartExecutor()

    sql = executor.compile_sql(
        make_execution_object()
    )

    assert (
        '"AUTO_ANALYTICS_DB"."CURATED"."review"'
        in sql
    )


def test_compile_sql_contains_all_columns():
    executor = CuratedMartExecutor()

    sql = executor.compile_sql(
        make_execution_object()
    )

    assert '"REVIEW_ID"' in sql
    assert '"RATING"' in sql


def test_compile_sql_rejects_invalid_identifier():
    executor = CuratedMartExecutor()

    execution_object = make_execution_object()

    execution_object.target_table = (
        "review; DROP TABLE customers"
    )

    with pytest.raises(ValueError):
        executor.compile_sql(
            execution_object
        )


def test_execute_requires_connection():
    executor = CuratedMartExecutor(
        connection=None
    )

    with pytest.raises(RuntimeError):
        executor.execute(
            make_execution_plan()
        )


class FakeCursor:
    def __init__(self):
        self.executed_sql = []
        self.sfqid = "FAKE_QUERY_ID"

    def execute(self, sql):
        self.executed_sql.append(sql)

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


def test_execute_runs_sql_for_each_object():
    connection = FakeConnection()

    executor = CuratedMartExecutor(
        connection=connection
    )

    plan = make_execution_plan()

    result = executor.execute(plan)

    assert len(result) == 1

    assert result[0]["logical_name"] == "review"

    assert (
        result[0]["source_table"]
        == "REVIEWS_BATCH_001"
    )

    assert (
        result[0]["target_table"]
        == "review"
    )

    assert (
        result[0]["query_id"]
        == "FAKE_QUERY_ID"
    )

    statements = connection.cursor_instance.executed_sql
    assert len(statements) == 2
    assert statements[0] == 'CREATE SCHEMA IF NOT EXISTS "AUTO_ANALYTICS_DB"."CURATED"'
    assert statements[1].startswith('CREATE OR REPLACE TABLE "AUTO_ANALYTICS_DB"."CURATED"."review"')


def test_execute_runs_every_object():
    connection = FakeConnection()

    executor = CuratedMartExecutor(
        connection=connection
    )

    first = make_execution_object()

    second = MartExecutionObject(
        logical_name="customer",
        source_database="AUTO_ANALYTICS_DB",
        source_schema="BRONZE",
        source_table="CUSTOMERS_BATCH_001",
        target_database="AUTO_ANALYTICS_DB",
        target_schema="CURATED",
        target_table="customer",
        columns=[
            "CUSTOMER_ID",
        ],
    )

    plan = MartExecutionPlan(
        objects=[
            first,
            second,
        ]
    )

    result = executor.execute(plan)

    assert len(result) == 2

    assert (
        result[0]["logical_name"]
        == "review"
    )

    assert (
        result[1]["logical_name"]
        == "customer"
    )

    statements = connection.cursor_instance.executed_sql
    # One schema bootstrap is shared by the two objects in the same target namespace.
    assert len(statements) == 3
    assert statements[0] == 'CREATE SCHEMA IF NOT EXISTS "AUTO_ANALYTICS_DB"."CURATED"'
    assert sum(stmt.startswith("CREATE OR REPLACE TABLE") for stmt in statements) == 2


def test_execute_provisions_each_distinct_target_schema_once():
    connection = FakeConnection()
    executor = CuratedMartExecutor(connection=connection)
    first = make_execution_object()
    second = MartExecutionObject(
        logical_name="daily_review",
        source_database="AUTO_ANALYTICS_DB",
        source_schema="BRONZE",
        source_table="REVIEWS_BATCH_001",
        target_database="AUTO_ANALYTICS_DB",
        target_schema="ANALYTICS_OUTPUT",
        target_table="daily_review",
        columns=["REVIEW_ID"],
    )

    executor.execute(MartExecutionPlan(objects=[first, second]))

    statements = connection.cursor_instance.executed_sql
    creates = [stmt for stmt in statements if stmt.startswith("CREATE SCHEMA IF NOT EXISTS")]
    assert creates == [
        'CREATE SCHEMA IF NOT EXISTS "AUTO_ANALYTICS_DB"."CURATED"',
        'CREATE SCHEMA IF NOT EXISTS "AUTO_ANALYTICS_DB"."ANALYTICS_OUTPUT"',
    ]
