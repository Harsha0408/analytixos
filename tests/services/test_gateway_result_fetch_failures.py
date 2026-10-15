from __future__ import annotations

import pytest

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class FetchFailCursor:
    sfqid = "fetch-fail-query"
    description = [("VALUE",)]
    rowcount = -1

    def __init__(self):
        self.closed = False
        self.fetchone_called = False

    def execute(self, sql, params=None):
        self.sql = sql

    def fetchall(self):
        raise RuntimeError("simulated result transport failure")

    def fetchone(self):
        self.fetchone_called = True
        return (42,)

    def close(self):
        self.closed = True


class Connection:
    def __init__(self, cursor):
        self.cursor_instance = cursor

    def cursor(self):
        return self.cursor_instance


def test_result_fetch_exception_is_propagated_and_not_replaced_by_fetchone():
    cursor = FetchFailCursor()
    gateway = SnowflakeExecutionGateway(Connection(cursor))

    with pytest.raises(RuntimeError, match="result retrieval failed") as exc_info:
        gateway.execute("SELECT 1", allowed_statement_types={"SELECT"})

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "simulated result transport failure" in str(exc_info.value.__cause__)
    assert cursor.fetchone_called is False
    assert cursor.closed is True


def test_statement_without_result_set_does_not_fetch_rows():
    from app.services.security.sql_guard import SQLAnalysis

    class DDLOnlyCursor:
        sfqid = "ddl-query"
        description = None
        rowcount = 0

        def __init__(self):
            self.closed = False

        def execute(self, sql, params=None):
            self.sql = sql

        def fetchall(self):
            raise AssertionError("DDL without a result set must not fetch rows")

        def fetchone(self):
            raise AssertionError("DDL without a result set must not fetch a scalar")

        def close(self):
            self.closed = True

    cursor = DDLOnlyCursor()
    gateway = SnowflakeExecutionGateway(
        Connection(cursor), allowed_tables={"DB.SCHEMA.T"}
    )
    gateway.guard.analyze = lambda _sql: SQLAnalysis(
        statement_type="CREATE", tables=["db.schema.t"], parser="test"
    )
    gateway.guard.validate = lambda *args, **kwargs: None

    result = gateway.execute(
        "CREATE TABLE DB.SCHEMA.T (ID INT)",
        allowed_tables={"DB.SCHEMA.T"},
        database="DB",
        schema="SCHEMA",
        allowed_statement_types={"CREATE"},
    )

    assert result.rows == []
    assert result.columns == []
    assert cursor.closed is True
