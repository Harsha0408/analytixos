from types import SimpleNamespace

import pytest

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.security.sql_guard import SQLAnalysis


class Cursor:
    def __init__(self):
        self.sql = None
        self.description = []
        self.rowcount = 0
        self.sfqid = "cleanup-test"
        self.closed = False

    def execute(self, sql, params=None):
        self.sql = sql

    def fetchall(self):
        return []

    def fetchone(self):
        return None

    def close(self):
        self.closed = True


class Connection:
    def __init__(self):
        self.last_cursor = None

    def cursor(self):
        self.last_cursor = Cursor()
        return self.last_cursor


def test_project_scoped_drop_uses_gateway_with_exact_project_prefix(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ALLOWED_TABLES", "DB.PUBLIC.CUSTOMERS")
    conn = Connection()
    gateway = SnowflakeExecutionGateway(conn, require_allowlist=True)
    validated = {}

    def analyze(_sql):
        return SQLAnalysis(statement_type="DROP", tables=["db.bronze.demo_orders"])

    def validate(_sql, **kwargs):
        validated.update(kwargs)
        return SimpleNamespace(statement_type="DROP", tables=["db.bronze.demo_orders"])

    gateway.guard.analyze = analyze
    gateway.guard.validate = validate

    gateway.drop_project_owned_object(
        database="DB", schema="BRONZE", name="DEMO_ORDERS", kind="TABLE", project_id="DEMO"
    )

    assert conn.last_cursor.sql == 'DROP TABLE IF EXISTS "DB"."BRONZE"."DEMO_ORDERS"'
    assert conn.last_cursor.closed is True
    assert validated["allowed_tables"] == {"db.bronze.demo_orders"}
    assert validated["allowed_statement_types"] == {"DROP"}
    assert validated["database"] == "DB"
    assert validated["schema"] == "BRONZE"


def test_project_scoped_drop_refuses_object_without_project_prefix(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ALLOWED_TABLES", "DB.PUBLIC.CUSTOMERS")
    conn = Connection()
    gateway = SnowflakeExecutionGateway(conn, require_allowlist=True)

    with pytest.raises(PermissionError, match="project prefix"):
        gateway.drop_project_owned_object(
            database="DB", schema="BRONZE", name="CUSTOMERS", kind="TABLE", project_id="DEMO"
        )
    assert conn.last_cursor is None
