import pytest

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class Connection:
    def cursor(self):
        raise AssertionError("A policy denial must happen before cursor creation")


def test_missing_allowlist_denial_includes_caller_site(monkeypatch):
    monkeypatch.delenv("SNOWFLAKE_ALLOWED_TABLES", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SQL_REQUIRE_ALLOWLIST", raising=False)
    monkeypatch.setenv("SNOWFLAKE_SQL_ALLOW_LEXICAL_FALLBACK", "1")
    gateway = SnowflakeExecutionGateway(Connection(), require_allowlist=True)

    with pytest.raises(PermissionError, match=r"call_site=test_sql_gateway_policy_denial_diagnostics.py:.*referenced_tables=\['db1.public.orders'\]"):
        gateway.execute("SELECT * FROM DB1.PUBLIC.ORDERS", allowed_statement_types={"SELECT"})
