import pytest

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class Connection:
    def cursor(self):
        raise AssertionError("policy denial must happen before cursor creation")


def test_gateway_can_require_a_central_or_per_call_allowlist():
    gateway = SnowflakeExecutionGateway(Connection(), require_allowlist=True)
    with pytest.raises(PermissionError, match="allowlist"):
        gateway.execute("SELECT * FROM DB1.PUBLIC.ORDERS", allowed_statement_types={"SELECT"})


def test_gateway_central_allowlist_cannot_be_broadened_by_caller():
    gateway = SnowflakeExecutionGateway(Connection(), allowed_tables={"DB1.PUBLIC.CUSTOMERS"})
    with pytest.raises(ValueError, match="approved catalog"):
        gateway.execute("SELECT * FROM DB1.PUBLIC.ORDERS", allowed_tables={"DB1.PUBLIC.ORDERS"}, allowed_statement_types={"SELECT"})


def test_table_allowlist_does_not_match_foreign_database_by_basename():
    from app.services.security.sql_guard import SQLGuard

    guard = SQLGuard()
    with pytest.raises(ValueError, match="approved catalog"):
        guard.validate(
            "SELECT * FROM DB2.PUBLIC.CUSTOMERS",
            allowed_tables={"DB1.PUBLIC.CUSTOMERS"},
            allowed_statement_types={"SELECT"},
        )


def test_env_central_allowlist_cannot_be_broadened_by_constructor_or_call(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ALLOWED_TABLES", "DB1.PUBLIC.CUSTOMERS")
    gateway = SnowflakeExecutionGateway(
        Connection(), allowed_tables={"DB1.PUBLIC.CUSTOMERS", "DB1.PUBLIC.ORDERS"}
    )
    with pytest.raises(ValueError, match="approved catalog"):
        gateway.execute(
            "SELECT * FROM DB1.PUBLIC.ORDERS",
            allowed_tables={"DB1.PUBLIC.CUSTOMERS", "DB1.PUBLIC.ORDERS"},
            allowed_statement_types={"SELECT"},
        )


def test_gateway_requires_allowlist_for_table_queries_by_default(monkeypatch):
    monkeypatch.delenv("SNOWFLAKE_ALLOWED_TABLES", raising=False)
    monkeypatch.delenv("SNOWFLAKE_SQL_REQUIRE_ALLOWLIST", raising=False)
    gateway = SnowflakeExecutionGateway(Connection())
    with pytest.raises(PermissionError, match="allowlist"):
        gateway.execute("SELECT * FROM DB1.PUBLIC.CUSTOMERS", allowed_statement_types={"SELECT"})


def test_provided_column_catalog_is_enforced_even_when_caller_omits_strict_flag():
    gateway = SnowflakeExecutionGateway(Connection(), allowed_tables={"DB1.PUBLIC.CUSTOMERS"})
    with pytest.raises(ValueError, match="unknown column"):
        gateway.execute(
            "SELECT C.PASSWORD_HASH FROM DB1.PUBLIC.CUSTOMERS C",
            allowed_tables={"DB1.PUBLIC.CUSTOMERS"},
            table_columns={"db1.public.customers": {"customer_id", "email"}},
            allowed_statement_types={"SELECT"},
        )

def test_sqlglot_is_required_when_lexical_fallback_is_not_explicitly_enabled():
    import importlib.util
    from app.services.security.sql_guard import SQLGuard

    if importlib.util.find_spec("sqlglot") is not None:
        assert SQLGuard(allow_lexical_fallback=False).analyze("SELECT 1").parser == "sqlglot"
    else:
        with pytest.raises(RuntimeError, match="sqlglot is required"):
            SQLGuard(allow_lexical_fallback=False).analyze("SELECT 1")


def test_central_table_allowlist_does_not_block_explicitly_scoped_create_schema(monkeypatch):
    from app.services.security.sql_guard import SQLAnalysis

    monkeypatch.setenv("SNOWFLAKE_ALLOWED_TABLES", "DB1.PUBLIC.CUSTOMERS")

    class Cursor:
        description = []
        rowcount = 0
        sfqid = "mock-query-id"

        def __init__(self):
            self.executed = None

        def execute(self, sql, params=None):
            self.executed = (sql, params)

        def fetchall(self):
            return []

        def fetchone(self):
            return None

        def close(self):
            pass

    class DDLConnection:
        def __init__(self):
            self.last_cursor = Cursor()

        def cursor(self):
            return self.last_cursor

    connection = DDLConnection()
    gateway = SnowflakeExecutionGateway(connection)
    # Isolate policy behavior from SQLGlot availability in this unit test.
    gateway.guard.analyze = lambda _sql: SQLAnalysis(
        statement_type="CREATE", tables=["db1.cleaned"], parser="test"
    )
    sql = 'CREATE SCHEMA IF NOT EXISTS "DB1"."CLEANED"'

    gateway.execute(
        sql,
        allowed_tables={"DB1.CLEANED"},
        database="DB1",
        schema="CLEANED",
        allowed_statement_types={"CREATE"},
    )

    assert connection.last_cursor.executed == (sql, None)


def test_create_schema_cannot_escape_the_explicit_namespace_scope(monkeypatch):
    from app.services.security.sql_guard import SQLAnalysis

    monkeypatch.setenv("SNOWFLAKE_ALLOWED_TABLES", "DB1.PUBLIC.CUSTOMERS")
    gateway = SnowflakeExecutionGateway(Connection())
    gateway.guard.analyze = lambda _sql: SQLAnalysis(
        statement_type="CREATE", tables=["db1.other_schema"], parser="test"
    )

    with pytest.raises(PermissionError, match="CREATE SCHEMA requires an explicit exact namespace scope"):
        gateway.execute(
            'CREATE SCHEMA IF NOT EXISTS "DB1"."OTHER_SCHEMA"',
            allowed_tables={"DB1.CLEANED"},
            database="DB1",
            schema="CLEANED",
            allowed_statement_types={"CREATE"},
        )



def _recording_schema_ddl_gateway(monkeypatch):
    from app.services.security.sql_guard import SQLAnalysis

    class Cursor:
        description = []
        rowcount = 0
        sfqid = "schema-query-id"

        def __init__(self):
            self.executed = None

        def execute(self, sql, params=None):
            self.executed = (sql, params)

        def fetchall(self):
            return []

        def fetchone(self):
            return None

        def close(self):
            pass

    class DDLConnection:
        def __init__(self):
            self.last_cursor = Cursor()

        def cursor(self):
            return self.last_cursor

    connection = DDLConnection()
    gateway = SnowflakeExecutionGateway(connection)
    # Simulate SQLGlot variants that classify CREATE correctly but don't expose
    # the schema namespace in analysis.tables.
    gateway.guard.analyze = lambda _sql: SQLAnalysis(
        statement_type="CREATE", tables=[], parser="test"
    )
    return connection, gateway


def test_create_schema_namespace_is_checked_when_parser_has_no_table_nodes(monkeypatch):
    connection, gateway = _recording_schema_ddl_gateway(monkeypatch)
    sql = 'CREATE SCHEMA IF NOT EXISTS "DB1"."CURATED"'

    gateway.execute(
        sql,
        allowed_tables={"DB1.CURATED"},
        database="DB1",
        schema="CURATED",
        allowed_statement_types={"CREATE"},
    )
    assert connection.last_cursor.executed == (sql, None)


def test_create_schema_rejects_sql_target_different_from_allowlisted_namespace(monkeypatch):
    connection, gateway = _recording_schema_ddl_gateway(monkeypatch)
    sql = 'CREATE SCHEMA IF NOT EXISTS "DB1"."OTHER_SCHEMA"'

    with pytest.raises(PermissionError, match="CREATE SCHEMA requires an explicit exact namespace scope"):
        gateway.execute(
            sql,
            allowed_tables={"DB1.CURATED"},
            database="DB1",
            schema="CURATED",
            allowed_statement_types={"CREATE"},
        )
    assert connection.last_cursor.executed is None
