from app.services.snowflake_cleaned_writer import SnowflakeCleanedWriter


class RecordingGateway:
    def __init__(self):
        self.calls = []

    def execute(self, sql, **kwargs):
        self.calls.append((sql, kwargs))
        return None


def test_create_schema_passes_exact_namespace_allowlist():
    gateway = RecordingGateway()
    writer = SnowflakeCleanedWriter(connection=object(), gateway=gateway)

    writer.ensure_schema("AUTO_ANALYTICS_DB", "CLEANED")

    assert len(gateway.calls) == 1
    sql, kwargs = gateway.calls[0]
    assert sql == 'CREATE SCHEMA IF NOT EXISTS "AUTO_ANALYTICS_DB"."CLEANED"'
    assert kwargs["allowed_tables"] == {"AUTO_ANALYTICS_DB.CLEANED"}
    assert kwargs["database"] == "AUTO_ANALYTICS_DB"
    assert kwargs["schema"] == "CLEANED"
    assert kwargs["allowed_statement_types"] == {"CREATE"}


def test_cleaned_writer_explicitly_preserves_canonical_column_identifiers(monkeypatch):
    import pandas as pd
    import app.services.snowflake_cleaned_writer as module

    calls = []

    def fake_write_pandas(connection, dataframe, table, **kwargs):
        calls.append((list(dataframe.columns), table, kwargs))
        return True, 1, len(dataframe), None

    monkeypatch.setattr(module, "write_pandas", fake_write_pandas)
    gateway = RecordingGateway()
    writer = SnowflakeCleanedWriter(connection=object(), gateway=gateway)

    writer.write(
        pd.DataFrame({"customer_id": [1], "txn_amount": [10.5]}),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
        project_id="project_test",
        target_table="transactions",
    )

    assert len(calls) == 1
    columns, _, kwargs = calls[0]
    assert columns == ["customer_id", "txn_amount"]
    assert kwargs["quote_identifiers"] is True


def test_schema_manager_validates_schema_identifiers_before_execution():
    from app.services.snowflake_schema_manager import SnowflakeSchemaManager
    gateway = RecordingGateway()
    manager = SnowflakeSchemaManager(connection=object(), gateway=gateway)

    import pytest
    with pytest.raises(ValueError, match="Invalid Snowflake identifier"):
        manager.ensure_schema("AUTO_ANALYTICS_DB", "CURATED; DROP TABLE T")
    assert gateway.calls == []
