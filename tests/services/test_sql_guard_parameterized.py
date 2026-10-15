
import importlib.util

import pytest

from app.services.security.sql_guard import SQLGuard


def test_parameterized_snowflake_query_parses_with_bind_placeholders():
    if importlib.util.find_spec("sqlglot") is None:
        pytest.skip("SQLGlot AST parsing requires the declared sqlglot dependency")
    sql = '''
        SELECT PROJECT_ID, DATASET_ID, TARGET_TABLE, FILE_HASH
        FROM "AUTO_ANALYTICS_DB"."BRONZE"."_INGESTION_BATCHES"
        WHERE PROJECT_ID = %s
          AND DATASET_ID = %s
          AND TARGET_TABLE = %s
          AND FILE_HASH = %s
        ORDER BY CREATED_AT DESC
    '''

    analysis = SQLGuard().analyze(sql)

    assert analysis.parser == "sqlglot"
    assert analysis.statement_type == "SELECT"
    assert analysis.tables == [
        "auto_analytics_db.bronze._ingestion_batches"
    ]


def test_placeholder_normalization_preserves_quoted_text():
    from app.services.security.sql_guard import (
        _normalize_bind_placeholders_for_parser,
    )

    sql = "SELECT '%s' AS literal_text WHERE PROJECT_ID = %s"

    normalized = _normalize_bind_placeholders_for_parser(sql)

    assert normalized == "SELECT '%s' AS literal_text WHERE PROJECT_ID = ?"


def test_parameterized_query_still_rejects_multiple_statements():
    sql = "SELECT PROJECT_ID FROM MY_TABLE WHERE PROJECT_ID = %s; DROP TABLE MY_TABLE"

    try:
        SQLGuard().analyze(sql)
    except ValueError:
        pass
    else:
        raise AssertionError("Multiple statements must be rejected")


def test_strict_column_guard_allows_select_alias_in_order_by():
    if importlib.util.find_spec("sqlglot") is None:
        pytest.skip("SQLGlot AST alias resolution requires the declared sqlglot dependency")
    table = "AUTO_ANALYTICS_DB.CURATED.FACT_DISPUTE"
    sql = (
        'SELECT "txn_type" AS DIMENSION, SUM("amount") AS VALUE '
        'FROM "AUTO_ANALYTICS_DB"."CURATED"."FACT_DISPUTE" '
        'WHERE "amount" IS NOT NULL AND "txn_type" IS NOT NULL '
        'GROUP BY 1 ORDER BY VALUE DESC LIMIT 20'
    )
    analysis = SQLGuard().validate(
        sql,
        allowed_tables={table},
        table_columns={table: {"txn_type", "amount"}},
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
        strict_columns=True,
    )
    assert analysis.statement_type == "SELECT"


def test_strict_column_guard_still_rejects_unknown_order_by_identifier():
    if importlib.util.find_spec("sqlglot") is None:
        pytest.skip("SQLGlot AST alias resolution requires the declared sqlglot dependency")
    table = "AUTO_ANALYTICS_DB.CURATED.FACT_DISPUTE"
    sql = (
        'SELECT SUM("amount") AS VALUE '
        'FROM "AUTO_ANALYTICS_DB"."CURATED"."FACT_DISPUTE" '
        'ORDER BY NOT_A_REAL_COLUMN DESC'
    )
    with pytest.raises(ValueError, match="unknown column"):
        SQLGuard().validate(
            sql,
            allowed_tables={table},
            table_columns={table: {"amount"}},
            database="AUTO_ANALYTICS_DB",
            schema="CURATED",
            strict_columns=True,
        )


def test_strict_column_guard_does_not_treat_output_alias_as_source_column_in_where():
    if importlib.util.find_spec("sqlglot") is None:
        pytest.skip("SQLGlot AST alias resolution requires the declared sqlglot dependency")
    table = "AUTO_ANALYTICS_DB.CURATED.FACT_DISPUTE"
    sql = (
        'SELECT SUM("amount") AS VALUE '
        'FROM "AUTO_ANALYTICS_DB"."CURATED"."FACT_DISPUTE" '
        'WHERE VALUE > 0'
    )
    with pytest.raises(ValueError, match="unknown column"):
        SQLGuard().validate(
            sql,
            allowed_tables={table},
            table_columns={table: {"amount"}},
            database="AUTO_ANALYTICS_DB",
            schema="CURATED",
            strict_columns=True,
        )
