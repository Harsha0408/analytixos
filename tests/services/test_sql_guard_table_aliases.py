"""Regression coverage for exact allowlist matching on aliased relations."""
from app.services.security.sql_guard import SQLGuard, _sqlglot_table_name_without_alias


class FakeTableExpression:
    """Small expression double for the alias-stripping helper's contract."""

    def __init__(self, name: str, alias: str | None = None):
        self.name = name
        self.args = {"alias": alias}

    def copy(self):
        return FakeTableExpression(self.name, self.args.get("alias"))

    def set(self, key, value):
        self.args[key] = value

    def sql(self, *, dialect: str, identify: bool):
        assert dialect == "snowflake"
        assert identify is False
        alias = self.args.get("alias")
        return f'{self.name}{f" AS {alias}" if alias else ""}'


def test_table_name_helper_removes_alias_but_preserves_qualified_name():
    table = FakeTableExpression(
        '"AUTO_ANALYTICS_DB"."CLEANED"."pilot_transactions_cleaned"', alias="c"
    )

    assert _sqlglot_table_name_without_alias(table) == (
        '"AUTO_ANALYTICS_DB"."CLEANED"."pilot_transactions_cleaned"'
    )
    # Confirm the helper doesn't mutate SQLGlot's original expression.
    assert table.args["alias"] == "c"


def test_sqlglot_table_catalog_excludes_join_aliases_for_allowlist_matching():
    import pytest
    pytest.importorskip("sqlglot")

    child = '"AUTO_ANALYTICS_DB"."CLEANED"."pilot_75b1014650e2_transactions_cleaned"'
    parent = '"AUTO_ANALYTICS_DB"."CLEANED"."pilot_75b1014650e2_disputes_cleaned"'
    sql = (
        f"SELECT COUNT(*) FROM {child} c "
        f"LEFT JOIN {parent} p ON c.\"CUSTOMER_ID\" = p.\"CUSTOMER_ID\" "
        f"WHERE c.\"CUSTOMER_ID\" IS NOT NULL AND p.\"CUSTOMER_ID\" IS NULL"
    )
    expected = {
        "auto_analytics_db.cleaned.pilot_75b1014650e2_transactions_cleaned",
        "auto_analytics_db.cleaned.pilot_75b1014650e2_disputes_cleaned",
    }

    guard = SQLGuard()
    analysis = guard.analyze(sql)

    assert set(analysis.tables) == expected
    assert analysis.aliases["c"] == "auto_analytics_db.cleaned.pilot_75b1014650e2_transactions_cleaned"
    assert analysis.aliases["p"] == "auto_analytics_db.cleaned.pilot_75b1014650e2_disputes_cleaned"
    guard.validate(sql, allowed_tables=expected, allowed_statement_types={"SELECT"})


def test_lexical_guard_treats_ctes_as_query_local_relations():
    sql = (
        'WITH numerator_aggregate AS ('
        'SELECT SUM("order"."revenue") AS VALUE '
        'FROM "AUTO_ANALYTICS_DB"."CURATED"."order"), '
        'denominator_aggregate AS ('
        'SELECT COUNT("customer"."customer_id") AS VALUE '
        'FROM "AUTO_ANALYTICS_DB"."CURATED"."customer") '
        'SELECT numerator_aggregate.VALUE / '
        'NULLIF(denominator_aggregate.VALUE, 0) AS "ratio" '
        'FROM numerator_aggregate CROSS JOIN denominator_aggregate'
    )
    guard = SQLGuard(allow_lexical_fallback=True)
    analysis = guard.analyze(sql)
    assert set(analysis.tables) == {
        "auto_analytics_db.curated.order",
        "auto_analytics_db.curated.customer",
    }
    guard.validate(
        sql,
        allowed_tables={
            "AUTO_ANALYTICS_DB.CURATED.order",
            "AUTO_ANALYTICS_DB.CURATED.customer",
        },
        table_columns={
            "AUTO_ANALYTICS_DB.CURATED.order": {"revenue"},
            "order": {"revenue"},
            "customer": {"customer_id"},
            "numerator_aggregate": {"VALUE"},
            "denominator_aggregate": {"VALUE"},
        },
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
        allowed_statement_types={"SELECT"},
        strict_columns=True,
    )
