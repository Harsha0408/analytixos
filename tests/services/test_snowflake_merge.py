import pytest
from pydantic import ValidationError

from app.artifacts.merge_plan import MergePlan
from app.services.snowflake_merge import (
    generate_merge_sql,
    validate_identifier,
)


def valid_plan():
    return MergePlan(
        target_table="CUSTOMERS",
        source_table="CUSTOMERS_BATCH",
        business_keys=["CUSTOMER_ID"],
        columns=[
            "CUSTOMER_ID",
            "NAME",
            "CITY",
            "ROW_HASH",
        ],
        hash_column="ROW_HASH",
    )


def test_merge_sql_contains_merge():
    sql = generate_merge_sql(valid_plan())

    assert sql.startswith("MERGE INTO")


def test_merge_sql_contains_source():
    sql = generate_merge_sql(valid_plan())

    assert 'USING "CUSTOMERS_BATCH"' in sql


def test_business_key_used_in_join():
    sql = generate_merge_sql(valid_plan())

    assert 'target."CUSTOMER_ID" = source."CUSTOMER_ID"' in sql


def test_hash_used_for_change_detection():
    sql = generate_merge_sql(valid_plan())

    assert 'target."ROW_HASH" <> source."ROW_HASH"' in sql


def test_update_clause_excludes_business_key():
    sql = generate_merge_sql(valid_plan())

    assert 'target."CUSTOMER_ID" = source."CUSTOMER_ID"' not in (
        sql.split("THEN UPDATE SET")[1].split("WHEN NOT MATCHED")[0]
    )


def test_insert_clause_contains_columns():
    sql = generate_merge_sql(valid_plan())

    assert 'THEN INSERT ("CUSTOMER_ID", "NAME", "CITY", "ROW_HASH")' in sql


def test_update_clause_contains_changed_columns():
    sql = generate_merge_sql(valid_plan())

    update_section = sql.split("THEN UPDATE SET")[1].split("WHEN NOT MATCHED")[0]

    assert 'target."NAME" = source."NAME"' in update_section
    assert 'target."CITY" = source."CITY"' in update_section


def test_invalid_identifier_rejected():
    with pytest.raises(ValueError):
        validate_identifier("CUSTOMERS; DROP TABLE USERS")


def test_invalid_identifier_with_space_rejected():
    with pytest.raises(ValueError):
        validate_identifier("CUSTOMERS BATCH")


def test_invalid_plan_empty_business_keys_rejected():
    with pytest.raises(ValidationError):
        MergePlan(
            target_table="CUSTOMERS",
            source_table="CUSTOMERS_BATCH",
            business_keys=[],
            columns=["CUSTOMER_ID", "NAME", "ROW_HASH"],
            hash_column="ROW_HASH",
        )


def test_merge_requires_updatable_column():
    plan = MergePlan(
        target_table="CUSTOMERS",
        source_table="CUSTOMERS_BATCH",
        business_keys=["CUSTOMER_ID"],
        columns=["CUSTOMER_ID", "ROW_HASH"],
        hash_column="ROW_HASH",
    )

    with pytest.raises(ValueError):
        generate_merge_sql(plan)


def test_unknown_merge_plan_field_rejected():
    with pytest.raises(ValidationError):
        MergePlan(
            target_table="CUSTOMERS",
            source_table="CUSTOMERS_BATCH",
            business_keys=["CUSTOMER_ID"],
            columns=["CUSTOMER_ID", "NAME", "ROW_HASH"],
            hash_column="ROW_HASH",
            hallucinated_field="bad",
        )
