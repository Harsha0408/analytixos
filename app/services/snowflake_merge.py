
from app.artifacts.merge_plan import MergePlan


def validate_identifier(identifier: str) -> str:
    """Validate a Snowflake identifier and return its normalized value.

    MERGE callers use this as a safety boundary before identifiers
    are interpolated into SQL.
    """
    if not isinstance(identifier, str):
        raise ValueError(
            f"Snowflake identifier must be a string: {identifier}"
        )

    value = identifier.strip()

    if not value:
        raise ValueError("Snowflake identifier cannot be empty")

    # Accept ordinary Snowflake identifiers only. Quoting is still
    # performed separately by quote_identifier().
    if not __import__('re').fullmatch(
        r"[A-Za-z_][A-Za-z0-9_$]*",
        value,
    ):
        raise ValueError(
            f"Invalid Snowflake identifier: {identifier}"
        )

    return value


def quote_identifier(identifier: str) -> str:
    if not isinstance(identifier, str):
        raise ValueError(
            f"Snowflake identifier must be a string: {identifier}"
        )

    identifier = identifier.strip()

    if not identifier:
        raise ValueError(
            "Snowflake identifier cannot be empty"
        )

    escaped = identifier.replace('"', '""')

    return f'"{escaped}"'

def generate_merge_sql(plan: MergePlan) -> str:
    target = quote_identifier(plan.target_table)
    source = quote_identifier(plan.source_table)

    columns = [quote_identifier(c) for c in plan.columns]
    keys = [quote_identifier(k) for k in plan.business_keys]
    hash_column = quote_identifier(plan.hash_column)

    on_clause = " AND ".join(
        f"target.{key} = source.{key}"
        for key in keys
    )

    update_columns = [
        column
        for column in columns
        if column not in keys and column != hash_column
    ]

    if not update_columns:
        raise ValueError(
            "MERGE requires at least one non-key, non-hash column to update"
        )

    update_clause = ", ".join(
        f"target.{column} = source.{column}"
        for column in update_columns
    )

    insert_columns = ", ".join(columns)
    insert_values = ", ".join(
        f"source.{column}"
        for column in columns
    )

    return f"""MERGE INTO {target} AS target
USING {source} AS source
ON {on_clause}
WHEN MATCHED
    AND target.{hash_column} <> source.{hash_column}
THEN UPDATE SET
    {update_clause},
    target.{hash_column} = source.{hash_column}
WHEN NOT MATCHED
THEN INSERT ({insert_columns})
VALUES ({insert_values});"""
