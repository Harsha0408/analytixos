from app.artifacts.merge_plan import MergePlan


class MergePlanBuilder:
    """
    Builds a deterministic MergePlan from validated ingestion
    metadata and the prepared Bronze batch schema.

    This service does not generate SQL and does not execute
    Snowflake statements.
    """

    def build(
        self,
        target_table: str,
        source_table: str,
        business_keys: list[str],
        columns: list[str],
        hash_column: str = "ROW_HASH",
    ) -> MergePlan:

        if not business_keys:
            raise ValueError(
                "MergePlan requires at least one business key"
            )

        if not columns:
            raise ValueError(
                "MergePlan requires at least one column"
            )

        missing_keys = [
            key
            for key in business_keys
            if key not in columns
        ]

        if missing_keys:
            raise ValueError(
                "Business key column(s) missing from "
                f"source columns: {missing_keys}"
            )

        if hash_column not in columns:
            raise ValueError(
                f"Hash column '{hash_column}' "
                "is missing from source columns"
            )

        if hash_column in business_keys:
            raise ValueError(
                "Hash column cannot be a business key"
            )

        return MergePlan(
            target_table=target_table,
            source_table=source_table,
            business_keys=business_keys,
            columns=columns,
            hash_column=hash_column,
        )