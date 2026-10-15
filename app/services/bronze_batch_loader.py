import re

import pandas as pd


_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_$]*$"
)


class BronzeBatchLoader:
    """Prepares validated DataFrames for Snowflake BRONZE batches."""

    def build_batch_table_name(
        self,
        project_id: str,
        target_table: str,
        batch_id: str,
    ) -> str:
        """Build the same project-isolated Bronze name as the writer."""

        project = project_id.upper()
        target = target_table.upper()
        batch = batch_id.upper()

        for value, label in (
            (project, "project identifier"),
            (target, "target table identifier"),
            (batch, "batch identifier"),
        ):
            if not _IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(
                    f"Invalid {label}: {value}"
                )

        return f"{project}_{target}_{batch}"

    def prepare_dataframe(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        if dataframe.columns.duplicated().any():
            raise ValueError(
                "DataFrame contains duplicate column names"
            )

        if dataframe.empty:
            raise ValueError(
                "Cannot ingest an empty DataFrame"
            )

        return dataframe.copy()
