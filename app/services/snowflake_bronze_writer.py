import logging

logger = logging.getLogger(__name__)
import re
from datetime import datetime, timezone

import pandas as pd
from app.services.change_detection import add_row_hash
from snowflake.connector.pandas_tools import write_pandas


_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_$]*$"
)


class SnowflakeBronzeWriter:
    """Writes ingestion batches into Snowflake BRONZE."""

    def build_table_name(
        self,
        project_id: str,
        target_table: str,
        batch_id: str,
    ) -> str:
        """Build a project-isolated physical Bronze table name.

        The project is part of the physical identifier because batch IDs are
        intentionally scoped to project + dataset + target table. Without
        the project component, two independent projects can both create
        ``<TARGET>_BATCH_001`` and write into the same Snowflake table.
        """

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

    def prepare_batch(
        self,
        dataframe: pd.DataFrame,
        batch_id: str,
    ) -> pd.DataFrame:
        if dataframe.empty:
            raise ValueError(
                "Cannot ingest an empty DataFrame"
            )

        if not _IDENTIFIER_PATTERN.fullmatch(batch_id):
            raise ValueError(
                f"Invalid batch identifier: {batch_id}"
            )

        if dataframe.columns.duplicated().any():
            raise ValueError(
                "DataFrame contains duplicate column names"
            )

        result = add_row_hash(dataframe)

        result["_BATCH_ID"] = batch_id
        result["_INGESTED_AT"] = datetime.now(
            timezone.utc
        )

        return result

    def write(
        self,
        connection,
        dataframe: pd.DataFrame,
        table_name: str,
        batch_id: str,
    ) -> dict:
        prepared = self.prepare_batch(
            dataframe,
            batch_id,
        )
        logger.debug("BRONZE TABLE BEING CREATED:", repr(table_name))
        success, _, rows_written, _ = write_pandas(
        connection,
        prepared,
        table_name,
        auto_create_table=True,
        overwrite=False,
        use_logical_type=True,
    )

        

        return {
            "success": success,
            "table_name": table_name,
            "rows_written": rows_written,
        }
