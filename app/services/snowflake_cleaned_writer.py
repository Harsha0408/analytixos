from __future__ import annotations

import re
from datetime import datetime, timezone

from snowflake.connector.pandas_tools import write_pandas
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.snowflake_schema_manager import SnowflakeSchemaManager


class SnowflakeCleanedWriter:
    """Materialize prepared data into project-scoped CLEANED tables."""

    IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway or SnowflakeExecutionGateway(connection)
        self.schema_manager = SnowflakeSchemaManager(connection, gateway=self.gateway)

    @classmethod
    def quote(cls, value: str) -> str:
        value = str(value).strip()
        if not cls.IDENTIFIER.fullmatch(value):
            raise ValueError(f"Invalid Snowflake identifier: {value}")
        return f'"{value.replace(chr(34), chr(34) * 2)}"'

    def ensure_schema(self, database: str, schema: str) -> None:
        self.schema_manager.ensure_schema(database, schema)

    def table_name(self, project_id: str, target_table: str) -> str:
        project = re.sub(r"[^A-Za-z0-9_$]+", "_", str(project_id).upper()).strip("_") or "PROJECT"
        target = re.sub(r"[^A-Za-z0-9_$]+", "_", str(target_table).upper()).strip("_") or "DATA"
        return f"{project}_{target}_CLEANED"

    def write(self, dataframe, *, database: str, schema: str, project_id: str, target_table: str) -> dict:
        if dataframe.empty:
            raise ValueError(f"Cannot materialize empty cleaned table: {target_table}")
        self.ensure_schema(database, schema)
        table = self.table_name(project_id, target_table)
        success, _, rows_written, _ = write_pandas(
            self.connection,
            dataframe,
            table,
            database=database,
            schema=schema,
            auto_create_table=True,
            overwrite=True,
            use_logical_type=True,
            # Prepared column names are canonical lowercase identifiers. Keep
            # them quoted and case-sensitive so downstream SQL can address the
            # exact schema represented by the prepared DataFrame.
            quote_identifiers=True,
        )
        return {
            "table_name": table,
            "rows_written": rows_written,
            "success": bool(success),
            "written_at": datetime.now(timezone.utc).isoformat(),
        }
