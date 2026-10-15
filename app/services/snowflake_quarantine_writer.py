from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd
from snowflake.connector.pandas_tools import write_pandas


class SnowflakeQuarantineWriter:
    """Persist records that cannot be safely cleaned into project-scoped quarantine tables."""

    IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")

    def __init__(self, connection):
        self.connection = connection

    @classmethod
    def _quote(cls, value: str) -> str:
        if not cls.IDENTIFIER.fullmatch(str(value)):
            raise ValueError(f"Invalid Snowflake identifier: {value}")
        return f'"{value}"'

    @classmethod
    def table_name(cls, project_id: str, source_table: str) -> str:
        p = re.sub(r"[^A-Za-z0-9_$]+", "_", str(project_id).upper()).strip("_") or "PROJECT"
        t = re.sub(r"[^A-Za-z0-9_$]+", "_", str(source_table).upper()).strip("_") or "DATA"
        return f"{p}_{t}_QUARANTINE"

    def write(self, records: pd.DataFrame, *, database: str, schema: str, project_id: str, source_table: str, reason: str) -> dict:
        if records.empty:
            return {"success": True, "rows_written": 0, "table_name": None}
        frame = records.copy().reset_index(drop=True)
        frame.insert(0, "_QUARANTINED_AT", datetime.now(timezone.utc).isoformat())
        frame.insert(0, "_QUARANTINE_REASON", reason)
        frame.insert(0, "_SOURCE_TABLE", source_table)
        table = self.table_name(project_id, source_table)
        success, _, rows_written, _ = write_pandas(
            self.connection,
            frame,
            table,
            database=database,
            schema=schema,
            auto_create_table=True,
            overwrite=False,
            use_logical_type=True,
        )
        return {"success": bool(success), "rows_written": int(rows_written or 0), "table_name": table}
