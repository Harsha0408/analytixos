from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class IngestionBatchRegistry:
    """Project-scoped ingestion registry with idempotency and lineage."""

    def __init__(self, connection, database: str | None = None, schema: str = "BRONZE", gateway=None):
        self.connection = connection
        self.database = database or os.getenv("INGESTION_REGISTRY_DATABASE") or os.getenv("SNOWFLAKE_DATABASE")
        self.schema = schema or os.getenv("INGESTION_REGISTRY_SCHEMA", "BRONZE")
        if not self.database:
            raise ValueError("Ingestion registry database is not configured")
        self.gateway = gateway or SnowflakeExecutionGateway(connection)

    @property
    def registry_table(self) -> str:
        return f'"{self.database}"."{self.schema}"."_INGESTION_BATCHES"'

    def _execute(self, sql: str, params=None):
        return self.gateway.execute(
            sql, params=params, allowed_tables={self.registry_table},
            table_columns={self.registry_table: {
                "PROJECT_ID", "DATASET_ID", "TARGET_TABLE", "BATCH_ID", "SOURCE_FILENAME",
                "FILE_HASH", "BRONZE_TABLE", "INGESTION_MODE", "RECORDS_RECEIVED", "STATUS",
                "SOURCE_MAX_TIMESTAMP", "CREATED_AT",
            }},
            database=self.database, schema=self.schema,
            allowed_statement_types={"SELECT", "CREATE", "ALTER", "INSERT"},
        )

    def ensure_table(self) -> None:
        sql = f"""
        CREATE TABLE IF NOT EXISTS {self.registry_table} (
            PROJECT_ID VARCHAR, DATASET_ID VARCHAR, TARGET_TABLE VARCHAR, BATCH_ID VARCHAR,
            SOURCE_FILENAME VARCHAR, FILE_HASH VARCHAR, BRONZE_TABLE VARCHAR, INGESTION_MODE VARCHAR,
            RECORDS_RECEIVED NUMBER, STATUS VARCHAR, SOURCE_MAX_TIMESTAMP TIMESTAMP_TZ, CREATED_AT TIMESTAMP_TZ
        )
        """
        self.gateway.execute(sql, allowed_tables={self.registry_table}, database=self.database, schema=self.schema, allowed_statement_types={"CREATE"})

    def find_existing(self, *, project_id: str, dataset_id: str, target_table: str, file_hash: str) -> dict | None:
        self.ensure_table()
        sql = f"""SELECT BATCH_ID, BRONZE_TABLE, STATUS, RECORDS_RECEIVED, SOURCE_MAX_TIMESTAMP FROM {self.registry_table}
                  WHERE PROJECT_ID = %s AND DATASET_ID = %s AND TARGET_TABLE = %s AND FILE_HASH = %s
                  ORDER BY CREATED_AT DESC LIMIT 1"""
        result = self._execute(sql, params=(project_id, dataset_id, target_table.upper(), file_hash))
        if not result.rows:
            return None
        row = result.rows[0]
        return {"batch_id": row[0], "bronze_table": row[1], "status": row[2], "records_received": row[3], "source_max_timestamp": row[4]}

    def next_batch_id(self, project_id: str, dataset_id: str, target_table: str, source_filename: str, ingestion_mode: str) -> str:
        self.ensure_table()
        sql = f"""SELECT COALESCE(MAX(TRY_TO_NUMBER(SPLIT_PART(BATCH_ID, '_', 2))), 0) FROM {self.registry_table}
                  WHERE PROJECT_ID = %s AND DATASET_ID = %s AND TARGET_TABLE = %s"""
        result = self._execute(sql, params=(project_id, dataset_id, target_table.upper()))
        current_number = int(result.rows[0][0] or 0) if result.rows else 0
        return f"batch_{current_number + 1:03d}"

    def get_batch(self, *, project_id: str, batch_id: str) -> dict | None:
        self.ensure_table()
        sql = f"""SELECT PROJECT_ID, DATASET_ID, TARGET_TABLE, BATCH_ID, SOURCE_FILENAME, INGESTION_MODE,
                         RECORDS_RECEIVED, FILE_HASH, BRONZE_TABLE, SOURCE_MAX_TIMESTAMP, STATUS
                  FROM {self.registry_table}
                  WHERE PROJECT_ID = %s AND BATCH_ID = %s
                  ORDER BY CREATED_AT DESC LIMIT 1"""
        result = self._execute(sql, params=(project_id, batch_id))
        if not result.rows:
            return None
        row = result.rows[0]
        return {
            "project_id": row[0], "dataset_id": row[1], "target_table": row[2],
            "batch_id": row[3], "source_filename": row[4], "ingestion_mode": row[5],
            "records_received": row[6], "file_hash": row[7], "bronze_table": row[8],
            "source_max_timestamp": row[9], "status": row[10],
        }

    def latest_batch(self, project_id: str, dataset_id: str, target_table: str) -> dict | None:
        self.ensure_table()
        sql = f"""SELECT BATCH_ID, BRONZE_TABLE, SOURCE_MAX_TIMESTAMP FROM {self.registry_table}
                  WHERE PROJECT_ID = %s AND DATASET_ID = %s AND TARGET_TABLE = %s
                  ORDER BY CREATED_AT DESC LIMIT 1"""
        result = self._execute(sql, params=(project_id, dataset_id, target_table.upper()))
        if not result.rows:
            return None
        row = result.rows[0]
        return {"batch_id": row[0], "bronze_table": row[1], "source_max_timestamp": row[2]}

    def latest_batch_id(self, project_id: str, dataset_id: str, target_table: str) -> str | None:
        self.ensure_table()
        sql = f"""SELECT BATCH_ID FROM {self.registry_table}
                  WHERE PROJECT_ID = %s AND DATASET_ID = %s AND TARGET_TABLE = %s
                  ORDER BY CREATED_AT DESC LIMIT 1"""
        result = self._execute(sql, params=(project_id, dataset_id, target_table.upper()))
        return result.rows[0][0] if result.rows else None

    def register(self, project_id: str, dataset_id: str, target_table: str, batch_id: str, source_filename: str, ingestion_mode: str, records_received: int, file_hash: str | None = None, bronze_table: str | None = None, source_max_timestamp=None, status: str = "COMPLETED") -> None:
        self.ensure_table()
        sql = f"""INSERT INTO {self.registry_table}
            (PROJECT_ID, DATASET_ID, TARGET_TABLE, BATCH_ID, SOURCE_FILENAME, FILE_HASH, BRONZE_TABLE, INGESTION_MODE, RECORDS_RECEIVED, STATUS, SOURCE_MAX_TIMESTAMP, CREATED_AT)
            SELECT %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s"""
        params = (project_id, dataset_id, target_table.upper(), batch_id, source_filename, file_hash, bronze_table, ingestion_mode, records_received, status, source_max_timestamp, datetime.now(timezone.utc))
        self._execute(sql, params=params)

    @staticmethod
    def file_hash(path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
