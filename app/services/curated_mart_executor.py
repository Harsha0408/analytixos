
import re

from app.artifacts.mart_execution_plan import (
    MartExecutionPlan,
)
from app.services.snowflake_schema_manager import SnowflakeSchemaManager
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class CuratedMartExecutor:
    """
    Controlled execution boundary for CURATED mart
    materialization.

    SQL is generated only from a validated
    MartExecutionPlan.

    Arbitrary agent-generated SQL is not accepted.
    """

    def __init__(self, connection=None, gateway=None):
        self.connection = connection
        self.gateway = gateway

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:

        if not isinstance(identifier,str):
            raise ValueError(
                f" Snowflake identifier must be a string: {identifier}"
            )
        identifier= identifier.strip()

        if not identifier:
            raise ValueError(
                "Snowflake identifier cannot be empty"
            )

        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_$]*",
            identifier,
        ):
            raise ValueError(
                f"Invalid Snowflake identifier: {identifier}"
            )

        escaped = identifier.replace('"','""')

        return f'"{escaped}"'

    def compile_sql(
        self,
        execution_object,
    ) -> str:

        source = ".".join(
            [
                self._quote_identifier(
                    execution_object.source_database
                ),
                self._quote_identifier(
                    execution_object.source_schema
                ),
                self._quote_identifier(
                    execution_object.source_table
                ),
            ]
        )

        target = ".".join(
            [
                self._quote_identifier(
                    execution_object.target_database
                ),
                self._quote_identifier(
                    execution_object.target_schema
                ),
                self._quote_identifier(
                    execution_object.target_table
                ),
            ]
        )

        columns = ", ".join(
            self._quote_identifier(column)
            for column in execution_object.columns
        )

        strategy = getattr(execution_object, "strategy", "table").lower()
        if strategy == "dynamic_table":
            warehouse = getattr(execution_object, "warehouse", None)
            if not warehouse:
                # Preserve safe local behavior: without an explicitly configured
                # warehouse the executor falls back to a regular table.
                strategy = "table"
            else:
                lag = getattr(execution_object, "target_lag", None) or "60 minutes"
                return (
                    f"CREATE OR REPLACE DYNAMIC TABLE {target} "
                    f"TARGET_LAG = '{lag}' WAREHOUSE = {self._quote_identifier(warehouse)} "
                    f"REFRESH_MODE = INCREMENTAL AS SELECT {columns} FROM {source}"
                )

        if strategy == "transient_table":
            return f"""
CREATE OR REPLACE TRANSIENT TABLE {target}
AS
SELECT
    {columns}
FROM {source}
""".strip()

        return f"""
CREATE OR REPLACE TABLE {target}
AS
SELECT
    {columns}
FROM {source}
""".strip()

    def execute(
        self,
        plan: MartExecutionPlan,
    ) -> list[dict]:

        if self.connection is None:
            raise RuntimeError(
                "Snowflake connection is not configured"
            )

        results = []
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        schema_manager = SnowflakeSchemaManager(self.connection, gateway=gateway)
        ensured_namespaces: set[tuple[str, str]] = set()

        for execution_object in plan.objects:
            target_namespace = (
                execution_object.target_database,
                execution_object.target_schema,
            )
            if target_namespace not in ensured_namespaces:
                try:
                    schema_manager.ensure_schema(*target_namespace)
                except Exception as exc:
                    database_name, schema_name = target_namespace
                    raise RuntimeError(
                        f"Unable to ensure target schema {database_name}.{schema_name} "
                        f"for mart object {execution_object.logical_name!r}. If the schema "
                        "does not exist, the active role needs CREATE SCHEMA on the database; "
                        "if it exists, verify USAGE on the schema and CREATE TABLE on the schema. "
                        f"Underlying Snowflake error: {type(exc).__name__}: {exc}"
                    ) from exc
                ensured_namespaces.add(target_namespace)

            sql = self.compile_sql(execution_object)

            allowed_tables = {
                f"{execution_object.source_database}.{execution_object.source_schema}.{execution_object.source_table}",
                f"{execution_object.target_database}.{execution_object.target_schema}.{execution_object.target_table}",
            }
            result = gateway.execute(
                sql, allowed_tables=allowed_tables,
                database=execution_object.target_database,
                schema=execution_object.target_schema,
                allowed_statement_types={"CREATE"},
            )
            query_id = result.query_id
            results.append({
                "logical_name": execution_object.logical_name,
                "source_table": execution_object.source_table,
                "target_table": execution_object.target_table,
                "query_id": query_id,
                "strategy": getattr(execution_object, "strategy", "table"),
            })

        return results