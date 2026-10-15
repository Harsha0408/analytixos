from __future__ import annotations

import re

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class SnowflakeSchemaManager:
    """Create or verify a specifically scoped Snowflake schema.

    Schema provisioning always goes through the central SQL gateway. This
    helper never grants privileges and never infers a broader namespace from
    user data.
    """

    IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway or (
            SnowflakeExecutionGateway(connection)
            if connection is not None else None
        )

    @classmethod
    def _quote_identifier(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Snowflake identifier must be a string: {value!r}")
        value = value.strip()
        if not cls.IDENTIFIER.fullmatch(value):
            raise ValueError(f"Invalid Snowflake identifier: {value!r}")
        return '"' + value.replace('"', '""') + '"'

    def ensure_schema(self, database: str, schema: str) -> None:
        if self.gateway is None:
            raise RuntimeError("Snowflake schema provisioning requires a configured connection")
        database = str(database).strip()
        schema = str(schema).strip()
        namespace = f"{database}.{schema}"
        sql = (
            "CREATE SCHEMA IF NOT EXISTS "
            f"{self._quote_identifier(database)}.{self._quote_identifier(schema)}"
        )
        # This is an exact namespace scope, not a data-table allowlist entry.
        self.gateway.execute(
            sql,
            allowed_tables={namespace},
            database=database,
            schema=schema,
            allowed_statement_types={"CREATE"},
        )
