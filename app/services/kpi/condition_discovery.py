import os

from app.artifacts.condition_candidate import (
    ConditionCandidate,
)
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class ConditionDiscovery:
    """
    Performs targeted value discovery for selected columns.

    This service does not infer business meaning.

    It only discovers observed categorical values and their
    frequencies from the source data.
    """

    TEXT_TYPES = {
        "TEXT",
        "VARCHAR",
        "CHAR",
        "CHARACTER",
        "STRING",
    }

    MAX_VALUES = max(1, int(os.getenv("CONDITION_DISCOVERY_MAX_VALUES", "20")))

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway

    def discover(
        self,
        database: str,
        schema: str,
        table: str,
        column: str,
        data_type: str,
        distinct_count: int | None,
    ) -> list[ConditionCandidate]:

        if not self._is_supported_type(data_type):
            return []

        if distinct_count is None:
            return []

        if distinct_count == 0:
            return []

        if distinct_count > self.MAX_VALUES:
            return []

        identifier = self._quote_identifier(column)
        sql = f"""
            SELECT {identifier} AS VALUE, COUNT(*) AS FREQUENCY
            FROM {database}.{schema}.{table}
            WHERE {identifier} IS NOT NULL
            GROUP BY {identifier}
            ORDER BY FREQUENCY DESC
            LIMIT {self.MAX_VALUES}
        """
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            sql,
            allowed_tables={f"{database}.{schema}.{table}"},
            table_columns={f"{database}.{schema}.{table}": {column}},
            database=database,
            schema=schema,
            allowed_statement_types={"SELECT"},
        )
        rows = result.rows
        total = sum(int(row[1] or 0) for row in rows if isinstance(row, (tuple, list)) and len(row) > 1)
        if total == 0:
            return []
        return [
            ConditionCandidate(field=column, value=str(row[0]), frequency=int(row[1] or 0), confidence=int(row[1] or 0) / total)
            for row in rows if isinstance(row, (tuple, list)) and len(row) > 1 and row[0] is not None
        ]

    @classmethod
    def _is_supported_type(
        cls,
        data_type: str,
    ) -> bool:

        return (
            data_type.upper()
            in cls.TEXT_TYPES
        )

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:

        escaped = identifier.replace(
            '"',
            '""',
        )

        return f'"{escaped}"'
