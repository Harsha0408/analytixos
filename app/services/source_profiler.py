from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)


class SourceProfiler:
    """
    Builds a domain-agnostic SourceProfile from Snowflake tables.

    This service observes structural and statistical evidence only.
    It does not infer business meaning.
    """

    NUMERIC_TYPES = {
        "NUMBER",
        "DECIMAL",
        "NUMERIC",
        "INTEGER",
        "INT",
        "BIGINT",
        "SMALLINT",
        "FLOAT",
        "FLOAT4",
        "FLOAT8",
        "DOUBLE",
        "DOUBLE PRECISION",
        "REAL",
    }

    ORDERABLE_TYPES = {
        "TEXT",
        "VARCHAR",
        "CHAR",
        "CHARACTER",
        "STRING",
        "DATE",
        "DATETIME",
        "TIMESTAMP",
        "TIMESTAMP_NTZ",
        "TIMESTAMP_LTZ",
        "TIMESTAMP_TZ",
        "TIME",
        "BOOLEAN",
    }

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway

    def profile_table(
        self,
        database: str,
        schema: str,
        table: str,
    ) -> TableProfile:
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        metadata = self._get_columns(gateway, database, schema, table)
        if not metadata:
            raise ValueError(f"Table does not exist or has no columns: {database}.{schema}.{table}")

        statistics = self._get_statistics(gateway, database, schema, table, metadata)
        columns = []
        for column in metadata:
            name = column["name"]
            stats = statistics.get(name.upper(), {})
            columns.append(ColumnProfile(
                name=name,
                data_type=column["data_type"],
                nullable=column["nullable"],
                null_count=int(stats.get("null_count") or 0),
                distinct_count=(int(stats["distinct_count"]) if stats.get("distinct_count") is not None else None),
                min_value=self._serialize_value(stats.get("min_value")),
                max_value=self._serialize_value(stats.get("max_value")),
                avg_value=(float(stats["avg_value"]) if stats.get("avg_value") is not None else None),
            ))

        row_count = int(statistics.get("__ROW_COUNT__", 0))
        return TableProfile(name=table, row_count=row_count, columns=columns)

    def profile_tables(
        self,
        database: str,
        schema: str,
        tables: list[str],
        source_type: str = "snowflake",
    ) -> SourceProfile:

        profiles = []

        for table in tables:
            profiles.append(
                self.profile_table(
                    database=database,
                    schema=schema,
                    table=table,
                )
            )

        return SourceProfile(
            source_type=source_type,
            tables=profiles,
        )

    @staticmethod
    def _get_columns(
        gateway,
        database: str,
        schema: str,
        table: str,
    ) -> list[dict]:

        result = gateway.execute(
            f"""
            SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE
            FROM {database}.INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
            ORDER BY ORDINAL_POSITION
            """,
            params=(schema.upper(), table.upper()),
            allowed_tables={f"{database}.INFORMATION_SCHEMA.COLUMNS"},
            table_columns={f"{database}.INFORMATION_SCHEMA.COLUMNS": {"COLUMN_NAME", "DATA_TYPE", "IS_NULLABLE", "TABLE_SCHEMA", "TABLE_NAME", "ORDINAL_POSITION"}},
            database=database,
            allowed_statement_types={"SELECT"},
        )
        rows = result.rows

        normalized = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) < 3:
                continue
            normalized.append({
                "name": row[0],
                "data_type": row[1],
                "nullable": str(row[2]).upper() == "YES",
            })
        return normalized

    @classmethod
    def _get_statistics(
        cls,
        gateway,
        database: str,
        schema: str,
        table: str,
        metadata: list[dict],
    ) -> dict:

        expressions = [
            "COUNT(*) AS __ROW_COUNT__"
        ]

        aliases = {
            "__ROW_COUNT__": "__ROW_COUNT__"
        }

        for index, column in enumerate(metadata):

            column_name = column["name"]
            data_type = column["data_type"].upper()

            identifier = cls._quote_identifier(
                column_name
            )

            null_alias = f"__C{index}_NULL_COUNT"
            distinct_alias = f"__C{index}_DISTINCT_COUNT"
            min_alias = f"__C{index}_MIN"
            max_alias = f"__C{index}_MAX"
            avg_alias = f"__C{index}_AVG"

            expressions.append(
                f'COUNT_IF({identifier} IS NULL) '
                f'AS "{null_alias}"'
            )

            expressions.append(
                f'COUNT(DISTINCT {identifier}) '
                f'AS "{distinct_alias}"'
            )

            aliases[null_alias] = column_name.upper()
            aliases[distinct_alias] = column_name.upper()

            if (
                data_type in cls.ORDERABLE_TYPES
                or data_type in cls.NUMERIC_TYPES
            ):
                expressions.append(
                    f'MIN({identifier}) '
                    f'AS "{min_alias}"'
                )

                expressions.append(
                    f'MAX({identifier}) '
                    f'AS "{max_alias}"'
                )

                aliases[min_alias] = column_name.upper()
                aliases[max_alias] = column_name.upper()

            if data_type in cls.NUMERIC_TYPES:
                expressions.append(
                    f'AVG({identifier}) '
                    f'AS "{avg_alias}"'
                )

                aliases[avg_alias] = column_name.upper()

        query = f"""
            SELECT
                {", ".join(expressions)}
            FROM {database}.{schema}."{table.upper()}"
        """

        physical_table = f"{database}.{schema}.{table}"
        result = gateway.execute(
            query, allowed_tables={physical_table},
            table_columns={physical_table: {str(item["name"]) for item in metadata}},
            database=database, schema=schema, allowed_statement_types={"SELECT"},
        )
        row = result.rows[0] if result.rows else None

        if row is None:
            return {}

        description = [(name,) for name in result.columns]

        result = {
            "__ROW_COUNT__": int(row[0] or 0)
        }

        column_positions = {
            description_item[0].upper(): index
            for index, description_item
            in enumerate(description)
        }

        for index, column in enumerate(metadata):

            name = column["name"].upper()

            null_alias = f"__C{index}_NULL_COUNT"
            distinct_alias = f"__C{index}_DISTINCT_COUNT"
            min_alias = f"__C{index}_MIN"
            max_alias = f"__C{index}_MAX"
            avg_alias = f"__C{index}_AVG"

            stats = {}

            if null_alias in column_positions:
                stats["null_count"] = row[
                    column_positions[null_alias]
                ]

            if distinct_alias in column_positions:
                stats["distinct_count"] = row[
                    column_positions[distinct_alias]
                ]

            if min_alias in column_positions:
                stats["min_value"] = row[
                    column_positions[min_alias]
                ]

            if max_alias in column_positions:
                stats["max_value"] = row[
                    column_positions[max_alias]
                ]

            if avg_alias in column_positions:
                stats["avg_value"] = row[
                    column_positions[avg_alias]
                ]

            result[name] = stats

        return result

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        """
        Safely quote a Snowflake identifier.

        Double quotes inside the identifier are escaped
        according to SQL identifier rules.
        """

        escaped = identifier.replace(
            '"',
            '""',
        )

        return f'"{escaped}"'

    @staticmethod
    def _serialize_value(value):
        """
        Convert Snowflake-native statistic values into
        representation-safe values for ColumnProfile.
        """

        if value is None:
            return None

        return str(value)
