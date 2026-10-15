from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

import json

from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
)
from app.artifacts.text_ai_execution_plan import (
    TextAIExecutionPlan,
    TextAIOperation,
)


class TextAIExecutor:
    """
    Controlled execution boundary for TEXT_AI KPIs.

    The TextAIPlanner determines the analytical structure.

    The TextAIExecutor executes only the resulting
    TextAIExecutionPlan and its physical KPIExecutionBinding.

    Supported operations:

        - sentiment
        - classification
        - translation
        - extraction
        - summarization
        - generation

    The executor does not:

        - invent categories
        - invent fields
        - invent tables
        - accept arbitrary SQL
        - modify the execution plan
        - resolve logical fields by guessing table names
    """

    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
        gateway=None,
    ):
        self.connection = connection
        self.model = model
        self.gateway = gateway
        self.last_query_id: str | None = None

    # ==========================================================
    # PUBLIC EXECUTION
    # ==========================================================

    def execute(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> list[dict]:

        if self.connection is None:
            raise RuntimeError(
                "Snowflake connection is not configured"
            )

        if not isinstance(
            plan,
            TextAIExecutionPlan,
        ):
            raise ValueError(
                "TEXT_AI execution requires a "
                "TextAIExecutionPlan"
            )

        if not source:
            raise ValueError(
                "TEXT_AI execution requires a source"
            )

        if not isinstance(
            binding,
            KPIExecutionBinding,
        ):
            raise ValueError(
                "TEXT_AI execution requires a "
                "KPIExecutionBinding"
            )

        if binding.kpi_name != plan.kpi_name:
            raise ValueError(
                "TEXT_AI binding does not match "
                f"execution plan: {plan.kpi_name}"
            )

        sql = self.compile_sql(
            plan=plan,
            source=source,
            binding=binding,
        )


        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            sql,
            allowed_tables={f"{b.database}.{b.schema_name}.{b.table}" for b in binding.fields},
            table_columns={
                f"{b.database}.{b.schema_name}.{b.table}": {field.column for field in binding.fields if field.database == b.database and field.schema_name == b.schema_name and field.table == b.table}
                for b in binding.fields
            },
            allowed_statement_types={"SELECT"},
        )
        self.last_query_id = result.query_id
        return [dict(zip(result.columns, row)) for row in result.rows]

    # ==========================================================
    # SQL COMPILATION
    # ==========================================================

    def compile_sql(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        field = self._bound_field(
            logical_field=plan.logical_field,
            binding=binding,
        )

        operation = plan.operation

        if operation == TextAIOperation.SENTIMENT:
            return self._compile_sentiment(
                plan=plan,
                source=source,
                field=field,
            )

        if operation == TextAIOperation.CLASSIFICATION:
            return self._compile_classification(
                plan=plan,
                source=source,
                field=field,
            )

        if operation == TextAIOperation.TRANSLATION:
            return self._compile_translation(
                plan=plan,
                source=source,
                field=field,
            )

        if operation == TextAIOperation.EXTRACTION:
            return self._compile_extraction(
                plan=plan,
                source=source,
                field=field,
            )

        if operation == TextAIOperation.SUMMARIZATION:
            return self._compile_summarization(
                plan=plan,
                source=source,
                field=field,
            )

        if operation == TextAIOperation.GENERATION:
            return self._compile_generation(
                plan=plan,
                source=source,
                field=field,
            )

        raise ValueError(
            f"Unsupported TEXT_AI operation: "
            f"{operation}"
        )

    # ==========================================================
    # SENTIMENT
    # ==========================================================

    def _compile_sentiment(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:

        expression = (
            "SNOWFLAKE.CORTEX.SENTIMENT("
            f"{field}"
            ")"
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # CLASSIFICATION
    # ==========================================================

    def _compile_classification(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:

        if not plan.categories:
            raise ValueError(
                "TEXT_AI classification requires "
                "discovered categories"
            )

        categories_json = json.dumps(
            plan.categories
        )

        expression = (
            "AI_CLASSIFY("
            f"{field}, "
            f"PARSE_JSON('{self._escape_sql_literal(categories_json)}')"
            ")"
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # EXTRACTION
    # ==========================================================

    def _compile_translation(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:
        if not plan.target_language:
            raise ValueError("TEXT_AI translation requires an explicit target_language.")
        source_language = plan.source_language if plan.source_language is not None else ""
        expression = (
            "AI_TRANSLATE("
            f"TO_VARCHAR({field}), "
            f"'{self._escape_sql_literal(source_language)}', "
            f"'{self._escape_sql_literal(plan.target_language)}'"
            ")"
        )
        return (
            "SELECT "
            f"{expression} AS {self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # EXTRACTION
    # ==========================================================

    def _compile_extraction(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:

        if plan.extraction_schema is None:
            raise ValueError(
                "TEXT_AI extraction requires "
                "an extraction_schema"
            )

        schema_json = json.dumps(
            plan.extraction_schema
        )

        prompt = (
            plan.prompt
            or
            "Extract the requested structured "
            "information from the supplied text."
        )

        prompt_text = (
            "Extract information from this text "
            "according to this JSON schema: "
            f"{schema_json}. "
            f"{prompt}"
        )

        expression = (
            "AI_COMPLETE("
            f"'{self._escape_sql_literal(self.model)}', "
            "CONCAT("
            f"'{self._escape_sql_literal(prompt_text)}', "
            "'\nTEXT:\n', "
            f"COALESCE(TO_VARCHAR({field}), '')"
            ")"
            ")"
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # SUMMARIZATION
    # ==========================================================

    def _compile_summarization(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:

        prompt = (
            plan.prompt
            or
            "Summarize the supplied text concisely "
            "while preserving the important facts."
        )

        expression = (
            "AI_COMPLETE("
            f"'{self._escape_sql_literal(self.model)}', "
            "CONCAT("
            f"'{self._escape_sql_literal(prompt)}', "
            "'\nTEXT:\n', "
            f"COALESCE(TO_VARCHAR({field}), '')"
            ")"
            ")"
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # GENERATION
    # ==========================================================

    def _compile_generation(
        self,
        plan: TextAIExecutionPlan,
        source: str,
        field: str,
    ) -> str:

        prompt = (
            plan.prompt
            or
            "Generate a useful analytical response "
            "based on the supplied text."
        )

        expression = (
            "AI_COMPLETE("
            f"'{self._escape_sql_literal(self.model)}', "
            "CONCAT("
            f"'{self._escape_sql_literal(prompt)}', "
            "'\nTEXT:\n', "
            f"COALESCE(TO_VARCHAR({field}), '')"
            ")"
            ")"
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # PHYSICAL FIELD RESOLUTION
    # ==========================================================

    @staticmethod
    def _bound_field(
        logical_field: str,
        binding: KPIExecutionBinding,
    ) -> str:

        for field in binding.fields:

            if (
                field.logical_field
                == logical_field
            ):

                logger.debug(
                    "TEXT AI BOUND FIELD:",
                    logical_field,
                    "=>",
                    field.database,
                    field.schema_name,
                    field.table,
                    field.column,
                )

                return (
                    f'{TextAIExecutor._quote_identifier("TEXT_AI_SOURCE")}.'
                    f'{TextAIExecutor._quote_identifier(field.column)}'
                )

        raise ValueError(
            "TEXT_AI logical field is not physically "
            f"bound: {logical_field}"
        )

    # ==========================================================
    # SQL HELPERS
    # ==========================================================

    @staticmethod
    def _escape_sql_literal(
        value: str,
    ) -> str:

        return value.replace(
            "'",
            "''",
        )

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:

        if not isinstance(
            identifier,
            str,
        ):
            raise ValueError(
                "Snowflake identifier must be a string"
            )

        identifier = identifier.strip()

        if not identifier:
            raise ValueError(
                "Snowflake identifier cannot be empty"
            )

        escaped = identifier.replace(
            '"',
            '""',
        )

        return f'"{escaped}"'
