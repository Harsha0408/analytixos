from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

import json
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.text_ai_execution_plan import (
    TextAIExecutionPlan,
    TextAIOperation,
)


class TextAIPlanner:
    """
    Builds a deterministic execution plan for TEXT_AI KPIs.

    TEXT_AI planning is evidence-driven.

    The planner:

        1. Resolves the logical text field.
        2. Samples real values from the physical source.
        3. Uses Snowflake Cortex to discover semantic categories
           when classification is required.
        4. Produces an explicit TextAIExecutionPlan.

    The planner does NOT:

        - invent physical tables
        - invent physical columns
        - execute arbitrary agent-generated SQL
        - modify KPI definitions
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

    # ==========================================================
    # PUBLIC API
    # ==========================================================

    def build(
        self,
        *,
        kpi_name: str,
        operation: TextAIOperation,
        logical_field: str,
        source: str,
        max_categories: int = 20,
        sample_size: int = 500,
        source_language: str | None = None,
        target_language: str | None = None,
        prompt: str | None = None,
        extraction_schema: dict | None = None,
    ) -> TextAIExecutionPlan:

        if not kpi_name:
            raise ValueError(
                "TEXT_AI planning requires a KPI name"
            )

        if not logical_field:
            raise ValueError(
                "TEXT_AI planning requires a logical field"
            )

        if not source:
            raise ValueError(
                "TEXT_AI planning requires a source"
            )

        if max_categories <= 0:
            raise ValueError(
                "max_categories must be greater than zero"
            )

        if sample_size <= 0:
            raise ValueError(
                "sample_size must be greater than zero"
            )

        if operation == TextAIOperation.TRANSLATION and not target_language:
            raise ValueError("TEXT_AI translation requires an explicit target_language.")
        if prompt is not None and (not isinstance(prompt, str) or len(prompt) > 2000):
            raise ValueError("TEXT_AI prompt must be a string of at most 2000 characters.")
        if operation == TextAIOperation.EXTRACTION and not isinstance(extraction_schema, dict):
            raise ValueError("TEXT_AI extraction requires a schema-grounded extraction_schema object.")
        if extraction_schema is not None:
            if not isinstance(extraction_schema, dict) or len(json.dumps(extraction_schema, ensure_ascii=False)) > 12000:
                raise ValueError("TEXT_AI extraction_schema must be a JSON object within the size limit.")
            if extraction_schema.get("type") not in (None, "object"):
                raise ValueError("TEXT_AI extraction_schema must describe an object.")

        if operation == TextAIOperation.CLASSIFICATION:

            values = self._sample_text_values(
                source=source,
                logical_field=logical_field,
                sample_size=sample_size,
            )

            if not values:
                raise ValueError(
                    "Unable to discover classification "
                    "categories because the text field "
                    "contains no usable values"
                )

            categories = (
                self._discover_categories_with_cortex(
                    values=values,
                    max_categories=max_categories,
                )
            )

            if not categories:
                raise ValueError(
                    "Snowflake Cortex did not return "
                    "classification categories"
                )

            return TextAIExecutionPlan(
                kpi_name=kpi_name,
                operation=operation,
                logical_field=logical_field,
                categories=categories,
                source_language=source_language,
                target_language=target_language,
                prompt=prompt,
                extraction_schema=extraction_schema,
            )

        return TextAIExecutionPlan(
            kpi_name=kpi_name,
            operation=operation,
            logical_field=logical_field,
            source_language=source_language,
            target_language=target_language,
            prompt=prompt,
            extraction_schema=extraction_schema,
        )

    # ==========================================================
    # SAMPLE TEXT DATA
    # ==========================================================

    def _sample_text_values(
        self,
        *,
        source: str,
        logical_field: str,
        sample_size: int,
    ) -> list[str]:

        column = self._extract_column(
            logical_field
        )

        quoted_column = self._quote_identifier(
            column
        )

        sql = (
            "SELECT "
            f"{quoted_column} "
            f"FROM {source} "
            f"WHERE {quoted_column} IS NOT NULL "
            f"AND TRIM({quoted_column}) <> '' "
            f"LIMIT {int(sample_size)}"
        )

        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            sql,
            allowed_tables={source},
            table_columns={source: {column}},
            allowed_statement_types={"SELECT"},
        )
        rows = result.rows

        values = []

        for row in rows:

            if not row:
                continue

            value = row[0]

            if value is None:
                continue

            value = str(value).strip()

            if not value:
                continue

            values.append(value)

        return values

    # ==========================================================
    # CORTEX CATEGORY DISCOVERY
    # ==========================================================

    def _discover_categories_with_cortex(
        self,
        *,
        values: list[str],
        max_categories: int,
    ) -> list[str]:

        samples = values[:500]

        numbered_samples = "\n".join(
            f"{index + 1}. {value}"
            for index, value in enumerate(samples)
        )

        prompt = f"""
You are performing controlled text classification
category discovery.

Below are real text samples from an analytical dataset.

Your task is to identify the smallest useful set of
business-meaningful categories that can classify these
texts.

Rules:

1. Use only evidence present in the supplied text.
2. Do not invent categories unrelated to the samples.
3. Categories must represent semantic groups, not individual
   sentences.
4. Similar texts must belong to the same category.
5. Use concise machine-readable category names.
6. Prefer snake_case.
7. Return at most {max_categories} categories.
8. Do not create a category for every unique text value.
9. Categories should be reusable for classifying future rows.
10. Return ONLY valid JSON.

Required format:

{{
    "categories": [
        "category_one",
        "category_two"
    ]
}}

TEXT SAMPLES:

{numbered_samples}
"""

        # ------------------------------------------------------
        # IMPORTANT:
        #
        # Do not use parameter placeholders here.
        #
        # The Snowflake connector was producing:
        #
        #     not all arguments converted during string formatting
        #
        # when executing AI_COMPLETE with the parameterized
        # statement.
        #
        # Escape the SQL string literals explicitly and execute
        # the resulting statement without parameters.
        # ------------------------------------------------------

        model_literal = self._escape_sql_literal(
            self.model
        )

        prompt_literal = self._escape_sql_literal(
            prompt
        )

        sql = (
            "SELECT AI_COMPLETE("
            f"'{model_literal}', "
            f"'{prompt_literal}'"
            ")"
        )

        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(sql, allowed_statement_types={"SELECT"})
        row = result.rows[0] if result.rows else None

        if not row:
            raise ValueError(
                "Snowflake Cortex returned no category "
                "discovery result"
            )

        raw_result = row[0]
        logger.debug(
            "\n========== RAW CORTEX CLASSIFICATION RESPONSE =========="
        )
        logger.debug(repr(raw_result))
        logger.debug("TYPE:",type(raw_result))
        logger.debug("=========================================================\n")

        return self._parse_categories(
            raw_result,
            max_categories=max_categories,
        )

    # ==========================================================
    # CATEGORY RESPONSE PARSING
    # ==========================================================

        # ==========================================================
    # CATEGORY RESPONSE PARSING
    # ==========================================================

    @staticmethod
    def _parse_categories(
        raw_result,
        *,
        max_categories: int,
    ) -> list[str]:

        if raw_result is None:
            return []

        if isinstance(raw_result, bytes):
            raw_result = raw_result.decode("utf-8")

        # ------------------------------------------------------
        # Normalize the Cortex result into a string.
        # ------------------------------------------------------

        if not isinstance(raw_result, str):
            raw_result = str(raw_result)

        normalized = raw_result.strip()

        if not normalized:
            return []

        # ------------------------------------------------------
        # Remove optional markdown JSON fences.
        # ------------------------------------------------------

        if normalized.startswith("```json"):
            normalized = normalized[len("```json"):].strip()

        elif normalized.startswith("```"):
            normalized = normalized[len("```"):].strip()

        if normalized.endswith("```"):
            normalized = normalized[:-3].strip()

        # ------------------------------------------------------
        # First JSON decode.
        #
        # Cortex may return:
        #
        #   {"categories": [...]}
        #
        # OR a JSON-encoded string containing that object:
        #
        #   "{\"categories\":[...]}"
        # ------------------------------------------------------

        try:
            payload = json.loads(normalized)

        except json.JSONDecodeError as exc:
            raise ValueError(
                "Snowflake Cortex returned invalid "
                "JSON during text category discovery"
            ) from exc

        # ------------------------------------------------------
        # Handle double-encoded JSON.
        # ------------------------------------------------------

        if isinstance(payload, str):

            payload = payload.strip()

            if not payload:
                return []

            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                # Cortex can return a natural-language wrapper around a valid
                # JSON object. Extract only the first balanced JSON object; do
                # not invent or transform category values.
                start = payload.find("{")
                end = payload.rfind("}")
                if start >= 0 and end > start:
                    try:
                        payload = json.loads(payload[start:end + 1])
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Snowflake Cortex returned a JSON string that did not contain a valid JSON object"
                        ) from exc
                else:
                    raise ValueError(
                        "Snowflake Cortex returned a JSON string that did not contain a valid JSON object"
                    )

        # ------------------------------------------------------
        # Some Cortex responses may expose the categories
        # directly as a list.
        #
        # Example:
        #
        #   ["duplicate_charge", "fraud", "refund"]
        #
        # Accept this as well.
        # ------------------------------------------------------

        if isinstance(payload, list):

            categories = payload

        elif isinstance(payload, dict):

            categories = payload.get("categories")

            if categories is None:
                raise ValueError(
                    "Text category discovery response "
                    "does not contain a 'categories' field"
                )

        else:

            raise ValueError(
                "Text category discovery response must be "
                "a JSON object or JSON array"
            )

        # ------------------------------------------------------
        # Validate categories.
        # ------------------------------------------------------

        if not isinstance(categories, list):
            raise ValueError(
                "Text category discovery response "
                "'categories' must be a list"
            )

        result = []
        seen = set()

        for category in categories:

            if not isinstance(category, str):
                continue

            category = category.strip()

            if not category:
                continue

            normalized_category = category.lower()

            if normalized_category in seen:
                continue

            seen.add(normalized_category)

            result.append(normalized_category)

            if len(result) >= max_categories:
                break

        return result
    # ==========================================================
    # FIELD RESOLUTION
    # ==========================================================

    @staticmethod
    def _extract_column(
        logical_field: str,
    ) -> str:

        parts = logical_field.split(".")

        if len(parts) != 2:
            raise ValueError(
                "TEXT_AI fields must use "
                "'object.column' format: "
                f"{logical_field}"
            )

        column = parts[1].strip()

        if not column:
            raise ValueError(
                "TEXT_AI logical field has no column name: "
                f"{logical_field}"
            )

        return column

    # ==========================================================
    # IDENTIFIERS
    # ==========================================================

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

    # ==========================================================
    # SQL LITERAL ESCAPING
    # ==========================================================

    @staticmethod
    def _escape_sql_literal(
        value: str,
    ) -> str:

        if not isinstance(
            value,
            str,
        ):
            raise ValueError(
                "SQL literal value must be a string"
            )

        return value.replace(
            "'",
            "''",
        )
    

