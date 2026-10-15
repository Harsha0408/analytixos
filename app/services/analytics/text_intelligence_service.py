from __future__ import annotations

import hashlib
import json
import logging
import os
import re

from app.artifacts.cortex_capability import CortexCapability
from app.artifacts.text_ai_execution_plan import TextAIOperation
from app.artifacts.text_intelligence import (
    TextCategoryAggregate,
    TextFieldInsight,
    TextIntelligenceReport,
)
from app.services.analytics.text_field_profiler import TextFieldProfiler
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

logger = logging.getLogger(__name__)


class TextIntelligenceService:
    """Run schema-driven Cortex classification and sentiment on narrative fields.

    Target fields are discovered from source-profile sample shape, matched to
    physical curated columns from the MartPlan, and executed through the central
    SQL gateway. Category labels are discovered from actual data by TextAIPlanner;
    neither table/column names nor classification classes are domain-hardcoded.
    Only aggregates are retained in workflow state (never source text samples).
    """

    def __init__(self, planner, gateway=None, *, max_rows: int | None = None):
        self.planner = planner
        self.gateway = gateway or getattr(planner, "gateway", None)
        configured = max_rows if max_rows is not None else os.getenv("TEXT_INTELLIGENCE_MAX_ROWS", "5000")
        self.max_rows = max(1, min(int(configured), 1_000_000))

    def run(self, state, *, database: str | None, schema: str | None = None) -> TextIntelligenceReport:
        profile = getattr(state, "source_profile", None)
        mart_plan = getattr(state, "mart_plan", None)
        assessment = getattr(state, "cortex_capability_assessment", None)
        if profile is None or mart_plan is None or assessment is None:
            return TextIntelligenceReport(
                status="skipped", warnings=["Text intelligence requires source profile, mart plan, and Cortex capability assessment."]
            )

        classify_needed = assessment.is_needed(CortexCapability.AI_CLASSIFY)
        sentiment_needed = assessment.is_needed(CortexCapability.SENTIMENT)
        narrative_fields = []
        for table in profile.tables:
            for column in table.columns:
                evidence = TextFieldProfiler.inspect(column)
                if evidence.is_narrative:
                    narrative_fields.append((table, column, evidence))

        if not narrative_fields:
            return TextIntelligenceReport(
                status="no_applicable_fields",
                fields_detected=0,
                warnings=["No narrative text fields were detected from sampled values; short categorical text fields were left to ordinary analytics."],
            )

        if not (classify_needed or sentiment_needed):
            return TextIntelligenceReport(
                status="disabled",
                fields_detected=len(narrative_fields),
                warnings=["Narrative fields were detected, but neither classification nor sentiment is enabled and available."],
            )

        if not database:
            return TextIntelligenceReport(
                status="failed", fields_detected=len(narrative_fields),
                warnings=["Text intelligence requires the configured analytics database."],
            )

        target_schema = schema or getattr(mart_plan, "schema_name", None)
        if not target_schema:
            return TextIntelligenceReport(
                status="failed", fields_detected=len(narrative_fields),
                warnings=["Text intelligence requires the curated schema from the mart plan."],
            )

        field_results: list[TextFieldInsight] = []
        report_warnings: list[str] = []
        base_physical_names = {
            obj.name.casefold(): str(obj.physical_name or obj.name).strip()
            for obj in (mart_plan.objects or [])
        }
        for table_profile, column_profile, evidence in narrative_fields:
            field_warnings: list[str] = []
            mart_object = self._resolve_mart_object(table_profile.name, mart_plan.objects)
            if mart_object is None:
                field_results.append(TextFieldInsight(
                    source_table=table_profile.name,
                    source_column=column_profile.name,
                    physical_table="unresolved",
                    status="skipped",
                    warnings=["Narrative field could not be resolved to a curated mart object by source metadata/aliases."],
                ))
                report_warnings.append(f"No curated mart mapping found for source table {table_profile.name!r}.")
                continue

            mart_column = self._resolve_mart_column(column_profile.name, mart_object.columns)
            if mart_column is None:
                warning = "Narrative field could not be resolved to an actual curated physical column."
                field_results.append(TextFieldInsight(
                    source_table=table_profile.name,
                    source_column=column_profile.name,
                    physical_table=str(mart_object.physical_name or mart_object.name),
                    status="skipped",
                    warnings=[warning],
                ))
                report_warnings.append(f"No physical column mapping for {table_profile.name}.{column_profile.name}.")
                continue

            physical_name = str(mart_object.physical_name or "").strip()
            if not physical_name:
                field_results.append(TextFieldInsight(
                    source_table=table_profile.name, source_column=column_profile.name,
                    physical_table="unresolved", status="skipped",
                    warnings=["Curated mart object has no physical table name."],
                ))
                report_warnings.append(f"Curated object {mart_object.name!r} has no physical table name.")
                continue

            physical_table_sql = self._qualified_name(database, target_schema, physical_name)
            categories: list[str] = []
            run_classification = bool(classify_needed)
            run_sentiment = bool(sentiment_needed)
            classification_column = None
            materialization_query_id = None
            if run_classification:
                try:
                    plan = self.planner.build(
                        kpi_name=f"{mart_object.name}_{mart_column.name}_classification",
                        operation=TextAIOperation.CLASSIFICATION,
                        logical_field=f"{mart_object.name}.{mart_column.name}",
                        source=physical_table_sql,
                        max_categories=20,
                        sample_size=min(self.max_rows, 500),
                    )
                    categories = self._distinct_categories(plan.categories)
                    if len(categories) < 2:
                        run_classification = False
                        field_warnings.append("Cortex category discovery returned fewer than two distinct categories; classification was skipped rather than using hardcoded labels.")
                except Exception as exc:
                    # Classification discovery and sentiment are independent. A
                    # category-discovery issue should not suppress sentiment.
                    run_classification = False
                    field_warnings.append(f"Classification category discovery failed: {type(exc).__name__}: {exc}")
                    logger.warning("text_intelligence_category_discovery_failed field=%s.%s error_type=%s", table_profile.name, column_profile.name, type(exc).__name__)

            # Materialize AI_CLASSIFY as a reusable, row-level curated feature
            # before computing any distributions. This means later KPI discovery
            # can bind to an ordinary VARCHAR column, rather than repeating a
            # prompt-only classification or relying on a narrative summary.
            if run_classification:
                try:
                    base_physical_name = base_physical_names.get(
                        mart_object.name.casefold(), physical_name
                    )
                    materialized_table, classification_column, materialization_query_id = self._materialize_classification_column(
                        database=database,
                        schema=target_schema,
                        source_table=physical_table_sql,
                        target_base_name=base_physical_name,
                        logical_object=mart_object.name,
                        source_column=mart_column.name,
                        categories=categories,
                        mart_object=mart_object,
                    )
                    mart_object.physical_name = materialized_table
                    physical_name = materialized_table
                    physical_table_sql = self._qualified_name(database, target_schema, physical_name)
                except Exception as exc:
                    run_classification = False
                    classification_column = None
                    field_warnings.append(
                        "AI_CLASSIFY labels could not be materialized as a reusable curated column; "
                        f"classification metrics were withheld ({type(exc).__name__}: {exc})."
                    )
                    logger.warning(
                        "text_intelligence_classification_materialization_failed field=%s.%s error_type=%s",
                        table_profile.name, column_profile.name, type(exc).__name__,
                    )

            if not run_classification and not run_sentiment:
                field_results.append(TextFieldInsight(
                    source_table=table_profile.name,
                    source_column=column_profile.name,
                    physical_table=physical_table_sql,
                    status="partial" if field_warnings else "skipped",
                    categories=categories,
                    warnings=field_warnings or ["No text AI operation remained eligible for this field."],
                ))
                report_warnings.extend(field_warnings)
                continue

            sql = self._compile_aggregate_sql(
                table_sql=physical_table_sql,
                column=mart_column.name,
                classification_column=classification_column,
                categories=categories if run_classification else [],
                use_classification=run_classification,
                use_sentiment=run_sentiment,
                row_limit=self.max_rows,
            )
            if self.gateway is None:
                # Service callers can inject a gateway; planner's gateway is the
                # preferred shared execution boundary in production.
                connection = getattr(self.planner, "connection", None)
                self.gateway = SnowflakeExecutionGateway(connection)

            table_fqn = f"{database}.{target_schema}.{physical_name}"
            catalog_columns = {str(c.name) for c in mart_object.columns}
            catalog_columns.update(str(c.source_column) for c in mart_object.columns)
            # CTEs are virtual relations, not physical Snowflake tables. Register
            # their explicitly projected columns with the SQL guard so strict
            # column validation can validate derived aliases without pretending
            # they exist on the underlying physical table.
            cte_columns = {
                "source_sample": {"text_value"} | ({"classification_category"} if run_classification else set()),
                "row_ai": {"classification_category", "sentiment_score"},
                "aggregate_by_category": {
                    "category", "record_count", "average_sentiment",
                    "negative_count", "neutral_count", "positive_count",
                },
            }
            column_catalog = {
                table_fqn: catalog_columns,
                physical_table_sql: catalog_columns,
                **cte_columns,
            }
            try:
                result = self.gateway.execute(
                    sql,
                    allowed_tables={table_fqn, physical_table_sql},
                    table_columns=column_catalog,
                    database=database,
                    schema=target_schema,
                    allowed_statement_types={"SELECT"},
                )
                categories_result = self._to_aggregates(result.rows, result.columns)
                rows_analyzed = sum(item.record_count for item in categories_result)
                sentiment_distribution = {
                    "negative": sum(item.negative_count for item in categories_result),
                    "neutral": sum(item.neutral_count for item in categories_result),
                    "positive": sum(item.positive_count for item in categories_result),
                } if run_sentiment else {}
                sentiments = [
                    (item.average_sentiment, item.record_count)
                    for item in categories_result
                    if item.average_sentiment is not None and item.record_count > 0
                ]
                sentiment_denominator = sum(count for _, count in sentiments)
                avg_sentiment = (
                    sum(score * count for score, count in sentiments) / sentiment_denominator
                    if sentiment_denominator else None
                )
                sampled = table_profile.row_count > self.max_rows
                insight = TextFieldInsight(
                    source_table=table_profile.name,
                    source_column=mart_column.name,
                    physical_table=physical_table_sql,
                    status="success" if not field_warnings else "partial",
                    classification_enabled=run_classification,
                    sentiment_enabled=run_sentiment,
                    categories=categories if run_classification else [],
                    classification_column=classification_column,
                    materialized_table=physical_name if classification_column else None,
                    materialization_query_id=materialization_query_id,
                    rows_analyzed=rows_analyzed,
                    sample_limit=self.max_rows,
                    sampled=sampled,
                    average_sentiment=avg_sentiment,
                    sentiment_distribution=sentiment_distribution,
                    classification_distribution=categories_result,
                    query_id=result.query_id,
                    warnings=field_warnings,
                )
                field_results.append(insight)
                if field_warnings:
                    report_warnings.extend(f"{table_profile.name}.{column_profile.name}: {item}" for item in field_warnings)
            except Exception as exc:
                warning = f"Text analysis query failed: {type(exc).__name__}: {exc}"
                logger.exception("text_intelligence_query_failed field=%s.%s", table_profile.name, column_profile.name)
                field_results.append(TextFieldInsight(
                    source_table=table_profile.name,
                    source_column=mart_column.name,
                    physical_table=physical_table_sql,
                    status="failed",
                    classification_enabled=False,
                    sentiment_enabled=False,
                    categories=categories,
                    classification_column=classification_column,
                    materialized_table=physical_name if classification_column else None,
                    materialization_query_id=materialization_query_id,
                    sample_limit=self.max_rows,
                    sampled=table_profile.row_count > self.max_rows,
                    warnings=field_warnings + [warning],
                ))
                report_warnings.append(f"{table_profile.name}.{column_profile.name}: {warning}")

        successful_fields = [field for field in field_results if field.status == "success"]
        partial_fields = [field for field in field_results if field.status == "partial"]
        rows_total = sum(field.rows_analyzed for field in field_results)
        if successful_fields and not partial_fields and not report_warnings:
            status = "completed"
        elif successful_fields or partial_fields:
            status = "partial"
        elif field_results:
            status = "failed"
        else:
            status = "no_applicable_fields"
        return TextIntelligenceReport(
            status=status,
            fields_detected=len(narrative_fields),
            fields_analyzed=len(successful_fields) + len(partial_fields),
            rows_analyzed=rows_total,
            fields=field_results,
            warnings=report_warnings,
        )

    @staticmethod
    def _normalize_name(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value).lower())

    @classmethod
    def _resolve_mart_object(cls, source_table: str, objects: list):
        target = cls._normalize_name(source_table)
        exact_source = [obj for obj in objects if cls._normalize_name(obj.source_table) == target]
        if len(exact_source) == 1:
            return exact_source[0]
        if len(exact_source) > 1:
            return None
        aliases = [
            obj for obj in objects
            if target == cls._normalize_name(obj.name)
            or target in {cls._normalize_name(alias) for alias in (obj.logical_aliases or [])}
        ]
        return aliases[0] if len(aliases) == 1 else None

    @classmethod
    def _resolve_mart_column(cls, profile_name: str, columns: list):
        target = cls._normalize_name(profile_name)
        matches = [
            column for column in columns
            if target in {cls._normalize_name(column.name), cls._normalize_name(column.source_column)}
        ]
        # Prefer exact physical column spelling where source and mart aliases differ.
        unique = {str(column.name).lower(): column for column in matches}
        return next(iter(unique.values())) if len(unique) == 1 else None

    @staticmethod
    def _quote_identifier(value: str) -> str:
        value = str(value).strip()
        if not value:
            raise ValueError("SQL identifier cannot be empty")
        return '"' + value.replace('"', '""') + '"'

    @classmethod
    def _qualified_name(cls, database: str, schema: str, table: str) -> str:
        return ".".join(cls._quote_identifier(part) for part in (database, schema, table))

    @staticmethod
    def _escape_literal(value: str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    @classmethod
    def _distinct_categories(cls, categories) -> list[str]:
        output = []
        seen = set()
        for category in categories or []:
            value = str(category).strip()
            key = value.casefold()
            if not value or key in seen:
                continue
            seen.add(key)
            output.append(value)
        return output

    @classmethod
    def _compile_aggregate_sql(
        cls,
        *,
        table_sql: str,
        column: str,
        classification_column: str | None = None,
        categories: list[str],
        use_classification: bool,
        use_sentiment: bool,
        row_limit: int,
    ) -> str:
        column_sql = cls._quote_identifier(column)
        category_projection = "'All text'::VARCHAR AS classification_category"
        if use_classification:
            if len(categories) < 2 or not classification_column:
                raise ValueError("Materialized Cortex AI_CLASSIFY requires at least two discovered categories and a persisted category column")
            category_projection = f"TO_VARCHAR(source_data.{cls._quote_identifier(classification_column)}) AS classification_category"
        sentiment_expression = "SNOWFLAKE.CORTEX.SENTIMENT(TO_VARCHAR(source_sample.text_value))::FLOAT" if use_sentiment else "NULL::FLOAT"
        return f"""
WITH source_sample AS (
    SELECT TO_VARCHAR(source_data.{column_sql}) AS text_value,
           {category_projection}
    FROM {table_sql} AS source_data
    WHERE source_data.{column_sql} IS NOT NULL
      AND TRIM(TO_VARCHAR(source_data.{column_sql})) <> ''
    LIMIT {int(row_limit)}
), row_ai AS (
    SELECT
        source_sample.classification_category AS classification_category,
        {sentiment_expression} AS sentiment_score
    FROM source_sample
), aggregate_by_category AS (
    SELECT
        COALESCE(row_ai.classification_category, 'Unclassified') AS category,
        COUNT(*) AS record_count,
        AVG(row_ai.sentiment_score) AS average_sentiment,
        COUNT_IF(row_ai.sentiment_score < -0.5) AS negative_count,
        COUNT_IF(row_ai.sentiment_score >= -0.5 AND row_ai.sentiment_score <= 0.5) AS neutral_count,
        COUNT_IF(row_ai.sentiment_score > 0.5) AS positive_count
    FROM row_ai
    GROUP BY COALESCE(row_ai.classification_category, 'Unclassified')
)
SELECT aggregate_by_category.category,
       aggregate_by_category.record_count,
       aggregate_by_category.average_sentiment,
       aggregate_by_category.negative_count,
       aggregate_by_category.neutral_count,
       aggregate_by_category.positive_count
FROM aggregate_by_category
ORDER BY aggregate_by_category.record_count DESC
""".strip()

    def _materialize_classification_column(
        self,
        *,
        database: str,
        schema: str,
        source_table: str,
        target_base_name: str,
        logical_object: str,
        source_column: str,
        categories: list[str],
        mart_object,
    ) -> tuple[str, str, str | None]:
        """Write a reusable transient curated table with a data-derived AI label.

        The original mart remains untouched. The target table name is derived
        from the logical object/field signature and uses only sanitized generated
        identifiers. Its new category column is registered in the in-memory
        MartPlan so downstream KPI discovery/binding can use it as ordinary data.
        """
        if len(categories) < 2:
            raise ValueError("AI_CLASSIFY requires at least two discovered categories")
        if self.gateway is None:
            connection = getattr(self.planner, "connection", None)
            self.gateway = SnowflakeExecutionGateway(connection)

        signature = hashlib.sha256(f"{logical_object}\0{source_column}".casefold().encode("utf-8")).hexdigest()[:8].upper()
        safe_base = re.sub(r"[^A-Za-z0-9_$]+", "_", str(target_base_name).upper()).strip("_") or "CURATED_OBJECT"
        target_table = f"{safe_base[:50]}_AI_{signature}"
        safe_column_base = re.sub(r"[^A-Za-z0-9_$]+", "_", str(source_column).upper()).strip("_") or "TEXT"
        classification_column = f"{safe_column_base[:45]}_AI_CATEGORY_{signature[:6]}"
        target_sql = self._qualified_name(database, schema, target_table)
        source_sql = source_table
        column_sql = self._quote_identifier(source_column)
        category_array = "[" + ", ".join(self._escape_literal(value) for value in categories) + "]"
        sql = f"""
CREATE OR REPLACE TRANSIENT TABLE {target_sql} AS
SELECT source_data.*,
       AI_CLASSIFY(TO_VARCHAR(source_data.{column_sql}), {category_array}):labels[0]::VARCHAR AS {self._quote_identifier(classification_column)}
FROM {source_sql} AS source_data
""".strip()
        source_fqn = f"{database}.{schema}.{str(source_table).replace('"', '').split('.')[-1]}"
        target_fqn = f"{database}.{schema}.{target_table}"
        known_columns = {str(column.name) for column in (mart_object.columns or [])}
        table_columns = {
            source_fqn: known_columns,
            source_sql: known_columns,
            target_fqn: known_columns | {classification_column},
            target_sql: known_columns | {classification_column},
        }
        result = self.gateway.execute(
            sql,
            allowed_tables={source_fqn, target_fqn},
            table_columns=table_columns,
            database=database,
            schema=schema,
            allowed_statement_types={"CREATE"},
        )
        if not any(str(column.name).casefold() == classification_column.casefold() for column in (mart_object.columns or [])):
            from app.artifacts.mart_plan import MartColumn
            mart_object.columns.append(MartColumn(
                name=classification_column,
                # The materialized category is a new curated field, not another
                # alias for the original free-text source column. Reusing the
                # original source_column here makes required-field resolution
                # ambiguous inside this mart object. Source-to-derived lineage
                # remains recorded by TextFieldInsight.source_column and the
                # classification materialization artifact.
                source_column=classification_column,
                data_type="VARCHAR",
                nullable=True,
            ))
        return target_table, classification_column, result.query_id

    @staticmethod
    def _to_aggregates(rows, columns) -> list[TextCategoryAggregate]:
        indexes = {str(name).lower(): idx for idx, name in enumerate(columns or [])}

        def get(row, key, fallback):
            index = indexes.get(key)
            return row[index] if index is not None and index < len(row) else fallback

        output = []
        for row in rows or []:
            avg = get(row, "average_sentiment", None)
            output.append(TextCategoryAggregate(
                category=str(get(row, "category", "Unclassified") or "Unclassified"),
                record_count=max(0, int(get(row, "record_count", 0) or 0)),
                average_sentiment=float(avg) if avg is not None else None,
                negative_count=max(0, int(get(row, "negative_count", 0) or 0)),
                neutral_count=max(0, int(get(row, "neutral_count", 0) or 0)),
                positive_count=max(0, int(get(row, "positive_count", 0) or 0)),
            ))
        return output
