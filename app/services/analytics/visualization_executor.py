from __future__ import annotations

import os
from time import perf_counter

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.artifacts.visualization import VisualizationExecutionResult, VisualizationType
from app.services.analytics.chart_quality import assess_executed_chart
from app.services.analytics.chart_semantic_contract import assess_chart_semantics
from app.services.observability.metrics import get_metrics_registry


class VisualizationExecutor:
    """Execute only deterministic visualizations represented by a validated plan."""

    ALLOWED_AGG = {"sum", "avg", "count", "count_distinct", "min", "max"}
    MAX_CHART_ROWS = max(1, int(os.getenv("VISUALIZATION_MAX_ROWS", "5000")))
    MAX_CATEGORY_ROWS = max(1, int(os.getenv("VISUALIZATION_MAX_CATEGORIES", "20")))

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway

    @staticmethod
    def _quote(identifier: str) -> str:
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Visualization identifier must be non-empty")
        if '"' in identifier or ";" in identifier or "--" in identifier or "/*" in identifier:
            raise ValueError(f"Unsafe visualization identifier: {identifier}")
        return '"' + identifier.strip().replace('"', '""') + '"'

    def compile_sql(self, item):
        table = ".".join([self._quote(item.database), self._quote(item.schema_name), self._quote(item.table)])
        chart_type = item.visualization_type
        aggregation = str(item.aggregation or "none").lower()

        if chart_type == VisualizationType.TABLE:
            selected = list(dict.fromkeys(c for c in (item.x_column, item.y_column) if c))
            if not selected:
                raise ValueError("Table visualization requires at least one selected column")
            projection = ", ".join(self._quote(c) for c in selected)
            return f"SELECT {projection} FROM {table} LIMIT {self.MAX_CHART_ROWS}"

        if chart_type == VisualizationType.HISTOGRAM:
            if not item.x_column:
                raise ValueError("Histogram requires x column")
            return f"SELECT {self._quote(item.x_column)} AS VALUE FROM {table} WHERE {self._quote(item.x_column)} IS NOT NULL LIMIT {self.MAX_CHART_ROWS}"

        if chart_type == VisualizationType.SCATTER:
            if not item.x_column or not item.y_column:
                raise ValueError("Scatter visualization requires x and y columns")
            x_column, y_column = self._quote(item.x_column), self._quote(item.y_column)
            return f"SELECT {x_column} AS DIMENSION, {y_column} AS VALUE FROM {table} WHERE {x_column} IS NOT NULL AND {y_column} IS NOT NULL LIMIT {self.MAX_CHART_ROWS}"

        if chart_type == VisualizationType.KPI:
            if not item.y_column:
                raise ValueError("KPI visualization requires a measure column")
            self._validate_aggregation(aggregation)
            measure = self._quote(item.y_column)
            expression = self._aggregate_expression(aggregation, measure)
            return f"SELECT {expression} AS VALUE FROM {table} WHERE {measure} IS NOT NULL"

        if chart_type in {VisualizationType.LINE, VisualizationType.AREA}:
            if not item.x_column or not item.y_column:
                raise ValueError("Time-series visualization requires x and y columns")
            self._validate_aggregation(aggregation)
            dimension = self._quote(item.x_column)
            measure = self._quote(item.y_column)
            expression = self._aggregate_expression(aggregation, measure)
            grain = str(item.grain or "day").lower()
            if grain not in {"minute", "hour", "day", "week", "month", "quarter", "year"}:
                raise ValueError(f"Unsupported time grain: {grain}")
            return f"SELECT DATE_TRUNC('{grain}', {dimension}) AS DIMENSION, {expression} AS VALUE FROM {table} WHERE {measure} IS NOT NULL AND {dimension} IS NOT NULL GROUP BY 1 ORDER BY 1 LIMIT {self.MAX_CHART_ROWS}"

        if chart_type == VisualizationType.GROUPED_BAR:
            if not item.x_column:
                raise ValueError("Grouped-bar visualization requires a category dimension")
            measures = list(dict.fromkeys(str(field).strip() for field in (getattr(item, "y_columns", []) or []) if str(field).strip()))
            if len(measures) < 2:
                measures = list(dict.fromkeys(field for field in (item.y_column, *measures) if field))
            if len(measures) < 2:
                raise ValueError("Grouped-bar visualization requires at least two distinct measure columns")
            aggregations = list(getattr(item, "series_aggregations", []) or [])
            if len(aggregations) != len(measures):
                aggregations = [str(item.aggregation or "sum").lower()] * len(measures)
            dimension = self._quote(item.x_column)
            projections = [f"{dimension} AS DIMENSION"]
            non_null_tests = []
            for index, (field, aggregation) in enumerate(zip(measures, aggregations), start=1):
                normalized_aggregation = str(aggregation or item.aggregation or "sum").lower()
                self._validate_aggregation(normalized_aggregation)
                quoted_measure = self._quote(field)
                projections.append(f"{self._aggregate_expression(normalized_aggregation, quoted_measure)} AS SERIES_{index}")
                non_null_tests.append(f"{quoted_measure} IS NOT NULL")
            where = f"{dimension} IS NOT NULL AND ({' OR '.join(non_null_tests)})"
            return f"SELECT {', '.join(projections)} FROM {table} WHERE {where} GROUP BY 1 ORDER BY 2 DESC LIMIT {self.MAX_CATEGORY_ROWS}"

        if chart_type in {VisualizationType.BAR, VisualizationType.PIE}:
            if not item.x_column or not item.y_column:
                raise ValueError("Categorical visualization requires x and y columns")
            self._validate_aggregation(aggregation)
            dimension, measure = self._quote(item.x_column), self._quote(item.y_column)
            expression = self._aggregate_expression(aggregation, measure)
            # Sort by the projected measure's ordinal rather than a SELECT
            # alias. This remains portable through strict catalog validation,
            # while SQLGuard separately understands aliases in other generated SQL.
            return f"SELECT {dimension} AS DIMENSION, {expression} AS VALUE FROM {table} WHERE {measure} IS NOT NULL AND {dimension} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT {self.MAX_CATEGORY_ROWS}"

        raise ValueError(f"Unsupported automatic visualization type: {chart_type}")

    def _validate_aggregation(self, aggregation: str) -> None:
        if aggregation not in self.ALLOWED_AGG:
            raise ValueError(f"Unsupported visualization aggregation: {aggregation}")

    @staticmethod
    def _aggregate_expression(aggregation: str, measure: str) -> str:
        if aggregation == "count_distinct":
            return f"COUNT(DISTINCT {measure})"
        return f"{aggregation.upper()}({measure})"

    def execute(self, plan):
        if self.connection is None:
            raise RuntimeError("Visualization execution requires a Snowflake connection")
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        results = []
        for item in plan.items:
            sql = None
            started = perf_counter()
            failure_phase = "compilation"
            semantic = assess_chart_semantics(
                title=item.title, x_column=item.x_column, y_column=item.y_column,
                aggregation=item.aggregation, chart_type=item.visualization_type,
            )
            if not semantic.valid:
                duration_ms = max(0.0, (perf_counter() - started) * 1000.0)
                results.append(VisualizationExecutionResult(
                    title=item.title, visualization_type=item.visualization_type,
                    status="failed", rows=[], sql=None, error=semantic.message,
                    quality_status="failed", quality_reason=semantic.message,
                    chart_id=item.chart_id, source_table=item.table,
                    source_fields=list(dict.fromkeys(c for c in (item.x_column, item.y_column, *(getattr(item, "y_columns", []) or [])) if c)),
                    aggregation=item.aggregation, x_column=item.x_column, y_column=item.y_column,
                    y_columns=list(getattr(item, "y_columns", []) or []),
                    series_aggregations=list(getattr(item, "series_aggregations", []) or []),
                    semantic_contract_status="failed", semantic_contract_reason=semantic.message,
                    row_count=0, result_schema=[], duration_ms=duration_ms,
                    failure_phase="semantic_contract",
                ))
                continue
            try:
                sql = self.compile_sql(item)
                allowed_table = f"{item.database}.{item.schema_name}.{item.table}"
                columns = {c for c in (item.x_column, item.y_column, *(getattr(item, "y_columns", []) or [])) if c}
                failure_phase = "execution"
                result = gateway.execute(
                    sql,
                    allowed_tables={allowed_table},
                    table_columns={allowed_table: columns, item.table: columns},
                    database=item.database,
                    schema=item.schema_name,
                    allowed_statement_types={"SELECT"},
                )
                result_columns = [str(name) for name in (result.columns or [])]
                normalized_columns = {name.casefold() for name in result_columns}
                if item.visualization_type == VisualizationType.TABLE:
                    required_result_columns = {str(column).casefold() for column in (item.x_column, item.y_column) if column}
                elif item.visualization_type == VisualizationType.GROUPED_BAR:
                    measure_count = max(2, len(getattr(item, "y_columns", []) or []))
                    required_result_columns = {"dimension", *{f"series_{index}" for index in range(1, measure_count + 1)}}
                elif item.visualization_type == VisualizationType.HISTOGRAM or item.visualization_type == VisualizationType.KPI:
                    required_result_columns = {"value"}
                else:
                    required_result_columns = {"dimension", "value"}
                if not required_result_columns.issubset(normalized_columns):
                    failure_phase = "result_contract"
                    raise ValueError(
                        "Executed query schema did not match the chart contract; "
                        f"expected {sorted(required_result_columns)}, received {result_columns or ['<no columns>']}."
                    )
                rows = [dict(zip(result_columns, row)) for row in result.rows[:self.MAX_CHART_ROWS]]
                effective_type, quality_status, quality_reason = assess_executed_chart(
                    item.visualization_type, rows
                )
                quality_failed = quality_status == "failed"
                duration_ms = max(0.0, (perf_counter() - started) * 1000.0)
                try:
                    get_metrics_registry().observe_component(
                        "visualization_chart", "quality_failed" if quality_failed else "success", duration_ms
                    )
                except Exception:
                    pass
                results.append(VisualizationExecutionResult(
                    title=item.title,
                    visualization_type=effective_type,
                    status="quality_failed" if quality_failed else "success",
                    rows=rows,
                    sql=sql,
                    query_id=result.query_id,
                    error=quality_reason if quality_failed else None,
                    quality_status=quality_status,
                    quality_reason=quality_reason,
                    chart_id=item.chart_id,
                    source_table=item.table,
                    source_fields=list(dict.fromkeys(c for c in (item.x_column, item.y_column, *(getattr(item, "y_columns", []) or [])) if c)),
                    aggregation=item.aggregation,
                    x_column=item.x_column, y_column=item.y_column,
                    y_columns=list(getattr(item, "y_columns", []) or []),
                    series_aggregations=list(getattr(item, "series_aggregations", []) or []),
                    semantic_contract_status="passed",
                    semantic_contract_reason=None,
                    row_count=len(rows),
                    result_schema=list(result.columns),
                    duration_ms=duration_ms,
                    failure_phase="quality" if quality_failed else None,
                ))
            except Exception as exc:
                duration_ms = max(0.0, (perf_counter() - started) * 1000.0)
                try:
                    get_metrics_registry().observe_component("visualization_chart", "failed", duration_ms)
                except Exception:
                    pass
                results.append(VisualizationExecutionResult(
                    title=item.title,
                    visualization_type=item.visualization_type,
                    status="failed",
                    rows=[],
                    sql=sql,
                    error=str(exc),
                    query_id=getattr(exc, "sfqid", None) or getattr(exc, "query_id", None),
                    quality_status="not_checked",
                    quality_reason="The query did not complete, so chart suitability could not be checked.",
                    chart_id=item.chart_id,
                    source_table=item.table,
                    source_fields=list(dict.fromkeys(c for c in (item.x_column, item.y_column, *(getattr(item, "y_columns", []) or [])) if c)),
                    aggregation=item.aggregation,
                    x_column=item.x_column, y_column=item.y_column,
                    y_columns=list(getattr(item, "y_columns", []) or []),
                    series_aggregations=list(getattr(item, "series_aggregations", []) or []),
                    semantic_contract_status="failed" if failure_phase == "result_contract" else "passed",
                    semantic_contract_reason=str(exc) if failure_phase == "result_contract" else None,
                    row_count=0,
                    result_schema=[],
                    duration_ms=duration_ms,
                    failure_phase=failure_phase,
                ))
        return results
