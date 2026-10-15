from __future__ import annotations

from datetime import datetime
import json
import os
import re
from typing import Any

from app.artifacts.visualization import (
    VisualizationPlan,
    VisualizationPlanItem,
    VisualizationType,
)
from app.services.analytics.chart_quality import MAX_PIE_CATEGORIES
from app.services.analytics.chart_semantic_contract import assess_chart_semantics, canonical_chart_title, canonical_measure_label
from app.services.cortex.cortex_response_parser import extract_ai_complete_value, CortexResponseParser
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway


class VisualizationPlanner:
    """Create KPI-aware, evidence-backed visualization opportunities.

    The planner deliberately does *not* assume a business domain. It starts
    from approved/executed KPI definitions and observed source statistics,
    then asks whether a useful time or categorical breakdown exists. A KPI
    may therefore become a chart, remain a KPI card, or (for text AI) remain
    an analytical result table.
    """

    NUMERIC_TOKENS = (
        "NUMBER", "DECIMAL", "NUMERIC", "INT", "INTEGER", "BIGINT",
        "SMALLINT", "FLOAT", "DOUBLE", "REAL",
    )
    DATE_TOKENS = ("DATE", "TIME", "TIMESTAMP", "DATETIME")
    TEXT_TOKENS = ("CHAR", "TEXT", "STRING", "VARCHAR", "OBJECT", "CATEGORY")
    EXCLUDED_DIMENSION_HINTS = (
        "DESCRIPTION", "MESSAGE", "COMMENT", "NOTE", "DETAIL",
        "TEXT", "NARRATIVE", "SUMMARY",
    )

    SIMPLE_CAPABILITIES = {"count", "count_distinct", "sum", "avg", "min", "max"}
    MIN_MEANINGFUL_TIME_PERIODS = max(4, int(os.getenv("VISUALIZATION_MIN_TIME_PERIODS", "4")))
    TEMPORAL_INTENT_RE = re.compile(
        r"\b(trend|trends|over time|time series|timeline|day[- ]over[- ]day|week[- ]over[- ]week|"
        r"month[- ]over[- ]month|daily|weekly|monthly|quarterly|yearly|year[- ]over[- ]year|growth over time)\b",
        re.IGNORECASE,
    )
    SHARE_INTENT_RE = re.compile(
        r"\b(share|proportion|percentage|percent of total|composition|mix|split|contribution)\b",
        re.IGNORECASE,
    )
    MAX_CHARTS_PER_KPI = max(0, int(os.getenv("VISUALIZATION_MAX_CHARTS_PER_KPI", "3")))
    MAX_PLAN_ITEMS = max(0, int(os.getenv("VISUALIZATION_MAX_PLAN_ITEMS", "8")))
    MAX_CATEGORY_CARDINALITY = max(2, int(os.getenv("VISUALIZATION_MAX_CATEGORY_CARDINALITY", "50")))
    # Auto-selected dimensions this sparse are rarely useful for breakdown charts.
    # Operators can tune this for domain-specific workloads without a code change.
    MAX_AUTO_DIMENSION_NULL_RATE = min(1.0, max(0.0, float(os.getenv("VISUALIZATION_MAX_DIMENSION_NULL_RATE", "0.75"))))

    def __init__(self, connection=None, gateway=None, model: str | None = None):
        """Use one portfolio-level Cortex call when configured; retain a safe local fallback.

        Every approved KPI is supplied to the SLM in one structured portfolio request.
        The SLM recommends views, while this class verifies every recommendation against
        the approved KPI definitions, actual mart objects, column roles and source profile.
        """
        self.connection = connection
        self.gateway = gateway or (SnowflakeExecutionGateway(connection) if connection is not None else None)
        self.model = model or os.getenv(
            "VISUALIZATION_PORTFOLIO_SLM_MODEL",
            os.getenv("KPI_SELECTION_SLM_MODEL", "llama3.1-8b"),
        )
        self.slm_enabled = os.getenv("VISUALIZATION_PORTFOLIO_SLM_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
        self.max_context_columns = max(10, int(os.getenv("VISUALIZATION_SLM_MAX_COLUMNS_PER_OBJECT", "80")))

    @staticmethod
    def _status(value) -> str:
        return str(getattr(value, "value", value) or "").strip().lower()

    @classmethod
    def _profile_payload(cls, profile, column_name: str) -> dict:
        column = next((c for c in (getattr(profile, "columns", []) or []) if str(getattr(c, "name", "")).casefold() == column_name.casefold()), None)
        if column is None:
            return {}
        return {
            "data_type": str(getattr(column, "data_type", "unknown")),
            "nullable": getattr(column, "nullable", None),
            "null_count": getattr(column, "null_count", None),
            "distinct_count": getattr(column, "distinct_count", None),
            "min_value": getattr(column, "min_value", None),
            "max_value": getattr(column, "max_value", None),
            "sample_values": [str(v) for v in (getattr(column, "sample_values", []) or [])[:4]],
        }

    def _portfolio_context(self, state, approved_kpis: list, objects: list[object]) -> dict:
        """Build one bounded, evidence-grounded request containing the complete approved KPI list."""
        object_payload = []
        for obj in objects:
            profile = self._profile_for_object(state, obj)
            referenced = set()
            for kpi in approved_kpis:
                for field in (getattr(kpi, "required_fields", []) or []) + (getattr(kpi, "group_by", []) or []) + (getattr(kpi, "dimensions", []) or []):
                    if isinstance(field, str):
                        referenced.add(str(self._field_name(field) or field).casefold())
            columns = list(getattr(obj, "columns", []) or [])
            columns.sort(key=lambda c: str(getattr(c, "name", "")).casefold())
            # Never truncate a field referenced by an approved KPI out of the SLM
            # evidence. The configurable limit bounds additional context columns;
            # the complete approved portfolio remains resolvable even for wide marts.
            referenced_columns = [
                column for column in columns
                if str(getattr(column, "name", "")).casefold() in referenced
            ]
            referenced_names = {str(getattr(column, "name", "")).casefold() for column in referenced_columns}
            remaining_columns = [
                column for column in columns
                if str(getattr(column, "name", "")).casefold() not in referenced_names
            ]
            extra_budget = max(0, self.max_context_columns - len(referenced_columns))
            selected_columns = referenced_columns + remaining_columns[:extra_budget]
            truncated = len(selected_columns) < len(columns)
            column_payload = []
            for column in selected_columns:
                name = str(getattr(column, "name", ""))
                entry = {"name": name, "data_type": str(getattr(column, "data_type", "unknown"))}
                entry.update(self._profile_payload(profile, name))
                column_payload.append(entry)
            object_payload.append({
                "logical_name": str(getattr(obj, "name", "")),
                "physical_name": str(getattr(obj, "physical_name", None) or getattr(obj, "name", "")),
                "source_table": str(getattr(obj, "source_table", "") or ""),
                "logical_aliases": list(getattr(obj, "logical_aliases", []) or []),
                "model_role": str(getattr(getattr(obj, "model_role", "standalone"), "value", getattr(obj, "model_role", "standalone"))),
                "row_count": getattr(profile, "row_count", None),
                "columns": column_payload,
                "column_count": len(columns),
                "columns_truncated": truncated,
            })

        kpi_payload = []
        for kpi in approved_kpis:
            kpi_payload.append({
                "name": str(getattr(kpi, "name", "")),
                "description": str(getattr(kpi, "description", "")),
                "formula": str(getattr(kpi, "formula", "")),
                "capability": self._status(getattr(kpi, "capability", "")),
                "computable": bool(getattr(kpi, "computable", False)),
                "required_fields": list(getattr(kpi, "required_fields", []) or []),
                "entity": getattr(kpi, "entity", None),
                "related_entities": list(getattr(kpi, "related_entities", []) or []),
                "metric_type": getattr(kpi, "metric_type", "unknown"),
                "unit": getattr(kpi, "unit", None),
                "measure_concept": getattr(kpi, "measure_concept", None),
                "requested_aggregation": getattr(kpi, "requested_aggregation", None),
                "analytical_type": getattr(kpi, "analytical_type", "descriptive"),
                "group_by": list(getattr(kpi, "group_by", []) or []),
                "dimensions": list(getattr(kpi, "dimensions", []) or []),
                "diagnostic_dimensions": list(getattr(kpi, "diagnostic_dimensions", []) or []),
                "intent_filters": list(getattr(kpi, "intent_filters", []) or []),
                "status": self._status(getattr(kpi, "status", "")),
                "confidence": getattr(kpi, "confidence", None),
            })
        relationships = []
        for rel in (getattr(getattr(state, "mart_plan", None), "relationships", []) or []):
            dump = getattr(rel, "model_dump", None)
            if callable(dump):
                relationships.append(dump(mode="json"))
            else:
                relationships.append({k: getattr(rel, k, None) for k in ("source_object", "target_object", "source_key", "target_key", "relationship_type", "confidence")})
        return {"approved_kpis": kpi_payload, "mart_objects": object_payload, "validated_relationships": relationships}

    @staticmethod
    def _response_schema() -> dict:
        return {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "charts": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "title": {"type": "string"}, "kpi_name": {"type": "string"},
                            "table": {"type": "string"}, "chart_type": {"type": "string"},
                            "x_column": {"type": "string"}, "y_column": {"type": "string"},
                            "aggregation": {"type": "string"}, "grain": {"type": "string"},
                            "reason": {"type": "string"}, "priority": {"type": "integer"},
                        },
                        "required": ["title", "kpi_name", "table", "chart_type", "x_column", "y_column", "aggregation", "grain", "reason", "priority"],
                    }},
                    "portfolio_summary": {"type": "string"},
                },
                "required": ["charts", "portfolio_summary"],
            },
        }

    @classmethod
    def _aggregation_for_capability(cls, capability: str) -> str | None:
        value = cls._status(capability)
        mapping = {"count": "count", "count_distinct": "count_distinct", "sum": "sum", "avg": "avg", "min": "min", "max": "max"}
        return mapping.get(value)

    def _validated_slm_portfolio(self, state, database: str, schema: str, approved_kpis: list, objects: list[object]) -> tuple[list[VisualizationPlanItem] | None, dict]:
        """Ask Cortex once for a portfolio and reject unsupported recommendations.

        ``None`` means the SLM path was not usable and deterministic planning should run.
        A non-empty list is a validated SLM portfolio.
        """
        if not self.slm_enabled:
            return None, {"kind": "slm_portfolio", "status": "disabled", "reason": "VISUALIZATION_PORTFOLIO_SLM_ENABLED is disabled."}
        if self.connection is None or self.gateway is None:
            return None, {"kind": "slm_portfolio", "status": "not_configured", "reason": "No Cortex-capable Snowflake connection/gateway is configured; deterministic chart planning was used."}
        if not approved_kpis:
            return None, {"kind": "slm_portfolio", "status": "skipped", "reason": "No approved KPIs were available to plan."}

        try:
            context = self._portfolio_context(state, approved_kpis, objects)
        except Exception as exc:
            return None, {"kind": "slm_portfolio", "status": "fallback", "reason": f"Could not assemble complete KPI/schema evidence for SLM planning: {type(exc).__name__}: {exc}", "model": self.model, "approved_kpis_considered": len(approved_kpis)}
        prompt = f"""You are the portfolio-level visualization planner inside a governed autonomous analytics system.
Select a small set of distinct, high-value visualizations across the COMPLETE APPROVED KPI PORTFOLIO below.
Every approved KPI is included for consideration; do not force a chart for every KPI. Some KPIs are best left as metric cards or tables.
Only recommend charts whose KPI is approved AND computable, and whose fields exist in one supplied mart object.
Do not invent names, fields, relationships, units, filters, values, or business context. Use only the supplied object and column names.
Do not include a KPI solely because it was easy to chart; prioritize business usefulness, evidence quality, complementary insights and different analytical questions.
Do not return duplicate views that use the same KPI measure, dimension, aggregation and grain.
Use bar for category comparisons, line/area for actual chronological trends with enough observed time coverage, scatter for relationships between numeric measures, histogram for a numeric distribution, and table when individual rows are the useful result.
A pie chart is suitable only for a genuine part-to-whole composition of additive/count values with a small number of non-negative categories; averages, minimums and maximums are comparisons, not parts of a whole.
Respect each KPI's required fields and aggregation. For aggregating charts, y_column must be a required metric field and aggregation must match its capability. For histogram use x_column as a numeric required metric field and an empty y_column. For scatter, both x and y must be numeric and one axis must be a required field of the selected KPI. For line/area, x_column must be a profiled temporal field.
Do not chart identifier-like dimensions when a business category or time dimension is available. Do not produce a chart if evidence is insufficient.
Return JSON only. `chart_type` must be one of bar, line, area, scatter, histogram, pie, table. `aggregation` must be sum, avg, count, count_distinct, min, max, or none. `grain` must be a supported time grain or an empty string. `priority` is 1 (highest) through 10. Recommend at most {self.MAX_PLAN_ITEMS} distinct charts and at most {self.MAX_CHARTS_PER_KPI} charts per KPI.

PORTFOLIO EVIDENCE:
{json.dumps(context, ensure_ascii=False, default=str)}
"""
        try:
            result = self.gateway.execute(
                "SELECT AI_COMPLETE(model => %s, prompt => %s, model_parameters => PARSE_JSON(%s), response_format => PARSE_JSON(%s), show_details => TRUE, return_error_details => TRUE)",
                params=(self.model, prompt, json.dumps({"temperature": 0, "max_tokens": max(1200, min(6000, self.MAX_PLAN_ITEMS * 500))}), json.dumps(self._response_schema())),
                allowed_statement_types={"SELECT"},
            )
            if not getattr(result, "rows", None):
                raise ValueError("Cortex returned no portfolio response row.")
            raw = extract_ai_complete_value(result.rows[0][0], context="Cortex visualization portfolio AI_COMPLETE")
            if isinstance(raw, str):
                raw = json.loads(raw)
            if isinstance(raw, dict) and any(key in raw for key in ("structured_output", "raw_message", "choices")):
                raw = CortexResponseParser.parse(raw)
            if not isinstance(raw, dict) or not isinstance(raw.get("charts"), list):
                raise ValueError("Portfolio response must contain a charts array.")
        except Exception as exc:
            return None, {"kind": "slm_portfolio", "status": "fallback", "reason": f"SLM portfolio planning failed validation or execution: {type(exc).__name__}: {exc}", "model": self.model, "approved_kpis_considered": len(approved_kpis)}

        kpi_lookup = {str(getattr(k, "name", "")).casefold(): k for k in approved_kpis}
        object_lookup = {}
        for obj in objects:
            for alias in (getattr(obj, "name", None), getattr(obj, "physical_name", None), getattr(obj, "source_table", None), *(getattr(obj, "logical_aliases", []) or [])):
                norm = self._normalized_table_key(alias)
                if norm:
                    object_lookup[norm] = obj
        profile_by_name = {self._normalized_table_key(getattr(t, "name", "")): t for profile in (getattr(state, "source_profile", None), getattr(state, "raw_source_profile", None)) if profile for t in (getattr(profile, "tables", []) or [])}
        accepted: list[VisualizationPlanItem] = []
        rejected: list[str] = []
        per_kpi: dict[str, int] = {}
        signatures = set()
        max_items = self.MAX_PLAN_ITEMS
        for candidate in raw["charts"]:
            if len(accepted) >= max_items:
                rejected.append("global chart budget reached")
                break
            if not isinstance(candidate, dict):
                rejected.append("recommendation was not an object")
                continue
            kpi_name = str(candidate.get("kpi_name", "")).strip()
            kpi = kpi_lookup.get(kpi_name.casefold())
            if kpi is None or self._status(getattr(kpi, "status", "")) != "approved":
                rejected.append(f"unapproved or unknown KPI: {kpi_name or '<empty>'}")
                continue
            if not bool(getattr(kpi, "computable", False)):
                rejected.append(f"KPI is not computable: {kpi_name}")
                continue
            capability = self._status(getattr(kpi, "capability", ""))
            expected_aggregation = self._aggregation_for_capability(capability)
            if expected_aggregation is None:
                rejected.append(f"unsupported chart capability for KPI: {kpi_name}")
                continue
            if per_kpi.get(kpi_name.casefold(), 0) >= self.MAX_CHARTS_PER_KPI:
                rejected.append(f"per-KPI chart budget reached: {kpi_name}")
                continue

            table_token = self._normalized_table_key(candidate.get("table", ""))
            obj = object_lookup.get(table_token)
            if obj is None:
                rejected.append(f"unknown mart object for KPI {kpi_name}: {candidate.get('table')}")
                continue
            required_fields = list(getattr(kpi, "required_fields", []) or [])
            field_prefixes = set()
            for field in required_fields:
                if not isinstance(field, str) or "." not in field:
                    continue
                prefix = field.rsplit(".", 1)[0]
                # Keep both the complete qualifier and the table leaf so logical
                # aliases still resolve when KPI metadata carries DB.SCHEMA.TABLE.COL.
                field_prefixes.add(self._normalized_table_key(prefix))
                field_prefixes.add(self._normalized_table_key(prefix.rsplit(".", 1)[-1]))
            logical_aliases = {
                self._normalized_table_key(alias)
                for alias in (
                    getattr(obj, "name", None), getattr(obj, "physical_name", None),
                    getattr(obj, "source_table", None), *(getattr(obj, "logical_aliases", []) or [])
                ) if alias
            }
            field_prefixes.discard("")
            logical_aliases.discard("")
            if field_prefixes and not (field_prefixes & logical_aliases):
                rejected.append(f"KPI required fields do not bind to selected mart object: {kpi_name}")
                continue

            columns = {str(getattr(c, "name", "")).casefold(): c for c in (getattr(obj, "columns", []) or [])}
            chart_type_text = str(candidate.get("chart_type", "")).strip().lower()
            try:
                chart_type = VisualizationType(chart_type_text)
            except ValueError:
                rejected.append(f"unsupported chart type: {chart_type_text}")
                continue
            if chart_type == VisualizationType.KPI:
                rejected.append("scalar KPI cards are rendered by the KPI panel, not as planned charts")
                continue

            x_name = str(candidate.get("x_column", "")).strip()
            y_name = str(candidate.get("y_column", "")).strip()
            x_column = columns.get(x_name.casefold())
            y_column = columns.get(y_name.casefold()) if y_name else None
            if x_column is None or (y_name and y_column is None):
                rejected.append(f"unknown chart field for KPI {kpi_name}: x={x_name}, y={y_name}")
                continue

            measure = self._measure_column(obj, kpi)
            if measure is None:
                rejected.append(f"approved KPI measure does not resolve to a physical column: {kpi_name}")
                continue
            profile = self._profile_for_object(state, obj)
            if profile is None:
                profile = profile_by_name.get(self._normalized_table_key(getattr(obj, "source_table", "")))
            profile_col = next((c for c in (getattr(profile, "columns", []) or []) if str(getattr(c, "name", "")).casefold() == x_name.casefold()), None) if profile else None
            row_count = int(getattr(profile, "row_count", 0) or 0) if profile else 0
            distinct = getattr(profile_col, "distinct_count", None) if profile_col else None

            if chart_type in {VisualizationType.BAR, VisualizationType.PIE, VisualizationType.LINE, VisualizationType.AREA}:
                if not self._dimension_has_acceptable_completeness(profile_col, row_count):
                    null_count = int(getattr(profile_col, "null_count", 0) or 0)
                    null_rate = 100.0 * null_count / row_count if row_count else 0.0
                    rejected.append(
                        f"sparse chart dimension suppressed: {x_name} has {null_rate:.1f}% missing values "
                        f"(limit {100.0 * self.MAX_AUTO_DIMENSION_NULL_RATE:.1f}%)"
                    )
                    continue

            aggregation = str(candidate.get("aggregation", "none") or "none").strip().lower()
            aggregation = {"mean": "avg", "average": "avg", "minimum": "min", "maximum": "max"}.get(aggregation, aggregation)
            grain = str(candidate.get("grain", "") or "").strip().lower() or None
            reason = str(candidate.get("reason", "")).strip()
            # Keep a useful SLM title when it agrees with the selected measure.
            # Repair only obvious contradictions, and always use field-grounded
            # wording for the repair. The source object name is not a metric.
            title = str(candidate.get("title", "")).strip() or canonical_chart_title(
                x_column=x_name, y_column=(y_name or measure.name),
                aggregation=aggregation, chart_type=chart_type,
            )
            title_check = assess_chart_semantics(
                title=title, x_column=x_name, y_column=(y_name or measure.name),
                aggregation=aggregation, chart_type=chart_type,
            )
            if not title_check.valid:
                title = canonical_chart_title(
                    x_column=x_name, y_column=(y_name or measure.name),
                    aggregation=aggregation, chart_type=chart_type,
                )
            expected_measure = str(measure.name).casefold()

            if chart_type in {VisualizationType.BAR, VisualizationType.PIE, VisualizationType.LINE, VisualizationType.AREA}:
                if y_column is None or y_column.name.casefold() != expected_measure:
                    rejected.append(f"chart measure is not bound to the approved KPI: {kpi_name}")
                    continue
                if aggregation != expected_aggregation:
                    rejected.append(f"aggregation does not match the approved KPI capability: {kpi_name}")
                    continue
            elif chart_type == VisualizationType.HISTOGRAM:
                if x_column.name.casefold() != expected_measure or not self._is_numeric(x_column.data_type) or aggregation != "none":
                    rejected.append(f"histogram must use the KPI's numeric field with aggregation=none: {kpi_name}")
                    continue
            elif chart_type == VisualizationType.SCATTER:
                if not y_column or not self._is_numeric(x_column.data_type) or not self._is_numeric(y_column.data_type):
                    rejected.append(f"scatter requires two available numeric fields: {kpi_name}")
                    continue
                if expected_measure not in {x_column.name.casefold(), y_column.name.casefold()}:
                    rejected.append(f"scatter must include the approved KPI measure: {kpi_name}")
                    continue
                if aggregation != "none":
                    rejected.append(f"scatter requires aggregation=none: {kpi_name}")
                    continue
            elif chart_type == VisualizationType.TABLE:
                if not y_column and not x_column:
                    rejected.append(f"table needs at least one known field: {kpi_name}")
                    continue
                if aggregation != "none":
                    rejected.append(f"table requires aggregation=none: {kpi_name}")
                    continue

            if chart_type in {VisualizationType.BAR, VisualizationType.PIE, VisualizationType.LINE, VisualizationType.AREA}:
                if self._is_identifier(x_name, distinct, row_count):
                    rejected.append(f"identifier-like chart dimension suppressed: {x_name}")
                    continue
            if chart_type in {VisualizationType.LINE, VisualizationType.AREA}:
                if not self._is_date(x_column.data_type) or profile_col is None:
                    rejected.append(f"time-series chart requires profiled temporal dimension: {x_name}")
                    continue
                inferred_grain, _ = self._time_grain(profile_col)
                grain = grain or inferred_grain
                support = self._has_meaningful_temporal_support(profile_col, grain)
                if support is not True:
                    rejected.append(f"insufficient observed time-series support: {x_name}")
                    continue
            if chart_type == VisualizationType.PIE:
                # Generic composition validation; the SLM must explain a whole/share objective.
                share_language = bool(self.SHARE_INTENT_RE.search(" ".join((title, reason, str(getattr(kpi, "description", "")), str(getattr(kpi, "measure_concept", "")) ))))
                additive = expected_aggregation in {"sum", "count", "count_distinct"}
                if not share_language or not additive or self._is_numeric(x_column.data_type) or self._is_date(x_column.data_type):
                    rejected.append(f"pie chart lacks supported part-to-whole semantics: {kpi_name}")
                    continue
                pie_distinct = getattr(profile_col, "distinct_count", None) if profile_col else None
                if pie_distinct is not None and not (2 <= int(pie_distinct) <= MAX_PIE_CATEGORIES):
                    rejected.append(f"pie chart category count is outside supported readable range: {x_name}")
                    continue
                if pie_distinct is None:
                    rejected.append(f"pie chart has no observed category-count evidence: {x_name}")
                    continue

            if chart_type == VisualizationType.BAR and (self._is_date(x_column.data_type) or self._is_numeric(x_column.data_type)):
                if self._is_numeric(x_column.data_type) and distinct is not None and int(distinct) > self.MAX_CATEGORY_CARDINALITY:
                    rejected.append(f"numeric category is too high-cardinality: {x_name}")
                    continue
            table_name = str(getattr(obj, "physical_name", None) or getattr(obj, "name", ""))
            signature = (self._normalized_table_key(table_name), chart_type.value, x_name.casefold(), (y_name or "").casefold(), aggregation, grain or "")
            semantic_signature = (self._normalized_table_key(table_name), x_name.casefold(), (y_name or "").casefold(), aggregation, grain or "")
            if semantic_signature in signatures:
                rejected.append(f"redundant semantic view: {title}")
                continue
            signatures.add(semantic_signature)
            try:
                priority = max(1, min(10, int(candidate.get("priority", 5))))
            except (TypeError, ValueError):
                priority = 5
            try:
                item = VisualizationPlanItem(
                    title=title, visualization_type=chart_type, database=database, schema_name=schema, table=table_name,
                    x_column=x_name, y_column=y_name or None, aggregation=aggregation, grain=grain,
                    reason=reason or "Selected by the portfolio SLM from the approved KPI and profiled schema evidence.",
                    priority=priority, kpi_name=kpi_name,
                )
            except Exception as exc:
                rejected.append(f"invalid plan item {title}: {exc}")
                continue
            accepted.append(item)
            per_kpi[kpi_name.casefold()] = per_kpi.get(kpi_name.casefold(), 0) + 1

        accepted.sort(key=lambda item: (item.priority, item.kpi_name.casefold() if item.kpi_name else "", item.title.casefold()))
        diagnostics = {
            "kind": "slm_portfolio", "status": "used" if accepted else "fallback",
            "model": self.model, "approved_kpis_considered": len(approved_kpis),
            "candidate_recommendations": len(raw["charts"]), "accepted_recommendations": len(accepted),
            "rejected_recommendations": rejected[:100], "portfolio_summary": str(raw.get("portfolio_summary", "")),
            "message": "Validated portfolio-level SLM recommendations." if accepted else "No SLM recommendation survived deterministic contract validation; using the schema-driven fallback planner.",
        }
        return (accepted or None), diagnostics

    @classmethod
    def _is_numeric(cls, dtype: str) -> bool:
        return any(token in (dtype or "").upper() for token in cls.NUMERIC_TOKENS)

    @classmethod
    def _is_date(cls, dtype: str) -> bool:
        return any(token in (dtype or "").upper() for token in cls.DATE_TOKENS)

    @classmethod
    def _is_text(cls, dtype: str) -> bool:
        return any(token in (dtype or "").upper() for token in cls.TEXT_TOKENS)

    @classmethod
    def _name_tokens(cls, name: str) -> set[str]:
        """Return generic semantic tokens from a physical or business field name."""
        return {part for part in re.split(r"[^A-Z0-9]+", str(name or "").upper()) if part}

    @classmethod
    def _is_identifier(cls, name: str, distinct_count: int | None, row_count: int) -> bool:
        """Reject true identifiers, but preserve low-cardinality keys as dimensions.

        A key such as STORE_ID can be a useful group-by when profiling proves it
        only has a few values. Near-unique customer/transaction identifiers stay
        excluded from charts. This decision is based on observed cardinality.
        """
        upper = str(name or "").upper()
        name_tokens = cls._name_tokens(upper)
        has_id_hint = bool(name_tokens & {"ID", "KEY", "UUID", "GUID"}) or upper.endswith("ID")
        if has_id_hint:
            semantic_measure_tokens = {"AMOUNT", "VALUE", "PRICE", "RATE", "SCORE", "TOTAL", "COUNT", "QUANTITY", "QTY", "UNITS"}
            if not (cls._name_tokens(upper) & semantic_measure_tokens):
                if distinct_count is None or row_count <= 0:
                    return True
                if int(distinct_count) > cls.MAX_CATEGORY_CARDINALITY or int(distinct_count) / max(1, row_count) >= 0.90:
                    return True
                # Measurable low-cardinality ID fields are valid categorical axes.
                return False
        if distinct_count is not None and row_count > 0:
            # A near-unique non-measure field is usually not a useful chart axis.
            if distinct_count / row_count >= 0.90 and not (cls._name_tokens(upper) & {"AMOUNT", "VALUE", "PRICE", "RATE", "SCORE", "TOTAL"}):
                return True
        return False

    @classmethod
    def _fallback_aggregation(cls, name: str) -> str:
        """Choose a generic aggregation from measure semantics, not a dataset name.

        Additive quantities and monetary totals sum naturally. Rates, ages,
        prices-per-unit, ratings, scores and other measurements are averaged by
        default. Unknown numeric fields also default to avg to avoid silently
        summing measurements that are not additive.
        """
        tokens = cls._name_tokens(name)
        average_tokens = {
            "AGE", "RATING", "SCORE", "PERCENT", "PCT", "PERCENTAGE", "RATE", "RATIO",
            "PRICE", "TEMPERATURE", "TEMP", "DURATION", "DAYS", "LATITUDE", "LONGITUDE",
            "INDEX", "AVERAGE", "AVG", "MEAN", "HEIGHT", "WEIGHT_PER", "DISTANCE",
        }
        additive_tokens = {
            "AMOUNT", "SALES", "SALE", "REVENUE", "PROFIT", "COST", "QUANTITY", "QTY",
            "UNITS", "TOTAL", "VALUE", "BILL", "BALANCE", "VOLUME", "COUNT", "SOLD",
            "PRODUCED", "WASTE", "FEE", "PAYMENT", "STOCK", "INVENTORY", "EXPENSE",
            "SPEND", "SPENDING", "ORDERS", "TRANSACTIONS", "DISCOUNT",
        }
        # Non-additive hints take precedence for names such as DISCOUNT_PERCENTAGE.
        if tokens & average_tokens:
            return "avg"
        if tokens & additive_tokens:
            return "sum"
        return "avg"

    @classmethod
    def _fallback_measure_family(cls, name: str, unit: str | None = None) -> str | None:
        """Infer comparable measure families from generic names and declared units.

        This is intentionally schema-driven: it does not know bakery, sales,
        disputes, or any particular dataset. Units take precedence when supplied.
        """
        unit_text = re.sub(r"[^a-z0-9]+", " ", str(unit or "").casefold()).strip()
        if unit_text:
            if any(token in unit_text for token in ("percent", "percentage", "ratio", "rate", "basis point", "%")):
                return "rate"
            if any(token in unit_text for token in ("currency", "usd", "eur", "gbp", "dollar", "money", "monetary")):
                return "monetary"
            if any(token in unit_text for token in ("year", "month", "day", "hour", "minute", "duration", "age")):
                return "duration"
            if any(token in unit_text for token in ("count", "unit", "item", "record", "transaction")):
                return "volume"
        tokens = cls._name_tokens(name)
        # Specific families must be identified before generic amount/count cues.
        if tokens & {"PERCENT", "PERCENTAGE", "PCT", "RATE", "RATIO", "MARGIN", "SHARE", "PROPORTION", "UTILIZATION"}:
            return "rate"
        if tokens & {"AGE", "DURATION", "LATENCY", "TENURE", "DAYS", "HOURS", "MINUTES", "SECONDS", "YEARS", "MONTHS", "DISTANCE", "HEIGHT", "WEIGHT", "TEMPERATURE"}:
            return "duration_or_physical_measurement"
        if tokens & {"RATING", "SCORE", "GRADE", "INDEX", "SATISFACTION", "QUALITY", "STAR"}:
            return "score"
        if tokens & {"AMOUNT", "BILL", "REVENUE", "PROFIT", "COST", "SPEND", "SPENDING", "BALANCE", "PRICE", "VALUE", "REFUND", "LOSS", "INCOME", "EARNINGS", "PAYMENT", "FEE", "EXPENSE", "EXPENSES", "DISCOUNT", "WASTE", "SALES", "SALE", "CHARGE", "MONEY", "CURRENCY", "EXPOSURE"}:
            return "monetary"
        if tokens & {"QUANTITY", "QTY", "UNIT", "UNITS", "COUNT", "NUMBER", "VOLUME", "SOLD", "PRODUCED", "ORDERS", "TRANSACTIONS", "RECORDS", "EVENTS", "STOCK", "INVENTORY", "FREQUENCY"}:
            return "volume"
        return None

    @classmethod
    def _compatible_measure_pair(cls, measures: list[Any], kpi_metadata: dict[str, dict] | None = None) -> tuple[Any, Any, str, str] | None:
        """Pick the highest-ranked pair of metrics with compatible semantics."""
        metadata = kpi_metadata or {}
        families: dict[tuple[str, str], list[Any]] = {}
        for column in sorted(measures, key=lambda c: cls._fallback_measure_rank(c.name)):
            key = str(column.name).casefold()
            unit = (metadata.get(key) or {}).get("unit")
            family = cls._fallback_measure_family(column.name, unit)
            aggregation = cls._fallback_aggregation(column.name)
            if family:
                families.setdefault((family, aggregation), []).append(column)
        for (family, aggregation), fields in families.items():
            unique = []
            seen = set()
            for field in fields:
                if field.name.casefold() not in seen:
                    seen.add(field.name.casefold())
                    unique.append(field)
            if len(unique) >= 2:
                return unique[0], unique[1], aggregation, family
        return None

    @classmethod
    def _fallback_measure_rank(cls, name: str) -> tuple[int, int, str]:
        tokens = cls._name_tokens(name)
        aggregation = cls._fallback_aggregation(name)
        # Pick high-value additive measure families before secondary measures,
        # while preserving discovery for unfamiliar schemas.
        if aggregation != "sum":
            family_rank = 5
        elif tokens & {"REVENUE", "SALES", "SALE", "TOTAL", "BILL", "VALUE"}:
            family_rank = 0
        elif tokens & {"PROFIT", "MARGIN", "EARNINGS"}:
            family_rank = 1
        elif tokens & {"AMOUNT", "COST", "DISCOUNT", "EXPENSE", "SPEND", "PAYMENT", "FEE", "BALANCE"}:
            family_rank = 2
        elif tokens & {"QUANTITY", "QTY", "UNITS", "SOLD", "PRODUCED", "VOLUME", "WEIGHT"}:
            family_rank = 3
        elif tokens & {"COUNT", "ORDERS", "TRANSACTIONS", "STOCK", "INVENTORY"}:
            family_rank = 4
        else:
            family_rank = 4
        return (family_rank, 0 if aggregation == "sum" else 1, str(name).casefold())

    @classmethod
    def _fallback_date_rank(cls, name: str) -> tuple[int, str]:
        """Prefer the primary business/event date for a compact Overview."""
        tokens = cls._name_tokens(name)
        if tokens & {"TRANSACTION", "ORDER", "EVENT", "ACTIVITY", "CREATED", "OCCURRED", "SALES"}:
            rank = 0
        elif tokens == {"DATE"} or "DATE" in tokens or "TIME" in tokens or "TIMESTAMP" in tokens:
            rank = 1
        elif tokens & {"EXPIRY", "EXPIRE", "MANUFACTURING", "MANUFACTURE", "PRODUCTION", "BIRTH", "START", "END"}:
            rank = 3
        else:
            rank = 2
        return (rank, str(name).casefold())

    @classmethod
    def _is_numeric_measure(cls, column, stats, row_count: int) -> bool:
        if not cls._is_numeric(getattr(column, "data_type", "")):
            return False
        name = str(getattr(column, "name", ""))
        tokens = cls._name_tokens(name)
        id_like = bool(tokens & {"ID", "KEY", "UUID", "GUID"})
        if id_like and not (tokens & {"AMOUNT", "VALUE", "PRICE", "RATE", "SCORE", "TOTAL", "COUNT", "QUANTITY", "QTY", "UNITS"}):
            return False
        return not cls._is_identifier(name, getattr(stats, "distinct_count", None), row_count)

    @staticmethod
    def _parse_dt(value: Any):
        if value is None:
            return None
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _time_grain(cls, column) -> tuple[str | None, str]:
        start = cls._parse_dt(getattr(column, "min_value", None))
        end = cls._parse_dt(getattr(column, "max_value", None))
        if not start or not end:
            return "day", "Temporal coverage was not parseable; daily grain is the conservative fallback."
        days = max(0.0, (end - start).total_seconds() / 86400)
        if days <= 14:
            return "day", f"Observed temporal coverage is {days:.1f} days, so daily grain preserves variation."
        if days <= 120:
            return "week", f"Observed temporal coverage is {days:.1f} days, so weekly grain avoids over-fragmentation."
        if days <= 900:
            return "month", f"Observed temporal coverage is {days:.1f} days, so monthly grain is appropriate."
        return "year", f"Observed temporal coverage is {days:.1f} days, so yearly grain is appropriate."

    @classmethod
    def _period_count(cls, column, grain: str) -> int | None:
        """Estimate available buckets from observed min/max without querying data."""
        start = cls._parse_dt(getattr(column, "min_value", None))
        end = cls._parse_dt(getattr(column, "max_value", None))
        if not start or not end or end < start:
            return None
        grain = str(grain or "day").lower()
        days = max(0.0, (end - start).total_seconds() / 86400)
        if grain == "day":
            return int(days) + 1
        if grain == "week":
            return int(days // 7) + 1
        if grain == "month":
            return max(1, (end.year - start.year) * 12 + end.month - start.month + 1)
        if grain == "year":
            return end.year - start.year + 1
        return None

    @classmethod
    def _has_meaningful_temporal_support(cls, column, grain: str) -> bool | None:
        """Return None if evidence is absent; True only when >=4 actual buckets are plausible."""
        distinct = getattr(column, "distinct_count", None)
        periods = cls._period_count(column, grain)
        if periods is None:
            return None
        if distinct is not None and int(distinct) < cls.MIN_MEANINGFUL_TIME_PERIODS:
            return False
        return periods >= cls.MIN_MEANINGFUL_TIME_PERIODS

    @classmethod
    def _kpi_requests_temporal_view(cls, kpi) -> bool:
        pieces = [getattr(kpi, "name", ""), getattr(kpi, "description", "")]
        for field in (getattr(kpi, "group_by", []) or []) + (getattr(kpi, "dimensions", []) or []):
            pieces.append(str(field))
        return bool(cls.TEMPORAL_INTENT_RE.search(" ".join(str(v or "") for v in pieces)))

    @classmethod
    def _kpi_requests_share_view(cls, kpi) -> bool:
        pieces = [getattr(kpi, "name", ""), getattr(kpi, "description", "")]
        return bool(cls.SHARE_INTENT_RE.search(" ".join(str(v or "") for v in pieces)))

    @classmethod
    def _explicit_date_dimensions(cls, obj, kpi) -> set[str]:
        fields = (getattr(kpi, "group_by", []) or []) + (getattr(kpi, "dimensions", []) or [])
        names = {str(cls._field_name(field) or field).lower() for field in fields}
        return {c.name.lower() for c in obj.columns if cls._is_date(c.data_type) and c.name.lower() in names}

    @staticmethod
    def _field_name(logical_field: str) -> str | None:
        if not isinstance(logical_field, str) or "." not in logical_field:
            return None
        return logical_field.rsplit(".", 1)[1].strip()

    @staticmethod
    def _normalized_table_key(value: Any) -> str:
        """Normalize source labels without assuming business-specific table names."""
        text = str(value or "").strip().strip('"`[]')
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
        text = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"_(csv|parquet|json|ndjson|xlsx?|tsv)$", "", text, flags=re.IGNORECASE)
        # If a schema-qualified name is provided, compare its table component.
        text = text.rsplit(".", 1)[-1]
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    @classmethod
    def _profile_for_object(cls, state, obj):
        profile_candidates = [getattr(state, "source_profile", None), getattr(state, "raw_source_profile", None)]
        profile = next((candidate for candidate in profile_candidates if getattr(candidate, "tables", None)), None)
        tables = list(getattr(profile, "tables", []) or [])
        if not tables:
            return None
        aliases = [
            getattr(obj, "source_table", None),
            getattr(obj, "name", None),
            getattr(obj, "physical_name", None),
            *(getattr(obj, "logical_aliases", []) or []),
        ]
        normalized_aliases = {cls._normalized_table_key(value) for value in aliases if value}
        normalized_aliases.discard("")
        for table in tables:
            if cls._normalized_table_key(getattr(table, "name", "")) in normalized_aliases:
                return table

        # Deterministic schema-overlap fallback for transformed mart names.
        # This is domain-agnostic: choose only when observed column overlap
        # identifies one clearly superior source profile; never guess on a tie.
        object_columns = {
            cls._normalized_table_key(value)
            for column in (getattr(obj, "columns", []) or [])
            for value in (getattr(column, "name", None), getattr(column, "source_column", None))
            if value
        }
        if not object_columns:
            return tables[0] if len(tables) == 1 else None

        scored = []
        for table in tables:
            profile_columns = {
                cls._normalized_table_key(getattr(column, "name", ""))
                for column in (getattr(table, "columns", []) or [])
                if getattr(column, "name", None)
            }
            overlap = object_columns & profile_columns
            if not profile_columns or not overlap:
                continue
            object_coverage = len(overlap) / max(1, len(object_columns))
            profile_coverage = len(overlap) / max(1, len(profile_columns))
            alias_text = " ".join(str(a or "") for a in aliases).lower()
            table_text = str(getattr(table, "name", "")).lower()
            alias_tokens = set(re.findall(r"[a-z0-9]+", alias_text))
            table_tokens = set(re.findall(r"[a-z0-9]+", table_text))
            token_overlap = len(alias_tokens & table_tokens) / max(1, len(alias_tokens | table_tokens))
            score = 0.65 * object_coverage + 0.25 * profile_coverage + 0.10 * token_overlap
            scored.append((score, object_coverage, table))
        scored.sort(key=lambda row: row[0], reverse=True)
        if not scored:
            return tables[0] if len(tables) == 1 else None
        best = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        # Accept high and unambiguous overlap only.
        if best[1] >= 0.50 and (len(scored) == 1 or best[0] - second_score >= 0.12):
            return best[2]
        return tables[0] if len(tables) == 1 and best[1] >= 0.35 else None

    @classmethod
    def _find_column(cls, obj, name: str | None):
        if not name:
            return None
        return next((c for c in obj.columns if c.name.lower() == name.lower()), None)

    @classmethod
    def _dimension_has_acceptable_completeness(cls, stats, row_count: int) -> bool:
        """Allow unknown completeness, but suppress profiled sparse dimensions."""
        if stats is None or row_count <= 0:
            return True
        null_count = getattr(stats, "null_count", None)
        if null_count is None:
            return True
        try:
            null_rate = max(0.0, min(1.0, float(null_count) / float(row_count)))
        except (TypeError, ValueError, ZeroDivisionError):
            return True
        return null_rate <= cls.MAX_AUTO_DIMENSION_NULL_RATE

    @classmethod
    def _dimension_candidates(cls, obj, profile, kpi) -> list[Any]:
        by_name = {c.name.lower(): c for c in (profile.columns if profile else [])}
        row_count = profile.row_count if profile else 0
        explicit = []
        for field in (getattr(kpi, "group_by", []) or []) + (getattr(kpi, "dimensions", []) or []):
            name = cls._field_name(field) or field
            column = cls._find_column(obj, name)
            stats = by_name.get(column.name.lower()) if column else None
            if column and cls._dimension_has_acceptable_completeness(stats, row_count):
                explicit.append(column)

        dates = [
            c for c in obj.columns
            if cls._is_date(c.data_type)
            and cls._dimension_has_acceptable_completeness(by_name.get(c.name.lower()), row_count)
        ]
        categorical = []
        for c in obj.columns:
            stats = by_name.get(c.name.lower())
            distinct = getattr(stats, "distinct_count", None)
            if cls._is_numeric(c.data_type) or cls._is_date(c.data_type):
                continue
            if cls._is_identifier(c.name, distinct, row_count):
                continue
            if not cls._dimension_has_acceptable_completeness(stats, row_count):
                continue
            if any(h in c.name.upper() for h in cls.EXCLUDED_DIMENSION_HINTS):
                continue
            if distinct is None or (2 <= distinct <= min(cls.MAX_CATEGORY_CARDINALITY, max(2, int(row_count * 0.4)))):
                categorical.append(c)

        # Explicit dimensions are trusted first, then dates, then observed
        # low-cardinality categorical fields. This remains domain neutral.
        ordered = []
        for c in explicit + dates + categorical:
            if c.name.lower() not in {x.name.lower() for x in ordered}:
                ordered.append(c)
        return ordered

    @classmethod
    def _measure_column(cls, obj, kpi):
        capability = getattr(kpi.capability, "value", kpi.capability)
        fields = list(getattr(kpi, "required_fields", []) or [])
        if not fields:
            return None
        field_name = cls._field_name(fields[0])
        column = cls._find_column(obj, field_name)
        if capability in {"count", "count_distinct"}:
            return column
        if column and cls._is_numeric(column.data_type):
            return column
        return None

    def _add(self, items, signatures, item):
        # Deduplicate identical source/query shapes even if one is KPI-backed
        # and another was discovered from the observed profile. Distinct chart
        # types (e.g. bar + donut) remain available when each is appropriate.
        signature = (
            item.visualization_type.value,
            item.table,
            (item.x_column or "").lower(),
            (item.y_column or "").lower(),
            tuple(str(value).casefold() for value in (getattr(item, "y_columns", []) or [])),
            tuple(str(value).casefold() for value in (getattr(item, "series_aggregations", []) or [])),
            item.aggregation,
            item.grain,
        )
        if signature in signatures:
            return False
        signatures.add(signature)
        items.append(item)
        return True

    def plan(self, state, database: str, schema: str) -> VisualizationPlan:
        if state.mart_plan is None:
            raise ValueError("VisualizationPlanner requires mart_plan")

        # Use the approved catalog as the analytical contract. If execution
        # has already happened, successful results provide an additional gate.
        catalog = getattr(state, "kpi_catalog", None)
        kpis = list(getattr(catalog, "kpis", []) or [])
        validated_names = {
            str(name).strip().casefold()
            for name in (getattr(getattr(state, "kpi_validation_report", None), "approved_kpis", []) or [])
        }
        approval_status_names = {
            k.name.strip().casefold() for k in kpis
            if str(getattr(getattr(k, "status", None), "value", getattr(k, "status", ""))).casefold() == "approved"
        }
        approved_names = {
            k.name.strip().casefold() for k in kpis
            if getattr(k, "computable", False) and (
                k.name.strip().casefold() in approval_status_names
                or k.name.strip().casefold() in validated_names
            )
        }

        # A draft workspace is planned from validator-approved definitions even
        # before the customer chooses which results to pin. Execution results
        # and semantic grounding are independently validated before approval.
        candidate_kpis = [k for k in kpis if k.name.strip().casefold() in approved_names]

        objects = [
            o for o in state.mart_plan.objects
            if getattr(o, "model_role", "standalone") in {"fact", "standalone"}
        ] or list(state.mart_plan.objects)

        # The portfolio reasoner should see the complete approved/validated
        # definitions, including non-chartable text-AI results. Only the
        # deterministic chart candidates are restricted to computable metrics.
        approved_kpis_for_slm = [
            k for k in kpis
            if k.name.strip().casefold() in approval_status_names
            or k.name.strip().casefold() in validated_names
        ]
        slm_items, slm_diagnostic = self._validated_slm_portfolio(
            state, database, schema, approved_kpis_for_slm, objects
        )
        # Preserve high-value Cortex suggestions, but reserve a proportional
        # part of the portfolio for schema/profile-driven views. This ensures
        # categories, time trends, distributions, and compatible multi-measure
        # comparisons remain discoverable even when the SLM returns a full list.
        if slm_items:
            slm_budget = max(1, self.MAX_PLAN_ITEMS // 2) if self.MAX_PLAN_ITEMS else 0
            if len(slm_items) > slm_budget:
                original_count = len(slm_items)
                slm_items = slm_items[:slm_budget]
                slm_diagnostic = dict(slm_diagnostic or {})
                slm_diagnostic["accepted_recommendations_before_portfolio_balance"] = original_count
                slm_diagnostic["retained_recommendations"] = len(slm_items)
                slm_diagnostic["portfolio_balance"] = "retained highest-priority SLM views and reserved remaining slots for schema/profile-driven chart variety"

        items: list[VisualizationPlanItem] = list(slm_items or [])
        signatures = {
            (
                item.visualization_type.value,
                item.table,
                (item.x_column or "").lower(),
                (item.y_column or "").lower(),
                tuple(str(value).casefold() for value in (getattr(item, "y_columns", []) or [])),
                tuple(str(value).casefold() for value in (getattr(item, "series_aggregations", []) or [])),
                item.aggregation,
                item.grain,
            )
            for item in items
        }
        preferred_portfolio_signatures = {
            (
                (item.table or "").casefold(),
                (item.x_column or "").casefold(),
                (item.y_column or "").casefold(),
                tuple(str(value).casefold() for value in (getattr(item, "y_columns", []) or [])),
                tuple(str(value).casefold() for value in (getattr(item, "series_aggregations", []) or [])),
                (item.aggregation or "none").casefold(),
                (item.grain or "").casefold(),
            )
            for item in (slm_items or [])
        }

        # KPI-specific views are useful, but must not crowd out generic, observed
        # time trends, distributions, and compatible multi-measure comparisons.
        # The budget is proportional to the configured chart portfolio, not any
        # particular data domain or field name.
        kpi_chart_budget = max(1, self.MAX_PLAN_ITEMS // 2) if self.MAX_PLAN_ITEMS else 0
        for kpi in candidate_kpis:
            if len(items) >= kpi_chart_budget:
                break
            capability = getattr(kpi.capability, "value", kpi.capability)
            if capability not in self.SIMPLE_CAPABILITIES:
                # Text AI output is rendered as an analytical result table by
                # the dashboard. It should not be fabricated into a numeric
                # chart unless its executed result has an explicit category.
                continue

            bound_fields = list(getattr(kpi, "required_fields", []) or [])
            object_names = {
                f.rsplit(".", 1)[0].rsplit(".", 1)[-1].strip().lower()
                for f in bound_fields if isinstance(f, str) and "." in f
            }

            for obj in objects:
                logical_names = {obj.name.lower(), *(a.lower() for a in (getattr(obj, "logical_aliases", []) or []))}
                if object_names and not (object_names & logical_names):
                    continue

                profile = self._profile_for_object(state, obj)
                if profile is None:
                    continue

                measure = self._measure_column(obj, kpi)
                if measure is None:
                    continue

                dimensions = self._dimension_candidates(obj, profile, kpi)
                if not dimensions:
                    continue

                # A timestamp is not automatically a useful chart axis. Rank
                # observed categorical breakdowns first unless the KPI itself
                # expresses temporal intent, and suppress sparse time series.
                budget = min(self.MAX_CHARTS_PER_KPI, max(0, kpi_chart_budget - len(items)))
                if budget <= 0:
                    continue
                date_dimensions = [d for d in dimensions if self._is_date(d.data_type)]
                categorical_dimensions = [d for d in dimensions if not self._is_date(d.data_type)]
                by_profile = {c.name.lower(): c for c in profile.columns}
                categorical_dimensions.sort(key=lambda d: (
                    0 if d.name.lower() in {
                        str(self._field_name(field) or field).lower()
                        for field in (getattr(kpi, "group_by", []) or []) + (getattr(kpi, "dimensions", []) or [])
                    } else 1,
                    getattr(by_profile.get(d.name.lower()), "distinct_count", 10**9) or 10**9,
                    d.name.lower(),
                ))

                aggregation = "count" if capability == "count" else (
                    "count_distinct" if capability == "count_distinct" else capability
                )
                temporal_intent = self._kpi_requests_temporal_view(kpi) or bool(self._explicit_date_dimensions(obj, kpi))
                share_intent = self._kpi_requests_share_view(kpi)

                def add_temporal_views():
                    nonlocal budget
                    for date_dimension in date_dimensions:
                        if budget <= 0:
                            break
                        profile_column = by_profile.get(date_dimension.name.lower())
                        if profile_column is None:
                            continue
                        grain, reason = self._time_grain(profile_column)
                        support = self._has_meaningful_temporal_support(profile_column, grain)
                        # No profile evidence means no automatic line chart. An
                        # explicit temporal goal may keep it only when coverage
                        # is unknown; the renderer checks actual returned rows.
                        if support is False or (support is None and not temporal_intent):
                            continue
                        self._add(items, signatures, VisualizationPlanItem(
                            title=canonical_chart_title(x_column=date_dimension.name, y_column=measure.name, aggregation=aggregation, chart_type=VisualizationType.LINE),
                            visualization_type=VisualizationType.LINE,
                            database=database, schema_name=schema,
                            table=obj.physical_name or obj.name,
                            x_column=date_dimension.name,
                            y_column=measure.name,
                            aggregation=aggregation,
                            grain=grain,
                            kpi_name=kpi.name,
                            reason=(f"Temporal view selected because the KPI signals a time-based question. {reason}"
                                    if temporal_intent else
                                    f"Observed temporal coverage supports a trend at the selected grain. {reason}"),
                            priority=1 if temporal_intent else 3,
                        ))
                        budget -= 1

                def add_categorical_views():
                    nonlocal budget
                    # Reserve at least one slot for a supported time trend. Two
                    # categorical views per KPI normally give a comparison plus
                    # a part-to-whole view without flooding the Overview.
                    category_budget = min(2, budget)
                    for categorical_dimension in categorical_dimensions:
                        if budget <= 0 or category_budget <= 0:
                            break
                        profile_column = by_profile.get(categorical_dimension.name.lower())
                        distinct = getattr(profile_column, "distinct_count", None)
                        pie_already_selected = any(
                            item.kpi_name == kpi.name and item.visualization_type == VisualizationType.PIE
                            for item in items
                        )
                        small_mix = distinct is not None and 2 <= int(distinct) <= 6
                        # A pie/donut represents parts of a whole. It is not a
                        # valid default for an average, minimum, or maximum.
                        # Require both explicit share intent and additive/count semantics.
                        additive_measure = aggregation in {"sum", "count", "count_distinct"}
                        use_pie = bool(small_mix and share_intent and additive_measure and not pie_already_selected)
                        chart_type = VisualizationType.PIE if use_pie else VisualizationType.BAR
                        reason = (
                            "Explicit share intent and additive/count semantics support a part-to-whole view; observed category count is within the configured readability range."
                            if use_pie else
                            "Observed categorical field supports a direct comparison; category labels and values come from the profiled data."
                        )
                        self._add(items, signatures, VisualizationPlanItem(
                            title=canonical_chart_title(x_column=categorical_dimension.name, y_column=measure.name, aggregation=aggregation, chart_type=chart_type),
                            visualization_type=chart_type,
                            database=database, schema_name=schema,
                            table=obj.physical_name or obj.name,
                            x_column=categorical_dimension.name,
                            y_column=measure.name,
                            aggregation=aggregation,
                            kpi_name=kpi.name,
                            reason=reason,
                            priority=1 if not temporal_intent else 2,
                        ))
                        budget -= 1
                        category_budget -= 1

                if temporal_intent:
                    add_temporal_views()
                    add_categorical_views()
                else:
                    add_categorical_views()
                    add_temporal_views()

        # Source-grounded discovery ensures Overview has multiple useful views
        # even when the selected KPI portfolio is small. Every candidate is
        # derived from observed mart types/cardinalities and matched source
        # profiles; no business-specific fields are assumed.
        object_count = max(1, len(objects))
        per_object_budget = max(2, (self.MAX_PLAN_ITEMS + object_count - 1) // object_count)
        for obj in objects:
            if len(items) >= self.MAX_PLAN_ITEMS:
                break
            profile = self._profile_for_object(state, obj)
            # Mart types alone are sufficient for conservative bar/scatter/
            # histogram candidates. A matched profile is required for
            # cardinality-sensitive donuts and evidence-backed time trends.
            by_name = {c.name.lower(): c for c in (profile.columns if profile else [])}
            row_count = int(getattr(profile, "row_count", 0) or 0)
            numeric = [
                c for c in obj.columns
                if self._is_numeric_measure(c, by_name.get(c.name.lower()), row_count)
            ]
            numeric.sort(key=lambda c: self._fallback_measure_rank(c.name))
            categorical = []
            for c in obj.columns:
                stats = by_name.get(c.name.lower())
                distinct = getattr(stats, "distinct_count", None)
                if self._is_numeric(c.data_type) or self._is_date(c.data_type):
                    continue
                if self._is_identifier(c.name, distinct, row_count):
                    continue
                if not self._dimension_has_acceptable_completeness(stats, row_count):
                    continue
                if any(h in c.name.upper() for h in self.EXCLUDED_DIMENSION_HINTS):
                    continue
                if distinct is not None and not (2 <= int(distinct) <= min(self.MAX_CATEGORY_CARDINALITY, max(2, int(row_count * 0.4)))):
                    continue
                categorical.append(c)
            def category_rank(column):
                stats = by_name.get(column.name.lower())
                distinct = getattr(stats, "distinct_count", None)
                null_count = int(getattr(stats, "null_count", 0) or 0)
                null_rate = (null_count / row_count) if row_count else 0.0
                distinct = int(distinct) if distinct is not None else 6
                tokens = self._name_tokens(column.name)
                # Prefer generally useful business breakdown concepts when the
                # profile is otherwise comparable; this is name-semantic ranking,
                # not a dataset-specific field list. Dates remain in their own path.
                concept_rank = 0 if "CATEGORY" in tokens else (
                    1 if tokens & {"SEGMENT", "REGION", "CHANNEL", "STORE", "BRANCH", "DEPARTMENT", "CLASS", "GROUP", "TYPE"} else (
                        2 if tokens & {"PRODUCT", "CUSTOMER", "SUPPLIER", "VENDOR", "EMPLOYEE", "TEAM"} else 3
                    )
                )
                sweet_spot = 0 if 3 <= distinct <= 12 else 1
                return (null_rate, concept_rank, sweet_spot, abs(distinct - 6), column.name.casefold())
            categorical.sort(key=category_rank)
            dates = [c for c in obj.columns if self._is_date(c.data_type)]
            dates.sort(key=lambda c: self._fallback_date_rank(c.name))
            table = obj.physical_name or obj.name
            added_for_object = 0
            local_budget = min(max(per_object_budget, 2), self.MAX_PLAN_ITEMS)
            if not numeric:
                continue

            # Build a deliberately varied set rather than filling the budget
            # with bars for the first numeric column. Candidate ordering is
            # generic and based on field semantics, cardinality, completeness,
            # and observed temporal coverage.
            additive_measures = [c for c in numeric if self._fallback_aggregation(c.name) == "sum"]
            average_measures = [c for c in numeric if self._fallback_aggregation(c.name) == "avg"]
            # Prefer representative measures across distinct semantic families,
            # rather than the first N numeric columns. This lets a dense schema
            # surface both additive totals and non-additive measures such as rates,
            # ages/durations, and scores without naming any domain-specific fields.
            average_family_rank = {"rate": 0, "duration_or_physical_measurement": 1, "score": 2, "monetary": 3, "volume": 4}
            ranked_average_measures = sorted(
                average_measures,
                key=lambda c: (
                    average_family_rank.get(self._fallback_measure_family(c.name) or "", 5),
                    self._fallback_measure_rank(c.name),
                ),
            )
            selected_measures = additive_measures[:2] + ranked_average_measures[:3] + additive_measures[2:3]
            selected_names = {c.name.casefold() for c in selected_measures}
            if len(selected_measures) < min(6, len(numeric)):
                selected_measures.extend(c for c in numeric if c.name.casefold() not in selected_names)
                selected_measures = selected_measures[:min(6, len(numeric))]
            best_categories = categorical[:min(3, len(categorical))]

            # Add a grouped comparison when two fields have the same inferred
            # semantic family and aggregation (e.g. two money measures). This
            # is discovered from schema/profile semantics; no fixed field names.
            metadata_by_field = {}
            for candidate_kpi in candidate_kpis:
                required = list(getattr(candidate_kpi, "required_fields", []) or [])
                if not required:
                    continue
                field_leaf = self._field_name(required[0]) or required[0]
                if isinstance(field_leaf, str):
                    metadata_by_field.setdefault(field_leaf.casefold(), {})["unit"] = getattr(candidate_kpi, "unit", None)
            grouped_pair = self._compatible_measure_pair(numeric, metadata_by_field)
            if (grouped_pair and best_categories and len(items) < self.MAX_PLAN_ITEMS
                    and added_for_object < local_budget):
                first_measure, second_measure, series_agg, family = grouped_pair
                category = best_categories[0]
                labels = [canonical_measure_label(field.name, series_agg) for field in (first_measure, second_measure)]
                grouped_title = f"{labels[0]} and {labels[1]} by {re.sub(r'[_\W]+', ' ', str(category.name)).strip().title()}"
                appended = self._add(items, signatures, VisualizationPlanItem(
                    title=grouped_title,
                    visualization_type=VisualizationType.GROUPED_BAR,
                    database=database, schema_name=schema, table=table,
                    x_column=category.name, y_column=first_measure.name,
                    y_columns=[first_measure.name, second_measure.name],
                    aggregation=series_agg,
                    series_aggregations=[series_agg, series_agg],
                    reason=f"A grouped comparison is supported by two profiled measures in the same inferred {family} family and compatible aggregation.",
                    priority=1,
                ))
                if appended:
                    added_for_object += 1

            # 1) A ranked category comparison complements the grouped low-cardinality
            # view. Prefer a readable, higher-cardinality business category when
            # one exists (e.g. product or region), without assuming its name.
            for measure_index, measure in enumerate(selected_measures[:1]):
                if added_for_object >= local_budget or len(items) >= self.MAX_PLAN_ITEMS:
                    break
                if not categorical:
                    break
                category = max(
                    categorical,
                    key=lambda c: int(getattr(by_name.get(c.name.lower()), "distinct_count", 0) or 0),
                )
                aggregation = self._fallback_aggregation(measure.name)
                appended = self._add(items, signatures, VisualizationPlanItem(
                    title=canonical_chart_title(x_column=category.name, y_column=measure.name, aggregation=aggregation, chart_type=VisualizationType.BAR),
                    visualization_type=VisualizationType.BAR,
                    database=database, schema_name=schema, table=table,
                    x_column=category.name, y_column=measure.name,
                    aggregation=aggregation,
                    reason="Observed schema and profile support a readable category comparison; aggregation follows generic measure semantics.",
                    priority=1 + (measure_index * 2),
                ))
                if appended:
                    added_for_object += 1

            # 2) Trends first-class when a date field has enough distinct periods.
            for date_column in dates[:1]:
                evidence = by_name.get(date_column.name.lower())
                if evidence is None:
                    continue
                grain, time_reason = self._time_grain(evidence)
                if self._has_meaningful_temporal_support(evidence, grain) is not True:
                    continue
                for measure_index, measure in enumerate(selected_measures[:1]):
                    if added_for_object >= local_budget or len(items) >= self.MAX_PLAN_ITEMS:
                        break
                    appended = self._add(items, signatures, VisualizationPlanItem(
                        title=canonical_chart_title(x_column=date_column.name, y_column=measure.name, aggregation=self._fallback_aggregation(measure.name), chart_type=VisualizationType.LINE),
                        visualization_type=VisualizationType.LINE,
                        database=database, schema_name=schema, table=table,
                        x_column=date_column.name, y_column=measure.name,
                        aggregation=self._fallback_aggregation(measure.name), grain=grain,
                        reason=f"Observed temporal coverage supports a trend at this grain. {time_reason}",
                        priority=2 + (measure_index * 2),
                    ))
                    if appended:
                        added_for_object += 1

            # 3) Distribution charts for varied, sufficiently granular measures.
            # Reserve some slots for distributions so the chart set is not only
            # category bars, especially when there are many binary dimensions.
            histogram_measures = []
            if ranked_average_measures:
                histogram_measures.append(ranked_average_measures[0])
            # A second distribution is useful when the profile exposes a distinct
            # measurement family (for example, a rate as well as an age/duration).
            first_family = self._fallback_measure_family(histogram_measures[0].name) if histogram_measures else None
            second_average = next((
                measure for measure in ranked_average_measures[1:]
                if self._fallback_measure_family(measure.name) != first_family
            ), None)
            if second_average is not None:
                histogram_measures.append(second_average)
            elif additive_measures and additive_measures[0].name.casefold() not in {c.name.casefold() for c in histogram_measures}:
                histogram_measures.append(additive_measures[0])
            for measure_index, measure in enumerate(histogram_measures[:2]):
                if added_for_object >= local_budget or len(items) >= self.MAX_PLAN_ITEMS:
                    break
                stats = by_name.get(measure.name.lower())
                distinct = getattr(stats, "distinct_count", None)
                if distinct is not None and int(distinct) < 5:
                    continue
                appended = self._add(items, signatures, VisualizationPlanItem(
                    title=canonical_chart_title(x_column=measure.name, y_column=None, aggregation="none", chart_type=VisualizationType.HISTOGRAM),
                    visualization_type=VisualizationType.HISTOGRAM,
                    database=database, schema_name=schema, table=table,
                    x_column=measure.name, aggregation="none",
                    reason="Observed numeric variation supports a distribution view.",
                    priority=6 + measure_index,
                ))
                if appended:
                    added_for_object += 1

            # 4) Add one additional category view only if there is room, using
            # a different dimension when available; avoid eight nearly identical
            # charts generated from the same measurement.
            remaining_categories = [c for c in categorical if c.name.casefold() not in {x.name.casefold() for x in best_categories}]
            # A moderately higher-cardinality dimension can be informative as
            # a ranked top-N chart; executor limits displayed categories.
            ranked_remaining = sorted(
                remaining_categories,
                key=lambda c: int(getattr(by_name.get(c.name.lower()), "distinct_count", 0) or 0),
                reverse=True,
            )
            fallback_category = ranked_remaining[0] if ranked_remaining else (best_categories[1] if len(best_categories) >= 2 else None)
            if added_for_object < local_budget and len(items) < self.MAX_PLAN_ITEMS and len(selected_measures) >= 1 and fallback_category is not None:
                measure = selected_measures[0]
                category = fallback_category
                measure_aggregation = self._fallback_aggregation(measure.name)
                appended = self._add(items, signatures, VisualizationPlanItem(
                    title=canonical_chart_title(x_column=category.name, y_column=measure.name, aggregation=measure_aggregation, chart_type=VisualizationType.BAR),
                    visualization_type=VisualizationType.BAR,
                    database=database, schema_name=schema, table=table,
                    x_column=category.name, y_column=measure.name,
                    aggregation=self._fallback_aggregation(measure.name),
                    reason="A second profiled dimension provides a distinct category comparison.",
                    priority=8,
                ))
                if appended:
                    added_for_object += 1

            # 5) A scatter plot is only a fallback when multiple numeric fields
            # exist and no more useful temporal/distribution view consumes the budget.
            if len(selected_measures) >= 2 and added_for_object < local_budget and len(items) < self.MAX_PLAN_ITEMS:
                x_measure, y_measure = selected_measures[0], selected_measures[1]
                appended = self._add(items, signatures, VisualizationPlanItem(
                    title=canonical_chart_title(x_column=x_measure.name, y_column=y_measure.name, aggregation="none", chart_type=VisualizationType.SCATTER),
                    visualization_type=VisualizationType.SCATTER,
                    database=database, schema_name=schema, table=table,
                    x_column=x_measure.name, y_column=y_measure.name,
                    aggregation="none",
                    reason="Two observed numeric measures support a relationship view without assuming causality.",
                    priority=9,
                ))
                if appended:
                    added_for_object += 1

            # 6) Fill remaining capacity with distinct measure-by-dimension views.
            # Use a round-robin over discovered measures and dimensions so a dense
            # dataset can produce varied, relevant charts (e.g. amount by segment,
            # rate by channel, age by category) without hardcoding field names.
            # Existing views are accounted for by their semantic field pair, not
            # their chart type, so the same exact bar is not accidentally repeated.
            if categorical and numeric and added_for_object < local_budget and len(items) < self.MAX_PLAN_ITEMS:
                candidate_measures = list(selected_measures)
                candidate_names = {str(c.name).casefold() for c in candidate_measures}
                for measure in numeric:
                    if str(measure.name).casefold() not in candidate_names:
                        candidate_measures.append(measure)
                        candidate_names.add(str(measure.name).casefold())

                existing_pairs = {
                    ((item.table or "").casefold(), (item.x_column or "").casefold(), (item.y_column or "").casefold())
                    for item in items
                    if item.table and item.x_column and item.y_column and not self._is_numeric(
                        next((c.data_type for c in obj.columns if c.name.casefold() == item.x_column.casefold()), "")
                    ) and not self._is_date(
                        next((c.data_type for c in obj.columns if c.name.casefold() == item.x_column.casefold()), "")
                    )
                }
                max_rounds = max(len(candidate_measures), len(categorical))
                for round_index in range(max_rounds):
                    for measure_index, measure in enumerate(candidate_measures):
                        if added_for_object >= local_budget or len(items) >= self.MAX_PLAN_ITEMS:
                            break
                        category_index = (measure_index + round_index) % len(categorical)
                        category = categorical[category_index]
                        pair_key = ((table or "").casefold(), category.name.casefold(), measure.name.casefold())
                        if pair_key in existing_pairs:
                            continue
                        aggregation = self._fallback_aggregation(measure.name)
                        appended = self._add(items, signatures, VisualizationPlanItem(
                            title=canonical_chart_title(x_column=category.name, y_column=measure.name, aggregation=aggregation, chart_type=VisualizationType.BAR),
                            visualization_type=VisualizationType.BAR,
                            database=database, schema_name=schema, table=table,
                            x_column=category.name, y_column=measure.name,
                            aggregation=aggregation,
                            reason="Additional category view selected from observed dimension completeness/cardinality and measure semantics; aggregation avoids summing non-additive measurements.",
                            priority=10,
                        ))
                        if appended:
                            existing_pairs.add(pair_key)
                            added_for_object += 1
                    if added_for_object >= local_budget or len(items) >= self.MAX_PLAN_ITEMS:
                        break

        # Rank and remove semantic duplicates independently of visual encoding.
        # A bar and donut that visualize the same measure/dimension/aggregation
        # are not two distinct insights. Prefer the highest-priority candidate;
        # type suitability above prevents non-additive measures being pies.
        def semantic_signature(item):
            return (
                (item.table or "").casefold(),
                (item.x_column or "").casefold(),
                (item.y_column or "").casefold(),
                tuple(str(value).casefold() for value in (getattr(item, "y_columns", []) or [])),
                tuple(str(value).casefold() for value in (getattr(item, "series_aggregations", []) or [])),
                (item.aggregation or "none").casefold(),
                (item.grain or "").casefold(),
            )

        items.sort(key=lambda x: (
            0 if semantic_signature(x) in preferred_portfolio_signatures else 1,
            x.priority,
            0 if x.visualization_type == VisualizationType.PIE and "explicit share intent" in x.reason.casefold() else 1,
            x.title.casefold(),
        ))
        ranked_items = []
        semantic_signatures = set()
        for item in items:
            signature = semantic_signature(item)
            if signature in semantic_signatures:
                continue
            semantic_signatures.add(signature)
            ranked_items.append(item)
        items = ranked_items[:self.MAX_PLAN_ITEMS]
        matched_profiles = sum(1 for obj in objects if self._profile_for_object(state, obj) is not None)
        observed_shape = []
        for obj in objects:
            profile = self._profile_for_object(state, obj)
            profile_columns = {c.name.lower(): c for c in (profile.columns if profile else [])}
            row_count = int(getattr(profile, "row_count", 0) or 0) if profile else 0
            numeric_measures = [
                c.name for c in obj.columns
                if self._is_numeric(c.data_type)
                and not self._is_identifier(c.name, getattr(profile_columns.get(c.name.lower()), "distinct_count", None), row_count)
            ]
            categorical_dimensions = [
                c.name for c in obj.columns
                if not self._is_numeric(c.data_type) and not self._is_date(c.data_type)
                and not self._is_identifier(c.name, getattr(profile_columns.get(c.name.lower()), "distinct_count", None), row_count)
                and self._dimension_has_acceptable_completeness(profile_columns.get(c.name.lower()), row_count)
                and not any(h in c.name.upper() for h in self.EXCLUDED_DIMENSION_HINTS)
            ]
            temporal_dimensions = [c.name for c in obj.columns if self._is_date(c.data_type)]
            observed_shape.append({
                "object": getattr(obj, "name", "unknown"),
                "matched_source_profile": profile is not None,
                "numeric_measures": numeric_measures,
                "categorical_dimensions": categorical_dimensions,
                "temporal_dimensions": temporal_dimensions,
            })
        planner_summary = {
            "kind": "planner_summary",
            "approved_computable_kpis": len(candidate_kpis),
            "eligible_model_objects": len(objects),
            "matched_source_profiles": matched_profiles,
            "planned_unique_charts": min(len(items), self.MAX_PLAN_ITEMS),
            "max_plan_items": self.MAX_PLAN_ITEMS,
            "max_charts_per_kpi": self.MAX_CHARTS_PER_KPI,
            "object_evidence": observed_shape,
            "message": (
                "Chart candidates combine valid Cortex recommendations with additional grounded opportunities from the observed schema and profiles."
                if items and slm_items else
                "Chart candidates were derived from approved KPI definitions, mart schema and observed profiles."
                if items else
                "No chart candidates met the planner's source/type/cardinality requirements; inspect object_evidence to see whether profiles, numeric measures or usable dimensions are missing."
            ),
        }
        if slm_items:
            diagnostics = [slm_diagnostic, planner_summary]
        else:
            diagnostics = [planner_summary, slm_diagnostic]
        diagnostics[-1]["fallback_mode"] = "mixed_schema_portfolio" if slm_items else "deterministic_schema_planner"
        return VisualizationPlan(items=items[:self.MAX_PLAN_ITEMS], diagnostics=diagnostics)
