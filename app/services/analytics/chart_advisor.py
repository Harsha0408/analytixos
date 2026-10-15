from __future__ import annotations

import json
import re
import os

import pandas as pd

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.analytics.chart_quality import assess_recommendation
from app.services.cortex.cortex_response_parser import CortexResponseParser, extract_ai_complete_value


class ChartAdvisor:
    """Uses Cortex to recommend data-driven visualizations without domain assumptions."""

    DEFAULT_MODEL = "claude-sonnet-4-6"
    ALLOWED_CHARTS = {"bar", "line", "area", "scatter", "histogram", "pie", "table"}
    MAX_CHARTS = max(0, int(os.getenv("CHART_ADVISOR_MAX_CHARTS", "3")))

    def __init__(self, connection, model: str = DEFAULT_MODEL, gateway=None):
        self.connection = connection
        self.model = model
        self.gateway = gateway or (SnowflakeExecutionGateway(connection) if connection is not None else None)

    @staticmethod
    def _rank_recommendations(charts: list[dict], dataframe, question: str | None) -> list[dict]:
        """Rank chart utility and reduce near-duplicate insights with lightweight MMR."""
        query_tokens = set(re.findall(r"[a-z0-9]+", str(question or "").casefold()))
        query_tokens -= {"show", "give", "me", "the", "a", "an", "of", "by", "for", "and", "or", "with", "what", "is"}
        candidates = []
        for chart in charts:
            x, y = str(chart.get("x") or ""), str(chart.get("y") or "")
            if x not in dataframe.columns or (y and y not in dataframe.columns):
                continue
            chart_tokens = set(re.findall(
                r"[a-z0-9]+",
                " ".join(str(chart.get(k) or "") for k in ("title", "reason", "x", "y")).casefold(),
            ))
            relevance = len(query_tokens & chart_tokens) / max(1, len(query_tokens)) if query_tokens else 0.5
            non_null = float(dataframe[x].notna().mean()) if len(dataframe) else 0.0
            distinct = int(dataframe[x].nunique(dropna=True))
            chart_type = str(chart.get("chart_type", "table")).casefold()
            data_fit = non_null
            if chart_type in {"bar", "pie"} and distinct > 0:
                data_fit *= 1.0 if distinct <= 12 else max(0.35, 12.0 / distinct)
            if y and y in dataframe.columns and chart_type in {"bar", "line", "area", "scatter", "pie"}:
                data_fit *= float(pd.to_numeric(dataframe[y], errors="coerce").notna().mean())
            quality = 0.65 if chart.get("quality_note") else 1.0
            type_fit = 1.0
            if chart_type == "line" and not re.search(r"\b(trend|over time|time series|timeline|daily|weekly|monthly|yearly)\b", str(question or ""), re.I):
                type_fit = 0.35
            if chart_type == "pie" and not re.search(r"\b(share|proportion|percentage|percent of total|composition|mix|split|contribution)\b", str(question or ""), re.I):
                type_fit = 0.1
            score = 0.40 * relevance + 0.35 * data_fit + 0.15 * quality + 0.10 * type_fit
            signature = (x.casefold(), y.casefold(), str(chart.get("aggregation", "none")).casefold())
            candidates.append({"chart": chart, "score": score, "signature": signature, "tokens": chart_tokens})

        # Stable exact-shape dedupe before MMR avoids spending UI slots on the same
        # metric/dimension query rendered with multiple decorative encodings.
        best_by_signature = {}
        for candidate in sorted(candidates, key=lambda c: (-c["score"], str(c["chart"].get("title", "")).casefold())):
            best_by_signature.setdefault(candidate["signature"], candidate)
        remaining = list(best_by_signature.values())
        selected = []
        lambda_value = min(1.0, max(0.0, float(os.getenv("CHART_ADVISOR_MMR_LAMBDA", "0.75"))))
        while remaining and len(selected) < ChartAdvisor.MAX_CHARTS:
            scored = []
            for candidate in remaining:
                similarities = []
                for chosen in selected:
                    left, right = candidate["tokens"], chosen["tokens"]
                    similarities.append(len(left & right) / max(1, len(left | right)))
                redundancy = max(similarities, default=0.0)
                mmr_score = lambda_value * candidate["score"] - (1.0 - lambda_value) * redundancy
                scored.append((mmr_score, candidate))
            _, winner = max(scored, key=lambda pair: (pair[0], -candidates.index(pair[1]) if pair[1] in candidates else 0))
            selected.append(winner)
            remaining.remove(winner)
        return [candidate["chart"] for candidate in selected]

    def recommend(self, dataframe, question: str | None = None) -> list[dict]:
        if dataframe is None or dataframe.empty:
            return []
        columns = []
        for column in dataframe.columns:
            series = dataframe[column]
            columns.append({
                "name": str(column),
                "dtype": str(series.dtype),
                "unique": int(series.nunique(dropna=True)),
                "nulls": int(series.isna().sum()),
                "sample": [str(v) for v in series.dropna().head(5).tolist()],
            })
        prompt = f"""
You are a neutral analytics visualization advisor.
The data can belong to ANY business or non-business domain.
Do not assume a domain and do not use a domain-specific chart vocabulary.
Recommend useful visualizations only from the observed data structure.
Prefer a small number of clear charts over decorative charts.
Do not invent columns or values.
Choose charts according to the user's analytical intent and the observed data shape.
Use line/area only for an explicit trend question with at least four distinct chronological buckets.
Use bar charts for exact category comparisons. Use pie/donut only for explicit share,
percentage, composition, mix, split, or contribution questions with 2 to 8 categories.
Do not choose a time series merely because a timestamp column exists.

Allowed chart types: bar, line, area, scatter, histogram, pie, table.
Return JSON only in this shape:
{{"charts":[{{"title":"...","chart_type":"bar","x":"COLUMN","y":"COLUMN","aggregation":"sum|mean|count|none","reason":"..."}}]}}
Use aggregation=none for scatter/histogram/table. For bar/line/area, y may be omitted only when aggregation=count.
Recommend at most {self.MAX_CHARTS} charts. If the configured budget is zero, return no charts.

USER QUESTION:
{question or "Create useful exploratory views of this data."}

COLUMNS:
{json.dumps(columns, indent=2)}
"""
        result = self.gateway.execute(
            """
            SELECT AI_COMPLETE(
                model => %s,
                prompt => %s,
                model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s),
                show_details => TRUE,
                return_error_details => TRUE
            )
            """,
            params=(
                self.model, prompt,
                json.dumps({"temperature": 0, "max_tokens": 1200}),
                json.dumps({
                    "type": "json",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "charts": {"type": "array", "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"}, "chart_type": {"type": "string"},
                                    "x": {"type": "string"}, "y": {"type": "string"},
                                    "aggregation": {"type": "string"}, "reason": {"type": "string"},
                                },
                                "required": ["title", "chart_type", "x", "aggregation", "reason"],
                            }},
                        },
                        "required": ["charts"],
                    },
                }),
            ),
            allowed_statement_types={"SELECT"},
        )
        raw = extract_ai_complete_value(
            result.rows[0][0] if result.rows else None,
            context="Cortex chart advisor AI_COMPLETE",
        )
        if isinstance(raw, str):
            raw = json.loads(raw)
        raw = CortexResponseParser.parse(raw) if isinstance(raw, dict) and "structured_output" in raw else raw
        charts = raw.get("charts", []) if isinstance(raw, dict) else []
        valid = []
        names = {str(c) for c in dataframe.columns}
        for chart in charts[:self.MAX_CHARTS]:
            if not isinstance(chart, dict):
                continue
            if chart.get("chart_type") not in self.ALLOWED_CHARTS:
                continue
            x = chart.get("x")
            y = chart.get("y")
            if x not in names:
                continue
            if y and y not in names:
                continue
            requested_type = str(chart.get("chart_type", "table")).lower()
            effective_type, quality_reason = assess_recommendation(
                requested_type, dataframe, x_column=str(x),
                y_column=str(y) if y else None, question=question,
                aggregation=str(chart.get("aggregation") or "none"),
            )
            chart = dict(chart)
            if effective_type != requested_type:
                logger_msg = (
                    f"ChartAdvisor changed SLM recommendation: title={chart.get('title')} "
                    f"from={requested_type} to={effective_type} reason={quality_reason}"
                )
                import logging
                logging.getLogger(__name__).info(logger_msg)
            chart["recommended_chart_type"] = requested_type
            chart["chart_type"] = effective_type
            if quality_reason:
                chart["quality_note"] = quality_reason
                original_reason = str(chart.get("reason", "")).strip()
                chart["reason"] = (original_reason + " " + quality_reason).strip()
            valid.append(chart)
        return self._rank_recommendations(valid, dataframe, question)

