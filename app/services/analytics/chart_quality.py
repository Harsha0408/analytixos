"""Post-query suitability checks for automatic visualizations.

Checks use returned data only. They do not change SQL, infer new values, or
silently upgrade a failed query into a successful chart.
"""
from __future__ import annotations

import re
import os
from datetime import datetime
from typing import Any

import pandas as pd

from app.artifacts.visualization import VisualizationType

MIN_TIME_POINTS = max(4, int(os.getenv("VISUALIZATION_MIN_TIME_PERIODS", "4")))
MAX_PIE_CATEGORIES = max(2, int(os.getenv("VISUALIZATION_MAX_PIE_CATEGORIES", "8")))


def _type(value: Any) -> VisualizationType:
    try:
        return value if isinstance(value, VisualizationType) else VisualizationType(str(getattr(value, "value", value)).lower())
    except ValueError:
        return VisualizationType.TABLE


def _normalised(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _numeric_ratio(rows: list[dict]) -> float:
    vals = [row.get("VALUE") for row in rows if row.get("VALUE") is not None]
    if not vals:
        return 0.0
    good = 0
    for value in vals:
        try:
            float(value)
            good += 1
        except (TypeError, ValueError):
            continue
    return good / len(vals)


def _parse_datetime(value: Any):
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def assess_executed_chart(chart_type: Any, rows: list[dict]) -> tuple[VisualizationType, str, str | None]:
    """Return effective chart type, quality state, and explanation.

    States are ``passed`` for a suitable planned chart, ``adjusted`` for a
    suitable deterministic fallback, and ``failed`` when no honest chart can
    be shown. Failed charts do not count as successful visualization coverage.
    """
    chart = _type(chart_type)
    if not rows:
        return chart, "failed", "The governed query executed but returned zero rows; this visualization is not counted as a successful chart."

    # Scalar KPI, raw table, and numeric distribution charts have different data
    # contracts than grouped dimensional charts.
    if chart == VisualizationType.KPI:
        if not any(row.get("VALUE") is not None for row in rows):
            return chart, "failed", "The KPI query returned no non-null value."
        return chart, "passed", None
    if chart == VisualizationType.TABLE:
        if not any(isinstance(row, dict) and row for row in rows):
            return chart, "failed", "The query returned no usable table columns."
        return chart, "passed", None
    if chart == VisualizationType.HISTOGRAM:
        if not any(row.get("VALUE") is not None for row in rows):
            return chart, "failed", "The distribution query returned no non-null values."
        if _numeric_ratio([{"VALUE": row.get("VALUE")} for row in rows]) < 0.8:
            return VisualizationType.TABLE, "adjusted", "The returned values are not predominantly numeric; showing the values as a table instead of a histogram."
        return chart, "passed", None

    if chart == VisualizationType.GROUPED_BAR:
        if not all(isinstance(row, dict) and "DIMENSION" in row for row in rows):
            return VisualizationType.TABLE, "adjusted", "The grouped comparison is missing its category dimension; showing the returned values as a table."
        series_columns = sorted({key for row in rows for key in row if str(key).upper().startswith("SERIES_")})
        if len(series_columns) < 2:
            return VisualizationType.TABLE, "adjusted", "The grouped comparison contains fewer than two measure series; showing the returned values as a table."
        dimensions = [row.get("DIMENSION") for row in rows if row.get("DIMENSION") is not None]
        distinct = len({_normalised(value) for value in dimensions if _normalised(value)})
        if distinct < 2:
            return VisualizationType.TABLE, "adjusted", "Fewer than two distinct categories were returned for the grouped comparison."
        for column in series_columns:
            if _numeric_ratio([{"VALUE": row.get(column)} for row in rows]) < 0.8:
                return VisualizationType.TABLE, "adjusted", f"Measure series {column} is not predominantly numeric; showing the result as a table."
        return chart, "passed", None

    if not all(isinstance(row, dict) and "DIMENSION" in row and "VALUE" in row for row in rows):
        return VisualizationType.TABLE, "adjusted", "The result did not contain the expected dimension/value shape; showing the result as a table."
    dimensions = [row.get("DIMENSION") for row in rows if row.get("DIMENSION") is not None]
    distinct = len({_normalised(value) for value in dimensions if _normalised(value)})
    if distinct < 2:
        return VisualizationType.TABLE, "failed", "Fewer than two distinct dimension values were returned; a comparison chart would be misleading."
    if _numeric_ratio(rows) < 0.8:
        return VisualizationType.TABLE, "failed", "Fewer than 80% of the returned values are numeric; the comparison chart is not analytically usable."

    if chart == VisualizationType.PIE:
        if distinct > MAX_PIE_CATEGORIES:
            return VisualizationType.BAR, "adjusted", f"Converted the pie chart to a bar chart because {distinct} categories exceed the readability limit of {MAX_PIE_CATEGORIES}."
        values = []
        for row in rows:
            try:
                values.append(float(row.get("VALUE")))
            except (TypeError, ValueError):
                continue
        if any(value < 0 for value in values):
            return VisualizationType.BAR, "adjusted", "Converted the pie chart to a bar chart because part-to-whole charts are not suitable for negative values."
        return chart, "passed", None

    if chart in {VisualizationType.LINE, VisualizationType.AREA}:
        parsed = [_parse_datetime(value) for value in dimensions]
        parsed_good = [value for value in parsed if value is not None]
        if len(set(parsed_good)) < MIN_TIME_POINTS:
            return VisualizationType.BAR, "adjusted", f"Converted the time-series chart to a bar comparison because fewer than {MIN_TIME_POINTS} distinct time points were returned."
        if len(parsed_good) / max(1, len(dimensions)) < 0.8:
            return VisualizationType.BAR, "adjusted", "Converted the time-series chart to a bar comparison because the returned dimension values are not consistently parseable timestamps."
        if max(parsed_good) <= min(parsed_good):
            return VisualizationType.BAR, "adjusted", "Converted the time-series chart to a bar comparison because the timestamps have no meaningful span."
        return chart, "passed", None

    if chart == VisualizationType.SCATTER and len(rows) < 2:
        return VisualizationType.TABLE, "failed", "Fewer than two points were returned for a scatter plot."
    return chart, "passed", None


def assess_recommendation(chart_type: Any, frame, *, x_column: str, y_column: str | None = None, question: str | None = None, aggregation: str | None = None) -> tuple[str, str | None]:
    """Validate an SLM chart recommendation against source shape and question intent."""
    chart = str(getattr(chart_type, "value", chart_type) or "table").lower()
    if frame is None or getattr(frame, "empty", True):
        return "table", "No source rows are available for a chart."
    if x_column not in frame.columns:
        return "table", "The recommended horizontal dimension is not present in the source frame."
    distinct = int(frame[x_column].nunique(dropna=True))
    if distinct < 2 and chart not in {"histogram", "table", "kpi"}:
        return "table", "Fewer than two distinct dimension values exist; showing a table instead of a comparison chart."

    question_text = str(question or "").casefold()
    explicit_time_intent = bool(re.search(r"\b(trend|over time|time series|timeline|daily|weekly|monthly|quarterly|yearly|growth)\b", question_text))
    share_intent = bool(re.search(r"\b(share|proportion|percentage|percent of total|composition|mix|split|contribution)\b", question_text))
    series = frame[x_column].dropna()
    date_series = None
    date_ratio = 0.0
    if len(series):
        # Avoid asking pandas to parse arbitrary categorical labels (which can
        # emit noisy format-inference warnings and misclassify ordinary strings).
        type_is_date = pd.api.types.is_datetime64_any_dtype(series)
        if type_is_date:
            date_series = pd.to_datetime(series, errors="coerce", utc=True)
            date_ratio = float(date_series.notna().mean())
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            string_values = series.astype(str).str.strip()
            date_like = string_values.str.match(
                r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[Tt\s].*)?$"
            )
            if float(date_like.mean()) >= 0.8:
                parsed = pd.to_datetime(string_values, errors="coerce", utc=True)
                date_ratio = float(parsed.notna().mean())
                date_series = parsed

    if chart in {"line", "area"}:
        if not explicit_time_intent:
            return "bar", "Changed the SLM recommendation to a category comparison because the question does not ask for a trend."
        if date_ratio < 0.8 or date_series is None:
            return "bar", "Changed the SLM recommendation because the proposed horizontal axis is not a reliable time dimension."
        if distinct < MIN_TIME_POINTS:
            return "bar", f"Changed the SLM recommendation because only {distinct} distinct time buckets exist; at least {MIN_TIME_POINTS} are required for a trend chart."
        if date_series.dropna().nunique() < MIN_TIME_POINTS:
            return "bar", f"Changed the SLM recommendation because fewer than {MIN_TIME_POINTS} distinct parsed time points remain."

    if chart == "pie":
        if not share_intent:
            return "bar", "Changed the SLM recommendation to a bar chart because the question asks for category comparison, not share-of-total composition."
        if str(aggregation or "").casefold() in {"mean", "avg", "average", "min", "max", "minimum", "maximum"}:
            return "bar", "Changed the SLM recommendation because an average/minimum/maximum is not a part-to-whole quantity; the bar chart preserves the requested comparison."
        if distinct > MAX_PIE_CATEGORIES:
            return "bar", f"Changed the SLM recommendation because {distinct} categories exceed the pie-chart readability limit of {MAX_PIE_CATEGORIES}."
        if y_column and y_column in frame.columns:
            numeric = pd.to_numeric(frame[y_column], errors="coerce")
            if numeric.notna().any() and (numeric.dropna() < 0).any():
                return "bar", "Changed the SLM recommendation because negative values cannot be represented honestly as pie slices."

    if chart in {"bar", "line", "area", "scatter"} and y_column and y_column in frame.columns:
        numeric = pd.to_numeric(frame[y_column], errors="coerce")
        if chart in {"bar", "line", "area"} and numeric.notna().mean() < 0.8:
            return "table", "The proposed measure is not predominantly numeric; showing the source rows instead of an invalid aggregate chart."
    return chart, None
