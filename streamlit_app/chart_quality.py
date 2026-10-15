"""Generic chart-suitability helpers for display-only visualization adaptation."""
from __future__ import annotations

from datetime import date, datetime
from textwrap import shorten
import re
from typing import Any

import pandas as pd


def choose_display_chart_type(chart_type: str, frame: pd.DataFrame, *, x_column: str = "DIMENSION", grain: str | None = None) -> tuple[str, str | None]:
    """Avoid misleading line charts and pies based on observed result shape.

    This does not alter the executed query or its results; it only chooses a
    clearer rendering for small/unsuitable result sets.
    """
    requested = str(getattr(chart_type, "value", chart_type) or "table").lower()
    if frame is None or frame.empty or x_column not in frame.columns:
        return "table", "No usable chart dimensions were returned; showing the result as a table."
    distinct = int(frame[x_column].nunique(dropna=False))
    if requested in {"line", "area"}:
        values = frame[x_column].dropna()
        date_ratio = 0.0
        parsed = None
        if len(values):
            is_datetime = pd.api.types.is_datetime64_any_dtype(values)
            text_values = values.astype(str)
            looks_like_date = is_datetime or bool(text_values.str.contains(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}", regex=True).mean() >= 0.8)
            if looks_like_date:
                parsed = pd.to_datetime(values, errors="coerce", utc=True)
                date_ratio = float(parsed.notna().mean())
        numeric_ratio = float(pd.to_numeric(values, errors="coerce").notna().mean()) if len(values) else 0.0
        enough_points = distinct >= 4
        ordered_dimension = date_ratio >= 0.8 or numeric_ratio >= 0.8
        if not enough_points:
            return "bar", f"Showing a bar comparison instead of a trend line because only {distinct} distinct points were returned."
        if not ordered_dimension:
            return "bar", "Showing a category comparison instead of a trend line because the horizontal axis is categorical, not a continuous time/numeric scale."
        if date_ratio >= 0.8 and parsed is not None:
            parsed_dates = parsed.dropna().sort_values()
            span = parsed_dates.max() - parsed_dates.min() if not parsed_dates.empty else pd.Timedelta(0)
            if span <= pd.Timedelta(0):
                return "bar", "Showing a category comparison because the returned timestamps have no time span."
            grain_text = str(grain or "").lower()
            period_count = None
            period_dates = parsed.dt.tz_localize(None) if getattr(parsed.dt, "tz", None) is not None else parsed
            if any(token in grain_text for token in ("day", "daily")):
                period_count = period_dates.dt.floor("D").nunique()
            elif any(token in grain_text for token in ("week", "weekly")):
                period_count = period_dates.dt.to_period("W").nunique()
            elif any(token in grain_text for token in ("month", "monthly")):
                period_count = period_dates.dt.to_period("M").nunique()
            elif any(token in grain_text for token in ("year", "yearly", "annual")):
                period_count = period_dates.dt.to_period("Y").nunique()
            if period_count is not None and period_count < 4:
                return "bar", f"Showing a bar comparison because the declared {grain_text} grain spans only {period_count} distinct periods."
    if requested == "pie" and distinct > 8:
        return "bar", f"Showing a bar chart because {distinct} categories are too many to compare clearly in a pie chart."
    return requested, None


def prepare_numeric_chart_frame(frame: pd.DataFrame, value_column: str = "VALUE") -> pd.DataFrame:
    """Return only rows with finite numeric chart values.

    The source result is not mutated. A non-renderable result should be displayed
    as supporting data, not as an empty chart that looks like a business finding.
    """
    if frame is None or frame.empty or value_column not in frame.columns:
        return pd.DataFrame(columns=list(frame.columns) if frame is not None else [value_column])
    result = frame.copy()
    raw = result[value_column].astype("string").str.strip()
    grouped_numbers = raw.str.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?", na=False)
    raw = raw.where(~grouped_numbers, raw.str.replace(",", "", regex=False))
    result[value_column] = pd.to_numeric(raw, errors="coerce")
    result = result.loc[result[value_column].notna() & result[value_column].map(lambda value: bool(pd.notna(value) and abs(float(value)) != float("inf")))].copy()
    return result


def format_category_label(value: Any, width: int = 18) -> str:
    """Readable axis label; source/result values are left unchanged."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "(Missing)"
    text = str(value).replace("_", " ").replace("\n", " ").strip()
    if len(text) <= width:
        return text
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    if len(lines) > 2:
        lines = lines[:2]
        lines[-1] = shorten(lines[-1], width=max(5, width - 1), placeholder="…")
    return "<br>".join(lines)
