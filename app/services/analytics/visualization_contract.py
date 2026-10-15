"""Shared validity contract for planned visualization outputs.

A SQL query completing is not sufficient for a chart to count as delivered:
its rows must be non-empty, pass quality checks, and match the output shape of
its effective visualization type.
"""
from __future__ import annotations

from typing import Any
import math
import re
from decimal import Decimal, InvalidOperation


def _value(value: Any) -> Any:
    return getattr(value, "value", value)


def _row_value(row: dict, expected_name: str):
    expected = expected_name.casefold()
    for key, value in row.items():
        if str(key).casefold() == expected:
            return value
    return None


def _finite_numeric(value: Any) -> bool:
    """Match the chart renderer's numeric contract; reject placeholders and NaN."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float, Decimal)):
        try:
            number = float(value)
            return math.isfinite(number)
        except (TypeError, ValueError, OverflowError):
            return False
    text = str(value).strip()
    if not text:
        return False
    # Accept properly grouped thousands such as 1,234.50, but not arbitrary
    # commas that would silently alter a non-numeric label.
    if "," in text:
        if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
            return False
        text = text.replace(",", "")
    try:
        number = Decimal(text)
        return number.is_finite() and math.isfinite(float(number))
    except (InvalidOperation, ValueError, OverflowError):
        return False


def visualization_result_is_usable(result: Any) -> bool:
    """Return True only when the result can produce a non-empty, meaningful UI output."""
    status = str(_value(getattr(result, "status", "")) or "").strip().lower()
    if status not in {"success", "passed"}:
        return False
    quality_status = str(_value(getattr(result, "quality_status", "")) or "").strip().lower()
    if quality_status == "failed":
        return False
    rows = getattr(result, "rows", None) or []
    if not rows or not all(isinstance(row, dict) for row in rows):
        return False
    kind = str(_value(getattr(result, "visualization_type", "")) or "").strip().lower()
    columns = {str(key).casefold() for row in rows for key in row.keys()}
    if kind == "table":
        return any(bool(row) for row in rows)
    if kind in {"histogram", "kpi"}:
        return "value" in columns and any(_finite_numeric(_row_value(row, "VALUE")) for row in rows)
    if kind == "grouped_bar":
        series_columns = sorted(column for column in columns if column.startswith("series_"))
        if "dimension" not in columns or len(series_columns) < 2:
            return False
        return any(
            _row_value(row, "DIMENSION") is not None
            and any(_finite_numeric(_row_value(row, column)) for column in series_columns)
            for row in rows
        )
    if not {"dimension", "value"}.issubset(columns):
        return False
    return any(
        _row_value(row, "DIMENSION") is not None
        and (not isinstance(_row_value(row, "DIMENSION"), str) or bool(_row_value(row, "DIMENSION").strip()))
        and _finite_numeric(_row_value(row, "VALUE"))
        for row in rows
    )


def visualization_failure_identity(value: Any) -> str:
    """Stable identity used to avoid counting one chart failure from multiple traces.

    The same failed chart is intentionally recorded both as an execution result
    and a stage failure detail; those are two references to one failure, not two.
    """
    if isinstance(value, dict):
        chart_id = str(value.get("chart_id") or "").strip()
        if chart_id:
            return f"chart:{chart_id}"
        kind = str(value.get("kind") or value.get("stage") or "failure")
        title = str(value.get("title") or "")
        error = str(value.get("error") or value.get("reason") or "")
        query_id = str(value.get("query_id") or "")
        sql = str(value.get("sql") or "")
        payload = "|".join((kind, title, query_id, sql, error))
    else:
        chart_id = str(getattr(value, "chart_id", "") or "").strip()
        if chart_id:
            return f"chart:{chart_id}"
        kind = str(getattr(getattr(value, "visualization_type", None), "value", getattr(value, "visualization_type", "")))
        payload = "|".join((
            kind, str(getattr(value, "title", "")), str(getattr(value, "source_table", "")),
            ",".join(str(x) for x in (getattr(value, "source_fields", []) or [])),
            str(getattr(value, "sql", "") or ""), str(getattr(value, "error", "") or getattr(value, "quality_reason", "") or ""),
        ))
    import hashlib
    return "failure:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def unique_visualization_failure_count(results: list[Any] | None, details: list[dict] | None) -> int:
    """Count unique failures across result records and stage-level diagnostics."""
    identities = set()
    for result in (results or []):
        if not visualization_result_is_usable(result):
            identities.add(visualization_failure_identity(result))
    for detail in (details or []):
        identities.add(visualization_failure_identity(detail))
    return len(identities)


def unique_stage_failure_details(results: list[Any] | None, details: list[dict] | None) -> list[dict]:
    """Return stage details not already represented by detailed chart results."""
    result_ids = {visualization_failure_identity(r) for r in (results or []) if not visualization_result_is_usable(r)}
    result_ids.update(
        visualization_failure_identity(r) for r in (results or [])
        if str(getattr(getattr(r, "status", None), "value", getattr(r, "status", ""))).lower() not in {"success", "passed"}
    )
    out = []
    seen = set(result_ids)
    for detail in (details or []):
        identity = visualization_failure_identity(detail)
        if identity in seen:
            continue
        seen.add(identity)
        out.append(detail)
    return out
