"""Dataset-agnostic labels and display units derived from metadata and metric semantics."""
from __future__ import annotations

import re
from typing import Any

_AGGREGATION_LABELS = {
    "sum": "Total",
    "avg": "Average",
    "average": "Average",
    "mean": "Average",
    "min": "Minimum",
    "max": "Maximum",
    "count": "Count",
    "count_distinct": "Distinct count",
}


def humanize_identifier(value: Any) -> str:
    """Render technical identifiers as readable labels without altering meaning."""
    text = str(value or "").strip()
    text = re.sub(r"\.(?=[A-Za-z_])", " · ", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title() if text else "Value"


def explicit_unit(metadata: Any) -> str | None:
    """Return a unit only when explicitly present in the schema/semantic metadata."""
    if metadata is None:
        return None
    candidates = ("unit", "unit_of_measure", "unit_label", "currency_code", "currency", "format")
    for key in candidates:
        value = metadata.get(key) if isinstance(metadata, dict) else getattr(metadata, key, None)
        if value is not None and str(value).strip():
            unit = str(value).strip()
            # Format hints are not units; preserve only recognized presentation metadata.
            if key == "format":
                has_unit_format = bool(re.search(r"(currency|percent|percentage)", unit, re.I))
                has_explicit_iso_code = bool(re.search(r"\b[A-Z]{3}\b", unit))
                if not (has_unit_format or has_explicit_iso_code):
                    continue
            return unit.upper() if key in {"currency_code", "currency"} else unit
    return None


def measure_display_label(
    metric_name: Any = None,
    column_name: Any = None,
    aggregation: Any = None,
    metadata: Any = None,
) -> str:
    """Build a readable measure name and append only an explicitly declared unit."""
    metric = str(metric_name or "").strip()
    column = str(column_name or "").strip()
    aggregation_value = str(getattr(aggregation, "value", aggregation) or "").strip().casefold()
    base = humanize_identifier(metric) if metric else humanize_identifier(column)
    # If only a raw column is available, expose the semantic aggregation as part
    # of the label. Existing governed KPI names are retained as authored.
    if not metric and aggregation_value in _AGGREGATION_LABELS:
        base = f"{_AGGREGATION_LABELS[aggregation_value]} {humanize_identifier(column)}".strip()
    unit = explicit_unit(metadata)
    if unit and unit.casefold() not in base.casefold():
        return f"{base} ({unit})"
    return base
