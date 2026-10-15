"""Deterministic guardrail that keeps chart language aligned with its measure.

This is intentionally conservative: it catches obvious category conflicts such
as a title claiming financial exposure when the plotted field is a count, and
returns a repairable message instead of rendering a plausible but misleading
chart. It does not attempt to infer arbitrary business semantics from names.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


_FINANCIAL_CUES = {
    "amount", "amt", "value", "exposure", "revenue", "cost", "spend",
    "balance", "price", "financial", "monetary", "dollars", "currency", "turnover",
    "ltv", "clv", "mrr", "arr", "arpu", "refund", "loss",
}
_COUNT_CUES = {
    "count", "volume", "frequency", "number", "quantity", "qty", "records",
    "events", "incidents", "occurrences",
}
_FINANCIAL_FIELD_CUES = _FINANCIAL_CUES | {"total", "net", "gross", "subtotal", "fee", "charge", "payment"}
_COUNT_FIELD_CUES = _COUNT_CUES | {"id", "identifier", "rows", "n"}


def _tokens(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def _has_cue(tokens: set[str], cues: set[str]) -> bool:
    return bool(tokens & cues)


@dataclass(frozen=True)
class ChartSemanticAssessment:
    valid: bool
    message: str | None
    title_concept: str | None
    measure_concept: str | None


def assess_chart_semantics(*, title: str, x_column: str | None, y_column: str | None,
                           aggregation: str | None = None, chart_type: Any = None,
                           question: str | None = None) -> ChartSemanticAssessment:
    """Check high-confidence title-vs-measure conflicts without guessing synonyms."""
    kind = str(getattr(chart_type, "value", chart_type) or "").casefold()
    if kind == "table" or not y_column:
        return ChartSemanticAssessment(True, None, None, None)

    title_tokens = _tokens(f"{title} {question or ''}")
    field_tokens = _tokens(y_column)
    agg = str(getattr(aggregation, "value", aggregation) or "").casefold().replace(" ", "_")

    title_financial = _has_cue(title_tokens, _FINANCIAL_CUES)
    title_count = _has_cue(title_tokens, _COUNT_CUES)
    field_financial = _has_cue(field_tokens, _FINANCIAL_FIELD_CUES)
    field_count = _has_cue(field_tokens, _COUNT_FIELD_CUES) or agg in {"count", "count_distinct"}
    field_numeric_aggregate = agg in {"sum", "avg", "average", "min", "max", "minimum", "maximum"}

    if title_financial and not field_financial:
        return ChartSemanticAssessment(
            False,
            f"The title describes financial exposure, but the selected measure is “{y_column}”. Choose an amount/value field or rename the chart to match the selected measure.",
            "financial_amount", "count" if field_count else "unknown",
        )
    if title_count and not field_count:
        return ChartSemanticAssessment(
            False,
            f"The title describes a count or volume, but the selected measure is “{y_column}”. Choose a count measure or rename the chart to match the calculated value.",
            "count", "financial_amount",
        )
    return ChartSemanticAssessment(True, None,
        "financial_amount" if title_financial else "count" if title_count else None,
        "financial_amount" if field_financial else "count" if field_count else None)


def canonical_measure_label(y_column: str | None, aggregation: str | None = None) -> str:
    """Render a measure and aggregation in customer-facing business language."""
    field = str(y_column or "").replace("_", " ").strip().title()
    if not field:
        return "Metric"
    agg = str(getattr(aggregation, "value", aggregation) or "").casefold().replace(" ", "_")
    words = field.split()
    first = words[0].casefold() if words else ""
    if agg in {"sum", "total"}:
        if first in {"total", "sum", "gross", "net"}:
            return field
        return f"Total {field}"
    if agg in {"avg", "average", "mean"}:
        if first in {"average", "avg", "mean"}:
            field = " ".join(words[1:]) or field
        return f"Average {field}"
    if agg in {"count", "count_distinct", "distinct_count"}:
        if first in {"count", "number"}:
            return field
        return f"Distinct Count of {field}" if agg in {"count_distinct", "distinct_count"} else f"Count of {field}"
    if agg in {"min", "minimum"}:
        return f"Minimum {' '.join(words[1:])}" if first in {"min", "minimum"} and len(words) > 1 else f"Minimum {field}"
    if agg in {"max", "maximum"}:
        return f"Maximum {' '.join(words[1:])}" if first in {"max", "maximum"} and len(words) > 1 else f"Maximum {field}"
    return field


def canonical_chart_title(*, x_column: str | None, y_column: str | None, aggregation: str | None, chart_type: Any) -> str:
    """Produce a transparent title from actual fields for customers who want a safe default."""
    kind = str(getattr(chart_type, "value", chart_type) or "table").casefold()
    x = str(x_column or "").replace("_", " ").strip().title()
    y = str(y_column or "").replace("_", " ").strip().title()
    if kind == "kpi":
        return canonical_measure_label(y_column, aggregation)
    if kind == "histogram":
        field = y or x
        return f"Distribution of {field}" if field else "Value Distribution"
    if kind == "scatter":
        return f"{x} vs {y}" if x and y else "Measure Relationship"
    if kind in {"line", "area"}:
        return f"{canonical_measure_label(y_column, aggregation)} over time" if y else "Trend over time"
    if kind == "grouped_bar":
        return f"Measures by {x}" if x else "Grouped Measure Comparison"
    if y and x:
        return f"{canonical_measure_label(y_column, aggregation)} by {x}"
    return canonical_measure_label(y_column, aggregation) if y else x or "Analysis Results"
