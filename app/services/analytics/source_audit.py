"""Compact, source-grounded control totals and relationship fan-out audits.

The audit is domain-agnostic. It records aggregate evidence only (never raw rows)
so the UI can reconcile generated metrics against uploaded sources and explain
which joins may multiply observations.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from numbers import Number
from typing import Any

import pandas as pd


_TIME_TOKENS = ("date", "time", "timestamp", "created_at", "updated_at", "event_at")
_IDENTIFIER_TOKENS = ("id", "key", "uuid", "guid", "identifier", "code", "number", "no", "num")
_MAX_CATEGORY_VALUES = 20


def _serialized_number(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    try:
        decimal_value = Decimal(str(value))
        if not decimal_value.is_finite():
            return str(value)
        return format(decimal_value.normalize(), "f")
    except (InvalidOperation, ValueError, TypeError):
        return str(value)


def _value_key(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value).strip().casefold()


class SourceAuditService:
    """Build concise, schema-driven audits for source frames."""

    @staticmethod
    def _safe_duplicate_rows(frame: pd.DataFrame) -> int:
        try:
            return int(frame.duplicated().sum())
        except (TypeError, ValueError):
            return int(frame.astype("string").fillna("<NULL>").duplicated().sum())

    @staticmethod
    def _safe_distinct_count(series: pd.Series) -> int:
        try:
            return int(series.nunique(dropna=True))
        except (TypeError, ValueError):
            return int(series.dropna().map(repr).nunique(dropna=True))

    def audit_sources(self, frames: dict[str, pd.DataFrame]) -> dict[str, dict]:
        audit: dict[str, dict] = {}
        for source_name, frame in frames.items():
            if frame is None:
                continue
            source = {
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "cells": int(frame.shape[0] * frame.shape[1]),
                "source_null_cells": int(frame.isna().sum().sum()),
                "exact_duplicate_rows": self._safe_duplicate_rows(frame),
                "numeric_summaries": [],
                "categorical_distributions": [],
                "temporal_ranges": [],
            }
            row_count = len(frame)
            for column in frame.columns:
                series = frame[column]
                non_null = series.dropna()
                numeric_values = None
                if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                    numeric_values = non_null
                elif len(non_null) and not any(token in str(column).strip().lower().split("_") for token in _IDENTIFIER_TOKENS) and not any(token in str(column).lower() for token in _TIME_TOKENS):
                    # Snowflake NUMBER columns can arrive in pandas as object dtype
                    # because the connector returns Decimal values. Detect these
                    # using value evidence, while avoiding obvious identifier fields.
                    converted = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
                    if float(converted.notna().mean()) >= 0.98 and converted.nunique(dropna=True) > 1:
                        # Keep original values for the sum. Coercing Decimal-like
                        # strings through pandas floats can lose financial precision.
                        numeric_values = non_null
                if numeric_values is not None:
                    decimal_values = []
                    for value in numeric_values.tolist():
                        try:
                            decimal_value = Decimal(str(value).replace(",", ""))
                            if decimal_value.is_finite():
                                decimal_values.append(decimal_value)
                        except (InvalidOperation, ValueError, TypeError):
                            continue
                    total = sum(decimal_values, Decimal("0")) if decimal_values else None
                    average = (total / Decimal(len(decimal_values))).quantize(Decimal("0.00000001")) if decimal_values else None
                    source["numeric_summaries"].append({
                        "column": str(column),
                        "non_null_count": int(len(decimal_values)),
                        "sum": _serialized_number(total) if total is not None else None,
                        "average": _serialized_number(average) if average is not None else None,
                        "minimum": _serialized_number(min(decimal_values)) if decimal_values else None,
                        "maximum": _serialized_number(max(decimal_values)) if decimal_values else None,
                    })
                    continue

                # Only show meaningful low-cardinality distributions. Avoid listing
                # customer IDs, free text, or other almost-unique values as charts.
                if not (
                    pd.api.types.is_object_dtype(series)
                    or pd.api.types.is_string_dtype(series)
                    or isinstance(series.dtype, pd.CategoricalDtype)
                ):
                    continue
                distinct_count = self._safe_distinct_count(series)
                max_allowed = min(_MAX_CATEGORY_VALUES, max(5, int(row_count * 0.25)))
                if not 2 <= distinct_count <= max_allowed or distinct_count >= row_count:
                    # Temporal columns are separately profiled even when their
                    # string representation is high cardinality.
                    if distinct_count >= 2 and any(token in str(column).lower() for token in _TIME_TOKENS):
                        parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
                        if parsed.notna().mean() >= 0.80 and parsed.notna().any():
                            source["temporal_ranges"].append({
                                "column": str(column),
                                "non_null_count": int(parsed.notna().sum()),
                                "minimum": parsed.min().isoformat(),
                                "maximum": parsed.max().isoformat(),
                            })
                    continue
                counts = series.astype("string").fillna("<NULL>").value_counts(dropna=False)
                source["categorical_distributions"].append({
                    "column": str(column),
                    "distinct_values": distinct_count,
                    "counts": [
                        {"value": str(value), "count": int(count)}
                        for value, count in counts.items()
                    ],
                })
            audit[str(source_name)] = source
        return audit

    def audit_relationships(self, frames: dict[str, pd.DataFrame], candidates: list) -> list[dict]:
        """Measure observed matching and row-multiplication risk for detected keys."""
        results: list[dict] = []
        for candidate in candidates or []:
            left_name = str(getattr(candidate, "left_table", ""))
            right_name = str(getattr(candidate, "right_table", ""))
            left_column = str(getattr(candidate, "left_column", ""))
            right_column = str(getattr(candidate, "right_column", ""))
            left = frames.get(left_name)
            right = frames.get(right_name)
            if left is None or right is None or left_column not in left.columns or right_column not in right.columns:
                continue
            left_series, right_series = left[left_column], right[right_column]
            left_non_null = left_series.dropna()
            right_non_null = right_series.dropna()
            left_keys = left_non_null.map(_value_key)
            right_keys = right_non_null.map(_value_key)
            left_counts = left_keys.value_counts(dropna=True)
            right_counts = right_keys.value_counts(dropna=True)
            shared = set(left_counts.index) & set(right_counts.index)
            matched_left_rows = int(left_keys.isin(shared).sum())
            matched_right_rows = int(right_keys.isin(shared).sum())
            join_rows = int(sum(int(left_counts[key]) * int(right_counts[key]) for key in shared))
            result = {
                "left_table": left_name,
                "left_column": left_column,
                "right_table": right_name,
                "right_column": right_column,
                "confidence": float(getattr(candidate, "confidence", 0.0)),
                "validated_candidate": bool(getattr(candidate, "validated", False)),
                "cardinality": str(getattr(candidate, "cardinality", "unknown")),
                "left_rows": int(len(left)),
                "right_rows": int(len(right)),
                "left_distinct_keys": int(left_non_null.nunique()),
                "right_distinct_keys": int(right_non_null.nunique()),
                "matched_left_rows": matched_left_rows,
                "matched_right_rows": matched_right_rows,
                "matched_distinct_keys": int(len(shared)),
                "inner_join_rows": join_rows,
                # A join is fan-out-risky if it emits more rows than the matched
                # population on either side. Compare against both sides; using max()
                # would miss a fact-to-fact join that duplicates only the smaller side.
                "fanout_risk": join_rows > matched_left_rows or join_rows > matched_right_rows,
            }
            results.append(result)
        results.sort(key=lambda item: (item["fanout_risk"], item["confidence"]), reverse=True)
        return results
