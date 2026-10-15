"""Evidence-based near-duplicate event detection.

The detector is domain-agnostic: it discovers temporal columns from data types and
schema names, removes likely identifiers from similarity scoring, and only emits
review candidates. It never removes or rewrites source rows.
"""
from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd


_TIME_NAME_TOKENS = ("date", "time", "timestamp", "created_at", "updated_at", "modified_at", "event_at")
_IDENTIFIER_EXACT = {"id", "key", "uuid", "guid", "identifier", "code"}
_IDENTIFIER_SUFFIXES = ("_id", "_key", "_uuid", "_guid", "_identifier", "_code")


class NearDuplicateDetector:
    """Discover likely duplicate events without automatically deleting them."""

    def __init__(self, window_seconds: int | None = None, min_similarity: float | None = None,
                 min_matching_fields: int | None = None, max_rows: int | None = None):
        self.window_seconds = max(0, int(window_seconds if window_seconds is not None else os.getenv("DATA_QUALITY_NEAR_DUPLICATE_WINDOW_SECONDS", "120")))
        self.min_similarity = min(1.0, max(0.0, float(min_similarity if min_similarity is not None else os.getenv("DATA_QUALITY_NEAR_DUPLICATE_MIN_SIMILARITY", "0.80"))))
        self.min_matching_fields = max(2, int(min_matching_fields if min_matching_fields is not None else os.getenv("DATA_QUALITY_NEAR_DUPLICATE_MIN_MATCHING_FIELDS", "3")))
        self.max_rows = max(2, int(max_rows if max_rows is not None else os.getenv("DATA_QUALITY_NEAR_DUPLICATE_MAX_ROWS", "5000")))

    @staticmethod
    def _is_identifier(column: str, series: pd.Series) -> bool:
        name = str(column).strip().lower()
        distinct_ratio = series.dropna().nunique() / max(1, len(series.dropna()))
        return name in _IDENTIFIER_EXACT or name.endswith(_IDENTIFIER_SUFFIXES) or (distinct_ratio >= 0.90 and len(series.dropna()) >= 5)

    @staticmethod
    def _temporal_series(frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
        candidates: list[tuple[str, pd.Series]] = []
        for column in frame.columns:
            series = frame[column]
            name = str(column).strip().lower()
            tokens = set(re.findall(r"[a-z0-9]+", name))
            # Summary/statistic boundaries are metadata about an entity's range,
            # not the timestamp of each observed event. Do not use them as the
            # event axis for near-duplicate detection when the schema exposes no
            # more appropriate varying temporal field.
            if tokens.intersection({"first", "last", "earliest", "latest", "minimum", "maximum"}):
                continue
            if not (pd.api.types.is_datetime64_any_dtype(series) or any(token in name for token in _TIME_NAME_TOKENS)):
                continue
            # A clock-only column (e.g. "19:30") has no date context and must
            # not be promoted to an event timestamp using an invented date.
            non_null_text = series.dropna().astype(str).str.strip()
            if len(non_null_text) and non_null_text.str.fullmatch(r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?").all():
                continue
            try:
                parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
            except (TypeError, ValueError):
                parsed = pd.to_datetime(series, errors="coerce", utc=True)
            # A column that parses as a date but has only one distinct value
            # is often an entity-level boundary (e.g. first_date/last_date in a
            # summary table), not an event-time axis. Treating it as time makes
            # every row in a summary look like a same-time event.
            if parsed.notna().mean() >= 0.80 and parsed.nunique(dropna=True) > 1:
                candidates.append((str(column), parsed))
        # Prefer the column with best parse coverage and then greatest variation.
        candidates.sort(key=lambda item: (float(item[1].notna().mean()), int(item[1].nunique())), reverse=True)
        return candidates

    @staticmethod
    def _same_value(left: Any, right: Any) -> bool:
        if pd.isna(left) and pd.isna(right):
            return True
        if pd.isna(left) or pd.isna(right):
            return False
        # Normalize string representations for comparisons without modifying data.
        if isinstance(left, str) or isinstance(right, str):
            return str(left).strip().casefold() == str(right).strip().casefold()
        return left == right

    @staticmethod
    def _value_key(value: Any) -> tuple[str, str]:
        if pd.isna(value):
            return ("<NULL>", "")
        if isinstance(value, str):
            return ("str", value.strip().casefold())
        return (type(value).__name__, str(value))

    def _entity_grouping_columns(
        self, frame: pd.DataFrame, time_column: str, time_values: pd.Series
    ) -> list[str]:
        """Discover stable entity dimensions so unlike entities are not compared.

        Repeated identifier-like values (for example an account/series identifier)
        are grouping dimensions; globally unique event IDs are not. For categorical
        fields without an identifier name, use within-timestamp cardinality evidence
        to detect a repeated entity dimension. This avoids comparing every item in a
        long-format time series against every other item at the same timestamp.
        """
        time_name = str(time_column)
        time_frame = pd.DataFrame({"__time": list(time_values)})
        sizes = time_frame.groupby("__time", dropna=True).size()
        if not (sizes > 1).any():
            return []

        grouping: list[str] = []
        for column in frame.columns:
            name = str(column)
            if name == time_name:
                continue
            series = frame[column]
            non_null = series.dropna()
            if len(non_null) < 2:
                continue
            distinct = int(non_null.nunique(dropna=True))
            global_ratio = distinct / max(1, len(non_null))
            normalized_name = name.strip().lower()
            id_signal = (
                normalized_name in _IDENTIFIER_EXACT
                or normalized_name.endswith(_IDENTIFIER_SUFFIXES)
            )

            # Stable identifiers that recur across observations are entity keys;
            # highly unique IDs are event identifiers and remain comparison evidence.
            if id_signal and 1 < distinct < len(non_null) * 0.90:
                grouping.append(name)
                continue

            # Also discover categorical entity labels from their behavior within
            # repeated time buckets, without assuming a specific column name.
            if global_ratio >= 0.90 or pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                continue
            work = pd.DataFrame({"__time": list(time_values), "__value": series.to_numpy()})
            grouped = work.dropna(subset=["__time"]).groupby("__time", dropna=True)["__value"].agg(
                row_count="size", distinct_count=lambda values: values.nunique(dropna=True)
            )
            crowded = grouped[grouped["row_count"] > 1]
            if len(crowded) < 2:
                continue
            local_ratio = crowded["distinct_count"] / crowded["row_count"].clip(lower=1)
            if float(local_ratio.median()) >= 0.60:
                grouping.append(name)

        return grouping

    def detect(self, table_name: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame is None or frame.empty or len(frame) > self.max_rows:
            return []
        temporal = self._temporal_series(frame)
        if not temporal or self.window_seconds <= 0:
            return []
        time_column, time_values = temporal[0]
        grouping_columns = self._entity_grouping_columns(frame, time_column, time_values)
        features = [
            str(column) for column in frame.columns
            if str(column) != time_column
            and str(column) not in grouping_columns
            and not self._is_identifier(str(column), frame[column])
            and frame[column].nunique(dropna=True) > 1
        ]
        if len(features) < self.min_matching_fields:
            return []

        time_by_position = list(time_values.tolist())
        valid = [(idx, ts) for idx, ts in enumerate(time_by_position) if not pd.isna(ts)]
        valid.sort(key=lambda pair: pair[1])
        candidates: list[dict[str, Any]] = []
        active_by_entity: dict[tuple, list[tuple[int, Any]]] = {}

        # Compare only rows in the same inferred entity group that fall inside
        # the temporal window. The former global pair loop did O(n^2) work for
        # long-format tables with many entities sharing one timestamp.
        from collections import deque
        active_by_entity = {}
        for right_idx, right_ts in valid:
            group_key = tuple(self._value_key(frame.iloc[right_idx][column]) for column in grouping_columns)
            active = active_by_entity.setdefault(group_key, deque())
            while active and (right_ts - active[0][1]).total_seconds() > self.window_seconds:
                active.popleft()

            for left_idx, left_ts in active:
                pair = (min(left_idx, right_idx), max(left_idx, right_idx))
                matches = [
                    column for column in features
                    if self._same_value(frame.iloc[pair[0]][column], frame.iloc[pair[1]][column])
                ]
                comparable = [
                    column for column in features
                    if not (pd.isna(frame.iloc[pair[0]][column]) or pd.isna(frame.iloc[pair[1]][column]))
                ]
                similarity = len(matches) / max(1, len(comparable))
                if len(matches) >= self.min_matching_fields and similarity >= self.min_similarity:
                    identifier_columns = [str(column) for column in frame.columns if self._is_identifier(str(column), frame[column])]
                    identifier_differences = [
                        column for column in identifier_columns
                        if not self._same_value(frame.iloc[pair[0]][column], frame.iloc[pair[1]][column])
                    ]
                    differing_columns = [
                        column for column in features
                        if not self._same_value(frame.iloc[pair[0]][column], frame.iloc[pair[1]][column])
                    ]
                    candidates.append({
                        "table": str(table_name),
                        "left_row_index": int(pair[0]),
                        "right_row_index": int(pair[1]),
                        "time_column": time_column,
                        "time_delta_seconds": float(abs((right_ts - left_ts).total_seconds())),
                        "matching_columns": matches,
                        "differing_columns": differing_columns,
                        "differing_identifier_columns": identifier_differences,
                        "left_identifier_values": {column: str(frame.iloc[pair[0]][column]) for column in identifier_columns if pd.notna(frame.iloc[pair[0]][column])},
                        "right_identifier_values": {column: str(frame.iloc[pair[1]][column]) for column in identifier_columns if pd.notna(frame.iloc[pair[1]][column])},
                        "similarity": round(float(similarity), 4),
                        "matching_field_count": len(matches),
                        "review_required": True,
                        "action": "REVIEW_ONLY",
                    })
            active.append((right_idx, right_ts))

        candidates.sort(key=lambda item: (-item["similarity"], item["time_delta_seconds"], item["left_row_index"]))
        return candidates

