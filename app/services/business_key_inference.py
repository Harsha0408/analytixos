from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path

import pandas as pd


def infer_business_key(*, file_path: Path, dataframe: pd.DataFrame) -> list[str]:
    """Infer a complete, unique key for safe incremental merge operations.

    A key inferred from a single uploaded batch is only a structural candidate;
    it does not prove semantic stability across future batches. This function
    therefore requires exact uniqueness and complete values and never guesses
    a fallback column when no safe candidate is available.
    """
    columns = [str(column).strip() for column in dataframe.columns]
    if not columns:
        raise ValueError(
            f"Unable to infer a business key for {file_path.name}: file has no columns"
        )
    if dataframe.empty:
        raise ValueError(
            f"Unable to infer a business key for {file_path.name}: file has no rows"
        )

    def non_null_uniqueness(column: str) -> float:
        values = dataframe[column].dropna()
        return values.nunique(dropna=True) / max(1, len(values)) if len(values) else 0.0

    # Single-column keys must be complete and unique across every source row.
    identifier_candidates = []
    for column in columns:
        series = dataframe[column]
        if series.isna().any():
            continue
        score = series.nunique(dropna=False) / len(dataframe)
        normalized = column.lower()
        name_score = 1.0 if normalized in {"id", "key"} or normalized.endswith(("_id", "_key")) else 0.0
        if score == 1.0 and (
            name_score
            or pd.api.types.is_integer_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            identifier_candidates.append((name_score + score, column))
    if identifier_candidates:
        identifier_candidates.sort(reverse=True)
        return [identifier_candidates[0][1]]

    # Composite candidates may be individually duplicated, but the complete
    # combination must contain no null component and be unique for every row.
    try:
        composite_max = max(2, int(os.getenv("MAX_COMPOSITE_KEY_COLUMNS", "2")))
    except ValueError:
        composite_max = 2
    high_cardinality = [column for column in columns if non_null_uniqueness(column) >= 0.75][:10]
    best: tuple[float, list[str]] | None = None
    for size in range(2, min(composite_max, len(high_cardinality)) + 1):
        for combo in combinations(high_cardinality, size):
            frame = dataframe[list(combo)]
            if frame.isna().any().any():
                continue
            ratio = len(frame.drop_duplicates()) / len(frame)
            if ratio == 1.0 and (best is None or ratio > best[0]):
                best = (ratio, list(combo))
    if best:
        return best[1]

    raise ValueError(
        f"No reliable business key could be inferred for {file_path.name}. "
        "Select a valid key or use an ingestion mode that does not require a merge key."
    )
