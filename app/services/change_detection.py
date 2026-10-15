import hashlib
import json
from typing import Any

import pandas as pd

from app.artifacts.change_detection import (
    ChangeDetectionResult,
    ChangeType,
    RecordChange,
)


def row_hash(row: dict[str, Any]) -> str:
    canonical = json.dumps(
        row,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def add_row_hash(
    dataframe: pd.DataFrame,
    hash_column: str = "ROW_HASH",
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError(
            "Cannot generate row hashes for an empty DataFrame"
        )

    if hash_column in dataframe.columns:
        raise ValueError(
            f"Hash column already exists: {hash_column}"
        )

    result = dataframe.copy()

    result[hash_column] = [
        row_hash(record)
        for record in result.to_dict(
            orient="records"
        )
    ]

    return result

def detect_changes(
    previous: pd.DataFrame,
    current: pd.DataFrame,
    business_keys: list[str],
) -> ChangeDetectionResult:

    if not business_keys:
        raise ValueError("At least one business key is required")

    missing_previous = set(business_keys) - set(previous.columns)
    missing_current = set(business_keys) - set(current.columns)

    if missing_previous:
        raise ValueError(
            f"Previous dataset missing business keys: {sorted(missing_previous)}"
        )

    if missing_current:
        raise ValueError(
            f"Current dataset missing business keys: {sorted(missing_current)}"
        )

    if previous.duplicated(business_keys).any():
        raise ValueError("Previous dataset contains duplicate business keys")

    if current.duplicated(business_keys).any():
        raise ValueError("Current dataset contains duplicate business keys")

    previous_map = {}

    for record in previous.to_dict(orient="records"):
        key = "|".join(str(record[key]) for key in business_keys)
        previous_map[key] = row_hash(record)

    changes = []

    for record in current.to_dict(orient="records"):
        key = "|".join(str(record[key]) for key in business_keys)
        current_hash = row_hash(record)
        previous_hash = previous_map.get(key)

        if previous_hash is None:
            change_type = ChangeType.NEW
        elif previous_hash != current_hash:
            change_type = ChangeType.CHANGED
        else:
            change_type = ChangeType.UNCHANGED

        changes.append(
            RecordChange(
                business_key=key,
                previous_hash=previous_hash,
                current_hash=current_hash,
                change_type=change_type,
            )
        )

    return ChangeDetectionResult(
        records=changes,
        new_count=sum(
            r.change_type == ChangeType.NEW for r in changes
        ),
        changed_count=sum(
            r.change_type == ChangeType.CHANGED for r in changes
        ),
        unchanged_count=sum(
            r.change_type == ChangeType.UNCHANGED for r in changes
        ),
    )
