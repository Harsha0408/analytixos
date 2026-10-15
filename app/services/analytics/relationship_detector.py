from __future__ import annotations

import os

import pandas as pd

from app.artifacts.analytics import RelationshipCandidate
from app.services.analytics.data_preparation import DataPreparationService


_IDENTIFIER_SUFFIXES = ("_id", "_key", "_code", "_uuid")
_IDENTIFIER_EXACT = {"id", "key", "code", "uuid", "identifier"}
_LOW_CARDINALITY_DISTINCT = int(os.getenv("RELATIONSHIP_MAX_LOW_CARDINALITY_DISTINCT", "20"))
_LOW_CARDINALITY_RATIO = float(os.getenv("RELATIONSHIP_LOW_CARDINALITY_RATIO", "0.80"))


def _identifier_like(name: str) -> bool:
    value = str(name).strip().lower()
    return value in _IDENTIFIER_EXACT or value.endswith(_IDENTIFIER_SUFFIXES)


class RelationshipDetector:
    """Evidence-driven cross-table relationship detection.

    Exact identifier-name matches remain strong evidence. The detector also
    considers semantically similar textual columns when name similarity and
    value overlap support a plausible match, e.g. `customer_name` and `c_name`.
    """

    def detect(self, tables: dict[str, pd.DataFrame]) -> list[RelationshipCandidate]:
        names = list(tables)
        candidates: list[RelationshipCandidate] = []
        prep = DataPreparationService()
        for i, left_name in enumerate(names):
            left = tables[left_name]
            for right_name in names[i + 1:]:
                right = tables[right_name]
                for left_col in left.columns:
                    for right_col in right.columns:
                        lname, rname = str(left_col), str(right_col)
                        exact = lname.lower() == rname.lower()
                        identifier = _identifier_like(lname) and _identifier_like(rname)
                        name_similarity = prep.name_similarity(lname, rname)
                        # Shared measures/low-cardinality labels are not strong
                        # evidence of a join merely because their headers match.
                        # Preserve identifier-like columns and semantically rich
                        # high-cardinality fields as relationship candidates.
                        if exact and not identifier:
                            left_series = left[left_col].dropna()
                            right_series = right[right_col].dropna()
                            left_ratio = left_series.nunique() / max(1, len(left_series))
                            right_ratio = right_series.nunique() / max(1, len(right_series))
                            low_cardinality = (
                                min(left_series.nunique(), right_series.nunique()) <= _LOW_CARDINALITY_DISTINCT
                                and max(left_ratio, right_ratio) < _LOW_CARDINALITY_RATIO
                            )
                            if (
                                pd.api.types.is_numeric_dtype(left[left_col])
                                or pd.api.types.is_numeric_dtype(right[right_col])
                                or low_cardinality
                            ):
                                continue
                        overlap = prep.value_overlap(left[left_col], right[right_col])
                        if not exact and not identifier and name_similarity < 0.62:
                            continue
                        lseries = left[left_col].dropna()
                        rseries = right[right_col].dropna()
                        if not len(lseries) or not len(rseries):
                            continue
                        if not (
                            pd.api.types.is_object_dtype(left[left_col])
                            or pd.api.types.is_numeric_dtype(left[left_col])
                            or pd.api.types.is_string_dtype(left[left_col])
                        ):
                            continue
                        if not (
                            pd.api.types.is_object_dtype(right[right_col])
                            or pd.api.types.is_numeric_dtype(right[right_col])
                            or pd.api.types.is_string_dtype(right[right_col])
                        ):
                            continue
                        if overlap < (0.50 if exact or identifier else 0.70):
                            continue
                        l_unique = lseries.nunique() == len(lseries)
                        r_unique = rseries.nunique() == len(rseries)
                        if l_unique and not r_unique:
                            cardinality = "one_to_many"
                        elif not l_unique and r_unique:
                            cardinality = "many_to_one"
                        elif l_unique and r_unique:
                            cardinality = "one_to_one"
                        else:
                            cardinality = "many_to_many"
                        confidence = min(0.99, 0.45 * (1.0 if exact else name_similarity) + 0.45 * overlap + 0.10 * (l_unique or r_unique))
                        # Overlap alone does not make a many-to-many relationship
                        # safe to activate. Keep it as a candidate for review, but
                        # lower confidence so modelling must corroborate it with
                        # stronger key/cardinality evidence before activation.
                        if cardinality == "many_to_many":
                            confidence = min(confidence, 0.69)
                        candidates.append(RelationshipCandidate(
                            left_table=left_name,
                            left_column=lname,
                            right_table=right_name,
                            right_column=rname,
                            confidence=confidence,
                            overlap_rate=overlap,
                            cardinality=cardinality,
                            validated=confidence >= 0.75 and cardinality != "many_to_many",
                        ))
        candidates.sort(key=lambda c: (c.validated, c.confidence, c.overlap_rate), reverse=True)
        return candidates
