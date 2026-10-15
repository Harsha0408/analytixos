"""Schema/profile-driven example questions for natural-language analytics."""
from __future__ import annotations

import os
import re

from app.services.analytics.semantic_presentation import humanize_identifier

_NUMERIC_TYPES = ("int", "number", "decimal", "float", "double", "numeric", "real", "fixed")
_DATE_TYPES = ("date", "time", "timestamp", "datetime")
_IDENTIFIER_TOKENS = {"id", "key", "uuid", "guid", "identifier", "recordno", "numberid"}
MAX_SUGGESTED_QUESTIONS = max(0, int(os.getenv("SUGGESTED_QUESTION_MAX_ITEMS", "3")))
MAX_SUGGESTION_CANDIDATES = max(0, int(os.getenv("SUGGESTED_QUESTION_CANDIDATE_LIMIT", "6")))


def _role(column, table) -> str:
    """Assign a broad analytical role using type, cardinality and key metadata."""
    name = str(getattr(column, "name", "") or "")
    data_type = str(getattr(column, "data_type", "") or "").casefold()
    tokens = {part for part in re.split(r"[^a-z0-9]+", name.casefold()) if part}
    row_count = int(getattr(table, "row_count", 0) or 0)
    distinct = getattr(column, "distinct_count", None)
    key_metadata = bool(
        getattr(column, "is_primary_key", False)
        or getattr(column, "is_identifier", False)
        or getattr(column, "semantic_role", "") in {"identifier", "primary_key", "foreign_key"}
    )
    identifier = key_metadata or bool(tokens & _IDENTIFIER_TOKENS) or name.casefold().endswith(("_id", "_key", "_uuid", "_guid"))
    if identifier:
        return "identifier"
    if any(token in data_type for token in _DATE_TYPES):
        return "date"
    if any(token in data_type for token in _NUMERIC_TYPES):
        # Numeric columns with identifier semantics are excluded above; a high
        # cardinality measure (e.g. amount) remains a measure, not an ID.
        return "measure"
    if distinct is not None and row_count > 0 and int(distinct) / row_count >= 0.90:
        return "identifier"
    return "dimension"


def suggest_schema_questions(state):
    """Offer diverse questions grounded in observed schema roles, not first columns."""
    profile = getattr(state, "source_profile", None) or getattr(state, "raw_source_profile", None)
    tables = getattr(profile, "tables", []) or []
    suggestions = []
    seen = set()
    for table in tables:
        columns = list(getattr(table, "columns", []) or [])
        roles = {getattr(c, "name", ""): _role(c, table) for c in columns}
        measures = [c for c in columns if roles.get(getattr(c, "name", "")) == "measure"]
        dates = [c for c in columns if roles.get(getattr(c, "name", "")) == "date"]
        row_count = int(getattr(table, "row_count", 0) or 0)
        dimensions = []
        for column in columns:
            if roles.get(getattr(column, "name", "")) != "dimension":
                continue
            distinct = getattr(column, "distinct_count", None)
            if distinct is not None and not (2 <= int(distinct) <= min(20, max(2, int(row_count * 0.4)))):
                continue
            dimensions.append(column)
        # Small, well-supported category sets are more interpretable than raw IDs
        # or near-unique labels. Sorting by cardinality prefers readable questions.
        dimensions.sort(key=lambda c: (
            getattr(c, "distinct_count", None) is None,
            getattr(c, "distinct_count", 10**9) or 10**9,
            str(getattr(c, "name", "")).casefold(),
        ))
        measures.sort(key=lambda c: str(getattr(c, "name", "")).casefold())
        dates.sort(key=lambda c: str(getattr(c, "name", "")).casefold())
        # Suggested questions should describe the analytical task, not expose
        # physical table names, tenant-scoped dataset handles, or generated IDs.
        if measures and dimensions:
            suggestions.append(
                f"Compare {humanize_identifier(measures[0].name)} by {humanize_identifier(dimensions[0].name)}."
            )
        if measures and dates:
            suggestions.append(
                f"Show the trend in {humanize_identifier(measures[0].name)} over {humanize_identifier(dates[0].name)}."
            )
        if measures:
            suggestions.append(f"Summarize {humanize_identifier(measures[0].name)}.")
            if len(measures) > 1:
                suggestions.append(
                    f"Compare {humanize_identifier(measures[1].name)} by {humanize_identifier(dimensions[0].name)}."
                    if dimensions else f"Summarize {humanize_identifier(measures[1].name)}."
                )
        for question in suggestions[:]:
            normalized = " ".join(question.casefold().split())
            if normalized not in seen:
                seen.add(normalized)
        # Limit first pass per table to avoid one wide dataset taking every slot.
        if len(seen) >= MAX_SUGGESTION_CANDIDATES:
            break
    return list(dict.fromkeys(suggestions))[:MAX_SUGGESTED_QUESTIONS]

