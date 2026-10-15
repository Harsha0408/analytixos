from __future__ import annotations

from typing import Any
import os

from app.artifacts.entity_blueprint import EntityBlueprint


_IDENTIFIER_SUFFIXES = ("_id", "_key", "_code", "_uuid", "_guid", "_identifier")
_IDENTIFIER_EXACT = {"id", "key", "uuid", "guid", "identifier", "code"}
_MIN_RELATIONSHIP_CONFIDENCE = float(os.getenv("RELATIONSHIP_MIN_VALIDATED_CONFIDENCE", "0.75"))


def is_identifier_like(name: str) -> bool:
    """Recognize generic identifier-shaped column names, not business entities."""
    normalized = str(name).strip().casefold()
    return normalized in _IDENTIFIER_EXACT or normalized.endswith(_IDENTIFIER_SUFFIXES)


def _case(value: Any) -> str:
    return str(value or "").strip().casefold()


def _relationship_candidates(source_profile) -> list:
    return list(getattr(source_profile, "relationship_candidates", []) or [])


def _profile_has_column(source_profile, table_name: str, column_name: str) -> bool:
    """Verify candidate identifiers still exist in the current source profile."""
    for table in (getattr(source_profile, "tables", []) or []):
        if _case(getattr(table, "name", "")) != _case(table_name):
            continue
        return any(
            _case(getattr(column, "name", "")) == _case(column_name)
            for column in (getattr(table, "columns", []) or [])
        )
    return False


def _candidate_matches(candidate, source_table: str, source_key: str, target_table: str, target_key: str) -> bool:
    left = (_case(getattr(candidate, "left_table", "")), _case(getattr(candidate, "left_column", "")))
    right = (_case(getattr(candidate, "right_table", "")), _case(getattr(candidate, "right_column", "")))
    return left == (_case(source_table), _case(source_key)) and right == (_case(target_table), _case(target_key)) or (
        left == (_case(target_table), _case(target_key)) and right == (_case(source_table), _case(source_key))
    )


def relationship_support(
    source_profile,
    source_table: str,
    target_table: str,
    source_keys: list[str] | None,
    target_keys: list[str] | None,
    *,
    minimum_confidence: float = _MIN_RELATIONSHIP_CONFIDENCE,
) -> dict[str, Any]:
    """Return deterministic evidence for whether a proposed relation may be a join.

    A key name or compatible SQL type is not enough. Every key pair must be
    supported by a validated cross-table candidate backed by observed values.
    Same-source logical concepts are intentionally not physical joins.
    """
    source_keys = [str(k).strip() for k in (source_keys or []) if str(k).strip()]
    target_keys = [str(k).strip() for k in (target_keys or []) if str(k).strip()]
    if _case(source_table) == _case(target_table):
        return {"supported": False, "reason": "same_source_relation_is_a_logical_alias_not_a_physical_join", "evidence": []}
    if not source_keys or len(source_keys) != len(target_keys):
        return {"supported": False, "reason": "relationship_keys_missing_or_mismatched", "evidence": []}

    all_candidates = _relationship_candidates(source_profile)
    matched = []
    for source_key, target_key in zip(source_keys, target_keys):
        evidence = [
            candidate for candidate in all_candidates
            if _candidate_matches(candidate, source_table, source_key, target_table, target_key)
            and bool(getattr(candidate, "validated", False))
            and float(getattr(candidate, "confidence", 0.0) or 0.0) >= minimum_confidence
            and _profile_has_column(source_profile, source_table, source_key)
            and _profile_has_column(source_profile, target_table, target_key)
        ]
        evidence.sort(key=lambda candidate: float(getattr(candidate, "confidence", 0.0) or 0.0), reverse=True)
        if not evidence:
            return {
                "supported": False,
                "reason": f"no_validated_value_evidence_for_key_pair:{source_key}->{target_key}",
                "evidence": matched,
            }
        item = evidence[0]
        matched.append({
            "source_key": source_key,
            "target_key": target_key,
            "confidence": float(getattr(item, "confidence", 0.0) or 0.0),
            "overlap_rate": float(getattr(item, "overlap_rate", 0.0) or 0.0),
            "observed_cardinality": str(getattr(item, "cardinality", "unknown")),
        })
    return {
        "supported": True,
        "reason": "all_key_pairs_have_validated_source_value_evidence",
        "evidence": matched,
        "confidence": min((item["confidence"] for item in matched), default=0.0),
    }


def attach_relationship_keys(
    blueprint: EntityBlueprint,
    source_profile,
) -> EntityBlueprint:
    """Fill missing key mappings only from validated, observed relationship evidence.

    Shared identifier-like headers without matching values are no longer enough
    to create a relationship key. Ambiguous candidates are left unresolved.
    """
    candidates = [
        candidate for candidate in _relationship_candidates(source_profile)
        if bool(getattr(candidate, "validated", False))
        and float(getattr(candidate, "confidence", 0.0) or 0.0) >= _MIN_RELATIONSHIP_CONFIDENCE
        and _profile_has_column(source_profile, str(getattr(candidate, "left_table", "")), str(getattr(candidate, "left_column", "")))
        and _profile_has_column(source_profile, str(getattr(candidate, "right_table", "")), str(getattr(candidate, "right_column", "")))
    ]

    for relationship in blueprint.relationships:
        if relationship.source_key and relationship.target_key:
            continue
        source = next((entity for entity in blueprint.entities if _case(entity.name) == _case(relationship.source_entity)), None)
        target = next((entity for entity in blueprint.entities if _case(entity.name) == _case(relationship.target_entity)), None)
        if source is None or target is None or _case(source.source_table) == _case(target.source_table):
            continue

        matches: list[tuple[float, str, str]] = []
        for candidate in candidates:
            left_table = _case(getattr(candidate, "left_table", ""))
            right_table = _case(getattr(candidate, "right_table", ""))
            source_table = _case(source.source_table)
            target_table = _case(target.source_table)
            if left_table == source_table and right_table == target_table:
                matches.append((float(candidate.confidence), str(candidate.left_column), str(candidate.right_column)))
            elif right_table == source_table and left_table == target_table:
                matches.append((float(candidate.confidence), str(candidate.right_column), str(candidate.left_column)))

        if not matches:
            continue
        matches.sort(reverse=True)
        highest = matches[0][0]
        best = [item for item in matches if abs(item[0] - highest) < 1e-9]
        if len(best) == 1:
            _, source_key, target_key = best[0]
            relationship.source_key = [source_key]
            relationship.target_key = [target_key]

    return blueprint
