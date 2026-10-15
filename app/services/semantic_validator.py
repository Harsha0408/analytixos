from __future__ import annotations

import re

from app.services.kpi.kpi_validator import KPIValidator


_IDENTIFIER = r'"(?:[^"]|"")*"|[A-Za-z_][A-Za-z0-9_$]*'
_QUALIFIED_REFERENCE = rf'(?:{_IDENTIFIER})\s*\.\s*(?:{_IDENTIFIER})(?:\s*\.\s*(?:{_IDENTIFIER}))*'
_QUALIFIED_EQUALITY = re.compile(
    rf'(?P<left>{_QUALIFIED_REFERENCE})\s*=\s*(?P<right>{_QUALIFIED_REFERENCE})',
    flags=re.IGNORECASE,
)


def _identifier_parts(reference: str) -> list[str]:
    """Split a SQL-style qualified identifier while preserving quoted names."""
    parts = []
    for quoted, unquoted in re.findall(r'"((?:[^"]|"")*)"|([A-Za-z_][A-Za-z0-9_$]*)', reference):
        value = quoted.replace('""', '"') if quoted else unquoted
        parts.append(value.casefold())
    return parts


def _object_reference_names(obj) -> list[list[str]]:
    """Return known names for a mart object, including quoted multiword names.

    Logical object names may contain spaces (for example, "Sales Transaction")
    even though physical SQL identifiers are usually underscore-delimited. Keep
    both tokenized and single-identifier representations so legacy unquoted
    semantic formulas and correctly quoted join references can resolve to the
    same schema object.
    """
    values = [getattr(obj, "name", ""), getattr(obj, "physical_name", "") or ""]
    values.extend(getattr(obj, "logical_aliases", []) or [])
    result = []
    for value in values:
        raw = str(value or "").strip()
        parts = _identifier_parts(raw)
        if parts and parts not in result:
            result.append(parts)
        # A non-qualified logical name with spaces can be one quoted identifier.
        # Do not apply this alternate to multi-part physical names.
        if raw and "." not in raw and not (raw.startswith('"') and raw.endswith('"')):
            single = [raw.casefold()]
            if any(ch.isspace() for ch in raw) and single not in result:
                result.append(single)
    return result


def _resolve_table_reference(reference: str, mart_objects: list) -> object | None:
    """Resolve an entity/table name against mart names, aliases, and qualified names."""
    parts = _identifier_parts(reference)
    if not parts:
        return None
    matches = []
    priorities = []
    for obj in mart_objects:
        for known_parts in _object_reference_names(obj):
            if parts == known_parts:
                matches.append(obj)
                priorities.append(len(known_parts) + 1000)
                break
            # Permit DB.SCHEMA.TABLE references when the physical contract records
            # SCHEMA.TABLE or TABLE, while retaining longest-match preference.
            if len(parts) >= len(known_parts) and parts[-len(known_parts):] == known_parts:
                matches.append(obj)
                priorities.append(len(known_parts))
                break
    if not matches:
        return None
    best = max(priorities)
    winners = {id(obj): obj for obj, score in zip(matches, priorities) if score == best}
    return next(iter(winners.values())) if len(winners) == 1 else None


def _resolve_column_reference(reference: str, mart_objects: list) -> tuple[object, str] | None:
    """Resolve a qualified reference while preserving quoted multiword identifiers."""
    # The matched reference comes from _QUALIFIED_REFERENCE, so tokenizing with
    # the SQL identifier pattern preserves a quoted identifier such as
    # "Sales Transaction" as one part. Rejoining normalized parts would lose the
    # quotes and split that logical name into two unrelated tokens.
    raw_parts = re.findall(_IDENTIFIER, str(reference or ""))
    if len(raw_parts) < 2:
        return None
    table_reference = ".".join(raw_parts[:-1])
    column_parts = _identifier_parts(raw_parts[-1])
    if len(column_parts) != 1:
        return None
    obj = _resolve_table_reference(table_reference, mart_objects)
    if obj is None:
        return None
    return obj, column_parts[0]


class SemanticValidator:
    """Deterministically validates a semantic model against the physical mart contract."""

    def validate(self, semantic_model, mart_plan) -> dict:
        if semantic_model is None or mart_plan is None:
            raise ValueError("Semantic validation requires semantic_model and mart_plan")
        aliases = {}
        for obj in mart_plan.objects:
            aliases[obj.name.casefold()] = obj
            for alias in obj.logical_aliases:
                aliases[str(alias).casefold()] = obj
        issues = []
        declared_entities = dict(aliases)
        valid_dimensions = 0
        total_dimensions = 0
        for entity in semantic_model.entities:
            obj = aliases.get(entity.name.casefold()) or _resolve_table_reference(entity.table, mart_plan.objects)
            if obj is not None:
                declared_entities[entity.name.casefold()] = obj
            if obj is None:
                issues.append(f"Semantic entity '{entity.name}' references unknown table '{entity.table}'")
                continue
            columns = {column.name.casefold() for column in obj.columns}
            for dimension in entity.dimensions:
                total_dimensions += 1
                if dimension.column.casefold() in columns:
                    valid_dimensions += 1
                else:
                    issues.append(f"Semantic dimension '{entity.name}.{dimension.name}' references missing column '{dimension.column}'")

        valid_metrics = 0
        total_metrics = len(semantic_model.metrics)
        for metric in semantic_model.metrics:
            refs = KPIValidator._extract_formula_fields(metric.expression)
            if not refs:
                issues.append(f"Semantic metric '{metric.name}' has no qualified mart field reference")
                continue
            metric_ok = True
            for ref in refs:
                try:
                    entity_name, column = ref.rsplit(".", 1)
                except ValueError:
                    metric_ok = False
                    issues.append(f"Semantic metric '{metric.name}' contains an invalid field reference '{ref}'")
                    continue
                obj = declared_entities.get(entity_name.strip().casefold()) or _resolve_table_reference(entity_name.strip(), mart_plan.objects)
                if obj is None or column.casefold() not in {item.name.casefold() for item in obj.columns}:
                    metric_ok = False
                    issues.append(f"Semantic metric '{metric.name}' references unknown field '{ref}'")
            if metric_ok:
                valid_metrics += 1

        valid_relationships = 0
        for relationship in semantic_model.relationships:
            left = declared_entities.get(relationship.left_entity.casefold()) or _resolve_table_reference(relationship.left_entity, mart_plan.objects)
            right = declared_entities.get(relationship.right_entity.casefold()) or _resolve_table_reference(relationship.right_entity, mart_plan.objects)
            if left is None or right is None:
                issues.append(
                    f"Semantic relationship references unknown entity: {relationship.left_entity} -> {relationship.right_entity}"
                )
                continue
            # The SQL join may reference declared logical aliases, physical table names,
            # or database/schema/table-qualified names. Resolve both sides to the
            # physical mart contract before validating the columns.
            equalities = list(_QUALIFIED_EQUALITY.finditer(relationship.join_expression))
            # Semantic joins are constrained to equality predicates joined by AND.
            # This also supports composite keys without treating one valid clause as
            # proof that the other clauses are valid.
            residue = _QUALIFIED_EQUALITY.sub("", relationship.join_expression)
            residue = re.sub(r"\bAND\b", "", residue, flags=re.IGNORECASE).strip()
            if not equalities or residue:
                issues.append(
                    f"Semantic relationship must contain only qualified column equalities joined by AND: {relationship.join_expression}"
                )
                continue

            relationship_valid = True
            relationship_issues = []
            for equality in equalities:
                left_ref, right_ref = equality.group("left"), equality.group("right")
                left_resolved = _resolve_column_reference(left_ref, mart_plan.objects)
                right_resolved = _resolve_column_reference(right_ref, mart_plan.objects)
                if left_resolved is None or right_resolved is None:
                    relationship_valid = False
                    relationship_issues.append(
                        f"Semantic relationship join references cannot be resolved to declared mart objects: {relationship.join_expression}"
                    )
                    break
                left_obj, left_col = left_resolved
                right_obj, right_col = right_resolved
                valid_pair = (left_obj is left and right_obj is right) or (left_obj is right and right_obj is left)
                if not valid_pair:
                    relationship_valid = False
                    relationship_issues.append(
                        f"Semantic relationship join objects do not match declared entities: {relationship.join_expression}"
                    )
                    break
                missing = []
                if left_col not in {column.name.casefold() for column in left_obj.columns}:
                    missing.append(f"{left_obj.name}.{left_col}")
                if right_col not in {column.name.casefold() for column in right_obj.columns}:
                    missing.append(f"{right_obj.name}.{right_col}")
                if missing:
                    relationship_valid = False
                    relationship_issues.append(
                        f"Semantic relationship references missing join column(s): {', '.join(missing)}"
                    )
                    break
            if relationship_valid:
                valid_relationships += 1
            else:
                issues.extend(relationship_issues)

        score_parts = [
            valid_dimensions / total_dimensions if total_dimensions else 1.0,
            valid_metrics / total_metrics if total_metrics else 1.0,
            valid_relationships / len(semantic_model.relationships) if semantic_model.relationships else 1.0,
        ]
        score = sum(score_parts) / len(score_parts)
        return {
            "status": "failed" if issues else "passed",
            "score": round(score, 4),
            "issues": issues,
            "entities": len(semantic_model.entities),
            "metrics": total_metrics,
            "relationships": len(semantic_model.relationships),
        }
