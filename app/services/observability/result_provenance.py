"""Stable fingerprints tying result artifacts to governed definitions and runs.

Only hashes are persisted as provenance identifiers; source rows and credentials
are never copied into log payloads by this module.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def stable_fingerprint(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def attach_kpi_result_provenance(result, *, run_id: str, definition, approved: bool = True):
    """Return a KPI result annotated with current-run and definition identity."""
    if not run_id:
        raise ValueError("KPI result provenance requires a non-empty run_id")
    if definition is None:
        raise ValueError("KPI result provenance requires its source definition")

    if hasattr(definition, "model_dump"):
        definition_payload = definition.model_dump(mode="json")
    elif isinstance(definition, dict):
        definition_payload = definition
    else:
        definition_payload = {"name": str(getattr(definition, "name", "unknown"))}

    definition_fingerprint = (
        getattr(result, "definition_fingerprint", None)
        or stable_fingerprint(definition_payload)
    )
    status = getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))
    result_payload = {
        "run_id": run_id,
        "kpi_name": getattr(result, "kpi_name", None),
        "definition_fingerprint": definition_fingerprint,
        "sql": getattr(result, "sql", None),
        "query_id": getattr(result, "query_id", None),
        "status": status,
        "result_schema": list(getattr(result, "result_schema", []) or []),
        "value": getattr(result, "value", None),
        "failure_stage": getattr(result, "failure_stage", None),
        "error_message": getattr(result, "error_message", None),
    }
    updates = {
        "run_id": run_id,
        "approval_status": "approved" if approved else "not_approved",
        "definition_fingerprint": definition_fingerprint,
        "result_fingerprint": stable_fingerprint(result_payload),
    }
    if hasattr(result, "model_copy"):
        return result.model_copy(update=updates)
    for key, value in updates.items():
        setattr(result, key, value)
    return result


def attach_visualization_result_provenance(result, *, run_id: str, plan_item):
    """Tie a visualization result to its exact planned chart and returned data."""
    if not run_id:
        raise ValueError("Visualization result provenance requires a non-empty run_id")
    if plan_item is None:
        raise ValueError("Visualization result provenance requires its plan item")
    if hasattr(plan_item, "model_dump"):
        plan_payload = plan_item.model_dump(mode="json")
    elif isinstance(plan_item, dict):
        plan_payload = plan_item
    else:
        plan_payload = {"chart_id": getattr(plan_item, "chart_id", None)}
    plan_fingerprint = stable_fingerprint(plan_payload)
    status = getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))
    result_payload = {
        "run_id": run_id,
        "chart_id": getattr(result, "chart_id", None),
        "plan_fingerprint": plan_fingerprint,
        "sql": getattr(result, "sql", None),
        "query_id": getattr(result, "query_id", None),
        "status": status,
        "rows": list(getattr(result, "rows", []) or []),
        "result_schema": list(getattr(result, "result_schema", []) or []),
        "quality_status": getattr(result, "quality_status", None),
        "quality_reason": getattr(result, "quality_reason", None),
    }
    updates = {
        "run_id": run_id,
        "plan_fingerprint": plan_fingerprint,
        "result_fingerprint": stable_fingerprint(result_payload),
    }
    if hasattr(result, "model_copy"):
        return result.model_copy(update=updates)
    for key, value in updates.items():
        setattr(result, key, value)
    return result
