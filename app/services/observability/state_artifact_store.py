"""Durable externalization of bulky workflow-state fields.

The workflow checkpoint stores compact references while the complete, typed
payload is written to a run-scoped artifact directory. Content-addressed names
make repeated writes of identical content idempotent. Configure
``ANALYTIXOS_ARTIFACT_DIR`` to point at durable shared storage in deployed
multiple-worker environments; the local default is intended for a single
persistent application instance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter


class MissingStateArtifactError(RuntimeError):
    """A checkpoint references a required artifact that is absent or invalid."""


class StateArtifactStoreError(RuntimeError):
    """An artifact could not be safely persisted or restored.

    ``report`` is populated for post-compaction budget failures so logs and
    callers can consume field-level diagnostics without parsing error text.
    """

    def __init__(self, message: str, *, report: dict[str, Any] | None = None):
        self.report = report
        super().__init__(message)


# These are state artifacts, not raw source datasets. Large raw/cleaned data
# should remain in the governed data store (for example Snowflake), not here.
COMPACTABLE_STATE_FIELDS: tuple[str, ...] = (
    "raw_source_profile", "source_profile",
    "data_quality_profile", "cleaned_data_quality_profile",
    "raw_dmf_quality_results", "dmf_quality_results",
    "column_mapping_candidates", "data_preparation_report",
    "descriptive_profiles", "diagnostic_profiles",
    "normalization_plan", "null_handling_plan", "cleaning_review_required",
    "cleaning_lineage", "schema_drift_report",
    "entity_blueprint", "business_ontology", "analytical_model_plan",
    "mart_plan", "physical_model_metadata", "kpi_catalog", "kpi_candidates",
    "kpi_scoring_artifact", "user_kpi_requests", "kpi_execution_results",
    "kpi_validation_report", "insight_portfolio", "cortex_capability_assessment",
    "text_intelligence_report", "diagnostic_results", "validation_report",
    "evaluation_report", "visualization_plan", "visualization_execution_results",
    "semantic_model", "product_definition", "state_debug_history",
    "observability_events", "stage_handoff_history",
)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", warnings="none")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value"):
        return _jsonable(value.value)
    return str(value)


def _compact_json_bytes(value: Any) -> bytes:
    return json.dumps(_jsonable(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _safe_token(value: Any, *, max_len: int = 100) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("._-")
    return (token or "unknown")[:max_len]


def _is_empty(value: Any) -> bool:
    return value is None or value == [] or value == {}


class StateArtifactStore:
    """Content-addressed, checksummed store for large serialized state fields."""

    SCHEMA_VERSION = 1

    def __init__(self, root: str | Path | None = None) -> None:
        configured = root if root is not None else os.getenv("ANALYTIXOS_ARTIFACT_DIR", "outputs/state_artifacts")
        self.root = Path(configured).expanduser().resolve()

    @staticmethod
    def _run_id(state: Any) -> str:
        return _safe_token(
            getattr(state, "correlation_id", None)
            or getattr(getattr(state, "workflow_run", None), "run_id", None)
            or getattr(state, "project_name", "unknown")
        )

    def _field_path(self, state: Any, field_name: str, digest: str) -> Path:
        run_dir = (self.root / self._run_id(state)).resolve()
        try:
            run_dir.relative_to(self.root)
        except ValueError as exc:  # pragma: no cover - defensive path contract
            raise StateArtifactStoreError("State artifact run path escaped the configured root") from exc
        return run_dir / f"{_safe_token(field_name)}-{digest}.json"

    def _write(self, state: Any, field_name: str, value: Any) -> dict[str, Any]:
        payload = _compact_json_bytes(value)
        digest = hashlib.sha256(payload).hexdigest()
        destination = self._field_path(state, field_name, digest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            fd, temp_name = tempfile.mkstemp(prefix=".state-artifact-", suffix=".tmp", dir=str(destination.parent))
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                # Concurrent identical writes are safe: atomic replace ensures
                # no consumer can observe a partially-written JSON payload.
                if not destination.exists():
                    os.replace(temp_name, destination)
                else:
                    os.unlink(temp_name)
            except Exception:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                raise
        try:
            relative = destination.relative_to(self.root).as_posix()
        except ValueError as exc:  # pragma: no cover - defensive
            raise StateArtifactStoreError("State artifact destination escaped the configured root") from exc
        count = None
        summary: dict[str, Any] = {}
        if isinstance(value, (list, dict)):
            count = len(value)
        elif value is not None:
            count = 1
        if hasattr(value, "tables"):
            tables = list(getattr(value, "tables", []) or [])
            summary["table_count"] = len(tables)
            summary["row_count"] = sum(int(getattr(table, "row_count", 0) or 0) for table in tables)
            summary["column_count"] = sum(len(getattr(table, "columns", []) or []) for table in tables)
            summary["null_cells"] = sum(
                int(getattr(column, "null_count", 0) or 0)
                for table in tables for column in (getattr(table, "columns", []) or [])
            )
        if hasattr(value, "total_null_cells"):
            summary["total_null_cells"] = int(getattr(value, "total_null_cells", 0) or 0)
            summary["total_cells"] = int(getattr(value, "total_cells", 0) or 0)
        if hasattr(value, "near_duplicate_candidates"):
            summary["near_duplicate_candidate_count"] = sum(
                len(rows) for rows in (getattr(value, "near_duplicate_candidates", {}) or {}).values()
            )
        return {
            "field": field_name,
            "relative_path": relative,
            "sha256": digest,
            "size_bytes": len(payload),
            "item_count": count,
            "summary": summary,
            "schema_version": self.SCHEMA_VERSION,
        }

    def _read(self, reference: dict[str, Any]) -> Any:
        relative = Path(str(reference.get("relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise MissingStateArtifactError("State artifact reference contains an unsafe relative path")
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise MissingStateArtifactError("State artifact reference resolves outside the configured root") from exc
        field_name = str(reference.get("field") or "unknown")
        if not path.is_file():
            raise MissingStateArtifactError(
                f"Required state artifact '{field_name}' is missing at '{relative.as_posix()}'. "
                "The consuming stage cannot continue without its original data."
            )
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != str(reference.get("sha256") or ""):
            raise MissingStateArtifactError(
                f"Required state artifact '{field_name}' failed its SHA-256 integrity check; refusing to use corrupted or fabricated data."
            )
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MissingStateArtifactError(f"Required state artifact '{field_name}' is not valid UTF-8 JSON") from exc

    def hydrate_state(self, state: Any) -> dict[str, Any]:
        """Restore referenced fields before a consuming node executes."""
        references = dict(getattr(state, "state_artifact_refs", {}) or {})
        started = time.perf_counter()
        restored: list[str] = []
        for field_name, reference in references.items():
            if field_name not in state.__class__.model_fields:
                raise MissingStateArtifactError(
                    f"Checkpoint references unknown state field '{field_name}'; refusing to drop its payload."
                )
            current = getattr(state, field_name, None)
            if not _is_empty(current):
                # A newer in-memory value supersedes this stale reference.
                state.state_artifact_refs.pop(field_name, None)
                continue
            try:
                payload = self._read(reference)
                annotation = state.__class__.model_fields[field_name].annotation
                restored_value = TypeAdapter(annotation).validate_python(payload)
            except MissingStateArtifactError:
                raise
            except Exception as exc:
                raise StateArtifactStoreError(
                    f"Could not reconstruct externalized state field '{field_name}': {exc}"
                ) from exc
            setattr(state, field_name, restored_value)
            state.state_artifact_refs.pop(field_name, None)
            restored.append(field_name)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return {"artifact_retrieval_ms": elapsed_ms, "artifacts_restored": restored, "artifact_count_restored": len(restored)}

    def compact_state(self, state: Any, max_bytes: int = 2_000_000) -> dict[str, Any]:
        """Externalize the largest state fields until the checkpoint fits.

        Only fields with a default value can be cleared; the full field value is
        durably written first and is restored from the checked reference before
        the next consuming graph node runs. Unresolvable or undersized states
        fail closed with a per-field size report.
        """
        started = time.perf_counter()
        before = state.state_size_report()
        if before["total_bytes"] <= max_bytes:
            return {
                "state_bytes_before": before["total_bytes"],
                "state_bytes_after": before["total_bytes"],
                "state_budget_bytes": max_bytes,
                "artifacts_externalized": [],
                "artifact_write_ms": 0.0,
                "state_compaction_ms": round((time.perf_counter() - started) * 1000, 3),
            }

        by_field = {item["field"]: item for item in before["fields"]}
        candidates = [
            (field_name, int(by_field.get(field_name, {}).get("bytes", 0)))
            for field_name in COMPACTABLE_STATE_FIELDS
            if int(by_field.get(field_name, {}).get("bytes", 0)) > 0
            and not _is_empty(getattr(state, field_name, None))
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        externalized: list[dict[str, Any]] = []
        write_ms = 0.0
        for field_name, field_bytes in candidates:
            current_value = getattr(state, field_name, None)
            if _is_empty(current_value):
                continue
            write_started = time.perf_counter()
            reference = self._write(state, field_name, current_value)
            write_ms += (time.perf_counter() - write_started) * 1000
            refs = dict(getattr(state, "state_artifact_refs", {}) or {})
            refs[field_name] = reference
            state.state_artifact_refs = refs
            field = state.__class__.model_fields[field_name]
            empty_value = field.get_default(call_default_factory=True)
            # Never discard a non-defaultable field. All supported candidates
            # either have a default or are optional.
            if empty_value is None and field.is_required():
                raise StateArtifactStoreError(
                    f"Cannot externalize required field '{field_name}' because it has no safe compact default."
                )
            setattr(state, field_name, empty_value)
            externalized.append({"field": field_name, "bytes": field_bytes, "sha256": reference["sha256"], "size_bytes": reference["size_bytes"]})

            after = state.state_size_report()
            if after["total_bytes"] <= max_bytes:
                break

        after = state.state_size_report()
        metrics = {
            "state_bytes_before": before["total_bytes"],
            "state_bytes_after": after["total_bytes"],
            "state_budget_bytes": max_bytes,
            "artifacts_externalized": externalized,
            "artifact_write_ms": round(write_ms, 3),
            "state_compaction_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        state.state_payload_metrics = {**(getattr(state, "state_payload_metrics", {}) or {}), **metrics}
        if after["total_bytes"] > max_bytes:
            raise StateArtifactStoreError(
                "Workflow state still exceeds checkpoint budget after safe artifact externalization: "
                f"{after['total_bytes']} > {max_bytes}. Top fields: "
                + ", ".join(f"{f['field']}={f['bytes']}B" for f in after["fields"][:10])
                + ". Original payloads remain persisted; no artifact data was silently discarded.",
                report=after,
            )
        return metrics
