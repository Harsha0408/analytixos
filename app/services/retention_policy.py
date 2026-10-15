"""Opt-in, project-scoped inactivity retention for local/self-hosted deployments.

The registry stores workspace metadata and fully-qualified Snowflake object names,
not customer row contents. Cleanup is dry-run by default and only drops objects
whose identifier is prefixed with the canonical project identifier.

This is a single-host file-backed implementation. Multi-replica deployments should
replace the registry with a transactional shared store and schedule the cleanup
worker from their deployment platform.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.services.snowflake_identifiers import canonical_identifier
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

logger = logging.getLogger(__name__)
_IDENTIFIER = re.compile(r"^[A-Z_][A-Z0-9_$]*$")
_ALLOWED_KINDS = {"TABLE", "VIEW", "DYNAMIC TABLE", "MATERIALIZED VIEW"}
_DEFAULT_REGISTRY = Path("outputs/retention/workspaces.json")


def retention_enabled() -> bool:
    return os.getenv("ANALYTIXOS_RETENTION_CLEANUP_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None = None) -> str:
    return (value or _utc_now()).isoformat()


def _registry_path(path: str | Path | None = None) -> Path:
    return Path(path or os.getenv("ANALYTIXOS_RETENTION_REGISTRY_PATH", str(_DEFAULT_REGISTRY)))


def _read_registry(path: Path) -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write_registry(path: Path, registry: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".retention-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(registry, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def _is_safe_identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER.fullmatch(value.upper()))


def _add_project_object(objects: dict[tuple[str, str, str], dict], project_prefix: str,
                        database: str | None, schema: str | None, name: str | None,
                        kind: str = "TABLE") -> None:
    if not (database and schema and name):
        return
    db, sc, obj = str(database).upper(), str(schema).upper(), str(name).upper()
    normalized_kind = str(kind or "TABLE").upper().replace("_", " ")
    if normalized_kind not in _ALLOWED_KINDS:
        normalized_kind = "TABLE"
    # Fail closed: every object we register for expiry must be project-scoped.
    if not all(_is_safe_identifier(value) for value in (db, sc, obj)):
        return
    if not obj.startswith(project_prefix + "_"):
        logger.warning("retention_object_skipped_unscoped project=%s object=%s.%s.%s", project_prefix, db, sc, obj)
        return
    objects[(db, sc, obj)] = {"database": db, "schema": sc, "name": obj, "kind": normalized_kind}


def record_workspace_activity(state: Any, *, database: str | None = None,
                              registry_path: str | Path | None = None,
                              now: datetime | None = None) -> None:
    """Refresh project last-activity and register only explicitly project-scoped objects."""
    scope = getattr(state, "data_scope", None)
    raw_project = getattr(scope, "project_id", None) or getattr(state, "project_name", None)
    if not raw_project:
        return
    project_id = canonical_identifier(str(raw_project), "PROJECT")
    path = _registry_path(registry_path)
    registry = _read_registry(path)
    previous = registry.get(project_id, {})
    objects = {
        (item.get("database"), item.get("schema"), item.get("name")): dict(item)
        for item in (previous.get("objects", []) or [])
        if isinstance(item, dict)
    }
    database = database or os.getenv("SNOWFLAKE_DATABASE") or os.getenv("SNOWFLAKE_DB")

    for name in (getattr(state, "bronze_table_map", {}) or {}).values():
        _add_project_object(objects, project_id, database, os.getenv("INGESTION_BRONZE_SCHEMA", "BRONZE"), name, "TABLE")
    for name in (getattr(state, "cleaned_table_map", {}) or {}).values():
        _add_project_object(objects, project_id, database, os.getenv("CLEANED_SCHEMA", "CLEANED"), name, "TABLE")
    for name in (getattr(state, "quarantine_table_map", {}) or {}).values():
        _add_project_object(objects, project_id, database, os.getenv("INGESTION_QUARANTINE_SCHEMA", "QUARANTINE"), name, "TABLE")

    mart_plan = getattr(state, "mart_plan", None)
    mart_schema = getattr(mart_plan, "schema_name", None)
    physical_metadata = getattr(state, "physical_model_metadata", None)
    strategy_by_name = {
        str(getattr(item, "object_name", "")).upper(): str(getattr(getattr(item, "strategy", "table"), "value", getattr(item, "strategy", "table"))).upper()
        for item in (getattr(physical_metadata, "objects", []) or [])
    }
    for item in (getattr(mart_plan, "objects", []) or []):
        name = getattr(item, "physical_name", None)
        if not name:
            name = canonical_identifier(project_id + "_" + str(getattr(item, "name", "OBJECT")))
        kind = strategy_by_name.get(str(name).upper(), str(getattr(getattr(item, "object_type", "table"), "value", getattr(item, "object_type", "table"))))
        _add_project_object(objects, project_id, database, mart_schema, name, kind)

    run_ids = set(str(value) for value in (previous.get("run_ids", []) or []) if value)
    correlation_id = getattr(state, "correlation_id", None)
    workflow_run = getattr(state, "workflow_run", None)
    workflow_run_id = getattr(workflow_run, "run_id", None)
    for value in (correlation_id, workflow_run_id):
        if value and re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", str(value)):
            run_ids.add(str(value))

    registry[project_id] = {
        "project_id": project_id,
        "last_activity_at": _iso(now),
        "run_ids": sorted(run_ids),
        "objects": [objects[key] for key in sorted(objects)],
        "workspace_policy_hours": max(1, int(os.getenv("ANALYTIXOS_WORKSPACE_TTL_HOURS", "24"))),
        "retention_policy_enabled": retention_enabled(),
    }
    _write_registry(path, registry)


def _drop_object(connection, project_id: str, item: dict) -> None:
    database, schema, name = (str(item.get(k, "")).upper() for k in ("database", "schema", "name"))
    kind = str(item.get("kind", "TABLE")).upper().replace("_", " ")
    if not all(_is_safe_identifier(value) for value in (database, schema, name)):
        raise ValueError("Unsafe identifier encountered in retention registry")
    if not name.startswith(project_id + "_"):
        raise ValueError(f"Refusing to delete object outside project prefix {project_id}: {name}")
    if kind not in _ALLOWED_KINDS:
        raise ValueError(f"Unsupported object kind in retention registry: {kind}")
    # All Snowflake SQL, including opt-in retention DDL, goes through the common
    # execution gateway. The gateway separately enforces the exact project-prefix
    # authorization for this maintenance-only DROP operation.
    SnowflakeExecutionGateway(connection).drop_project_owned_object(
        database=database,
        schema=schema,
        name=name,
        kind=kind,
        project_id=project_id,
    )


def _delete_local_metadata(project_id: str, run_ids: list[str]) -> list[str]:
    deleted = []
    trace_dir = Path(os.getenv("PLATFORM_TRACE_DIR", "outputs/observability"))
    workflow_dir = Path(os.getenv("WORKFLOW_RUNS_DIR", "outputs/workflow_runs"))
    baseline_dir = Path(os.getenv("SCHEMA_BASELINE_DIR", "outputs/schema_baselines"))
    safe_ids = [value for value in run_ids if re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", str(value))]
    paths = [trace_dir / f"{run_id}.jsonl" for run_id in safe_ids]
    paths.extend(workflow_dir / f"{run_id}.json" for run_id in safe_ids)
    paths.extend([baseline_dir / f"{project_id}.json", baseline_dir / f"{project_id}.history.jsonl"])
    for path in paths:
        try:
            if path.is_file():
                path.unlink()
                deleted.append(str(path))
        except OSError as exc:
            logger.warning("retention_local_delete_failed path=%s error=%s", path, exc)
            raise
    return deleted


def cleanup_expired_workspaces(*, connection=None, registry_path: str | Path | None = None,
                               ttl_hours: int | None = None, now: datetime | None = None,
                               dry_run: bool = True) -> dict:
    """Report expired workspaces by default; drop scoped Snowflake objects only with dry_run=False."""
    path = _registry_path(registry_path)
    registry = _read_registry(path)
    now = now or _utc_now()
    ttl = max(1, int(ttl_hours or os.getenv("ANALYTIXOS_WORKSPACE_TTL_HOURS", "24")))
    report = {"dry_run": dry_run, "ttl_hours": ttl, "expired_workspaces": [], "errors": []}
    for project_id, record in list(registry.items()):
        try:
            last = datetime.fromisoformat(str(record.get("last_activity_at", "")))
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
        except Exception:
            report["errors"].append({"project_id": project_id, "error": "invalid or missing last_activity_at; entry retained"})
            continue
        if now - last < timedelta(hours=ttl):
            continue
        item = {"project_id": project_id, "inactive_hours": round((now - last).total_seconds() / 3600, 2),
                "objects": record.get("objects", []) or [], "local_files": [], "deleted": False}
        report["expired_workspaces"].append(item)
        if dry_run:
            continue
        if connection is None:
            item["error"] = "Snowflake connection required for applied cleanup"
            report["errors"].append({"project_id": project_id, "error": item["error"]})
            continue
        try:
            for object_ref in item["objects"]:
                _drop_object(connection, project_id, object_ref)
            item["local_files"] = _delete_local_metadata(project_id, record.get("run_ids", []) or [])
            item["deleted"] = True
            registry.pop(project_id, None)
        except Exception as exc:
            item["error"] = f"Cleanup incomplete; registry retained for retry: {type(exc).__name__}: {exc}"
            report["errors"].append({"project_id": project_id, "error": item["error"]})
            # Continue trying other expired projects but never discard this entry.
    if not dry_run:
        _write_registry(path, registry)
    return report


def record_cleanup_worker_status(report: dict, *, registry_path: str | Path | None = None) -> None:
    """Persist whether an applied cleanup worker actually ran recently."""
    path = _registry_path(registry_path).parent / "worker_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_run_at": _iso(),
        "applied": not bool(report.get("dry_run", True)),
        "errors": len(report.get("errors", []) or []),
        "expired_workspaces_seen": len(report.get("expired_workspaces", []) or []),
    }
    fd, temp_name = tempfile.mkstemp(prefix=".retention-worker-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def retention_status(*, registry_path: str | Path | None = None, now: datetime | None = None) -> dict:
    """Return an honest UI state; enabled env alone does not prove a worker is scheduled."""
    if not retention_enabled():
        return {"active": False, "state": "not_enabled", "message": "24-hour cleanup is not enabled in this deployment."}
    path = _registry_path(registry_path).parent / "worker_status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
        last_run = datetime.fromisoformat(str(status.get("last_run_at", "")))
        if last_run.tzinfo is None:
            last_run = last_run.replace(tzinfo=timezone.utc)
        age_minutes = ((now or _utc_now()) - last_run).total_seconds() / 60
        recent_successful_run = bool(status.get("applied")) and int(status.get("errors", 0)) == 0 and 0 <= age_minutes <= 130
        if recent_successful_run:
            scheduler_verified = os.getenv("ANALYTIXOS_RETENTION_SCHEDULER_VERIFIED", "0").strip().lower() in {"1", "true", "yes", "on"}
            if not scheduler_verified:
                return {
                    "active": False,
                    "state": "schedule_verification_required",
                    "last_run_at": last_run.isoformat(),
                    "message": "A recent cleanup run succeeded, but the hourly schedule has not been explicitly verified for this deployment. Deletion after 24 hours is not being promised.",
                }
            return {"active": True, "state": "active", "last_run_at": last_run.isoformat(), "message": "The verified scheduled cleanup worker has run successfully within the last two hours."}
    except (OSError, ValueError, TypeError):
        pass
    return {"active": False, "state": "setup_required", "message": "Cleanup is enabled in configuration, but a recent successful applied worker run could not be verified. Schedule the cleanup script hourly with --apply."}
