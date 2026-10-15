"""Thread-safe run progress and cancellation primitives for workflow execution.

Progress files contain only status/stage metadata and timing, never SQL, prompts,
credentials, or returned business rows. Cursor cancellation is best effort and
uses the Snowflake driver's native cancel method when available.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Iterator, Any

_ACTIVE_RUN_ID: ContextVar[str | None] = ContextVar("analytixos_active_run_id", default=None)
_ACTIVE_STAGE: ContextVar[str] = ContextVar("analytixos_active_stage", default="unassigned")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe(value: object) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("._-")
    return (token or "unknown")[:120]


class RunCancellationRequested(RuntimeError):
    """Raised at a safe boundary after a run has been cancelled."""


@dataclass
class _RunRecord:
    run_id: str
    started_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    status: str = "running"
    stage: str = "starting"
    progress: float = 0.0
    cancelled: bool = False
    active_cursor: Any = None
    events: list[dict] = field(default_factory=list)


class RunControlRegistry:
    """Process-local coordination with append-only metadata for inspection."""

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory or os.getenv("ANALYTIXOS_PROGRESS_DIR", "outputs/observability/progress")).expanduser()
        self._lock = threading.RLock()
        self._runs: dict[str, _RunRecord] = {}

    def _event_path(self, run_id: str) -> Path:
        return self.directory / f"{_safe(run_id)}.jsonl"

    def record(self, run_id: str, *, status: str | None = None, stage: str | None = None,
               progress: float | None = None, query_id: str | None = None,
               duration_ms: float | None = None, error_type: str | None = None) -> dict:
        run_id = _safe(run_id)
        with self._lock:
            record = self._runs.setdefault(run_id, _RunRecord(run_id=run_id))
            if record.cancelled and status not in {"cancelled", "failed"}:
                status = "cancelled"
            if status:
                record.status = str(status)
            if stage:
                record.stage = str(stage)[:120]
            if progress is not None:
                new_progress = max(0.0, min(1.0, float(progress)))
                # Progress is monotonic for a run even if a bounded repair loop
                # revisits an earlier stage. A retry is visible in stage events.
                record.progress = max(record.progress, new_progress)
            record.updated_at = _now()
            event = {
                "schema_version": 1,
                "timestamp": record.updated_at,
                "run_id": run_id,
                "status": record.status,
                "stage": record.stage,
                "progress": record.progress,
            }
            if query_id:
                event["query_id"] = str(query_id)[:128]
            if duration_ms is not None:
                event["duration_ms"] = max(0.0, float(duration_ms))
            if error_type:
                event["error_type"] = str(error_type)[:100]
            record.events.append(event)
            if len(record.events) > 100:
                record.events[:] = record.events[-100:]
            try:
                path = self._event_path(run_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, separators=(",", ":")) + "\n")
            except OSError:
                # Observability must never block analytics execution.
                pass
            return dict(event)

    def register_cursor(self, run_id: str, cursor: Any) -> None:
        run_id = _safe(run_id)
        with self._lock:
            record = self._runs.setdefault(run_id, _RunRecord(run_id=run_id))
            if record.cancelled:
                raise RunCancellationRequested("This analysis was cancelled before the query started.")
            record.active_cursor = cursor
            record.updated_at = _now()

    def unregister_cursor(self, run_id: str, cursor: Any) -> None:
        with self._lock:
            record = self._runs.get(_safe(run_id))
            if record and record.active_cursor is cursor:
                record.active_cursor = None
                record.updated_at = _now()

    def check_cancelled(self, run_id: str | None) -> None:
        if not run_id:
            return
        with self._lock:
            record = self._runs.get(_safe(run_id))
            if record and record.cancelled:
                raise RunCancellationRequested("This analysis was cancelled by the user.")

    def cancel(self, run_id: str) -> dict:
        run_id = _safe(run_id)
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                return {"accepted": False, "status": "not_active", "message": "No active analysis was found for this run."}
            if record.status not in {"running", "query_running", "query_completed", "query_failed", "cancelling"}:
                return {"accepted": False, "status": record.status, "message": "This analysis is no longer running."}
            record.cancelled = True
            record.status = "cancelling"
            record.updated_at = _now()
            cursor = record.active_cursor
        cancelled_query = False
        if cursor is not None:
            cancel_method = getattr(cursor, "cancel", None)
            if callable(cancel_method):
                try:
                    cancel_method()
                    cancelled_query = True
                except Exception:
                    # Checkpoints still observe cancellation after the query returns.
                    pass
        event = self.record(run_id, status="cancelling", stage="cancellation_requested")
        return {"accepted": True, "status": "cancelling", "query_cancel_requested": cancelled_query, "event": event}

    def snapshot(self, run_id: str) -> dict | None:
        with self._lock:
            record = self._runs.get(_safe(run_id))
            if record is None:
                path = self._event_path(run_id)
                if not path.exists():
                    return None
                last = None
                try:
                    with path.open("r", encoding="utf-8") as handle:
                        for line in handle:
                            try:
                                last = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                except OSError:
                    return None
                if not last:
                    return None
                return {**last, "active": last.get("status") in {"running", "query_running", "query_completed", "query_failed", "cancelling"}, "cancelled": last.get("status") in {"cancelled", "cancelling"}}
            return {
                "run_id": record.run_id,
                "started_at": record.started_at,
                "updated_at": record.updated_at,
                "status": record.status,
                "stage": record.stage,
                "progress": record.progress,
                "active": record.status in {"running", "query_running", "query_completed", "query_failed", "cancelling"},
                "cancelled": record.cancelled,
                "recent_events": list(record.events[-10:]),
            }


RUN_CONTROL = RunControlRegistry()


def current_run_id() -> str | None:
    return _ACTIVE_RUN_ID.get()


def current_stage() -> str:
    return _ACTIVE_STAGE.get()


@contextmanager
def run_control_context(run_id: str) -> Iterator[None]:
    safe_id = _safe(run_id)
    token = _ACTIVE_RUN_ID.set(safe_id)
    RUN_CONTROL.record(safe_id, status="running", stage="starting", progress=0.0)
    try:
        yield
        RUN_CONTROL.check_cancelled(safe_id)
        snapshot = RUN_CONTROL.snapshot(safe_id) or {}
        current_status = str(snapshot.get("status", "running")).casefold()
        # Runtime callers can record a workflow's real terminal state before
        # leaving this context. Never replace failed/approval/cancelled with a
        # misleading completed event; generic contexts still auto-complete.
        if current_status in {"running", "query_running", "query_completed", "query_failed"}:
            RUN_CONTROL.record(safe_id, status="completed", stage="complete", progress=1.0)
    except RunCancellationRequested:
        RUN_CONTROL.record(safe_id, status="cancelled", stage=current_stage())
        raise
    except BaseException as exc:
        RUN_CONTROL.record(safe_id, status="failed", stage=current_stage(), error_type=type(exc).__name__)
        raise
    finally:
        _ACTIVE_RUN_ID.reset(token)


@contextmanager
def run_stage_context(stage: str, *, progress: float | None = None) -> Iterator[None]:
    stage_name = _safe(stage)
    run_id = current_run_id()
    token = _ACTIVE_STAGE.set(stage_name)
    if run_id:
        RUN_CONTROL.check_cancelled(run_id)
        RUN_CONTROL.record(run_id, status="running", stage=stage_name, progress=progress)
    try:
        yield
        if run_id:
            RUN_CONTROL.check_cancelled(run_id)
            RUN_CONTROL.record(run_id, status="running", stage=f"{stage_name}_complete", progress=progress)
    finally:
        _ACTIVE_STAGE.reset(token)
