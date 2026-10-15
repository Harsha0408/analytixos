"""Cost and usage accounting helpers for AnalytixOS.

The governed Snowflake execution gateway records redacted query metadata when
ANALYTIXOS_COST_ACCOUNTING_ENABLED is enabled (on by default). CostTrackingGateway
remains available for external/custom execution gateways. Only query metadata is
persisted; SQL text, bind values, prompts, row values and credentials are excluded.

Only query metadata is persisted. SQL text, bind values, prompts, row values,
and credentials are never stored by this module.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator
from uuid import uuid4

logger = logging.getLogger(__name__)

_ACTIVE_RUN_ID: ContextVar[str | None] = ContextVar("analytixos_cost_run_id", default=None)
_ACTIVE_STAGE: ContextVar[str | None] = ContextVar("analytixos_cost_stage", default=None)
_LEDGER_LOCK = threading.RLock()

_CORTEX_FUNCTION_PATTERN = re.compile(
    r"\b(?:AI_COMPLETE|AI_CLASSIFY|AI_SENTIMENT|SENTIMENT|AI_TRANSLATE|TRANSLATE|"
    r"AI_SUMMARIZE|AI_EXTRACT|AI_EMBED|EMBED_TEXT|AI_FILTER|AI_AGG|AI_PARSE_DOCUMENT)\s*\(",
    re.IGNORECASE,
)
_STATEMENT_PATTERN = re.compile(r"^\s*(?:/\*.*?\*/\s*)*(SELECT|WITH|INSERT|UPDATE|DELETE|MERGE|COPY|CREATE|ALTER|DROP|CALL|SHOW|DESCRIBE|DESC|USE|TRUNCATE)\b", re.IGNORECASE | re.DOTALL)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_run_id(value: object) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("._-")
    return (token or "unknown")[:120]


def _query_id_from_exception(exc: BaseException) -> str | None:
    candidate = getattr(exc, "query_id", None) or getattr(exc, "sfqid", None)
    if candidate:
        return str(candidate)
    # The gateway's fetch error messages include a query ID. Preserve only the ID,
    # never the complete exception string, which could contain SQL or data details.
    match = re.search(r"query_id=([A-Za-z0-9_-]{8,})", str(exc))
    return match.group(1) if match else None


class CostLedger:
    """Append-only JSONL usage ledger with atomic per-run summaries."""

    def __init__(self, path: str | Path | None = None, runs_dir: str | Path | None = None):
        default_path = os.getenv("ANALYTIXOS_COST_LEDGER", "outputs/observability/cost_ledger.jsonl")
        default_runs = os.getenv("PLATFORM_RUNS_DIR", "outputs/runs")
        self.path = Path(path or default_path).expanduser()
        self.runs_dir = Path(runs_dir or default_runs).expanduser()

    def record(self, event: str, *, run_id: str | None = None, **fields: Any) -> dict:
        """Persist a sanitized metadata event; tracking failures never affect analytics."""
        effective_run_id = _safe_run_id(run_id or _ACTIVE_RUN_ID.get())
        allowed = {
            "stage", "query_id", "operation", "statement_type", "status", "duration_ms",
            "rowcount", "warehouse_name", "model", "prompt_tokens", "completion_tokens",
            "total_tokens", "credits", "component", "currency", "amount", "details",
            "timestamp_start", "timestamp_end", "reconciliation_status", "query_count",
        }
        payload = {key: value for key, value in fields.items() if key in allowed}
        record = {
            "schema_version": 1,
            "event_id": uuid4().hex,
            "timestamp": _utc_now(),
            "run_id": effective_run_id,
            "event": str(event),
            **payload,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _LEDGER_LOCK:
                # O_APPEND keeps independent writes contiguous on normal local filesystems.
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, default=str, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
            return record
        except Exception as exc:  # cost telemetry must never break product execution
            logger.warning("cost_ledger_write_failed event=%s run_id=%s error=%s", event, effective_run_id, type(exc).__name__)
            return record

    def read_events(self, run_id: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        target = _safe_run_id(run_id) if run_id is not None else None
        events = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("cost_ledger_invalid_json line=%s", line_number)
                    continue
                if isinstance(event, dict) and (target is None or event.get("run_id") == target):
                    events.append(event)
        return events

    def write_run_summary(self, run_id: str, summary: dict) -> Path | None:
        """Write a summary under the existing run bundle without changing run.json."""
        safe_run_id = _safe_run_id(run_id)
        try:
            root = (self.runs_dir / safe_run_id).resolve()
            root.relative_to(self.runs_dir.resolve())
            root.mkdir(parents=True, exist_ok=True)
            target = root / "cost.json"
            temp = target.with_suffix(".json.tmp")
            temp.write_text(json.dumps(summary, default=str, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, target)
            return target
        except Exception as exc:
            logger.warning("cost_summary_write_failed run_id=%s error=%s", safe_run_id, type(exc).__name__)
            return None

    def query_events(self, run_id: str) -> list[dict]:
        return [event for event in self.read_events(run_id) if event.get("event") == "query_observed"]

    def summarize(self, run_id: str, *, credit_price_usd: float | None = None,
                  warehouse_credits_per_hour: float | None = None) -> dict:
        events = self.read_events(run_id)
        query_events = [event for event in events if event.get("event") == "query_observed"]
        query_ids = sorted({str(event["query_id"]) for event in query_events if event.get("query_id")})
        cortex_query_ids = sorted({
            str(event["query_id"]) for event in query_events
            if event.get("query_id") and event.get("operation") == "cortex_ai"
        })
        durations_ms = [max(0.0, float(event.get("duration_ms") or 0.0)) for event in query_events]
        seconds = sum(durations_ms) / 1000.0
        estimated_credits = None
        estimated_compute_usd = None
        if warehouse_credits_per_hour is not None and warehouse_credits_per_hour >= 0:
            estimated_credits = (seconds / 3600.0) * float(warehouse_credits_per_hour)
            if credit_price_usd is not None and credit_price_usd >= 0:
                estimated_compute_usd = estimated_credits * float(credit_price_usd)
        reconciliation_events = [event for event in events if event.get("event") == "cost_reconciled"]
        latest_reconciliation = reconciliation_events[-1] if reconciliation_events else None
        stage_breakdown: dict[str, dict[str, Any]] = {}
        for event in query_events:
            stage = str(event.get("stage") or "unassigned")
            bucket = stage_breakdown.setdefault(stage, {
                "query_count": 0, "successful_queries": 0, "failed_queries": 0,
                "duration_ms": 0.0, "query_ids": [], "cortex_queries": 0,
            })
            bucket["query_count"] += 1
            bucket["successful_queries"] += int(event.get("status") == "success")
            bucket["failed_queries"] += int(event.get("status") == "failed")
            bucket["duration_ms"] += max(0.0, float(event.get("duration_ms") or 0.0))
            if event.get("query_id"):
                bucket["query_ids"].append(str(event["query_id"]))
            if event.get("operation") == "cortex_ai":
                bucket["cortex_queries"] += 1
        for bucket in stage_breakdown.values():
            bucket["duration_ms"] = round(bucket["duration_ms"], 3)
            bucket["query_ids"] = sorted(set(bucket["query_ids"]))
        token_events = [event for event in events if event.get("event") == "cortex_usage_observed"]
        observed_tokens = {
            "prompt_tokens": sum(int(event.get("prompt_tokens") or 0) for event in token_events),
            "completion_tokens": sum(int(event.get("completion_tokens") or 0) for event in token_events),
            "total_tokens": sum(int(event.get("total_tokens") or 0) for event in token_events),
            "events_with_usage": len(token_events),
            "status": "observed" if token_events else "not_observed",
        }
        reconciliation_status = latest_reconciliation.get("reconciliation_status") if latest_reconciliation else "not_reconciled"
        summary = {
            "schema_version": 1,
            "run_id": _safe_run_id(run_id),
            "generated_at": _utc_now(),
            "tracking_mode": "opt_in_gateway_observer",
            "query_count": len(query_events),
            "successful_query_count": sum(event.get("status") == "success" for event in query_events),
            "failed_query_count": sum(event.get("status") == "failed" for event in query_events),
            "query_ids": query_ids,
            "query_events_without_query_id": sum(1 for event in query_events if not event.get("query_id")),
            "cortex_query_ids": cortex_query_ids,
            "cortex_query_count": len(cortex_query_ids),
            "cortex_token_usage": observed_tokens,
            "stage_breakdown": stage_breakdown,
            "query_duration_ms_sum": round(sum(durations_ms), 3),
            "estimated_warehouse_compute_credits": estimated_credits,
            "estimated_warehouse_compute_cost_usd": estimated_compute_usd,
            "estimate_method": (
                "rough estimate: summed query wall time x configured warehouse credits/hour; excludes warehouse startup/idle, Cortex, storage, transfer, and app hosting"
                if estimated_credits is not None else None
            ),
            "actual_cost": latest_reconciliation.get("details") if latest_reconciliation else None,
            "reconciliation_status": reconciliation_status,
            "unreconciled_cost": {
                "status": "reconciled" if latest_reconciliation and reconciliation_status in {"reconciled", "complete", "success"} else "unreconciled",
                "actual_amount": latest_reconciliation.get("amount") if latest_reconciliation else None,
                "currency": latest_reconciliation.get("currency") if latest_reconciliation else None,
                "message": (
                    "Actual billing data was attached by the reconciliation step."
                    if latest_reconciliation and reconciliation_status in {"reconciled", "complete", "success"}
                    else "Actual billed cost has not been reconciled. Query-duration estimates are not billed charges; missing costs are not treated as zero."
                ),
            },
            "limitations": [
                "Only queries passing through CostTrackingGateway are recorded.",
                "Query wall time is a rough estimate, not billed warehouse credits.",
                "Snowflake account usage views can be delayed; missing records are not assumed to cost zero.",
                "Storage, data transfer, shared idle compute, and application hosting are not included unless separately allocated.",
            ],
        }
        self.write_run_summary(run_id, summary)
        return summary


@contextmanager
def cost_run_context(run_id: str, *, ledger: CostLedger | None = None) -> Iterator[None]:
    """Set the active run ID for any CostTrackingGateway instances in this context."""
    active_ledger = ledger or CostLedger()
    safe_id = _safe_run_id(run_id)
    token = _ACTIVE_RUN_ID.set(safe_id)
    started = time.perf_counter()
    active_ledger.record("run_started", run_id=safe_id)
    status = "completed"
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    finally:
        active_ledger.record(
            "run_finished", run_id=safe_id, status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
        )
        _ACTIVE_RUN_ID.reset(token)


@contextmanager
def cost_stage_context(stage: str) -> Iterator[None]:
    """Attach a stage label to query events inside this context."""
    token = _ACTIVE_STAGE.set(str(stage or "unknown")[:120])
    try:
        yield
    finally:
        _ACTIVE_STAGE.reset(token)


class CostTrackingGateway:
    """Transparent, opt-in observer wrapper for an existing gateway.

    Pass an existing SnowflakeExecutionGateway to this class at a dependency
    injection boundary. It delegates every call unchanged and never changes SQL,
    parameters, return values, allowlists, or exception behavior.
    """

    def __init__(self, gateway: Any, *, ledger: CostLedger | None = None, run_id: str | None = None, stage: str | None = None):
        if gateway is None:
            raise ValueError("CostTrackingGateway requires an existing gateway")
        self._gateway = gateway
        self.ledger = ledger or CostLedger()
        self.run_id = _safe_run_id(run_id) if run_id else None
        self.stage = str(stage) if stage else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gateway, name)

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        # Inspect only in memory. Never persist SQL or bind values.
        statement_match = _STATEMENT_PATTERN.search(str(sql or ""))
        statement_type = statement_match.group(1).upper() if statement_match else "OTHER"
        operation = "cortex_ai" if _CORTEX_FUNCTION_PATTERN.search(str(sql or "")) else "sql"
        run_id = self.run_id or _ACTIVE_RUN_ID.get()
        stage = self.stage or _ACTIVE_STAGE.get() or "unassigned"
        result = None
        status = "success"
        error: BaseException | None = None
        try:
            result = self._gateway.execute(sql, *args, **kwargs)
            return result
        except BaseException as exc:
            status = "failed"
            error = exc
            raise
        finally:
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            query_id = getattr(result, "query_id", None) if result is not None else _query_id_from_exception(error) if error else None
            rowcount = getattr(result, "rowcount", None) if result is not None else None
            self.ledger.record(
                "query_observed", run_id=run_id,
                stage=stage, query_id=str(query_id) if query_id else None,
                operation=operation, statement_type=statement_type, status=status,
                duration_ms=getattr(result, "duration_ms", elapsed) if result is not None else elapsed,
                rowcount=rowcount,
            )


def record_cortex_usage(*, run_id: str | None = None, query_id: str | None = None,
                        stage: str | None = None, model: str | None = None,
                        prompt_tokens: int | None = None,
                        completion_tokens: int | None = None, total_tokens: int | None = None,
                        ledger: CostLedger | None = None) -> dict:
    """Record token usage when a caller already has structured usage metadata."""
    return (ledger or CostLedger()).record(
        "cortex_usage_observed", run_id=run_id, query_id=query_id, stage=stage,
        model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        total_tokens=total_tokens, operation="cortex_ai",
    )


