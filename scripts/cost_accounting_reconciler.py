"""Read-only Snowflake account-usage reconciliation for the cost-ledger CLI.

Kept under scripts/ intentionally: the application package maintains its
centralized SQL execution boundary. This operator-only utility queries metadata
views on a separate, explicitly configured usage connection and never submits
customer analytics SQL.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from typing import Any

from app.services.observability.cost_accounting import CostLedger, _safe_run_id, _utc_now

logger = logging.getLogger(__name__)


def reconcile_run_cost(connection: Any, run_id: str, *, ledger: CostLedger | None = None,
                       credit_price_usd: float | None = None, min_reconciliation_age_hours: float = 4.0) -> dict:
    """Reconcile tracked query IDs with Snowflake ACCOUNT_USAGE attribution views.

    Snowflake usage history is delayed; missing usage is never treated as zero.
    """
    active_ledger = ledger or CostLedger()
    query_events = active_ledger.query_events(run_id)
    query_ids = sorted({str(event["query_id"]) for event in query_events if event.get("query_id")})
    events_without_query_id = sum(1 for event in query_events if not event.get("query_id"))
    cortex_ids = sorted({
        str(event["query_id"]) for event in query_events
        if event.get("query_id") and event.get("operation") == "cortex_ai"
    })
    if not query_ids:
        summary = {
            "run_id": _safe_run_id(run_id), "generated_at": _utc_now(),
            "reconciliation_status": "no_tracked_query_ids",
            "query_ids_requested": 0, "query_events_without_query_id": events_without_query_id,
            "warehouse_query_ids_matched": 0,
            "cortex_query_ids_expected": len(cortex_ids), "cortex_query_ids_matched": 0,
            "warehouse_compute_credits": None, "query_acceleration_credits": None,
            "cortex_ai_credits": None, "total_snowflake_credits": None,
            "credit_price_usd": credit_price_usd, "total_snowflake_cost_usd": None,
            "note": "No query IDs were recorded. Add the opt-in CostTrackingGateway at the gateway injection boundary and rerun.",
        }
        active_ledger.record("cost_reconciled", run_id=run_id, reconciliation_status=summary["reconciliation_status"], details=summary)
        active_ledger.write_run_summary(run_id, active_ledger.summarize(run_id, credit_price_usd=credit_price_usd))
        return summary

    warehouse: dict[str, dict[str, float | None]] = {}
    cortex: dict[str, float | None] = {}
    cursor = connection.cursor()
    try:
        # Chunk large runs to keep bind counts and SQL size bounded.
        for offset in range(0, len(query_ids), 500):
            batch = query_ids[offset:offset + 500]
            placeholders = ",".join(["%s"] * len(batch))
            cursor.execute(
                f"""SELECT QUERY_ID,
                           SUM(COALESCE(CREDITS_ATTRIBUTED_COMPUTE, 0)) AS COMPUTE_CREDITS,
                           SUM(COALESCE(CREDITS_USED_QUERY_ACCELERATION, 0)) AS QAS_CREDITS
                    FROM SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY
                    WHERE QUERY_ID IN ({placeholders})
                    GROUP BY QUERY_ID""",
                tuple(batch),
            )
            rows = cursor.fetchall() or []
            warehouse.update({
                str(row[0]): {
                    # NULL compute attribution can mean an Adaptive Warehouse or
                    # unavailable per-query attribution. Never coerce it to zero.
                    "compute": float(row[1]) if row[1] is not None else None,
                    # Snowflake documents NULL QAS credits for non-accelerated queries.
                    "qas": float(row[2]) if row[2] is not None else 0.0,
                }
                for row in rows
            })
        for offset in range(0, len(cortex_ids), 500):
            batch = cortex_ids[offset:offset + 500]
            placeholders = ",".join(["%s"] * len(batch))
            cursor.execute(
                f"""SELECT QUERY_ID, SUM(COALESCE(CREDITS, 0)) AS CORTEX_CREDITS
                    FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY
                    WHERE QUERY_ID IN ({placeholders})
                    GROUP BY QUERY_ID""",
                tuple(batch),
            )
            rows = cursor.fetchall() or []
            cortex.update({str(row[0]): float(row[1]) if row[1] is not None else None for row in rows})
    finally:
        close = getattr(cursor, "close", None)
        if callable(close):
            close()

    compute_credits = sum(value["compute"] or 0.0 for value in warehouse.values())
    qas_credits = sum(value["qas"] or 0.0 for value in warehouse.values())
    cortex_credits = sum(value or 0.0 for value in cortex.values())
    missing_warehouse = sorted(set(query_ids) - set(warehouse))
    missing_cortex = sorted(set(cortex_ids) - set(cortex))
    unknown_compute = sorted(query_id for query_id, value in warehouse.items() if value["compute"] is None)
    unknown_cortex = sorted(query_id for query_id, value in cortex.items() if value is None)
    latest_event_time = max((event.get("timestamp") or "" for event in query_events), default="")
    try:
        event_time = datetime.fromisoformat(latest_event_time.replace("Z", "+00:00"))
        age_hours = max(0.0, (datetime.now(timezone.utc) - event_time.astimezone(timezone.utc)).total_seconds() / 3600)
    except (ValueError, TypeError):
        age_hours = 0.0
    # A missing query ID can never be repaired by waiting for ACCOUNT_USAGE;
    # the application did not capture an authoritative ID for that event.
    missing_usage = bool(missing_warehouse or missing_cortex)
    unknown_usage = bool(unknown_compute or unknown_cortex)
    if events_without_query_id or unknown_usage:
        reconciliation_status = "partial_or_unavailable_attribution"
    elif missing_usage and age_hours < max(0.0, float(min_reconciliation_age_hours)):
        reconciliation_status = "pending_usage_data"
    elif missing_usage:
        reconciliation_status = "partial_or_unavailable_attribution"
    else:
        reconciliation_status = "reconciled"
    total_credits = compute_credits + qas_credits + cortex_credits if reconciliation_status == "reconciled" else None
    cost_usd = total_credits * float(credit_price_usd) if total_credits is not None and credit_price_usd is not None else None
    summary = {
        "run_id": _safe_run_id(run_id), "generated_at": _utc_now(),
        "reconciliation_status": reconciliation_status,
        "query_ids_requested": len(query_ids), "query_events_without_query_id": events_without_query_id,
        "warehouse_query_ids_matched": len(warehouse),
        "missing_warehouse_query_ids": missing_warehouse,
        "unknown_compute_attribution_query_ids": unknown_compute,
        "cortex_query_ids_expected": len(cortex_ids), "cortex_query_ids_matched": len(cortex),
        "missing_cortex_query_ids": missing_cortex,
        "unknown_cortex_credit_query_ids": unknown_cortex,
        "warehouse_compute_credits": round(compute_credits, 8) if not unknown_compute else None,
        "query_acceleration_credits": round(qas_credits, 8),
        "cortex_ai_credits": round(cortex_credits, 8) if not missing_cortex and not unknown_cortex else None,
        "total_snowflake_credits": round(total_credits, 8) if total_credits is not None else None,
        "credit_price_usd": credit_price_usd,
        "total_snowflake_cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
        "age_hours_at_reconciliation": round(age_hours, 3),
        "note": "USD uses the caller-supplied account-specific credit rate; storage, transfer, idle warehouse and app hosting are excluded. Missing IDs or NULL attribution values prevent a complete cost from being reported.",
    }
    active_ledger.record("cost_reconciled", run_id=run_id, reconciliation_status=reconciliation_status, details=summary)
    active_ledger.write_run_summary(run_id, active_ledger.summarize(run_id, credit_price_usd=credit_price_usd))
    try:
        root = active_ledger.runs_dir / _safe_run_id(run_id)
        root.mkdir(parents=True, exist_ok=True)
        target = root / "cost_reconciliation.json"
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, target)
    except Exception as exc:
        logger.warning("cost_reconciliation_artifact_write_failed run_id=%s error=%s", run_id, type(exc).__name__)
    return summary
