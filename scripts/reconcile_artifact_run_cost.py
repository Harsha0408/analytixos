#!/usr/bin/env python3
"""Retroactively reconcile query IDs in an existing AnalytixOS run bundle.

This script is read-only against Snowflake. It does not set query tags, change
warehouse/session state, replay queries, or store query text. It writes only
outputs/runs/<run_id>/cost.json and a sanitized usage-input snapshot alongside it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config.settings import load_config  # noqa: E402
from app.services.snowflake_connection import SnowflakeConnectionFactory  # noqa: E402
from scripts.build_run_cost import build_cost, query_ids_from_events, read_json, read_jsonl  # noqa: E402


def _utc_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _fetch_dicts(cursor) -> list[dict[str, Any]]:
    rows = cursor.fetchall()
    columns = [d[0].upper() for d in (cursor.description or [])]
    return [dict(zip(columns, row)) for row in rows]


def _in_query(ids: list[str]) -> tuple[str, tuple[str, ...]]:
    placeholders = ", ".join(["%s"] * len(ids))
    return placeholders, tuple(ids)


def _query_history_candidates(connection, run: dict[str, Any], user: str | None,
                              warehouse: str | None) -> list[dict[str, Any]]:
    if not user and not warehouse:
        return []
    start = _utc_time(str(run.get("started_at"))).isoformat()
    finish_raw = run.get("finished_at") or run.get("updated_at")
    if not finish_raw:
        raise ValueError("run.json has no finished_at or updated_at timestamp")
    finish = _utc_time(str(finish_raw)).isoformat()
    predicates = []
    params: list[Any] = [start, finish]
    if user:
        predicates.append("USER_NAME = %s")
        params.append(user)
    if warehouse:
        predicates.append("WAREHOUSE_NAME = %s")
        params.append(warehouse)
    where = " AND ".join(predicates) or "1=1"
    sql = f"""
        SELECT QUERY_ID, START_TIME, END_TIME, USER_NAME, ROLE_NAME,
               WAREHOUSE_NAME, EXECUTION_STATUS, TOTAL_ELAPSED_TIME,
               QUERY_TAG, QUERY_TYPE
        FROM TABLE(INFORMATION_SCHEMA.QUERY_HISTORY(
            END_TIME_RANGE_START => TO_TIMESTAMP_TZ(%s),
            END_TIME_RANGE_END => TO_TIMESTAMP_TZ(%s),
            RESULT_LIMIT => 10000
        ))
        WHERE {where}
        ORDER BY START_TIME
    """
    cur = connection.cursor()
    try:
        cur.execute(sql, tuple(params))
        return _fetch_dicts(cur)
    finally:
        cur.close()


def _fetch_attribution(connection, query_ids: list[str]) -> list[dict[str, Any]]:
    if not query_ids:
        return []
    placeholders, params = _in_query(query_ids)
    sql = f"""
        SELECT QUERY_ID, WAREHOUSE_NAME, CREDITS_ATTRIBUTED_COMPUTE,
               CREDITS_USED_QUERY_ACCELERATION
        FROM SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY
        WHERE QUERY_ID IN ({placeholders})
    """
    cur = connection.cursor()
    try:
        cur.execute(sql, params)
        return _fetch_dicts(cur)
    finally:
        cur.close()


def _fetch_cortex(connection, query_ids: list[str]) -> list[dict[str, Any]]:
    if not query_ids:
        return []
    placeholders, params = _in_query(query_ids)
    sql = f"""
        SELECT QUERY_ID, FUNCTION_NAME, MODEL_NAME, SUM(CREDITS) AS CORTEX_AI_CREDITS
        FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY
        WHERE QUERY_ID IN ({placeholders})
        GROUP BY QUERY_ID, FUNCTION_NAME, MODEL_NAME
    """
    cur = connection.cursor()
    try:
        cur.execute(sql, params)
        return _fetch_dicts(cur)
    finally:
        cur.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Existing run ID under outputs/runs")
    parser.add_argument("--runs-dir", type=Path, default=Path(os.getenv("PLATFORM_RUNS_DIR", "outputs/runs")))
    parser.add_argument("--user", default=os.getenv("SNOWFLAKE_COST_USER"), help="Optional service user for run-window query discovery")
    parser.add_argument("--warehouse", default=os.getenv("SNOWFLAKE_COST_WAREHOUSE"), help="Optional warehouse for run-window query discovery")
    parser.add_argument("--session-id", default=os.getenv("ANALYTIXOS_SESSION_ID"), help="Optional session ID to group this run with follow-up Ask Your Data runs")
    parser.add_argument("--include-window-candidates", action="store_true", help="Include every query found for the selected user/warehouse within run time; may include concurrent unrelated queries")
    parser.add_argument("--credit-price-usd", type=float, default=(float(os.environ["SNOWFLAKE_CREDIT_PRICE_USD"]) if os.getenv("SNOWFLAKE_CREDIT_PRICE_USD") else None), help="Actual account-specific USD per Snowflake credit")
    parser.add_argument("--output", type=Path, help="Optional output path; default is <run-dir>/cost.json")
    args = parser.parse_args()

    run_dir = args.runs_dir / args.run_id
    try:
        run = read_json(run_dir / "run.json")
        events = read_jsonl(run_dir / "events.jsonl")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR reading run artifacts: {exc}", file=sys.stderr)
        return 2
    if str(run.get("run_id")) != args.run_id:
        print(f"ERROR: run.json ID {run.get('run_id')!r} does not match {args.run_id!r}", file=sys.stderr)
        return 2

    known_ids = sorted(query_ids_from_events(events))
    if not known_ids:
        print("No query IDs found in events.jsonl. This run cannot be reconciled by query ID from these artifacts.", file=sys.stderr)
        return 2

    usage_file = run_dir / "cost_usage_reconciliation.json"
    connection = None
    try:
        connection = SnowflakeConnectionFactory(load_config().snowflake).connect()
        history_candidates = _query_history_candidates(connection, run, args.user, args.warehouse)
        candidate_ids = sorted({str(row["QUERY_ID"]) for row in history_candidates if row.get("QUERY_ID")})
        if args.include_window_candidates:
            if not (args.user or args.warehouse):
                raise ValueError("--include-window-candidates requires --user and/or --warehouse to scope the history")
            query_ids = sorted(set(known_ids) | set(candidate_ids))
        else:
            query_ids = known_ids

        wh_records = _fetch_attribution(connection, query_ids)
        cortex_records = _fetch_cortex(connection, query_ids)
        usage = {
            "session_id": args.session_id,
            "currency": "USD",
            "warehouse_attribution_status": "measured" if wh_records else "no_rows_returned",
            "cortex_usage_status": "partial" if cortex_records else "no_rows_returned",
            "query_coverage_exhaustive": False,
            "query_history_records": history_candidates if args.include_window_candidates else [],
            "query_attribution_records": wh_records,
            "cortex_usage_records": cortex_records,
            "reconciled_at": datetime.now(timezone.utc).isoformat(),
            "credit_price_usd": args.credit_price_usd,
            "notes": [
                f"Query IDs explicitly present in run events: {len(known_ids)}.",
                f"Query-history candidates found in the requested run window/user/warehouse filters: {len(candidate_ids)}.",
                "Window candidates are not included unless --include-window-candidates is set.",
                "Window-based attribution can include unrelated concurrent queries; use a dedicated service user/warehouse or query tags for exact isolation.",
                "No query text or result data is persisted.",
                "A missing ACCOUNT_USAGE row is pending/unavailable, not zero cost.",
            ],
        }
        # Keep a sanitized audit of returned usage data so reports can be refreshed later.
        usage_file.write_text(json.dumps(usage, indent=2, default=_as_jsonable), encoding="utf-8")
        report = build_cost(run_dir, usage_file, args.output, args.credit_price_usd)
        print(f"Cost report updated: {args.output or run_dir / 'cost.json'}")
        print(f"Run: {args.run_id}")
        print(f"Explicit query IDs: {len(known_ids)}")
        print(f"Window history candidates: {len(candidate_ids)}")
        print(f"IDs included in report: {len(report['queries'])}")
        print(f"Measured Cortex credits: {report['costs']['cortex_ai_credits_measured']}")
        print(f"Warehouse compute credits: {report['costs']['warehouse_compute_credits']}")
        print(f"Total USD cost: {report['costs']['total_cost_usd']}")
        print(f"Cost status: {report['cost_status']}")
        if not args.include_window_candidates:
            print("NOTE: report includes only query IDs explicitly found in event logs; rerun with scoped --user/--warehouse and --include-window-candidates to broaden retrospective coverage.")
        return 0
    except Exception as exc:
        print(f"ERROR during reconciliation: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    finally:
        if connection is not None:
            close = getattr(connection, "close", None)
            if callable(close):
                close()

if __name__ == "__main__":
    raise SystemExit(main())
