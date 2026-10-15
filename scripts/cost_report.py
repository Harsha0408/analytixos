#!/usr/bin/env python3
"""Summarize AnalytixOS cost-ledger events for one run or all tracked runs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.observability.cost_accounting import CostLedger  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Run identifier; omit to list all runs found in the ledger")
    parser.add_argument("--ledger", default=os.getenv("ANALYTIXOS_COST_LEDGER", "outputs/observability/cost_ledger.jsonl"))
    parser.add_argument("--credit-price-usd", type=float, default=(float(os.environ["SNOWFLAKE_CREDIT_PRICE_USD"]) if os.getenv("SNOWFLAKE_CREDIT_PRICE_USD") else None), help="Your negotiated USD per Snowflake credit; do not use a generic assumed rate")
    parser.add_argument("--warehouse-credits-per-hour", type=float, default=(float(os.environ["ANALYTIXOS_EST_WAREHOUSE_CREDITS_PER_HOUR"]) if os.getenv("ANALYTIXOS_EST_WAREHOUSE_CREDITS_PER_HOUR") else None), help="Optional rough estimate input; set to the actual warehouse size/rate")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()
    ledger = CostLedger(path=args.ledger)
    events = ledger.read_events(args.run_id)
    if not events:
        print(f"No cost-ledger events found at {args.ledger!r}. This is an additive opt-in module; query events appear after a tracked gateway is used.", file=sys.stderr)
        return 2
    run_ids = sorted({event.get("run_id", "unknown") for event in events})
    reports = [ledger.summarize(run_id, credit_price_usd=args.credit_price_usd,
                                warehouse_credits_per_hour=args.warehouse_credits_per_hour) for run_id in run_ids]
    if args.json:
        print(json.dumps(reports[0] if args.run_id else reports, indent=2, ensure_ascii=False))
        return 0
    for report in reports:
        print(f"Run: {report['run_id']}")
        print(f"  Tracked queries: {report['query_count']} (success={report['successful_query_count']}, failed={report['failed_query_count']})")
        print(f"  Distinct query IDs: {len(report['query_ids'])}; Cortex candidates: {len(report['cortex_query_ids'])}")
        print(f"  Total query wall time: {report['query_duration_ms_sum']:.1f} ms")
        print(f"  Reconciliation: {report['reconciliation_status']}")
        if report["estimated_warehouse_compute_credits"] is not None:
            print(f"  Rough warehouse compute estimate: {report['estimated_warehouse_compute_credits']:.6f} credits")
            if report["estimated_warehouse_compute_cost_usd"] is not None:
                print(f"  Rough warehouse compute estimate: ${report['estimated_warehouse_compute_cost_usd']:.6f} USD")
        actual = report.get("actual_cost")
        if actual:
            print(f"  Actual Snowflake cost: {actual.get('total_snowflake_credits')} credits; ${actual.get('total_snowflake_cost_usd')} USD")
        print("  Note: estimates exclude or may omit Cortex, idle compute, storage, transfer, and app hosting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
