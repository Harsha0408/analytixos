#!/usr/bin/env python3
"""Reconcile tracked query IDs to Snowflake account usage for a single run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config.settings import load_config  # noqa: E402
from app.services.observability.cost_accounting import CostLedger  # noqa: E402
from scripts.cost_accounting_reconciler import reconcile_run_cost  # noqa: E402
from app.services.snowflake_connection import SnowflakeConnectionFactory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ledger", default=os.getenv("ANALYTIXOS_COST_LEDGER", "outputs/observability/cost_ledger.jsonl"))
    parser.add_argument("--credit-price-usd", type=float, default=(float(os.environ["SNOWFLAKE_CREDIT_PRICE_USD"]) if os.getenv("SNOWFLAKE_CREDIT_PRICE_USD") else None), help="Account-specific negotiated USD per credit")
    args = parser.parse_args()
    ledger = CostLedger(path=args.ledger)
    if not ledger.query_events(args.run_id):
        print("No tracked query IDs found. Use CostTrackingGateway at the intended injection boundary, then rerun the workflow.", file=sys.stderr)
        return 2
    connection = SnowflakeConnectionFactory(load_config().snowflake).connect()
    try:
        result = reconcile_run_cost(connection, args.run_id, ledger=ledger, credit_price_usd=args.credit_price_usd)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["reconciliation_status"] == "reconciled" else 3
    finally:
        close = getattr(connection, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    raise SystemExit(main())
