#!/usr/bin/env python3
"""Run the optional AnalytixOS 24-hour workspace inactivity cleanup.

Dry-run is the default. To apply deletion, set
ANALYTIXOS_RETENTION_CLEANUP_ENABLED=1 and run with --apply. Schedule this script
hourly in the deployment platform; the Streamlit UI does not run background jobs.
"""
from __future__ import annotations

import argparse
import json
import logging
import os

from app.config.settings import load_config
from app.services.retention_policy import cleanup_expired_workspaces, record_cleanup_worker_status, retention_enabled
from app.services.snowflake_connection import SnowflakeConnectionFactory


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean up AnalytixOS project workspaces after inactivity.")
    parser.add_argument("--apply", action="store_true", help="Actually delete scoped Snowflake objects and local metadata; dry-run otherwise.")
    parser.add_argument("--ttl-hours", type=int, default=None, help="Override inactivity TTL (default: ANALYTIXOS_WORKSPACE_TTL_HOURS or 24).")
    parser.add_argument("--registry", default=None, help="Override registry JSON path.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    connection = None
    if args.apply:
        if not retention_enabled():
            parser.error("Set ANALYTIXOS_RETENTION_CLEANUP_ENABLED=1 before using --apply.")
        config = load_config()
        connection = SnowflakeConnectionFactory(config.snowflake).connect()
    try:
        report = cleanup_expired_workspaces(connection=connection, registry_path=args.registry, ttl_hours=args.ttl_hours, dry_run=not args.apply)
        if args.apply:
            record_cleanup_worker_status(report, registry_path=args.registry)
        print(json.dumps(report, indent=2, default=str))
        return 1 if report["errors"] else 0
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
