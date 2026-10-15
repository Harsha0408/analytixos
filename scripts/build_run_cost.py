#!/usr/bin/env python3
"""Build/update a per-run cost.json from existing AnalytixOS run artifacts.

This utility is additive: it reads run JSON/JSONL artifacts and optional usage
query results; it never edits the source run traces or connects to Snowflake.
Missing billing rows remain unknown/pending, never silently converted to zero.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if isinstance(item, dict):
                records.append(item)
    return records


def query_ids_from_events(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Find distinct Snowflake query IDs while retaining event-stage evidence."""
    found: dict[str, dict[str, Any]] = {}

    def visit(value: Any, event: dict[str, Any], path: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if isinstance(child, str) and UUID_RE.fullmatch(child):
                    normalized = key.lower()
                    if "query_id" in normalized or normalized in {"sfqid", "queryid"} or normalized.endswith("_query_id"):
                        qid = child
                        record = found.setdefault(qid, {
                            "query_id": qid,
                            "stage": event.get("stage"),
                            "event": event.get("event"),
                            "first_seen_at": event.get("timestamp"),
                            "source_paths": [],
                            "query_kind": infer_query_kind(event, child_path),
                            "warehouse_compute_credits": None,
                            "query_acceleration_credits": None,
                            "cortex_ai_credits": None,
                            "attribution_status": "pending",
                        })
                        record["source_paths"].append({
                            "file": "events.jsonl",
                            "sequence": event.get("sequence"),
                            "path": child_path,
                        })
                visit(child, event, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, event, f"{path}[{index}]")

    for event in events:
        visit(event, event)
    return found


def infer_query_kind(event: dict[str, Any], path: str) -> str:
    low = path.lower()
    stage = str(event.get("stage") or "unknown")
    if "materialization_query_id" in low:
        return "text_ai_materialization_or_function_call"
    if "kpi_lineage" in low:
        return "kpi_execution"
    if "field_statuses" in low:
        return "text_intelligence"
    return stage


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_cost(run_dir: Path, usage_path: Path | None, output_path: Path | None,
               credit_price_usd: float | None) -> dict[str, Any]:
    run_json_path = run_dir / "run.json"
    events_path = run_dir / "events.jsonl"
    if not run_json_path.exists():
        raise FileNotFoundError(f"Required run metadata not found: {run_json_path}")
    if not events_path.exists():
        raise FileNotFoundError(f"Required run events not found: {events_path}")

    run = read_json(run_json_path)
    events = read_jsonl(events_path)
    ids = query_ids_from_events(events)
    usage: dict[str, Any] = read_json(usage_path) if usage_path else {}
    if credit_price_usd is None:
        credit_price_usd = safe_float(usage.get("credit_price_usd"))

    warehouse_records = usage.get("query_attribution_records", []) or []
    cortex_records = usage.get("cortex_usage_records", []) or []
    history_records = usage.get("query_history_records", []) or []
    if not isinstance(warehouse_records, list) or not isinstance(cortex_records, list) or not isinstance(history_records, list):
        raise ValueError("Usage records must be JSON arrays")

    # Query-history rows can expand coverage for a bounded run window. SQL text is never
    # copied into cost.json; only query metadata is persisted.
    for row in history_records:
        if not isinstance(row, dict) or not (row.get("QUERY_ID") or row.get("query_id")):
            continue
        qid = str(row.get("QUERY_ID") or row.get("query_id"))
        ids.setdefault(qid, {
            "query_id": qid,
            "stage": "unmapped",
            "event": "query_history_window_candidate",
            "first_seen_at": str(row.get("START_TIME") or row.get("start_time") or "") or None,
            "source_paths": [{"file": "Snowflake QUERY_HISTORY", "path": "bounded_time_window_candidate"}],
            "query_kind": "query_history_window_candidate",
            "warehouse_compute_credits": None,
            "query_acceleration_credits": None,
            "cortex_ai_credits": None,
            "attribution_status": "pending",
            "warehouse_name": row.get("WAREHOUSE_NAME", row.get("warehouse_name")),
            "execution_status": row.get("EXECUTION_STATUS", row.get("execution_status")),
            "elapsed_ms": row.get("TOTAL_ELAPSED_TIME", row.get("total_elapsed_time")),
            "query_tag": row.get("QUERY_TAG", row.get("query_tag")),
            "query_text_persisted": False,
        })

    # Join warehouse attribution. More than one row per query is aggregated.
    wh_by_id: dict[str, dict[str, float]] = defaultdict(lambda: {
        "compute": 0.0, "acceleration": 0.0, "rows": 0,
        "compute_known_rows": 0, "compute_missing_rows": 0,
        "acceleration_known_rows": 0, "acceleration_missing_rows": 0,
    })
    for row in warehouse_records:
        if not isinstance(row, dict) or not row.get("QUERY_ID") and not row.get("query_id"):
            continue
        qid = str(row.get("QUERY_ID") or row.get("query_id"))
        compute = safe_float(row.get("CREDITS_ATTRIBUTED_COMPUTE", row.get("credits_attributed_compute")))
        accel = safe_float(row.get("ACCELERATION_CREDITS", row.get("CREDITS_USED_QUERY_ACCELERATION", row.get("credits_used_query_acceleration"))))
        if compute is not None:
            wh_by_id[qid]["compute"] += compute
            wh_by_id[qid]["compute_known_rows"] += 1
        else:
            wh_by_id[qid]["compute_missing_rows"] += 1
        if accel is not None:
            wh_by_id[qid]["acceleration"] += accel
            wh_by_id[qid]["acceleration_known_rows"] += 1
        else:
            wh_by_id[qid]["acceleration_missing_rows"] += 1
        wh_by_id[qid]["rows"] += 1
        ids.setdefault(qid, {
            "query_id": qid, "stage": "unknown", "event": None, "first_seen_at": None,
            "source_paths": [], "query_kind": "found_in_usage_result",
            "warehouse_compute_credits": None, "query_acceleration_credits": None,
            "cortex_ai_credits": None, "attribution_status": "pending"
        })

    cortex_by_id: dict[str, dict[str, Any]] = defaultdict(lambda: {"credits": 0.0, "rows": 0, "credits_known_rows": 0, "functions": [], "models": []})
    for row in cortex_records:
        if not isinstance(row, dict) or not row.get("QUERY_ID") and not row.get("query_id"):
            continue
        qid = str(row.get("QUERY_ID") or row.get("query_id"))
        credits = safe_float(row.get("CORTEX_AI_CREDITS", row.get("CREDITS", row.get("credits"))))
        if credits is not None:
            cortex_by_id[qid]["credits"] += credits
            cortex_by_id[qid]["credits_known_rows"] += 1
        cortex_by_id[qid]["rows"] += 1
        fn = row.get("FUNCTION_NAME", row.get("function_name"))
        model = row.get("MODEL_NAME", row.get("model_name"))
        if fn and fn not in cortex_by_id[qid]["functions"]:
            cortex_by_id[qid]["functions"].append(fn)
        if model and model not in cortex_by_id[qid]["models"]:
            cortex_by_id[qid]["models"].append(model)
        ids.setdefault(qid, {
            "query_id": qid, "stage": "unknown", "event": None, "first_seen_at": None,
            "source_paths": [], "query_kind": "found_in_usage_result",
            "warehouse_compute_credits": None, "query_acceleration_credits": None,
            "cortex_ai_credits": None, "attribution_status": "pending"
        })

    for qid, item in ids.items():
        wh = wh_by_id.get(qid)
        cx = cortex_by_id.get(qid)
        if wh:
            item["warehouse_compute_credits"] = round(wh["compute"], 12) if wh["rows"] and wh["compute_missing_rows"] == 0 else None
            item["warehouse_compute_credits_observed_subtotal"] = round(wh["compute"], 12) if wh["compute_known_rows"] else None
            item["query_acceleration_credits"] = round(wh["acceleration"], 12) if wh["rows"] and wh["acceleration_missing_rows"] == 0 else None
            item["query_acceleration_credits_observed_subtotal"] = round(wh["acceleration"], 12) if wh["acceleration_known_rows"] else None
            item["warehouse_attribution_rows"] = wh["rows"]
            item["warehouse_compute_missing_rows"] = wh["compute_missing_rows"]
        if cx:
            item["cortex_ai_credits"] = round(cx["credits"], 12) if cx["rows"] and cx["credits_known_rows"] == cx["rows"] else None
            item["cortex_ai_credits_observed_subtotal"] = round(cx["credits"], 12) if cx["credits_known_rows"] else None
            item["cortex_functions"] = cx["functions"]
            item["cortex_models"] = cx["models"]
            item["cortex_usage_rows"] = cx["rows"]
        if wh and cx:
            item["attribution_status"] = "warehouse_and_cortex_measured"
        elif wh:
            item["attribution_status"] = "warehouse_measured_cortex_not_seen"
        elif cx:
            item["attribution_status"] = "cortex_measured_warehouse_pending"

    measured_cortex = sum(v["credits"] for v in cortex_by_id.values() if v["credits_known_rows"]) if any(v["credits_known_rows"] for v in cortex_by_id.values()) else None
    measured_wh_compute = sum(v["compute"] for v in wh_by_id.values() if v["compute_known_rows"]) if any(v["compute_known_rows"] for v in wh_by_id.values()) else None
    measured_accel = sum(v["acceleration"] for v in wh_by_id.values() if v["acceleration_known_rows"]) if any(v["acceleration_known_rows"] for v in wh_by_id.values()) else None
    known_total_credits = None
    if measured_cortex is not None or measured_wh_compute is not None or measured_accel is not None:
        known_total_credits = (measured_cortex or 0.0) + (measured_wh_compute or 0.0) + (measured_accel or 0.0)

    # Never call a full-run total complete if query IDs aren't explicitly known to be exhaustive,
    # or if the warehouse attribution has not been returned for all observed queries.
    cortex_query_ids = set(cortex_by_id)
    warehouse_query_ids = set(wh_by_id)
    all_observed_ids = set(ids)
    attribution_status = usage.get("warehouse_attribution_status", "not_requested")
    cortex_status = usage.get("cortex_usage_status", "not_requested")
    query_coverage_exhaustive = bool(usage.get("query_coverage_exhaustive", False))
    warehouse_complete_for_observed = bool(all_observed_ids) and all_observed_ids.issubset(warehouse_query_ids) and all(
        wh_by_id.get(qid) is not None and wh_by_id[qid]["rows"] > 0 and wh_by_id[qid]["compute_missing_rows"] == 0
        for qid in all_observed_ids
    )
    all_cost_inputs_complete = query_coverage_exhaustive and warehouse_complete_for_observed and cortex_status == "complete"

    estimated_known_cost_usd = round(known_total_credits * credit_price_usd, 8) if known_total_credits is not None and credit_price_usd is not None else None
    actual_total_cost_usd = estimated_known_cost_usd if all_cost_inputs_complete else None

    # Source artifact integrity/coverage diagnostics.
    seqs = [e.get("sequence") for e in events if isinstance(e.get("sequence"), int)]
    run_event_count = run.get("event_count")
    unique_sequences = len(set(seqs))
    discovered_stages = sorted({str(e.get("stage")) for e in events if e.get("stage")})
    cortex_status_out = "measured_partial" if cortex_by_id else ("pending" if cortex_status == "pending" else "not_reconciled")
    warehouse_status_out = "measured_partial" if wh_by_id else ("pending" if attribution_status in {"pending", "no_rows_returned", "not_requested"} else "not_reconciled")

    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run.get("run_id"),
        "session_id": usage.get("session_id"),
        "project": run.get("project"),
        "release_version": run.get("last_seen_release_version") or run.get("created_with_release_version"),
        "run_status": run.get("status"),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at") or run.get("updated_at"),
        "run_duration_seconds": _duration_seconds(run.get("started_at"), run.get("finished_at") or run.get("updated_at")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "currency": usage.get("currency", "USD"),
        "cost_status": "complete" if actual_total_cost_usd is not None else "partial",
        "costs": {
            "warehouse_compute_credits": round(measured_wh_compute, 12) if warehouse_complete_for_observed and measured_wh_compute is not None else None,
            "warehouse_compute_credits_observed_subtotal": round(measured_wh_compute, 12) if measured_wh_compute is not None else None,
            "query_acceleration_credits": round(measured_accel, 12) if warehouse_complete_for_observed and measured_accel is not None else None,
            "query_acceleration_credits_observed_subtotal": round(measured_accel, 12) if measured_accel is not None else None,
            "cortex_ai_credits_measured": round(measured_cortex, 12) if measured_cortex is not None else None,
            "known_credits_sum_partial": round(known_total_credits, 12) if known_total_credits is not None else None,
            "configured_usd_per_credit": credit_price_usd,
            "known_cost_usd_partial": estimated_known_cost_usd,
            "total_cost_usd": actual_total_cost_usd,
            "storage_cost_usd": safe_float(usage.get("storage_cost_usd")),
            "application_cost_usd": safe_float(usage.get("application_cost_usd")),
            "allocated_overhead_usd": safe_float(usage.get("allocated_overhead_usd")),
        },
        "coverage": {
            "distinct_query_ids_discovered_in_run_artifacts": len(query_ids_from_events(events)),
            "query_ids_in_report_including_window_candidates": len(ids),
            "query_ids_with_warehouse_attribution": len(warehouse_query_ids),
            "query_ids_with_cortex_usage": len(cortex_query_ids),
            "query_coverage_exhaustive": query_coverage_exhaustive,
            "warehouse_attribution_status": warehouse_status_out,
            "cortex_usage_status": cortex_status_out,
            "query_tags_present_in_run_artifacts": any(bool(e.get("query_tag")) for e in events),
            "limitations": [
                "Only query IDs recorded in the provided run artifacts are discovered; this does not prove all run queries were captured.",
                "Warehouse attribution with no returned rows is pending/unavailable, not zero cost.",
                "A complete currency total requires actual account-specific rates and all required billable components."
            ],
        },
        "operations": operation_totals(ids),
        "queries": sorted(ids.values(), key=lambda x: (x.get("first_seen_at") or "", x["query_id"])),
        "run_artifact_diagnostics": {
            "events_jsonl_lines": len(events),
            "run_json_event_count": run_event_count,
            "distinct_event_sequence_values": unique_sequences,
            "event_line_count_matches_run_summary": len(events) == run_event_count,
            "stages_observed": discovered_stages,
            "observed_attribution_status_input": attribution_status,
            "observed_cortex_status_input": cortex_status,
            "query_history_candidate_rows": len(history_records),
        },
        "reconciliation": {
            "source_usage_file": str(usage_path) if usage_path else None,
            "reconciled_at": usage.get("reconciled_at"),
            "warehouse_query_attribution_records": len(warehouse_records),
            "cortex_usage_records": len(cortex_records),
            "notes": usage.get("notes", []),
        },
    }
    out = output_path or (run_dir / "cost.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return report


def _duration_seconds(start: Any, finish: Any) -> float | None:
    if not start or not finish:
        return None
    try:
        a = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        b = datetime.fromisoformat(str(finish).replace("Z", "+00:00"))
        return round(max(0.0, (b - a).total_seconds()), 3)
    except (ValueError, TypeError):
        return None


def operation_totals(ids: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ops: dict[str, dict[str, Any]] = {}
    for item in ids.values():
        if item.get("query_kind") == "kpi_execution":
            key = "kpi_generation"
        elif item.get("query_kind") in {"text_intelligence", "text_ai_materialization_or_function_call"} or item.get("stage") == "text_intelligence":
            key = "text_ai"
        else:
            key = str(item.get("stage") or "unknown")
        bucket = ops.setdefault(key, {
            "query_ids": [],
            "warehouse_compute_credits": None,
            "warehouse_compute_credits_observed_subtotal": None,
            "query_acceleration_credits": None,
            "query_acceleration_credits_observed_subtotal": None,
            "cortex_ai_credits_measured": 0.0,
            "cortex_query_count": 0,
            "warehouse_query_count": 0,
            "warehouse_attribution_missing_count": 0,
            "_warehouse_compute_sum": 0.0,
            "_warehouse_compute_complete_count": 0,
            "_warehouse_compute_subtotal_count": 0,
            "_accel_sum": 0.0,
            "_accel_complete_count": 0,
            "_accel_subtotal_count": 0,
        })
        bucket["query_ids"].append(item["query_id"])
        if item.get("cortex_ai_credits") is not None:
            bucket["cortex_ai_credits_measured"] += item["cortex_ai_credits"]
            bucket["cortex_query_count"] += 1
        if item.get("warehouse_compute_credits") is not None:
            bucket["_warehouse_compute_sum"] += item["warehouse_compute_credits"]
            bucket["_warehouse_compute_complete_count"] += 1
            bucket["warehouse_query_count"] += 1
        elif item.get("warehouse_compute_credits_observed_subtotal") is not None:
            bucket["_warehouse_compute_sum"] += item["warehouse_compute_credits_observed_subtotal"]
            bucket["_warehouse_compute_subtotal_count"] += 1
            bucket["warehouse_attribution_missing_count"] += 1
        else:
            bucket["warehouse_attribution_missing_count"] += 1
        if item.get("query_acceleration_credits") is not None:
            bucket["_accel_sum"] += item["query_acceleration_credits"]
            bucket["_accel_complete_count"] += 1
        elif item.get("query_acceleration_credits_observed_subtotal") is not None:
            bucket["_accel_sum"] += item["query_acceleration_credits_observed_subtotal"]
            bucket["_accel_subtotal_count"] += 1

    for bucket in ops.values():
        bucket["cortex_ai_credits_measured"] = round(bucket["cortex_ai_credits_measured"], 12) if bucket["cortex_query_count"] else None
        bucket["query_ids"] = sorted(set(bucket["query_ids"]))
        bucket["query_id_count"] = len(bucket["query_ids"])
        if bucket["_warehouse_compute_complete_count"] == bucket["query_id_count"] and bucket["query_id_count"] > 0:
            bucket["warehouse_compute_credits"] = round(bucket["_warehouse_compute_sum"], 12)
        if bucket["_warehouse_compute_complete_count"] + bucket["_warehouse_compute_subtotal_count"] > 0:
            bucket["warehouse_compute_credits_observed_subtotal"] = round(bucket["_warehouse_compute_sum"], 12)
        if bucket["_accel_complete_count"] == bucket["query_id_count"] and bucket["query_id_count"] > 0:
            bucket["query_acceleration_credits"] = round(bucket["_accel_sum"], 12)
        if bucket["_accel_complete_count"] + bucket["_accel_subtotal_count"] > 0:
            bucket["query_acceleration_credits_observed_subtotal"] = round(bucket["_accel_sum"], 12)
        for internal in ("_warehouse_compute_sum", "_warehouse_compute_complete_count", "_warehouse_compute_subtotal_count", "_accel_sum", "_accel_complete_count", "_accel_subtotal_count"):
            bucket.pop(internal, None)
    return ops


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Path such as outputs/runs/<run_id>")
    parser.add_argument("--usage-json", type=Path, help="Optional JSON file with Snowflake usage query results")
    parser.add_argument("--output", type=Path, help="Output cost JSON (default: <run-dir>/cost.json)")
    parser.add_argument("--credit-price-usd", type=float, help="Actual USD price per Snowflake credit from your agreement")
    args = parser.parse_args()
    try:
        report = build_cost(args.run_dir, args.usage_json, args.output, args.credit_price_usd)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Cost report written for run {report.get('run_id')}: {args.output or args.run_dir / 'cost.json'}")
    print(f"Status: {report['cost_status']}")
    print(f"Observed query IDs: {report['coverage']['distinct_query_ids_discovered_in_run_artifacts']}")
    print(f"Measured Cortex credits: {report['costs']['cortex_ai_credits_measured']}")
    print(f"Warehouse compute credits: {report['costs']['warehouse_compute_credits']}")
    print(f"Total cost USD: {report['costs']['total_cost_usd']}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
