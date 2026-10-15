from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

EXPECTED = [
    "ingestion", "schema", "normalization", "data_quality", "business",
    "modeling", "validation", "mart", "mart_execution",
    "curated_data_quality", "cortex", "text_intelligence", "kpi", "kpi_approval",
    "kpi_execution", "insights", "visualization", "semantic",
    "evaluation", "product", "governance",
]

_TERMINAL_EVENTS = {
    "stage_complete", "stage_failed", "evaluation_gate_failed",
    "terminal_integrity_failed", "approval_decided", "quality_gate",
}
_BLOCKING_STATUSES = {"failed", "rejected", "error"}


def _normal_status(item: dict) -> str:
    event = str(item.get("event", "")).lower()
    status = str(item.get("status", "unknown")).lower()
    if event in {"stage_failed", "evaluation_gate_failed", "terminal_integrity_failed"}:
        return "failed"
    if event == "quality_gate":
        return "success" if status in {"passed", "success", "succeeded"} else status
    if event == "approval_decided":
        return "success" if status in {"success", "approved", "passed"} else status
    return status


def _trace_details(item: dict) -> list[dict]:
    details = item.get("details", {}) or {}
    failures = details.get("failure_details", []) or []
    return [x for x in failures if isinstance(x, dict) and x.get("kind") == "chart_result"]


def _failure_phase(detail: dict) -> str:
    phase = detail.get("failure_phase")
    if phase:
        return str(phase)
    error = str(detail.get("error", "")).lower()
    if "sql references unknown column" in error or "outside approved catalog" in error or "strict column" in error:
        return "sql_preflight_validation"
    if not detail.get("query_id") and detail.get("quality_status") == "not_checked":
        return "pre-execution (inferred from missing query id and unchecked quality)"
    if detail.get("quality_status") == "failed":
        return "quality"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect an autonomous analytics workflow trace and report stage/chart failures.")
    parser.add_argument("run_id", nargs="?", help="Run ID; defaults to newest JSONL trace")
    parser.add_argument("--trace-dir", default=os.getenv("PLATFORM_TRACE_DIR", "outputs/observability"))
    parser.add_argument("--show-sql", action="store_true", help="Print generated SQL for failed charts; may expose schema names.")
    args = parser.parse_args()
    root = Path(args.trace_dir)
    paths = sorted(root.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
    path = (root / f"{args.run_id}.jsonl") if args.run_id else (paths[0] if paths else None)
    if path is None or not path.exists():
        print(f"No trace found in {root}")
        return 2

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"TRACE FILE: {path}")
    print("time | stage | event | status | key counts")
    print("-" * 154)
    started_order: list[str] = []
    started: set[str] = set()
    stage_outcomes: dict[str, str] = {}
    outcome_events: Counter[tuple[str, str]] = Counter()
    terminal_event_counts: Counter[tuple[str, str]] = Counter()
    terminal_event_times: dict[tuple[str, str], list[str]] = defaultdict(list)

    for item in rows:
        stage = str(item.get("stage", "?"))
        event = str(item.get("event", ""))
        status = str(item.get("status", ""))
        if event == "stage_start" and stage not in started:
            started.add(stage)
            started_order.append(stage)
        if event in _TERMINAL_EVENTS:
            normalized = _normal_status(item)
            stage_outcomes[stage] = normalized
            outcome_events[(stage, event)] += 1
            terminal_event_counts[(stage, event)] += 1
            terminal_event_times[(stage, event)].append(str(item.get("timestamp", "")))

        snap = item.get("snapshot", {}) or {}
        print(
            f"{str(item.get('timestamp', ''))[:19]} | {stage:22} | {event:25} | {status:9} | "
            f"datasets={snap.get('datasets', 0)} bronze={snap.get('bronze_tables', 0)} "
            f"cleaned={snap.get('cleaned_tables', 0)} marts={snap.get('mart_objects', 0)} "
            f"kpi_candidates={snap.get('kpi_candidates', 0)} validated={snap.get('kpi_validated', 0)} "
            f"shortlist={snap.get('kpi_llm_shortlist', 0)} recommended={snap.get('kpi_recommended', 'n/a')} "
            f"approved={snap.get('kpi_approved', 'n/a')} results={snap.get('kpi_results', 0)} "
            f"charts={snap.get('visualizations_executed', 0)} chart_failed={snap.get('visualizations_failed', 0)} "
            f"workflow_errors={snap.get('workflow_errors', snap.get('errors', 0))}"
        )

    expected_index = {name: i for i, name in enumerate(EXPECTED)}
    ordered_unique = []
    for stage in started_order:
        if stage in expected_index and stage not in ordered_unique:
            ordered_unique.append(stage)
    order_ok = [expected_index[s] for s in ordered_unique] == sorted(expected_index[s] for s in ordered_unique)

    failed_expected_indices = [expected_index[s] for s, status in stage_outcomes.items() if s in expected_index and status in _BLOCKING_STATUSES]
    first_block_index = min(failed_expected_indices) if failed_expected_indices else None
    stage_summary: dict[str, str] = {}
    for stage in EXPECTED:
        if stage in stage_outcomes:
            stage_summary[stage] = stage_outcomes[stage]
        elif stage in started:
            stage_summary[stage] = "started_but_no_terminal_event"
        elif first_block_index is not None and expected_index[stage] > first_block_index:
            stage_summary[stage] = "not_run_upstream_blocked"
        else:
            stage_summary[stage] = "not_started"

    repeated_terminal_events = {
        f"{stage}:{event}": count
        for (stage, event), count in terminal_event_counts.items()
        if count > 1
    }
    close_duplicate_terminal_events = {}
    for (stage, event), timestamps in terminal_event_times.items():
        if len(timestamps) < 2:
            continue
        parsed = []
        for timestamp in timestamps:
            try:
                parsed.append(datetime.fromisoformat(timestamp.replace("Z", "+00:00")))
            except ValueError:
                continue
        parsed.sort()
        if any((right - left).total_seconds() <= 1.0 for left, right in zip(parsed, parsed[1:])):
            close_duplicate_terminal_events[f"{stage}:{event}"] = len(timestamps)
    failing_rows = [r for r in rows if str(r.get("status", "")).lower() in _BLOCKING_STATUSES or r.get("event") in {"evaluation_gate_failed", "terminal_integrity_failed", "stage_failed"}]

    print("-" * 154)
    print(f"events={len(rows)} stage_start_events={len(started)} order_ok={order_ok}")
    print("STAGE OUTCOMES:")
    for stage, status in stage_summary.items():
        print(f"  {stage:24} {status}")
    if close_duplicate_terminal_events:
        print("CLOSE DUPLICATE TERMINAL EVENTS (same stage/event within 1 second):")
        for event_name, count in close_duplicate_terminal_events.items():
            print(f"  {event_name}: {count}")
    else:
        print("CLOSE DUPLICATE TERMINAL EVENTS: none")
    if repeated_terminal_events:
        print("REPEATED TERMINAL ENTRIES (may be legitimate retries/repair loops; inspect timestamps):")
        for event_name, count in repeated_terminal_events.items():
            print(f"  {event_name}: {count}")

    # Report unique chart failures directly from the latest visualization outcome.
    viz_events = [r for r in rows if r.get("stage") == "visualization" and r.get("event") in {"stage_complete", "stage_failed"}]
    if viz_events:
        latest = viz_events[-1]
        details = _trace_details(latest)
        by_identity = {}
        for detail in details:
            identity = str(detail.get("chart_id") or (detail.get("title"), detail.get("sql"), detail.get("error")))
            by_identity[identity] = detail
        print("VISUALIZATION SUMMARY:")
        event_details = latest.get("details", {}) or {}
        for key in ("planned", "attempted", "succeeded", "failed", "not_attempted", "renderable"):
            if key in event_details:
                print(f"  {key}: {event_details[key]}")
        grouped = Counter(( _failure_phase(d), str(d.get("error") or "unknown error")) for d in by_identity.values())
        if grouped:
            print("  failure groups:")
            for (phase, error), count in grouped.most_common():
                print(f"    {count} chart(s) | {phase} | {error}")
            print("  failed charts:")
            for detail in by_identity.values():
                print(
                    f"    chart_id={detail.get('chart_id')} title={detail.get('title')} "
                    f"phase={_failure_phase(detail)} query_id={detail.get('query_id')} "
                    f"quality={detail.get('quality_status')} rows={detail.get('row_count', 0)}"
                )
                if args.show_sql and detail.get("sql"):
                    print("      SQL:", detail["sql"])
        elif int(event_details.get("failed", 0) or 0) == 0:
            print("  no chart failures recorded")

    if failing_rows:
        last = failing_rows[-1]
        print("LATEST FAILURE:")
        print(f"  stage={last.get('stage')} event={last.get('event')} error={last.get('error')}")
        details = last.get("details", {}) or {}
        if details.get("failed_metrics"):
            print("  failed metrics:")
            for metric in details["failed_metrics"]:
                print(f"    {metric.get('metric_name')}: score={metric.get('score')} required={metric.get('threshold')}")
        elif details:
            print("  details:", json.dumps(details, default=str)[:3000])

    not_started = [s for s, status in stage_summary.items() if status == "not_started"]
    if not_started:
        print(f"not_started_before_failure_or_absent_from_trace={not_started}")
    return 1 if failing_rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
