import json
import sys
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE_ROOT / "scripts"))
from build_run_cost import build_cost  # noqa: E402


def _make_run(tmp_path):
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({
        "run_id": "run_x", "project": "test", "started_at": "2026-10-12T22:00:00+00:00",
        "finished_at": "2026-10-12T22:01:00+00:00", "updated_at": "2026-10-12T22:01:00+00:00",
        "status": "completed", "event_count": 2, "last_seen_release_version": "test"
    }))
    event = {
        "run_id": "run_x", "sequence": 1, "timestamp": "2026-10-12T22:00:30+00:00",
        "stage": "kpi_execution", "event": "stage_complete", "details": {"query_id": "12345678-1234-1234-1234-123456789abc"}
    }
    (run_dir / "events.jsonl").write_text(json.dumps(event) + "\n" + json.dumps(event) + "\n")
    return run_dir


def test_distinct_query_ids_and_unknown_cost_stay_unknown(tmp_path):
    run_dir = _make_run(tmp_path)
    report = build_cost(run_dir, None, tmp_path / "cost.json", None)
    assert report["coverage"]["distinct_query_ids_discovered_in_run_artifacts"] == 1
    assert report["costs"]["warehouse_compute_credits"] is None
    assert report["costs"]["total_cost_usd"] is None
    assert report["cost_status"] == "partial"


def test_cortex_records_sum_by_query_id_without_inventing_warehouse_cost(tmp_path):
    run_dir = _make_run(tmp_path)
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps({
        "cortex_usage_status": "partial", "warehouse_attribution_status": "no_rows_returned",
        "cortex_usage_records": [
            {"QUERY_ID": "12345678-1234-1234-1234-123456789abc", "FUNCTION_NAME": "SENTIMENT", "CREDITS": 0.00002},
            {"QUERY_ID": "12345678-1234-1234-1234-123456789abc", "FUNCTION_NAME": "AI_CLASSIFY", "CREDITS": 0.0068}
        ]
    }))
    report = build_cost(run_dir, usage, tmp_path / "cost.json", None)
    assert abs(report["costs"]["cortex_ai_credits_measured"] - 0.00682) < 1e-12
    assert report["costs"]["warehouse_compute_credits"] is None
    assert report["costs"]["total_cost_usd"] is None


def test_null_warehouse_attribution_does_not_become_zero(tmp_path):
    run_dir = _make_run(tmp_path)
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps({
        "query_attribution_records": [{
            "QUERY_ID": "12345678-1234-1234-1234-123456789abc",
            "CREDITS_ATTRIBUTED_COMPUTE": None,
            "CREDITS_USED_QUERY_ACCELERATION": None
        }],
        "warehouse_attribution_status": "measured", "cortex_usage_status": "partial",
        "cortex_usage_records": []
    }))
    report = build_cost(run_dir, usage, tmp_path / "cost.json", None)
    q = report["queries"][0]
    assert q["warehouse_compute_credits"] is None
    assert report["costs"]["warehouse_compute_credits"] is None
