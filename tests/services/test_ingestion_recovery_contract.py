from datetime import datetime, timezone, timedelta

from app.services.ingestion_recovery import BackfillPlan, IngestionRecoveryService


def test_backfill_failure_is_not_reported_as_completed():
    plan = BackfillPlan(batch_id="batch_004", reason="late correction", source_table="orders")
    result = IngestionRecoveryService.execute_backfill(plan, lambda _: (_ for _ in ()).throw(RuntimeError("merge failed")))
    assert result["status"] == "failed"
    assert result["idempotency_key"] == "backfill:batch_004:orders"


def test_late_arrivals_are_reconciled_through_callback():
    watermark = datetime(2026, 1, 3, tzinfo=timezone.utc)
    times = [watermark - timedelta(days=2), watermark + timedelta(days=1)]
    result = IngestionRecoveryService.reconcile_late_arrivals(times, watermark, lambda late: {"merged": len(late)})
    assert result == {"status": "reconciled", "late_rows_detected": 1, "result": {"merged": 1}}


def test_no_late_data_does_not_call_reconciler():
    result = IngestionRecoveryService.reconcile_late_arrivals([], None, lambda _: 1)
    assert result["status"] == "no_late_data"
