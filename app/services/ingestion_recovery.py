from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from datetime import datetime


@dataclass(frozen=True)
class BackfillPlan:
    batch_id: str
    reason: str
    source_table: str | None = None


@dataclass(frozen=True)
class ArrivalAssessment:
    late_rows: int
    late_window_detected: bool


class IngestionRecoveryService:
    """Planning and execution helpers for safe backfills and late-arriving data.

    Actual ingestion is supplied as a callback so the recovery layer remains
    independent of a particular storage implementation.
    """

    def plan_backfill(self, *, batch_id: str, source_table: str | None = None, reason: str = "data correction") -> BackfillPlan:
        if not batch_id:
            raise ValueError("batch_id is required for backfill")
        return BackfillPlan(batch_id=batch_id, reason=reason, source_table=source_table)

    @staticmethod
    def assess_arrival(timestamps: list[datetime], last_processed_at: datetime | None) -> ArrivalAssessment:
        if not timestamps or last_processed_at is None:
            return ArrivalAssessment(late_rows=0, late_window_detected=False)
        late = sum(ts < last_processed_at for ts in timestamps)
        return ArrivalAssessment(late_rows=late, late_window_detected=late > 0)

    @staticmethod
    def execute_backfill(plan: BackfillPlan, processor: Callable[[BackfillPlan], object], *, idempotency_key: str | None = None):
        """Execute a replay callback and preserve failure state accurately.

        The processor must itself use an idempotent merge/replace strategy; this
        wrapper never labels a failed replay as complete and returns a stable
        key callers can persist in their batch registry.
        """
        if not callable(processor):
            raise TypeError("processor must be callable")
        key = idempotency_key or f"backfill:{plan.batch_id}:{plan.source_table or '*'}"
        try:
            result = processor(plan)
            return {"batch_id": plan.batch_id, "idempotency_key": key, "status": "completed", "result": result}
        except Exception as exc:
            return {"batch_id": plan.batch_id, "idempotency_key": key, "status": "failed", "error": str(exc)}

    @classmethod
    def reconcile_late_arrivals(cls, timestamps: list[datetime], last_processed_at: datetime | None,
                                reconciler: Callable[[list[datetime]], object]) -> dict:
        """Reconcile identified late rows through a caller-provided idempotent merge.

        Timestamp detection alone cannot prove record identity. The caller must
        resolve these timestamps to primary keys/records and perform a MERGE or
        equivalent idempotent downstream refresh.
        """
        late = cls.late_arrival_rows(timestamps, last_processed_at)
        if not late:
            return {"status": "no_late_data", "late_rows_detected": 0, "result": None}
        if not callable(reconciler):
            raise TypeError("reconciler must be callable when late data exists")
        try:
            result = reconciler(late)
            return {"status": "reconciled", "late_rows_detected": len(late), "result": result}
        except Exception as exc:
            return {"status": "failed", "late_rows_detected": len(late), "error": str(exc)}

    @staticmethod
    def late_arrival_rows(timestamps: list[datetime], last_processed_at: datetime | None) -> list[datetime]:
        if not timestamps or last_processed_at is None:
            return []
        return [ts for ts in timestamps if ts < last_processed_at]
