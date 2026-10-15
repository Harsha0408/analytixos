from pathlib import Path

import pandas as pd

from app.services.analytics.relationship_detector import RelationshipDetector
from app.services.analytics.source_audit import SourceAuditService

DATA = Path(__file__).resolve().parents[1] / "golden" / "datasets"


def _frames():
    return {
        name: pd.read_csv(DATA / name)
        for name in ("transactions.csv", "disputes.csv")
    }


def _numeric_summary(audit, column):
    return next(item for item in audit["numeric_summaries"] if item["column"] == column)


def _distribution(audit, column):
    distribution = next(item for item in audit["categorical_distributions"] if item["column"] == column)
    return {item["value"]: item["count"] for item in distribution["counts"]}


def test_source_audit_control_totals_match_both_uploaded_csvs():
    frames = _frames()
    audit = SourceAuditService().audit_sources(frames)

    tx = audit["transactions.csv"]
    ds = audit["disputes.csv"]

    assert (tx["rows"], tx["columns"], tx["cells"]) == (26, 7, 182)
    assert (ds["rows"], ds["columns"], ds["cells"]) == (20, 8, 160)
    assert tx["source_null_cells"] == ds["source_null_cells"] == 0
    assert tx["exact_duplicate_rows"] == ds["exact_duplicate_rows"] == 0
    assert _numeric_summary(tx, "amount")["sum"] == "69486"
    assert _numeric_summary(ds, "amount")["sum"] == "61569"
    assert _numeric_summary(tx, "amount")["average"] == "2672.53846154"
    assert _numeric_summary(ds, "amount")["average"] == "3078.45"


def test_source_audit_preserves_full_transaction_status_counts():
    audit = SourceAuditService().audit_sources(_frames())
    assert _distribution(audit["transactions.csv"], "status") == {
        "SUCCESS": 17,
        "FAILED": 6,
        "CANCELLED": 1,
        "PENDING": 1,
        "PROCESSED": 1,
    }
    assert sum(_distribution(audit["transactions.csv"], "status").values()) == 26


def test_relationship_audit_detects_customer_join_fanout_but_not_transaction_key_join():
    frames = _frames()
    candidates = RelationshipDetector().detect(frames)
    audits = SourceAuditService().audit_relationships(frames, candidates)
    by_key = {item["left_column"]: item for item in audits}

    txn_id = by_key["txn_id"]
    assert txn_id["inner_join_rows"] == 20
    assert txn_id["matched_left_rows"] == txn_id["matched_right_rows"] == 20
    assert txn_id["fanout_risk"] is False

    customer_id = by_key["customer_id"]
    assert customer_id["inner_join_rows"] == 26
    assert customer_id["matched_left_rows"] == 26
    assert customer_id["matched_right_rows"] == 20
    assert customer_id["fanout_risk"] is True


def test_source_audit_preserves_decimal_precision_for_object_numeric_columns():
    from decimal import Decimal

    frame = pd.DataFrame({"amount": [Decimal("0.10"), Decimal("0.20"), Decimal("1.005")]})
    audit = SourceAuditService().audit_sources({"payments": frame})["payments"]
    summary = _numeric_summary(audit, "amount")
    assert summary["sum"] == "1.305"
    assert summary["minimum"] == "0.1"
    assert summary["maximum"] == "1.005"
