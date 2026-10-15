"""Independent golden-value checks for the synthetic transaction/dispute fixtures.

These are arithmetic oracles, not claims that AI semantic classification has
already run. They protect dashboard KPI values and join-denominator assumptions.
"""
from pathlib import Path
import pandas as pd

from app.services.analytics.duplicate_detection import NearDuplicateDetector

DATA = Path(__file__).resolve().parents[1] / "golden" / "datasets"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def test_transaction_and_dispute_overview_kpis_match_independent_oracle():
    transactions = _read("transactions.csv")
    disputes = _read("disputes.csv")

    assert len(transactions) == 26
    assert transactions["txn_id"].nunique() == 26
    assert round(float(transactions["amount"].sum()), 2) == 69486.00
    assert round(float(transactions["amount"].mean()), 2) == 2672.54
    assert float(transactions["amount"].min()) == 220.0
    assert float(transactions["amount"].max()) == 25000.0

    assert len(disputes) == 20
    assert disputes["dispute_id"].nunique() == 20
    assert round(float(disputes["amount"].sum()), 2) == 61569.00
    assert round(float(disputes["amount"].mean()), 2) == 3078.45
    assert float(disputes["amount"].min()) == 220.0
    assert float(disputes["amount"].max()) == 25000.0


def test_duplicate_event_candidates_remain_review_only_and_reconcile_amount():
    transactions = _read("transactions.csv")
    candidates = NearDuplicateDetector().detect("transactions", transactions)

    assert len(candidates) == 6
    assert all(item["action"] == "REVIEW_ONLY" for item in candidates)
    assert all(item["review_required"] for item in candidates)

    # Amount of the six candidate duplicate rows; do not treat this as an
    # automatically authorized financial adjustment.
    duplicate_row_ids = {
        item["right_identifier_values"]["txn_id"] for item in candidates
    }
    duplicate_rows = transactions[transactions["txn_id"].isin(duplicate_row_ids)]
    assert len(duplicate_rows) == 6
    assert round(float(duplicate_rows["amount"].sum()), 2) == 7917.00
    assert round(float(transactions["amount"].sum() - duplicate_rows["amount"].sum()), 2) == 61569.00


def test_transaction_to_dispute_join_preserves_transaction_grain():
    transactions = _read("transactions.csv")
    disputes = _read("disputes.csv")
    joined = transactions.merge(disputes, on="txn_id", how="left", suffixes=("_txn", "_dispute"))

    assert len(joined) == len(transactions) == 26
    assert int(joined["dispute_id"].notna().sum()) == 20
    # This check catches row-multiplication regressions that could inflate KPIs.
    assert round(float(joined["amount_txn"].sum()), 2) == 69486.00
