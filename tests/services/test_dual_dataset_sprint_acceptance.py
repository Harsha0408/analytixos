from pathlib import Path
import pandas as pd

from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
from app.services.analytics.data_quality import DataQualityService
from app.services.analytics.duplicate_detection import NearDuplicateDetector
from app.services.analytics.relationship_detector import RelationshipDetector

DATA = Path(__file__).resolve().parents[1] / "golden" / "datasets"


def _read(name):
    return pd.read_csv(DATA / name)


def test_source_files_have_no_nulls_and_quality_profile_preserves_separate_schemas():
    frames = {
        name: _read(name)
        for name in ("transactions.csv", "disputes.csv", "restaurants.csv", "reviews.csv", "reservations.csv")
    }
    assert all(int(frame.isna().sum().sum()) == 0 for frame in frames.values())
    agent = DataPreparationAgent.__new__(DataPreparationAgent)
    agent.dq = DataQualityService()
    profile = agent._combined_quality(frames)
    assert profile.total_null_cells == 0
    assert profile.total_cells == sum(frame.shape[0] * frame.shape[1] for frame in frames.values())
    assert profile.duplicate_rows == 0


def test_near_duplicate_event_detection_is_review_only_and_schema_driven():
    transactions = _read("transactions.csv")
    candidates = NearDuplicateDetector().detect("transactions", transactions)
    assert len(candidates) == 6
    assert all(candidate["review_required"] for candidate in candidates)
    assert all(candidate["action"] == "REVIEW_ONLY" for candidate in candidates)
    assert all(candidate["matching_field_count"] >= 3 for candidate in candidates)
    assert all(candidate["time_delta_seconds"] <= 120 for candidate in candidates)


def test_relationship_detector_reports_observed_customer_cardinality():
    transactions = _read("transactions.csv")
    disputes = _read("disputes.csv")
    candidates = RelationshipDetector().detect({"transactions": transactions, "disputes": disputes})
    customer_edges = [candidate for candidate in candidates if candidate.left_column.lower() == "customer_id" and candidate.right_column.lower() == "customer_id"]
    assert customer_edges
    # Customer is repeated in transactions but unique in disputes. That is a
    # many-to-one candidate, not a transaction-level foreign-key guarantee.
    assert customer_edges[0].cardinality == "many_to_one"


def test_many_to_many_candidates_are_not_auto_validated():
    left = pd.DataFrame({"entity_id": [1, 2, 3, 4], "shared_key": ["A", "A", "B", "B"], "left_value": [10, 11, 12, 13]})
    right = pd.DataFrame({"other_id": [5, 6, 7, 8], "shared_key": ["A", "A", "B", "B"], "right_value": [20, 21, 22, 23]})
    candidates = RelationshipDetector().detect({"left": left, "right": right})
    shared = [candidate for candidate in candidates if candidate.left_column == "shared_key" and candidate.right_column == "shared_key"]
    assert shared and shared[0].cardinality == "many_to_many"
    assert not shared[0].validated


def test_restaurant_join_fanout_regression_has_known_source_grain():
    restaurants = _read("restaurants.csv")
    reviews = _read("reviews.csv")
    reservations = _read("reservations.csv")
    assert len(restaurants) == 15 and len(reviews) == 15 and len(reservations) == 8
    assert int(reservations["party_size"].sum()) == 34
    assert reviews["restaurant_id"].isin(restaurants["restaurant_id"]).all()
    assert reservations["restaurant_id"].isin(restaurants["restaurant_id"]).all()
    raw_join = restaurants.merge(reviews, on="restaurant_id", how="left").merge(reservations, on="restaurant_id", how="left")
    assert int(raw_join["party_size"].sum()) == 38
    assert len(raw_join.dropna(subset=["reservation_id"])) == 9
    assert round(float(restaurants["aggregate_rating"].mean()), 4) == 4.3133
    assert round(float(reviews["rating"].mean()), 4) == 4.2667


def test_payment_dataset_relationship_is_transaction_key_not_customer_fanout():
    transactions = _read("transactions.csv")
    disputes = _read("disputes.csv")
    txn_join = transactions.merge(disputes, on="txn_id", how="left", suffixes=("_transaction", "_dispute"))
    assert len(txn_join) == len(transactions)
    assert int(txn_join["dispute_id"].notna().sum()) == len(disputes)
    assert int(txn_join["dispute_id"].isna().sum()) == len(transactions) - len(disputes)
    assert round(len(disputes) / len(transactions), 6) == 0.769231


def test_near_duplicate_detection_is_not_dataset_specific():
    detector = NearDuplicateDetector()
    for name in ("disputes.csv", "restaurants.csv", "reviews.csv", "reservations.csv"):
        assert detector.detect(name, _read(name)) == []


def test_missingness_classifications_are_disjoint_and_require_explicit_context():
    service = DataQualityService()
    frame = pd.DataFrame({"left_value": [None, 2, None, 4], "right_value": [None, None, None, 3]})
    source_frame = pd.DataFrame({"left_value": [None, 2, 7, 4], "right_value": [None, 5, None, 3]})
    applicable = pd.DataFrame({"left_value": [True, True, True, True], "right_value": [False, True, True, True]})
    unmatched = pd.DataFrame({"left_value": [False, False, False, False], "right_value": [False, False, True, False]})
    profile = service.profile(
        "example", frame, source_frame=source_frame,
        applicability_mask=applicable, unmatched_join_mask=unmatched,
    )
    assert profile.total_null_cells == 5
    assert profile.null_classification_counts == {
        "source_missing": 1,
        "not_applicable": 1,
        "unmatched_join": 1,
        "parse_failure": 2,
        "unclassified_missing": 0,
    }
    plain = service.profile("example", frame)
    assert plain.null_classification_counts == {
        "source_missing": 0,
        "not_applicable": 0,
        "unmatched_join": 0,
        "parse_failure": 0,
        "unclassified_missing": 5,
    }


def test_dataset_expected_results_oracle_matches_uploaded_fixtures():
    import json
    oracle = json.loads((DATA.parent / "dataset_expected_results.json").read_text(encoding="utf-8"))
    for name, expected in oracle["sources"].items():
        frame = _read(name)
        assert len(frame) == expected["rows"]
        assert len(frame.columns) == expected["columns"]
        assert int(frame.shape[0] * frame.shape[1]) == expected["cells"]
        assert int(frame.isna().sum().sum()) == expected["null_cells"]
        assert int(frame.duplicated().sum()) == expected["exact_duplicate_rows"]
        assert list(frame.columns) == expected["column_names"]
    assert oracle["relationships"]["raw_dispute_link_rate"] == 0.769231
    assert oracle["join_fanout_regression"]["correct_party_size_sum"] == 34
    assert oracle["join_fanout_regression"]["naive_join_party_size_sum"] == 38
    assert len(oracle["near_duplicate_candidates"]["transactions.csv"]) == 6
    # Cross-fact denominators are computed independently: 20 disputes / 26
    # transaction rows, not 20 / a join multiplied by customer-level duplicates.
    assert round(20 / 26, 6) == oracle["relationships"]["raw_dispute_link_rate"]
    assert round(61569 / 69486, 6) == 0.886063


def test_unclassified_missingness_does_not_recommend_destructive_column_drop():
    service = DataQualityService()
    frame = pd.DataFrame({"sparse_field": [None, None, None, 1]})
    profile = service.profile("example", frame)
    assert profile.recommendations
    assert profile.recommendations[0].recommended_strategy == "REVIEW_MISSINGNESS"
    assert "cause is unclassified" in profile.recommendations[0].rationale



def test_time_series_with_many_entities_at_same_timestamp_avoids_cross_entity_duplicate_noise():
    frame = pd.DataFrame({
        "date": ["2025-01-01"] * 20 + ["2025-02-01"] * 20,
        "series_id": [f"S{i:02d}" for i in range(20)] * 2,
        "item": [f"Item {i:02d}" for i in range(20)] * 2,
        "category": [f"Category {i % 4}" for i in range(20)] * 2,
        "unit": [f"Unit {i % 3}" for i in range(20)] * 2,
        "price": [float(i + 1) for i in range(20)] + [float(i + 1.1) for i in range(20)],
    })
    detector = NearDuplicateDetector(max_rows=100)
    assert detector.detect("monthly_prices", frame) == []


def test_summary_date_boundaries_are_not_treated_as_event_timestamps():
    frame = pd.DataFrame({
        "item": [f"Item {i:02d}" for i in range(20)],
        "first_date": ["2015-01-01"] * 20,
        "last_date": ["2026-07-01"] * 20,
        "first_price": [float(i + 1) for i in range(20)],
        "last_price": [float(i + 2) for i in range(20)],
        "pct_change_12mo_avg": [float(i + 3) for i in range(20)],
    })
    assert NearDuplicateDetector(max_rows=100).detect("item_summary", frame) == []
