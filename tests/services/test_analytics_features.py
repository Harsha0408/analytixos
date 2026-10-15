import pandas as pd
import pytest

from app.services.analytics.analytics_service import AnalyticsService
from app.services.analytics.data_quality import DataQualityService
from app.services.analytics.relationship_detector import RelationshipDetector


def test_relationship_detector_requires_data_evidence():
    left = pd.DataFrame({"KEY": [1, 2, 3], "VALUE": [10, 20, 30]})
    right = pd.DataFrame({"KEY": [1, 2, 2], "OTHER": [4, 5, 6]})
    candidates = RelationshipDetector().detect({"left": left, "right": right})
    assert candidates
    assert candidates[0].validated is True
    assert candidates[0].cardinality == "one_to_many"


def test_unrelated_tables_are_not_forced_into_relationship():
    left = pd.DataFrame({"A": [1, 2, 3]})
    right = pd.DataFrame({"B": [10, 20, 30]})
    assert RelationshipDetector().detect({"left": left, "right": right}) == []


def test_data_quality_recommends_numeric_imputation():
    frame = pd.DataFrame({"amount": [10.0, 20.0, None, 40.0]})
    profile = DataQualityService().profile("t", frame)
    assert profile.total_null_cells == 1
    assert profile.recommendations[0].recommended_strategy in {"MEAN", "MEDIAN"}


def test_data_quality_apply_median():
    frame = pd.DataFrame({"amount": [10.0, 20.0, None, 100.0]})
    result = DataQualityService().apply(frame, {"amount": "MEDIAN"})
    assert result["amount"].isna().sum() == 0
    assert result.loc[2, "amount"] == 20.0


def test_data_quality_forward_and_backward_fill():
    frame = pd.DataFrame({"sequence": [1, 2, 3], "value": [1, None, 3]})
    service = DataQualityService()
    assert service.apply(frame, {"value": "FORWARD_FILL"}, order_by="sequence").loc[1, "value"] == 1
    assert service.apply(frame, {"value": "BACKWARD_FILL"}, order_by="sequence").loc[1, "value"] == 3


def test_forward_fill_requires_explicit_order_by():
    frame = pd.DataFrame({"value": [1, None, 3]})
    with pytest.raises(ValueError, match="requires an explicit order_by"):
        DataQualityService().apply(frame, {"value": "FORWARD_FILL"})


def test_forward_fill_respects_entity_boundaries():
    frame = pd.DataFrame({"entity": ["a", "b", "a", "b"], "sequence": [1, 1, 2, 2], "value": [5, 9, None, None]})
    result = DataQualityService().apply(frame, {"value": "FORWARD_FILL"}, order_by="sequence", group_by=["entity"])
    assert result["value"].tolist() == [5, 9, 5, 9]


def test_pivot_is_generic():
    frame = pd.DataFrame({"region": ["A", "A", "B"], "month": ["Jan", "Feb", "Jan"], "amount": [10, 20, 30]})
    result = AnalyticsService().pivot(frame, "region", "month", "amount", "sum")
    assert result.loc["A", "Jan"] == 10
    assert result.loc["A", "Feb"] == 20


def test_diagnostic_correlation_is_available():
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8], "segment": ["a", "a", "b", "b"]})
    profile = AnalyticsService().diagnostic("t", frame)
    assert any(item["correlation"] > 0.99 for item in profile.correlations)
