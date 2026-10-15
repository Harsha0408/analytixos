import pandas as pd
import pytest

from app.services.analytics.data_quality import DataQualityService


def test_knn_imputation_fills_numeric_nulls():
    pytest.importorskip("sklearn")
    frame = pd.DataFrame({"x": [1.0, 2.0, None, 4.0], "y": [1.0, 2.0, 3.0, 4.0]})
    result = DataQualityService().apply(frame, {"x": "KNN"})
    assert result["x"].isna().sum() == 0
