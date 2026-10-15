from pathlib import Path

import pandas as pd
import pytest

from app.services.business_key_inference import infer_business_key


def test_complete_unique_identifier_is_accepted():
    frame = pd.DataFrame({"customer_id": [101, 102, 103]})
    assert infer_business_key(file_path=Path("customers.csv"), dataframe=frame) == ["customer_id"]


def test_98_percent_unique_column_is_not_accepted_as_a_merge_key():
    # 49/50 unique values is the former unsafe 98% threshold.
    frame = pd.DataFrame({"record_id": list(range(1, 50)) + [49]})
    with pytest.raises(ValueError, match="No reliable business key"):
        infer_business_key(file_path=Path("events.csv"), dataframe=frame)


def test_identifier_with_null_value_is_not_accepted():
    frame = pd.DataFrame({"customer_id": [101, 102, None]})
    with pytest.raises(ValueError, match="No reliable business key"):
        infer_business_key(file_path=Path("customers.csv"), dataframe=frame)


def test_complete_unique_composite_key_is_supported():
    frame = pd.DataFrame({
        "group": ["A", "A", "B", "C"],
        "code": ["X", "Y", "Y", "Z"],
    })
    assert infer_business_key(file_path=Path("items.csv"), dataframe=frame) == ["group", "code"]


def test_composite_key_with_null_component_is_rejected():
    frame = pd.DataFrame({
        "group": ["A", "A", "B", "C"],
        "code": ["X", None, "Y", "Z"],
    })
    with pytest.raises(ValueError, match="No reliable business key"):
        infer_business_key(file_path=Path("items.csv"), dataframe=frame)


def test_no_reliable_key_does_not_fall_back_to_first_column():
    frame = pd.DataFrame({"description": ["same", "same", "other", "other"]})
    with pytest.raises(ValueError, match="No reliable business key"):
        infer_business_key(file_path=Path("descriptions.csv"), dataframe=frame)


def test_empty_file_rows_are_rejected():
    frame = pd.DataFrame({"customer_id": pd.Series(dtype="int64")})
    with pytest.raises(ValueError, match="file has no rows"):
        infer_business_key(file_path=Path("empty.csv"), dataframe=frame)
