import pandas as pd

from app.artifacts.data_preparation import CleaningAction
from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
from app.services.analytics.data_preparation import DataPreparationService


def test_prepare_normalizes_names_whitespace_and_empty_text_to_null():
    service = DataPreparationService()
    source = pd.DataFrame({" Customer Name ": [" Alice ", "", "Bob"]})

    cleaned, recommendations = service.prepare("customers", source)

    assert list(cleaned.columns) == ["customer_name"]
    assert cleaned.loc[0, "customer_name"] == "Alice"
    assert pd.isna(cleaned.loc[1, "customer_name"])
    assert cleaned.loc[2, "customer_name"] == "Bob"
    actions = {item.action for item in recommendations}
    assert CleaningAction.NORMALIZE_COLUMN_NAME in actions
    assert CleaningAction.TRIM_TEXT in actions
    assert CleaningAction.EMPTY_TO_NULL in actions
    # Preparation never mutates the raw input dataframe.
    assert source.columns.tolist() == [" Customer Name "]
    assert source.iloc[0, 0] == " Alice "


def test_prepare_flags_mixed_numeric_values_instead_of_lossy_cast():
    service = DataPreparationService()
    source = pd.DataFrame({"amount": ["10", "20", "oops", "30"]})

    cleaned, recommendations = service.prepare("orders", source)

    assert cleaned["amount"].tolist() == ["10", "20", "oops", "30"]
    assert any(
        item.action == CleaningAction.FLAG_INVALID_VALUES and not item.applied
        for item in recommendations
    )


def test_exact_duplicates_are_preserved_by_default_and_audited():
    service = DataPreparationService()
    source = pd.DataFrame({"category": ["A", "A", "B"], "amount": [10, 10, 20]})

    cleaned, applied, review = service.apply_quality_fixes("facts", source)

    assert len(cleaned) == 3
    assert len(source) == 3  # raw data was not mutated
    assert not any(item.action == CleaningAction.REMOVE_EXACT_DUPLICATES and item.applied for item in applied)
    assert any(item.column == "__ROW__" and not item.applied for item in review)


def test_exact_duplicate_removal_requires_explicit_policy(monkeypatch):
    monkeypatch.setattr(DataPreparationService, "AUTO_DROP_EXACT_DUPLICATES", True)
    service = DataPreparationService()
    source = pd.DataFrame({"category": ["A", "A", "B"], "amount": [10, 10, 20]})

    cleaned, applied, _ = service.apply_quality_fixes("facts", source)

    assert len(cleaned) == 2
    assert any(item.action == CleaningAction.REMOVE_EXACT_DUPLICATES and item.applied for item in applied)


def test_cross_file_mapping_uses_name_and_value_evidence_for_abbreviations():
    service = DataPreparationService()
    tables = {
        "customers": pd.DataFrame({"customer_name": ["Alice", "Bob", "Cara"]}),
        "orders": pd.DataFrame({"c_name": ["Alice", "Bob", "Cara"]}),
    }

    candidates = service.mapping_candidates(tables)
    assert candidates
    assert candidates[0].confidence >= service.CROSS_FILE_MAPPING_MIN_CONFIDENCE
    mapped, column_map = service.canonicalize_cross_file_columns(tables, candidates)

    assert mapped["customers"].columns.tolist() == ["customer_name"]
    assert mapped["orders"].columns.tolist() == ["customer_name"]
    assert column_map["orders"]["c_name"] == "customer_name"
    assert "c_name" in tables["orders"].columns  # source names preserved in source frames


def test_cross_file_mapping_keeps_ambiguous_candidate_separate_below_threshold(monkeypatch):
    service = DataPreparationService()
    monkeypatch.setattr(DataPreparationService, "CROSS_FILE_MAPPING_MIN_CONFIDENCE", 0.95)
    tables = {
        "customers": pd.DataFrame({"customer_name": ["Alice", "Bob", "Cara"]}),
        "inventory": pd.DataFrame({"region_code": ["Alice", "Bob", "Cara"]}),
    }

    candidates = service.mapping_candidates(tables)
    mapped, column_map = service.canonicalize_cross_file_columns(tables, candidates)

    assert mapped["customers"].columns.tolist() == ["customer_name"]
    assert mapped["inventory"].columns.tolist() == ["region_code"]



def test_key_inference_does_not_promote_nullable_unique_numeric_measure():
    frame = pd.DataFrame({
        "item": ["Alpha", "Bravo", "Charlie", "Delta"],
        "first_price": [1.11, 2.22, 3.33, 4.44],
        "pct_change_12mo_avg": [2.1, 3.2, None, 4.3],
    })
    assert DataPreparationAgent._infer_key(frame) == ["item"]


def test_key_inference_returns_no_primary_key_when_only_numeric_measures_are_unique():
    frame = pd.DataFrame({
        "measure_a": [1.1, 2.2, 3.3],
        "measure_b": [11.0, 22.0, 33.0],
        "nullable_measure": [100.0, None, 300.0],
    })
    assert DataPreparationAgent._infer_key(frame) == []


def test_key_inference_finds_complete_time_series_composite_key():
    frame = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01", "2025-02-01", "2025-02-01"],
        "series_id": ["S1", "S2", "S1", "S2"],
        "price": [1.1, 2.2, 1.2, 2.3],
    })
    key = DataPreparationAgent._infer_key(frame)
    assert len(key) == 2
    assert set(key) == {"date", "series_id"}


def test_explicit_forward_fill_requires_and_uses_declared_order_and_group():
    service = DataPreparationService()
    source = pd.DataFrame({
        "series": ["a", "a", "a", "b", "b"],
        "period": [1, 2, 3, 1, 2],
        "measurement": [10.0, None, 12.0, 20.0, None],
    })
    cleaned, applied, review = service.apply_quality_fixes(
        "observations", source,
        overrides={"observations.measurement": {
            "strategy": "FORWARD_FILL", "order_by": "period", "group_by": ["series"], "max_fill_gap": 1,
        }},
    )
    assert cleaned["measurement"].tolist() == [10.0, 10.0, 12.0, 20.0, 20.0]
    recommendation = next(item for item in applied if item.column == "measurement")
    assert recommendation.parameters["order_by"] == "period"
    assert recommendation.parameters["group_by"] == "series"
    assert recommendation.affected_values == 2
    assert source["measurement"].isna().sum() == 2
    assert isinstance(review, list)


def test_unique_numeric_measure_is_not_misclassified_as_identifier_for_null_filling():
    service = DataPreparationService()
    source = pd.DataFrame({"measurement": [1.0, None, 3.0]})
    cleaned, applied, review = service.apply_quality_fixes(
        "observations", source, overrides={"observations.measurement": "MEDIAN"}
    )
    assert cleaned["measurement"].isna().sum() == 0
    assert any(item.column == "measurement" and item.applied for item in applied)
    assert not any(item.column == "measurement" and item.parameters.get("identifier_role") for item in review)


def test_incompatible_fill_strategy_is_recorded_without_dropping_dataset():
    service = DataPreparationService()
    source = pd.DataFrame({"measurement": ["10", None, "20"]})
    cleaned, applied, review = service.apply_quality_fixes(
        "observations", source, overrides={"observations.measurement": "MEDIAN"}
    )
    assert cleaned["measurement"].tolist() == ["10", None, "20"]
    assert not any(item.column == "measurement" and item.applied for item in applied)
    assert any("requires a numeric column" in item.rationale for item in review)


def test_all_null_numeric_imputation_is_audited_as_no_op():
    service = DataPreparationService()
    source = pd.DataFrame({"measurement": pd.Series([None, None, None], dtype="float64")})
    cleaned, applied, review = service.apply_quality_fixes(
        "observations", source, overrides={"observations.measurement": "MEDIAN"}
    )
    assert cleaned["measurement"].isna().all()
    assert not any(item.column == "measurement" and item.applied for item in applied)
    recommendation = next(item for item in review if item.column == "measurement")
    assert "no observed donor values" in recommendation.rationale
    assert recommendation.parameters["donor_values"] == 0
