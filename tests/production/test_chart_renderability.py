from __future__ import annotations

import pandas as pd

from types import SimpleNamespace

from app.services.analytics.visualization_contract import visualization_result_is_usable
from streamlit_app.chart_quality import prepare_numeric_chart_frame


def test_nonnumeric_chart_values_are_not_presented_as_an_empty_chart():
    original = pd.DataFrame({"DIMENSION": ["a", "b"], "VALUE": ["unknown", "n/a"]})
    prepared = prepare_numeric_chart_frame(original)
    assert prepared.empty
    # The source/evidence table remains intact for user review.
    assert original["VALUE"].tolist() == ["unknown", "n/a"]


def test_numeric_chart_values_are_coerced_and_invalid_rows_are_removed():
    original = pd.DataFrame({"DIMENSION": ["a", "b", "c"], "VALUE": ["1.5", "bad", 3]})
    prepared = prepare_numeric_chart_frame(original)
    assert prepared["DIMENSION"].tolist() == ["a", "c"]
    assert prepared["VALUE"].tolist() == [1.5, 3.0]
    assert len(original) == 3


def _chart_result(rows, kind="bar"):
    return SimpleNamespace(
        status="success", quality_status="passed", rows=rows,
        visualization_type=kind,
    )


def test_chart_contract_rejects_non_numeric_values_even_when_sql_succeeded():
    result = _chart_result([
        {"DIMENSION": "a", "VALUE": "unknown"},
        {"DIMENSION": "b", "VALUE": "n/a"},
    ])
    assert not visualization_result_is_usable(result)


def test_chart_contract_rejects_nan_and_infinite_values():
    assert not visualization_result_is_usable(_chart_result([{"DIMENSION": "a", "VALUE": "NaN"}]))
    assert not visualization_result_is_usable(_chart_result([{"DIMENSION": "a", "VALUE": "inf"}]))


def test_chart_contract_accepts_numeric_strings_and_grouped_numbers_case_insensitively():
    result = _chart_result([
        {"Dimension": "first", "Value": "1,234.50"},
        {"Dimension": "second", "Value": "bad"},
    ])
    assert visualization_result_is_usable(result)


def test_histogram_and_kpi_require_a_finite_numeric_value():
    assert visualization_result_is_usable(_chart_result([{"value": "12.5"}], "kpi"))
    assert not visualization_result_is_usable(_chart_result([{"VALUE": None}], "histogram"))


def test_table_can_still_be_reviewable_without_a_numeric_measure():
    assert visualization_result_is_usable(_chart_result([{"category": "unknown", "note": "source value"}], "table"))


def test_chart_frame_preparation_parses_grouped_numeric_strings_consistently():
    original = pd.DataFrame({"DIMENSION": ["a", "b"], "VALUE": ["1,234.50", "unknown"]})
    prepared = prepare_numeric_chart_frame(original)
    assert prepared["DIMENSION"].tolist() == ["a"]
    assert prepared["VALUE"].tolist() == [1234.5]
