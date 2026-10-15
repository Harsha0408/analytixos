"""Cross-shape regression benchmarks for dataset-general analytics behavior.

These tests use synthetic, domain-neutral fixtures. They must exercise behavior
by schema/data evidence and must not cause the runtime to branch on test names.
"""
from __future__ import annotations

import pandas as pd

from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
from app.services.analytics.duplicate_detection import NearDuplicateDetector
from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService


def test_nullable_unique_numeric_measure_is_not_promoted_to_primary_key():
    frame = pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03", "2024-04"],
        "change_ratio": [0.1, None, 0.3, 0.4],
        "observed_value": [10.0, 11.0, 12.0, 13.0],
    })
    inferred = DataPreparationAgent._infer_key(frame)
    assert inferred != ["change_ratio"]
    assert inferred != ["observed_value"]


def test_entity_time_series_uses_complete_composite_key_when_supported_by_evidence():
    frame = pd.DataFrame({
        "series_code": ["A", "A", "B", "B"],
        "period_date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-01-01", "2024-02-01"]),
        "measure": [10.0, 11.0, 20.0, 21.0],
    })
    inferred = DataPreparationAgent._infer_key(frame)
    assert set(inferred) == {"series_code", "period_date"}


def test_summary_boundaries_do_not_create_same_time_near_duplicate_events():
    frame = pd.DataFrame({
        "entity_label": [f"entity-{i}" for i in range(30)],
        "first_observed_date": ["2019-01-01"] * 30,
        "last_observed_date": ["2025-01-01"] * 30,
        "start_value": [float(i) for i in range(30)],
        "end_value": [float(i + 1) for i in range(30)],
    })
    assert NearDuplicateDetector(max_rows=100).detect("summary", frame) == []


def test_long_format_series_same_timestamp_is_partitioned_by_entity():
    rows = []
    for month in ("2024-01-01", "2024-02-01", "2024-03-01"):
        for entity in range(40):
            rows.append({
                "period_date": month,
                "series_code": f"S{entity:03d}",
                "category": f"C{entity % 5}",
                "measure": entity * 2.0 + (0.25 if month != "2024-01-01" else 0.0),
            })
    frame = pd.DataFrame(rows)
    assert NearDuplicateDetector(max_rows=500).detect("long_series", frame) == []


def test_null_dmf_type_support_is_conservative_for_boolean_and_variant():
    assert not SnowflakeDataQualityService._supports_null_dmf_type("BOOLEAN")
    assert not SnowflakeDataQualityService._supports_null_dmf_type("VARIANT")
    assert SnowflakeDataQualityService._supports_null_dmf_type("VARCHAR")
    assert SnowflakeDataQualityService._supports_null_dmf_type("NUMBER(18,2)")
    assert SnowflakeDataQualityService._supports_null_dmf_type("TIMESTAMP_NTZ")


def test_source_profiling_tolerates_nested_object_cells_without_aborting_frame():
    frame = pd.DataFrame({
        "entity_label": [{"source": "a"}, {"source": "b"}, None],
        "measure": [1.0, 2.0, None],
    })
    profile = DataPreparationAgent._profile("nested_payload", frame)
    assert profile.row_count == 3
    assert len(profile.columns) == 2
    assert next(column for column in profile.columns if column.name == "entity_label").null_count == 1
