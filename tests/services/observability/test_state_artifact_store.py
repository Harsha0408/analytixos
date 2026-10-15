import json
from pathlib import Path

import pytest

from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.observability.state_artifact_store import (
    MissingStateArtifactError,
    StateArtifactStore,
    StateArtifactStoreError,
)
from app.state.platform_state import PlatformFactoryState, StateSizeBudgetError


def large_profile(value_count: int = 30_000) -> SourceProfile:
    repeated = "sample-value-" + ("x" * 64)
    return SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="large_profile_table",
                row_count=value_count,
                columns=[
                    ColumnProfile(
                        name="description",
                        data_type="VARCHAR",
                        nullable=True,
                        null_count=0,
                        sample_values=[f"{i}-{repeated}" for i in range(value_count)],
                    )
                ],
            )
        ],
    )


def test_large_profile_is_externalized_and_restored_as_typed_object(tmp_path):
    state = PlatformFactoryState(project_name="test-large-profile", source_profile=large_profile())
    store = StateArtifactStore(tmp_path)

    before = state.state_size_report()
    assert before["total_bytes"] > 2_000_000

    metrics = store.compact_state(state, max_bytes=2_000_000)

    assert state.source_profile is None
    assert "source_profile" in state.state_artifact_refs
    assert metrics["state_bytes_after"] <= 2_000_000
    assert state.validate_state_size() <= 2_000_000
    assert list(tmp_path.rglob("*.json"))

    retrieval = store.hydrate_state(state)
    assert retrieval["artifact_count_restored"] == 1
    assert state.source_profile is not None
    assert isinstance(state.source_profile, SourceProfile)
    assert len(state.source_profile.tables[0].columns[0].sample_values) == 30_000
    assert "source_profile" not in state.state_artifact_refs


def test_remaining_oversize_reports_fields_without_losing_original_error(tmp_path):
    original_error = "normalization diagnostic " + ("E" * 2_100_000)
    state = PlatformFactoryState(
        project_name="test-budget-failure",
        source_profile=large_profile(value_count=15_000),
        errors=[original_error],
    )
    store = StateArtifactStore(tmp_path)

    with pytest.raises(StateArtifactStoreError, match="still exceeds checkpoint budget") as exc_info:
        store.compact_state(state, max_bytes=2_000_000)

    assert state.errors[0] == original_error
    assert "errors=" in str(exc_info.value)
    assert exc_info.value.report is not None
    assert exc_info.value.report["fields"][0]["field"] == "errors"
    assert state.state_artifact_refs.get("source_profile")
    with pytest.raises(StateSizeBudgetError) as size_exc:
        state.validate_state_size()
    assert size_exc.value.report["total_bytes"] > 2_000_000
    assert size_exc.value.report["fields"][0]["field"] == "errors"


def test_missing_artifact_fails_closed_without_placeholder_data(tmp_path):
    state = PlatformFactoryState(
        project_name="missing-ref",
        state_artifact_refs={
            "source_profile": {
                "field": "source_profile",
                "relative_path": "missing-ref/source_profile-deadbeef.json",
                "sha256": "deadbeef",
                "size_bytes": 5,
                "schema_version": 1,
            }
        },
    )

    with pytest.raises(MissingStateArtifactError, match="cannot continue"):
        StateArtifactStore(tmp_path).hydrate_state(state)
    assert state.source_profile is None
    assert "source_profile" in state.state_artifact_refs


def test_artifact_content_hash_detects_corruption(tmp_path):
    state = PlatformFactoryState(project_name="tamper", source_profile=large_profile(15_000))
    store = StateArtifactStore(tmp_path)
    store.compact_state(state, max_bytes=100_000)
    reference = state.state_artifact_refs["source_profile"]
    path = tmp_path / reference["relative_path"]
    path.write_text('{"fake":"data"}', encoding="utf-8")

    with pytest.raises(MissingStateArtifactError, match="SHA-256"):
        store.hydrate_state(state)


def test_identical_retry_is_content_addressed_and_does_not_duplicate_artifact(tmp_path):
    state = PlatformFactoryState(project_name="idempotent", source_profile=large_profile(15_000))
    store = StateArtifactStore(tmp_path)
    store.compact_state(state, max_bytes=100_000)
    first_reference = dict(state.state_artifact_refs["source_profile"])
    assert len(list(Path(tmp_path).rglob("*.json"))) == 1

    store.hydrate_state(state)
    store.compact_state(state, max_bytes=100_000)

    assert state.state_artifact_refs["source_profile"]["sha256"] == first_reference["sha256"]
    assert state.state_artifact_refs["source_profile"]["relative_path"] == first_reference["relative_path"]
    assert len(list(Path(tmp_path).rglob("*.json"))) == 1


def test_compaction_preserves_other_dataset_outcomes(tmp_path):
    outcomes = {f"dataset_{i}": {"status": "passed" if i != 4 else "failed", "rows": i * 100} for i in range(8)}
    state = PlatformFactoryState(
        project_name="batch-isolation",
        source_profile=large_profile(15_000),
        dataset_outcomes=outcomes.copy(),
    )
    store = StateArtifactStore(tmp_path)
    store.compact_state(state, max_bytes=100_000)
    store.hydrate_state(state)

    assert state.dataset_outcomes == outcomes
