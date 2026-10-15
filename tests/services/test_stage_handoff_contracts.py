from app.artifacts.data_scope import DataScope
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.observability.stage_handoff import StageHandoffError, StageHandoffValidator
from app.state.platform_state import PlatformFactoryState


def test_schema_handoff_does_not_require_profile_created_by_later_normalization_stage():
    state = PlatformFactoryState(
        project_name="stage-contract-test",
        data_scope=DataScope(tenant_id="tenant", project_id="project", dataset_ids=["orders"]),
        source_profile=SourceProfile(source_type="csv", tables=[TableProfile(name="orders", row_count=1, columns=[ColumnProfile(name="ORDER_ID", data_type="int64", nullable=False, null_count=0)])], relationship_candidates=[]),
    )

    result = StageHandoffValidator.validate(state, "schema")

    assert result["status"] == "passed"
    assert "raw_source_profile" not in result["required_artifacts"]


def test_normalization_handoff_still_requires_raw_source_profile():
    state = PlatformFactoryState(
        project_name="stage-contract-test",
        data_scope=DataScope(tenant_id="tenant", project_id="project", dataset_ids=["orders"]),
        source_profile=SourceProfile(source_type="csv", tables=[TableProfile(name="orders", row_count=1, columns=[ColumnProfile(name="ORDER_ID", data_type="int64", nullable=False, null_count=0)])], relationship_candidates=[]),
        cleaned_table_map={"orders": "ORDERS_CLEANED"},
        dmf_quality_results=[{"metric": "ROW_COUNT", "status": "success"}],
    )

    try:
        StageHandoffValidator.validate(state, "normalization")
    except StageHandoffError as exc:
        assert "raw_source_profile" in str(exc)
    else:
        raise AssertionError("Normalization must require the raw source profile")



def test_handoff_rejects_nonempty_profile_without_real_column_or_row_evidence():
    state = PlatformFactoryState(
        project_name="stage-contract-test",
        data_scope=DataScope(tenant_id="tenant", project_id="project", dataset_ids=["events"]),
        source_profile=SourceProfile(
            source_type="csv",
            tables=[TableProfile(name="events", row_count=0, columns=[ColumnProfile(name="event_id", data_type="NUMBER", nullable=False, null_count=0)])],
            relationship_candidates=[],
        ),
        raw_source_profile=SourceProfile(
            source_type="csv",
            tables=[TableProfile(name="events", row_count=1, columns=[ColumnProfile(name="event_id", data_type="NUMBER", nullable=False, null_count=0)])],
            relationship_candidates=[],
        ),
        cleaned_table_map={"events": '"DB"."CLEANED"."EVENTS"'},
        dmf_quality_results=[{"metric": "NULL_COUNT", "status": "unavailable", "value": None}],
    )
    try:
        StageHandoffValidator.validate(state, "normalization")
    except StageHandoffError as exc:
        assert "row_count" in str(exc).lower() or "required row/null measurement" in str(exc).lower()
    else:
        raise AssertionError("Normalization must reject a non-empty artifact shell without usable evidence")


def test_handoff_returns_per_artifact_content_evidence():
    state = PlatformFactoryState(
        project_name="stage-contract-test",
        data_scope=DataScope(tenant_id="tenant", project_id="project", dataset_ids=["events"]),
        source_profile=SourceProfile(
            source_type="csv",
            tables=[TableProfile(name="events", row_count=1, columns=[ColumnProfile(name="event_id", data_type="NUMBER", nullable=False, null_count=0)])],
            relationship_candidates=[],
        ),
    )
    result = StageHandoffValidator.validate(state, "schema")
    assert result["artifact_evidence"]["source_profile"]["tables_count"] == 1
    assert result["content_contracts_checked"] >= 1
