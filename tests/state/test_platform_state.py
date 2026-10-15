import pytest
from pydantic import ValidationError

from app.state.platform_state import (
    ApprovalStatus,
    BatchMetadata,
    IngestionMode,
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)


def test_initial_state():
    state = PlatformFactoryState(
        project_name="test_project"
    )

    assert state.workflow_status == WorkflowStatus.NOT_STARTED
    assert state.current_stage is None
    assert state.retry_count == 0
    assert state.source_profile is None
    assert state.kpi_catalog is None


def test_initial_batch_state():
    state = PlatformFactoryState(
        project_name="test_project",
        ingestion_mode=IngestionMode.INITIAL_BATCH,
        batch=BatchMetadata(
            batch_id="batch_001",
            records_received=100,
        ),
    )

    assert state.ingestion_mode == IngestionMode.INITIAL_BATCH
    assert state.batch.records_received == 100
    assert state.batch.previous_batch_id is None


def test_incremental_batch_state():
    state = PlatformFactoryState(
        project_name="test_project",
        ingestion_mode=IngestionMode.INCREMENTAL_BATCH,
        batch=BatchMetadata(
            batch_id="batch_002",
            previous_batch_id="batch_001",
            records_received=105,
        ),
    )

    assert state.ingestion_mode == IngestionMode.INCREMENTAL_BATCH
    assert state.batch.previous_batch_id == "batch_001"
    assert state.batch.records_received == 105


def test_negative_retry_count_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            retry_count=-1,
        )


def test_negative_max_retries_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            max_retries=-1,
        )


def test_invalid_workflow_status_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            workflow_status="invalid",
        )


def test_invalid_workflow_stage_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            current_stage="invalid",
        )


def test_invalid_ingestion_mode_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            ingestion_mode="realtime",
        )


def test_invalid_approval_status_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            approvals={
                "kpi": "invalid",
            },
        )


def test_empty_project_name_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="",
        )


def test_negative_records_received_rejected():
    with pytest.raises(ValidationError):
        BatchMetadata(
            batch_id="batch_001",
            records_received=-1,
        )


def test_empty_batch_id_rejected():
    with pytest.raises(ValidationError):
        BatchMetadata(
            batch_id="",
            records_received=100,
        )


def test_approval_state_supported():
    state = PlatformFactoryState(
        project_name="test_project",
        approvals={
            "kpi": ApprovalStatus.APPROVED,
            "semantic": ApprovalStatus.PENDING,
            "deployment": ApprovalStatus.REJECTED,
        },
    )

    assert state.approvals.kpi == ApprovalStatus.APPROVED
    assert state.approvals.semantic == ApprovalStatus.PENDING
    assert state.approvals.deployment == ApprovalStatus.REJECTED


def test_error_collection():
    state = PlatformFactoryState(
        project_name="test_project",
        errors=[
            "Schema validation failed",
            "Repair attempt required",
        ],
    )

    assert len(state.errors) == 2


def test_unknown_state_field_rejected():
    with pytest.raises(ValidationError):
        PlatformFactoryState(
            project_name="test_project",
            hallucinated_field="bad",
        )

def test_incremental_merge_state():
    state = PlatformFactoryState(
        project_name="test_project",
        ingestion_mode=IngestionMode.INCREMENTAL_BATCH,
        batch=BatchMetadata(
            batch_id="batch_002",
            previous_batch_id="batch_001",
            records_received=105,
            incremental_strategy="merge",
            records_inserted=3,
            records_updated=2,
        ),
    )

    assert state.batch.incremental_strategy.value == "merge"
    assert state.batch.records_inserted == 3
    assert state.batch.records_updated == 2


def test_negative_inserted_records_rejected():
    with pytest.raises(ValidationError):
        BatchMetadata(
            batch_id="batch_002",
            records_received=100,
            records_inserted=-1,
        )


def test_negative_updated_records_rejected():
    with pytest.raises(ValidationError):
        BatchMetadata(
            batch_id="batch_002",
            records_received=100,
            records_updated=-1,
        )


def test_invalid_incremental_strategy_rejected():
    with pytest.raises(ValidationError):
        BatchMetadata(
            batch_id="batch_002",
            records_received=100,
            incremental_strategy="cdc_stream",
        )

def test_state_size_report_is_byte_based_and_orders_largest_fields():
    state = PlatformFactoryState(
        project_name="size-report",
        errors=["é" * 1000],
        dataset_outcomes={"dataset_a": {"status": "passed"}},
    )
    report = state.state_size_report()
    assert report["total_bytes"] > 1000
    assert report["fields"][0]["field"] == "errors"
    assert report["fields"][0]["bytes"] > 2000
