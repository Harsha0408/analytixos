from enum import Enum

from app.artifacts.data_scope import DataScope
from app.state.platform_state import IngestionMode, PlatformFactoryState, WorkflowStatus
from app.services.observability.checkpoint_serde import checkpoint_data_types
from app.artifacts.kpi_execution_result import KPIExecutionResult
from app.artifacts.validation_report import ValidationReport
from app.artifacts.source_profile import SourceProfile


def test_checkpoint_serde_allowlists_application_owned_artifact_types():
    types = checkpoint_data_types()
    identifiers = {(item.__module__, item.__name__) for item in types}
    assert (DataScope.__module__, DataScope.__name__) in identifiers
    assert (WorkflowStatus.__module__, WorkflowStatus.__name__) in identifiers
    assert (IngestionMode.__module__, IngestionMode.__name__) in identifiers
    assert (KPIExecutionResult.__module__, KPIExecutionResult.__name__) in identifiers
    assert (ValidationReport.__module__, ValidationReport.__name__) in identifiers
    assert (SourceProfile.__module__, SourceProfile.__name__) in identifiers
    assert all(module.startswith(("app.artifacts.", "app.state.platform_state")) for module, _ in identifiers)


def test_legacy_checkpoint_enum_values_are_rebound_to_current_state_contract():
    state = PlatformFactoryState(project_name="checkpoint-test")
    stale_enum = Enum("IngestionMode", {"INITIAL_BATCH": "initial_batch", "INCREMENTAL_BATCH": "incremental_batch"})
    state.ingestion_mode = stale_enum.INITIAL_BATCH

    # model_dump itself must normalize values even when an agent/UI path serializes
    # state without going through the workflow's explicit checkpoint boundary.
    dumped = state.model_dump(mode="json", warnings="error")
    assert state.ingestion_mode is IngestionMode.INITIAL_BATCH
    assert dumped["ingestion_mode"] == "initial_batch"
