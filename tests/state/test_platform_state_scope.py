import pytest

from app.state.platform_state import PlatformFactoryState
from app.artifacts.data_scope import DataScope


def test_require_data_scope_returns_scope():
    state = PlatformFactoryState(
        project_name="test_project",
        data_scope=DataScope(
            tenant_id="tenant_001",
            project_id="project_001",
            dataset_ids=[
                "dataset_001",
                "dataset_002",
            ],
        ),
    )

    scope = state.require_data_scope()

    assert scope.tenant_id == "tenant_001"
    assert scope.project_id == "project_001"
    assert scope.dataset_ids == [
        "dataset_001",
        "dataset_002",
    ]


def test_require_data_scope_rejects_missing_scope():
    state = PlatformFactoryState(
        project_name="test_project"
    )

    with pytest.raises(
        ValueError,
        match="Workflow execution requires a DataScope",
    ):
        state.require_data_scope()