from app.agents.base.bootstrap_agent import BootstrapAgent
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)


def test_bootstrap_agent_name():
    assert BootstrapAgent().name == "bootstrap_agent"


def test_bootstrap_initializes_workflow():
    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = BootstrapAgent().run(state)

    assert result.workflow_status == WorkflowStatus.RUNNING
    assert result.current_stage == WorkflowStage.INGESTION


def test_bootstrap_preserves_project_name():
    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = BootstrapAgent().run(state)

    assert result.project_name == "test_project"
