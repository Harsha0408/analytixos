from app.repositories.workflow_run_repository import (
    FileWorkflowRunRepository,
)

from app.state.platform_state import (
    ApprovalStatus,
    WorkflowStatus,
)

from tests.workflows.test_langgraph_workflow import (
    make_langgraph_workflow,
    make_approved_state,
)


def test_workflow_persists_run_when_started(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow = make_langgraph_workflow(
        workflow_run_repository=repository
    )

    state = make_approved_state()

    result = workflow.run(
        state
    )

    persisted = repository.get(
        result.project_name
    )

    assert persisted is not None

    assert (
        persisted.run_id
        == result.project_name
    )

    assert (
        persisted.project_name
        == result.project_name
    )


def test_workflow_persists_completed_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow = make_langgraph_workflow(
        workflow_run_repository=repository
    )

    state = make_approved_state()

    result = workflow.run(
        state
    )

    assert (
        result.workflow_status
        == WorkflowStatus.COMPLETED
    )

    persisted = repository.get(
        result.project_name
    )

    assert persisted is not None

    assert (
        persisted.status.value
        == "completed"
    )

    assert (
        persisted.current_stage
        == "governance"
    )


def test_workflow_persists_agent_execution_history(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow = make_langgraph_workflow(
        workflow_run_repository=repository
    )

    state = make_approved_state()

    result = workflow.run(
        state
    )

    persisted = repository.get(
        result.project_name
    )

    assert persisted is not None

    assert (
        len(
            persisted.agent_executions
        )
        > 0
    )


def test_workflow_persists_completed_analysis_without_kpi_interrupt(tmp_path):
    repository = FileWorkflowRunRepository(tmp_path)
    workflow = make_langgraph_workflow(workflow_run_repository=repository)
    state = make_approved_state()
    state.project_name = "workflow_autonomous_persistence_test"
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.APPROVED
    state.approvals.deployment = ApprovalStatus.APPROVED

    result = workflow.run(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    persisted = repository.get(result.project_name)
    assert persisted is not None
    assert persisted.status.value == "completed"
    assert persisted.current_stage == "governance"
    assert len(persisted.agent_executions) > 0
    assert persisted.approval_audit == []

