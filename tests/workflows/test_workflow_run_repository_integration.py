from app.repositories.workflow_run_repository import (
    FileWorkflowRunRepository,
)

from app.state.platform_state import (
    ApprovalStatus,
    WorkflowStatus,
)

from app.artifacts.workflow_run import (
    RunStatus,
)

from tests.workflows.test_langgraph_workflow import (
    make_langgraph_workflow,
    make_approved_state,
)


def test_repository_tracks_autonomous_publication_without_kpi_approval(tmp_path):
    repository = FileWorkflowRunRepository(tmp_path)
    workflow = make_langgraph_workflow(workflow_run_repository=repository)
    state = make_approved_state()
    state.project_name = "repository_autonomous_publication_test"
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.APPROVED
    state.approvals.deployment = ApprovalStatus.APPROVED

    result = workflow.run(state)
    persisted = repository.get("repository_autonomous_publication_test")

    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert persisted is not None
    assert persisted.status == RunStatus.COMPLETED
    assert persisted.current_stage == "governance"
    assert len(persisted.agent_executions) > 0
    assert persisted.approval_audit == []
    assert result.approvals.kpi == ApprovalStatus.PENDING

