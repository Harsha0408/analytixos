from app.repositories.workflow_run_repository import (
    FileWorkflowRunRepository,
)

from app.artifacts.workflow_run import (
    RunStatus,
)

from app.state.platform_state import (
    ApprovalStatus,
    WorkflowStatus,
)

from tests.workflows.test_langgraph_workflow import (
    make_langgraph_workflow,
    make_approved_state,
)


def test_workflow_run_can_be_recovered_from_repository(tmp_path):
    repository_1 = FileWorkflowRunRepository(tmp_path)
    workflow_1 = make_langgraph_workflow(workflow_run_repository=repository_1)
    state = make_approved_state()
    state.project_name = "restart_recovery_test"
    state.approvals.kpi = ApprovalStatus.PENDING

    result = workflow_1.run(state)
    assert result.workflow_status == WorkflowStatus.COMPLETED

    persisted = repository_1.get("restart_recovery_test")
    assert persisted is not None
    assert persisted.run_id == "restart_recovery_test"
    assert persisted.status == RunStatus.COMPLETED
    assert persisted.current_stage == "governance"
    assert len(persisted.agent_executions) > 0
    assert persisted.approval_audit == []

    del workflow_1
    del repository_1

    recovered = FileWorkflowRunRepository(tmp_path).get("restart_recovery_test")
    assert recovered is not None
    assert recovered.run_id == "restart_recovery_test"
    assert recovered.status == RunStatus.COMPLETED
    assert recovered.current_stage == "governance"
    assert len(recovered.agent_executions) > 0
    assert recovered.approval_audit == []

def test_repository_recovery_does_not_invent_kpi_selection_audit(tmp_path):
    repository_1 = FileWorkflowRunRepository(tmp_path)
    workflow = make_langgraph_workflow(workflow_run_repository=repository_1)
    state = make_approved_state()
    state.project_name = "approval_restart_recovery_test"
    state.approvals.kpi = ApprovalStatus.PENDING

    result = workflow.run(state)
    assert result.workflow_status == WorkflowStatus.COMPLETED
    persisted = repository_1.get("approval_restart_recovery_test")
    assert persisted is not None
    assert persisted.status == RunStatus.COMPLETED
    assert persisted.approval_audit == []

    del workflow
    del repository_1
    recovered = FileWorkflowRunRepository(tmp_path).get("approval_restart_recovery_test")
    assert recovered is not None
    assert recovered.status == RunStatus.COMPLETED
    assert recovered.approval_audit == []

def test_langgraph_checkpoint_survives_workflow_restart(tmp_path):
    checkpoint_db = tmp_path / "langgraph_checkpoints.sqlite"
    repository_path = tmp_path / "workflow_repository"

    repository_1 = FileWorkflowRunRepository(repository_path)
    workflow_1 = make_langgraph_workflow(
        workflow_run_repository=repository_1,
        checkpoint_db_path=checkpoint_db,
    )
    state = make_approved_state()
    state.project_name = "langgraph_restart_recovery_test"
    state.approvals.kpi = ApprovalStatus.PENDING

    result = workflow_1.run(state)
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert checkpoint_db.exists()
    workflow_1.checkpoint_connection.close()
    del workflow_1
    del repository_1

    repository_2 = FileWorkflowRunRepository(repository_path)
    workflow_2 = make_langgraph_workflow(
        workflow_run_repository=repository_2,
        checkpoint_db_path=checkpoint_db,
    )
    recovered = repository_2.get("langgraph_restart_recovery_test")
    assert recovered is not None
    assert recovered.status == RunStatus.COMPLETED
    assert recovered.current_stage == "governance"
    assert recovered.approval_audit == []

    snapshot = workflow_2.graph.get_state({"configurable": {"thread_id": "langgraph_restart_recovery_test"}})
    assert snapshot is not None and snapshot.values is not None
    recovered_state = snapshot.values if isinstance(snapshot.values, type(state)) else type(state).model_validate(snapshot.values)
    assert recovered_state.workflow_status == WorkflowStatus.COMPLETED
    workflow_2.checkpoint_connection.close()

