from datetime import datetime, timezone

import pytest

from app.artifacts.workflow_run import (
    AgentExecution,
    AgentExecutionStatus,
    ApprovalAudit,
    ApprovalDecision,
    RunStatus,
    WorkflowRun,
)

from app.repositories.workflow_run_repository import (
    FileWorkflowRunRepository,
)


def make_workflow_run(
    run_id: str = "repository_test",
) -> WorkflowRun:

    now = datetime.now(
        timezone.utc
    )

    return WorkflowRun(
        run_id=run_id,
        project_name="analytics_project",
        status=RunStatus.RUNNING,
        current_stage="kpi",
        started_at=now,
        updated_at=now,
        agent_executions=[
            AgentExecution(
                agent_name="kpi_agent",
                stage="kpi",
                status=AgentExecutionStatus.SUCCESS,
                started_at=now,
                completed_at=now,
            )
        ],
        approval_audit=[
            ApprovalAudit(
                approval_type="kpi_approval",
                decision=ApprovalDecision.APPROVED,
                timestamp=now,
            )
        ],
    )


def test_repository_creates_and_gets_workflow_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    created = repository.create(
        workflow_run
    )

    assert (
        created.run_id
        == workflow_run.run_id
    )

    loaded = repository.get(
        workflow_run.run_id
    )

    assert loaded is not None

    assert (
        loaded.run_id
        == workflow_run.run_id
    )

    assert (
        loaded.project_name
        == workflow_run.project_name
    )

    assert (
        loaded.status
        == RunStatus.RUNNING
    )

    assert (
        loaded.current_stage
        == "kpi"
    )


def test_repository_preserves_agent_execution_history(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    repository.create(
        workflow_run
    )

    loaded = repository.get(
        workflow_run.run_id
    )

    assert loaded is not None

    assert len(
        loaded.agent_executions
    ) == 1

    execution = (
        loaded.agent_executions[0]
    )

    assert (
        execution.agent_name
        == "kpi_agent"
    )

    assert (
        execution.stage
        == "kpi"
    )

    assert (
        execution.status
        == AgentExecutionStatus.SUCCESS
    )


def test_repository_preserves_approval_audit(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    repository.create(
        workflow_run
    )

    loaded = repository.get(
        workflow_run.run_id
    )

    assert loaded is not None

    assert len(
        loaded.approval_audit
    ) == 1

    approval = (
        loaded.approval_audit[0]
    )

    assert (
        approval.approval_type
        == "kpi_approval"
    )

    assert (
        approval.decision
        == ApprovalDecision.APPROVED
    )


def test_repository_updates_workflow_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    repository.create(
        workflow_run
    )

    workflow_run.status = (
        RunStatus.COMPLETED
    )

    workflow_run.current_stage = (
        "governance"
    )

    repository.update(
        workflow_run
    )

    loaded = repository.get(
        workflow_run.run_id
    )

    assert loaded is not None

    assert (
        loaded.status
        == RunStatus.COMPLETED
    )

    assert (
        loaded.current_stage
        == "governance"
    )


def test_repository_rejects_duplicate_create(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    repository.create(
        workflow_run
    )

    with pytest.raises(
        ValueError,
        match="already exists",
    ):

        repository.create(
            workflow_run
        )


def test_repository_rejects_update_of_missing_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    with pytest.raises(
        ValueError,
        match="missing workflow run",
    ):

        repository.update(
            workflow_run
        )


def test_repository_returns_none_for_missing_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    assert (
        repository.get(
            "does_not_exist"
        )
        is None
    )


def test_repository_lists_runs(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    first = make_workflow_run(
        "run_001"
    )

    second = make_workflow_run(
        "run_002"
    )

    repository.create(
        first
    )

    repository.create(
        second
    )

    runs = repository.list()

    assert len(runs) == 2

    run_ids = {
        run.run_id
        for run in runs
    }

    assert run_ids == {
        "run_001",
        "run_002",
    }


def test_repository_deletes_run(
    tmp_path,
):

    repository = FileWorkflowRunRepository(
        tmp_path
    )

    workflow_run = make_workflow_run()

    repository.create(
        workflow_run
    )

    assert (
        repository.get(
            workflow_run.run_id
        )
        is not None
    )

    repository.delete(
        workflow_run.run_id
    )

    assert (
        repository.get(
            workflow_run.run_id
        )
        is None
    )


def test_repository_survives_new_repository_instance(
    tmp_path,
):

    """
    This is the important durability test.

    Repository instance #1 writes the run.

    Repository instance #2 is created afterwards.

    Instance #2 must be able to recover the run from disk.

    This proves that the data is not merely living in Python
    memory.
    """

    first_repository = (
        FileWorkflowRunRepository(
            tmp_path
        )
    )

    workflow_run = make_workflow_run(
        "restart_test"
    )

    first_repository.create(
        workflow_run
    )

    del first_repository

    second_repository = (
        FileWorkflowRunRepository(
            tmp_path
        )
    )

    recovered = second_repository.get(
        "restart_test"
    )

    assert recovered is not None

    assert (
        recovered.run_id
        == "restart_test"
    )

    assert (
        recovered.status
        == RunStatus.RUNNING
    )

    assert len(
        recovered.agent_executions
    ) == 1

    assert len(
        recovered.approval_audit
    ) == 1

    