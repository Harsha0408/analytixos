from app.api.workflow_api import WorkflowAPI

from app.state.platform_state import (
    ApprovalStatus,
    DataScope,
    PlatformFactoryState,
    WorkflowStatus,
)

from tests.workflows.test_langgraph_workflow import (
    make_approved_state,
    make_langgraph_workflow,
)


def make_api():

    workflow = make_langgraph_workflow()

    return WorkflowAPI(
        workflow=workflow
    )


def make_state():

    state = PlatformFactoryState(
        project_name="workflow_api_test"
    )

    state.approvals.kpi = (
        ApprovalStatus.PENDING
    )

    state.approvals.semantic = (
        ApprovalStatus.APPROVED
    )

    state.approvals.deployment = (
        ApprovalStatus.APPROVED
    )

    return PlatformFactoryState(
        project_name="workflow_api_test",
        data_scope=DataScope(
            tenant_id="tenant_test",
            project_id="workflow_api_test",
            dataset_ids=["dataset_reviews"],
        ),
    )


def test_workflow_api_completes_automatically_without_kpi_approval():
    api = make_api()
    state = make_state()
    state.approvals.kpi = ApprovalStatus.PENDING
    result = api.start(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    status = api.status(result)
    assert status["pending_approval"] is None
    assert api.get_pending_approval("workflow_api_test") is None
    assert result.workflow_run is not None
    assert result.workflow_run.status.value == "completed"

def test_workflow_api_does_not_accept_kpi_decision_after_publication():
    import pytest
    api = make_api()
    state = make_state()
    result = api.start(state)
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert api.get_pending_approval("workflow_api_test") is None

    with pytest.raises(ValueError, match="No pending approval"):
        api.submit_approval(workflow_id="workflow_api_test", decision="approved")

def test_declining_kpi_cards_is_not_a_workflow_rejection():
    import pytest
    api = make_api()
    result = api.start(make_state())
    assert result.workflow_status == WorkflowStatus.COMPLETED
    with pytest.raises(ValueError, match="No pending approval"):
        api.submit_approval(
            workflow_id="workflow_api_test",
            decision="rejected",
            reason="Do not pin any KPI cards.",
        )
    assert result.workflow_status == WorkflowStatus.COMPLETED

def test_workflow_api_completion_does_not_depend_on_kpi_card_selection():
    api = make_api()
    state = make_state()
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.PENDING
    state.approvals.deployment = ApprovalStatus.PENDING

    result = api.start(state)
    status = api.status(result)

    assert status["pending_approval"] is None
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.approvals.kpi == ApprovalStatus.PENDING
    assert result.workflow_run is not None
    assert result.workflow_run.status.value == "completed"

def test_workflow_api_refuses_retired_semantic_or_deployment_approval_types():
    api = make_api()
    state = make_state()
    state = api.start(state)

    import pytest
    # Simulate a saved checkpoint from an old build that still has a
    # retired approval interrupt. The API must refuse to resume it.
    api.get_pending_approval = lambda _workflow_id: {"type": "semantic_approval"}
    with pytest.raises(ValueError, match="Only KPI selection approval is supported"):
        api.submit_approval(workflow_id=state.project_name, decision="approved")


def test_workflow_api_executions_returns_empty_when_run_missing():

    workflow = make_langgraph_workflow()

    api = WorkflowAPI(workflow)

    state = make_approved_state()

    assert state.workflow_run is None

    assert (
        api.executions(state)
        == []
    )


def test_workflow_api_audit_returns_empty_when_run_missing():

    workflow = make_langgraph_workflow()

    api = WorkflowAPI(workflow)

    state = make_approved_state()

    assert (
        api.audit(state)
        == []
    )


def test_workflow_api_executions_exposes_agent_history():

    workflow = make_langgraph_workflow()

    api = WorkflowAPI(workflow)

    state = make_approved_state()

    result = api.start(state)

    executions = api.executions(
        result
    )

    assert isinstance(
        executions,
        list,
    )

    assert len(executions) > 0

    first = executions[0]

    assert "agent_name" in first
    assert "stage" in first
    assert "status" in first
    assert "started_at" in first


def test_workflow_api_does_not_fabricate_kpi_audit_for_legacy_pending_status():
    workflow = make_langgraph_workflow()
    api = WorkflowAPI(workflow)
    state = make_approved_state()
    state.approvals.kpi = ApprovalStatus.PENDING

    result = api.start(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert api.audit(result) == []

def test_workflow_api_run_view_contains_operational_read_model():

    workflow = make_langgraph_workflow()

    api = WorkflowAPI(workflow)

    state = make_approved_state()

    result = api.start(state)

    view = api.run_view(
        result
    )

    assert set(view.keys()) == {
        "run_id",
        "status",
        "stage",
        "pending_approval",
        "errors",
        "executions",
        "approval_audit",
    }

    assert (
        view["run_id"]
        == result.project_name
    )

    assert isinstance(
        view["executions"],
        list,
    )

    assert isinstance(
        view["approval_audit"],
        list,
    )