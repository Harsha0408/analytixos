from langgraph.types import Command

from app.artifacts.workflow_run import (
    AgentExecutionStatus,
    ApprovalDecision,
    RunStatus,
)

from app.state.platform_state import (
    ApprovalStatus,
    DataScope,
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)

from app.workflows.langgraph_workflow import (
    LangGraphPlatformWorkflow,
)

from app.workflows.langgraph_workflow import (
    LangGraphPlatformWorkflow,
)

from tests.workflows.test_real_platform_workflow import (
    make_workflow as make_real_workflow,
)

from app.services.kpi.kpi_executor import KPIExecutor

from tests.fakes.fake_curated_mart_executor import (
    FakeCuratedMartExecutor,
)
# ==========================================================
# TEST KPI DATABASE CONNECTION
# ==========================================================

class FakeCursor:

    def __init__(self):
        self.executed_sql = None
        self.closed = False
        self.sfqid = "TEST_QUERY_001"

    def execute(self, sql):
        self.executed_sql = sql

    def fetchone(self):
        return (42,)

    def close(self):
        self.closed = True


class FakeConnection:

    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


# ==========================================================
# WORKFLOW FIXTURE
# ==========================================================

def make_langgraph_workflow(
        workflow_run_repository=None,
        checkpoint_db_path=None,
):
    """
    Build the LangGraph workflow for non-live tests.

    Agent behavior is reused from the real workflow fixture,
    while external Snowflake execution boundaries are replaced
    with deterministic test doubles.
    """

    existing_workflow = make_real_workflow()

    return LangGraphPlatformWorkflow(
        bootstrap_agent=existing_workflow.bootstrap_agent,
        ingestion_agent=existing_workflow.ingestion_agent,
        schema_agent=existing_workflow.schema_agent,
        business_agent=existing_workflow.business_agent,
        modeling_agent=existing_workflow.modeling_agent,
        validation_agent=existing_workflow.validation_agent,
        repair_agent=existing_workflow.repair_agent,
        mart_agent=existing_workflow.mart_agent,
        kpi_agent=existing_workflow.kpi_agent,
        semantic_agent=existing_workflow.semantic_agent,
        evaluation_agent=existing_workflow.evaluation_agent,
        product_agent=existing_workflow.product_agent,

        # ------------------------------------------------------
        # MART execution dependencies
        #
        # The test exercises the complete mart execution
        # boundary but does not connect to Snowflake.
        # ------------------------------------------------------

        mart_executor=FakeCuratedMartExecutor(),
        mart_database="AUTO_ANALYTICS_DB",
        mart_bronze_schema="BRONZE",

        # ------------------------------------------------------
        # KPI execution dependencies
        #
        # Same principle: controlled execution boundary,
        # fake connection, no real Snowflake.
        # ------------------------------------------------------

        kpi_executor=KPIExecutor(
            FakeConnection()
        ),
        kpi_database="AUTO_ANALYTICS_DB",
        kpi_schema="CURATED",

        workflow_run_repository=workflow_run_repository,
        checkpoint_db_path=checkpoint_db_path,
    )

# ==========================================================
# APPROVED STATE
# ==========================================================


def make_approved_state():

    state = PlatformFactoryState(
        project_name="langgraph_e2e_test",
        data_scope=DataScope(
            tenant_id="tenant_test",
            project_id="langgraph_e2e_test",
            dataset_ids=["dataset_reviews"],
        ),
    )

    state.approvals.kpi = (
        ApprovalStatus.APPROVED
    )

    state.approvals.semantic = (
        ApprovalStatus.APPROVED
    )

    state.approvals.deployment = (
        ApprovalStatus.APPROVED
    )

    return state


# ==========================================================
# GRAPH COMPILATION
# ==========================================================


def test_repair_route_returns_to_validation_for_recoverable_state():
    workflow = make_langgraph_workflow()
    state = make_approved_state()

    assert workflow._route_repair(state) == "validation"


def test_repair_route_terminates_failed_state():
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.workflow_status = WorkflowStatus.FAILED

    assert workflow._route_repair(state) == "__end__"


def test_validation_pass_records_explicit_conditional_repair_skip(monkeypatch):
    from app.artifacts.validation_report import ValidationCheck, ValidationReport, ValidationSeverity, ValidationStatus

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.validation_report = ValidationReport(
        overall_status=ValidationStatus.PASSED,
        failed_checks=0,
        checks=[ValidationCheck(check_name="model_contract", status=ValidationStatus.PASSED, message="All required model checks passed", severity=ValidationSeverity.INFO)],
    )
    state.retry_count = 0
    state.observability_events = []
    state.stage_results = []

    assert workflow._route_validation(state) == "mart"
    skip_events = [
        event for event in state.observability_events
        if event.get("stage") == "repair" and event.get("event") == "stage_skipped"
    ]
    assert len(skip_events) == 1
    assert skip_events[0]["status"] == "skipped"
    assert skip_events[0]["details"]["reason"] == "validation_passed_no_repairs_needed"


def test_validation_pass_after_repair_does_not_record_repair_skip(monkeypatch):
    from app.artifacts.validation_report import ValidationCheck, ValidationReport, ValidationSeverity, ValidationStatus

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.validation_report = ValidationReport(
        overall_status=ValidationStatus.PASSED,
        failed_checks=0,
        checks=[ValidationCheck(check_name="model_contract", status=ValidationStatus.PASSED, message="All required model checks passed", severity=ValidationSeverity.INFO)],
    )
    state.retry_count = 1
    state.observability_events = [{"stage": "repair", "event": "stage_complete", "status": "success"}]
    state.stage_results = []

    assert workflow._route_validation(state) == "mart"
    assert not any(
        event.get("stage") == "repair" and event.get("event") == "stage_skipped"
        for event in state.observability_events
    )


def test_langgraph_workflow_compiles():

    workflow = make_langgraph_workflow()

    assert workflow.graph is not None


# ==========================================================
# END-TO-END EXECUTION
# ==========================================================


def test_langgraph_workflow_executes_end_to_end():

    workflow = make_langgraph_workflow()

    state = make_approved_state()

    result = workflow.run(state)

    # ------------------------------------------------------
    # WORKFLOW
    # ------------------------------------------------------

    assert (
        result.workflow_status
        == WorkflowStatus.COMPLETED
    )

    assert (
        result.current_stage
        == WorkflowStage.GOVERNANCE
    )

    # ------------------------------------------------------
    # INGESTION
    # ------------------------------------------------------

    assert result.ingestion_mode is not None

    assert result.batch is not None

    assert (
        result.batch.batch_id
        == "batch_001"
    )

    assert (
        result.batch.records_received
        == 3
    )

    assert (
        result.batch.records_inserted
        == 3
    )

    # ------------------------------------------------------
    # SOURCE PROFILE
    # ------------------------------------------------------

    assert result.source_profile is not None

    assert len(
        result.source_profile.tables
    ) == 1

    assert (
        result.source_profile.tables[0].name
        == "reviews"
    )

    # ------------------------------------------------------
    # BUSINESS ONTOLOGY
    # ------------------------------------------------------

    assert result.business_ontology is not None

    assert len(
        result.business_ontology.concepts
    ) == 1

    # ------------------------------------------------------
    # ENTITY BLUEPRINT
    # ------------------------------------------------------

    assert result.entity_blueprint is not None

    assert len(
        result.entity_blueprint.entities
    ) == 1

    assert (
        result.entity_blueprint.entities[0].name
        == "review"
    )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    assert result.validation_report is not None

    assert (
        result.validation_report.failed_checks
        == 0
    )

    # ------------------------------------------------------
    # MART
    # ------------------------------------------------------

    assert result.mart_plan is not None

    assert len(
        result.mart_plan.objects
    ) == 1

    assert (
        result.mart_plan.objects[0].name
        == "review"
    )

    # ------------------------------------------------------
    # KPI
    # ------------------------------------------------------

    assert result.kpi_catalog is not None

    assert len(
        result.kpi_catalog.kpis
    ) == 1

    assert (
        result.kpi_catalog.kpis[0].name
        == "average_review_rating"
    )

    # ------------------------------------------------------
    # SEMANTIC MODEL
    # ------------------------------------------------------

    assert result.semantic_model is not None

    assert (
        result.semantic_model.name
        == "review_analytics"
    )

    assert len(
        result.semantic_model.entities
    ) == 1

    assert len(
        result.semantic_model.metrics
    ) == 1

    assert (
        result.semantic_model.metrics[0].name
        == "average_review_rating"
    )

    # ------------------------------------------------------
    # EVALUATION
    # ------------------------------------------------------

    assert result.evaluation_report is not None

    assert (
        result.evaluation_report.overall_score
        == 1.0
    )

    # ------------------------------------------------------
    # PRODUCT
    # ------------------------------------------------------

    assert result.product_definition is not None

    assert (
        result.product_definition.status
        == "ready"
    )

    assert (
        "average_review_rating"
        in result.product_definition.exposed_metrics
    )


# ==========================================================
# KPI HUMAN-IN-THE-LOOP
# ==========================================================


def test_langgraph_workflow_completes_without_kpi_selection_interrupt():
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    # Legacy pending status must not pause the new autonomous graph.
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.APPROVED
    state.approvals.deployment = ApprovalStatus.APPROVED

    result = workflow.run(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.kpi_catalog is not None and len(result.kpi_catalog.kpis) > 0
    assert result.semantic_model is not None
    assert result.evaluation_report is not None
    assert result.product_definition is not None
    assert result.approvals.kpi == ApprovalStatus.PENDING
    assert result.workflow_run is not None
    assert result.workflow_run.status == RunStatus.COMPLETED
    assert not result.workflow_run.approval_audit
    assert any(
        event.get("stage") == "governance"
        and event.get("event") == "stage_complete"
        and event.get("status") == "success"
        and (event.get("details") or {}).get("completed") is True
        for event in result.observability_events
    )

def test_declining_kpi_personalization_cannot_reject_the_workflow():
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.APPROVED
    state.approvals.deployment = ApprovalStatus.APPROVED

    result = workflow.run(state)

    # KPI card choice is a DashboardStore preference, not a graph approval.
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.workflow_run is not None
    assert result.workflow_run.status == RunStatus.COMPLETED
    assert not result.workflow_run.approval_audit
    assert any(
        event.get("stage") == "governance"
        and event.get("event") == "stage_complete"
        and event.get("status") == "success"
        for event in result.observability_events
    )

def test_workflow_run_records_agent_execution_history():

    workflow = make_langgraph_workflow()

    state = make_approved_state()

    result = workflow.run(state)

    assert result.workflow_run is not None

    run = result.workflow_run

    # ------------------------------------------------------
    # Run-level metadata
    # ------------------------------------------------------

    assert run.run_id == result.project_name
    assert run.project_name == result.project_name

    assert (
        run.status
        == RunStatus.COMPLETED
    )

    assert run.current_stage == WorkflowStage.GOVERNANCE.value

    assert run.started_at is not None
    assert run.updated_at is not None

    # ------------------------------------------------------
    # Agent execution history
    #
    # Full approved workflow:
    #
    # bootstrap
    # ingestion
    # schema
    # business
    # modeling
    # validation
    # mart
    # kpi
    # semantic
    # evaluation
    # product
    # ------------------------------------------------------

    assert (
        len(run.agent_executions)
        == 11
    )

    agent_names = [
        execution.agent_name
        for execution in run.agent_executions
    ]

    expected_agents = [
        workflow.bootstrap_agent.name,
        workflow.ingestion_agent.name,
        workflow.schema_agent.name,
        workflow.business_agent.name,
        workflow.modeling_agent.name,
        workflow.validation_agent.name,
        workflow.mart_agent.name,
        workflow.kpi_agent.name,
        workflow.semantic_agent.name,
        workflow.evaluation_agent.name,
        workflow.product_agent.name,
    ]

    assert (
        agent_names
        == expected_agents
    )

    # ------------------------------------------------------
    # Every agent should have completed successfully.
    # ------------------------------------------------------

    for execution in run.agent_executions:

        assert (
            execution.status
            == AgentExecutionStatus.SUCCESS
        )

        assert execution.started_at is not None

        assert execution.completed_at is not None

        assert (
            execution.completed_at
            >= execution.started_at
        )

        assert execution.error is None


def test_workflow_run_does_not_fake_human_approval_audit_for_preapproved_state():

    workflow = make_langgraph_workflow()

    state = make_approved_state()

    result = workflow.run(state)

    assert result.workflow_run is not None

    run = result.workflow_run

    # ------------------------------------------------------
    # The test state enters the workflow with all approvals
    # already granted.
    #
    # Therefore no human approval checkpoint is actually
    # executed.
    # ------------------------------------------------------

    assert (
        state.approvals.kpi
        == ApprovalStatus.APPROVED
    )

    assert (
        state.approvals.semantic
        == ApprovalStatus.APPROVED
    )

    assert (
        state.approvals.deployment
        == ApprovalStatus.APPROVED
    )

    # ------------------------------------------------------
    # The workflow should complete normally.
    # ------------------------------------------------------

    assert (
        result.workflow_status
        == WorkflowStatus.COMPLETED
    )

    assert (
        run.status
        == RunStatus.COMPLETED
    )

    # ------------------------------------------------------
    # IMPORTANT:
    #
    # These were pre-existing approvals, not decisions made
    # during this workflow execution.
    #
    # Therefore we must NOT fabricate human audit events.
    # ------------------------------------------------------

    assert (
        len(run.approval_audit)
        == 0
    )

def test_workflow_run_does_not_fabricate_optional_kpi_selection_audit():
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.approvals.kpi = ApprovalStatus.PENDING
    result = workflow.run(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.workflow_run is not None
    assert result.workflow_run.status == RunStatus.COMPLETED
    assert result.workflow_run.approval_audit == []

def test_workflow_run_is_completed_even_when_legacy_kpi_status_is_pending():
    workflow = make_langgraph_workflow()
    state = make_approved_state()
    state.approvals.kpi = ApprovalStatus.PENDING
    state.approvals.semantic = ApprovalStatus.APPROVED
    state.approvals.deployment = ApprovalStatus.APPROVED

    result = workflow.run(state)

    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.workflow_run is not None
    assert result.workflow_run.status == RunStatus.COMPLETED
    assert not result.workflow_run.approval_audit
    assert any(
        event.get("stage") == "governance" and event.get("event") == "stage_complete"
        and event.get("status") == "success"
        for event in result.observability_events
    )

def test_governance_is_bound_as_classmethod_and_blocks_failed_state():
    state = make_approved_state()
    state.workflow_status = WorkflowStatus.FAILED
    result = LangGraphPlatformWorkflow._run_governance(state)
    assert result.workflow_status == WorkflowStatus.FAILED
    assert result.workflow_run.status == RunStatus.FAILED
    assert any(item.get("stage") == "governance" and item.get("status") == "failed" for item in result.stage_results)


def test_visualization_stage_fails_when_planner_returns_empty_plan():
    from app.artifacts.visualization import VisualizationPlan

    workflow = make_langgraph_workflow()
    state = make_approved_state()
    class EmptyPlanner:
        def plan(self, state, database, schema):
            return VisualizationPlan(items=[])
    class FakeExecutor:
        connection = object()
        def execute(self, plan):
            return []
    workflow.visualization_planner = EmptyPlanner()
    workflow.visualization_executor = FakeExecutor()
    result = workflow._run_visualization(state)
    record = next(item for item in reversed(result.stage_results) if item.get("stage") == "visualization")
    assert record["status"] == "failed"
    assert record["planned"] == 0
    assert record["succeeded"] == 0
    assert any(error.startswith("Visualization stage failed:") for error in result.errors)
