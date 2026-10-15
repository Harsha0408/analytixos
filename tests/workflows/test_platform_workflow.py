from app.artifacts.validation_report import (
    ValidationCheck,
    ValidationReport,
    ValidationSeverity,
    ValidationStatus,
)
from app.state.platform_state import (
    ApprovalStatus,
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)
from app.workflows.platform_workflow import (
    PlatformWorkflow,
)


# ==========================================================
# GENERIC FAKE AGENT
# ==========================================================


class FakeAgent:

    def __init__(
        self,
        name,
        next_stage=None,
    ):
        self._name = name
        self.next_stage = next_stage
        self.calls = 0

    @property
    def name(self):
        return self._name

    def run(self, state):

        self.calls += 1

        if self.next_stage is not None:
            state.current_stage = self.next_stage

        return state


# ==========================================================
# FAKE VALIDATION AGENT
# ==========================================================


class FakeValidationAgent(FakeAgent):

    def __init__(self):

        super().__init__(
            name="validation",
            next_stage=WorkflowStage.MART,
        )

        # Test controls.
        #
        # fail_first:
        #   First validation attempt fails.
        #   All subsequent attempts pass.
        #
        # always_fail:
        #   Every validation attempt fails.

        self.fail_first = False
        self.always_fail = False

    def run(self, state):

        self.calls += 1

        should_fail = (
            self.always_fail
            or (
                self.fail_first
                and self.calls == 1
            )
        )

        # --------------------------------------------------
        # FAILED VALIDATION
        # --------------------------------------------------

        if should_fail:

            state.validation_report = ValidationReport(
                overall_status=ValidationStatus.FAILED,
                checks=[
                    ValidationCheck(
                        check_name="fake_validation_check",
                        status=ValidationStatus.FAILED,
                        message="Fake validation failed.",
                        severity=ValidationSeverity.ERROR,
                    )
                ],
                failed_checks=1,
            )

            state.current_stage = (
                WorkflowStage.REPAIR
            )

            return state

        # --------------------------------------------------
        # PASSED VALIDATION
        # --------------------------------------------------

        state.validation_report = ValidationReport(
            overall_status=ValidationStatus.PASSED,
            checks=[
                ValidationCheck(
                    check_name="fake_validation_check",
                    status=ValidationStatus.PASSED,
                    message="Fake validation passed.",
                    severity=ValidationSeverity.INFO,
                )
            ],
            failed_checks=0,
        )

        state.current_stage = (
            WorkflowStage.MART
        )

        return state


# ==========================================================
# FAKE REPAIR AGENT
# ==========================================================


class FakeRepairAgent(FakeAgent):

    def __init__(self):

        super().__init__(
            name="repair",
            next_stage=WorkflowStage.VALIDATION,
        )

    def run(self, state):

        self.calls += 1

        # The real RepairAgent increments the retry count.
        #
        # The workflow depends on this value to determine
        # whether the maximum repair budget has been reached.

        state.retry_count += 1

        state.current_stage = (
            WorkflowStage.VALIDATION
        )

        return state


# ==========================================================
# WORKFLOW FACTORY
# ==========================================================


def make_workflow():

    return PlatformWorkflow(

        bootstrap_agent=FakeAgent(
            "bootstrap",
            WorkflowStage.INGESTION,
        ),

        ingestion_agent=FakeAgent(
            "ingestion",
            WorkflowStage.SCHEMA,
        ),

        schema_agent=FakeAgent(
            "schema",
            WorkflowStage.BUSINESS,
        ),

        business_agent=FakeAgent(
            "business",
            WorkflowStage.MODELING,
        ),

        modeling_agent=FakeAgent(
            "modeling",
            WorkflowStage.VALIDATION,
        ),

        validation_agent=FakeValidationAgent(),

        repair_agent=FakeRepairAgent(),

        mart_agent=FakeAgent(
            "mart",
            WorkflowStage.KPI,
        ),

        kpi_agent=FakeAgent(
            "kpi",
            WorkflowStage.SEMANTIC,
        ),

        semantic_agent=FakeAgent(
            "semantic",
            WorkflowStage.EVALUATION,
        ),

        evaluation_agent=FakeAgent(
            "evaluation",
            WorkflowStage.PRODUCT,
        ),

        product_agent=FakeAgent(
            "product",
            WorkflowStage.GOVERNANCE,
        ),
    )


# ==========================================================
# GOVERNANCE HELPER
# ==========================================================


def approve_all_governance(state):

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
# NORMAL WORKFLOW
# ==========================================================


def test_workflow_completes():

    workflow = make_workflow()

    state = PlatformFactoryState(
        project_name="workflow_test"
    )

    approve_all_governance(state)

    result = workflow.run(state)

    assert result.workflow_status == (
        WorkflowStatus.COMPLETED
    )

    assert result.current_stage == (
        WorkflowStage.GOVERNANCE
    )


def test_workflow_runs_agents_in_order():

    workflow = make_workflow()

    state = PlatformFactoryState(
        project_name="workflow_test"
    )

    approve_all_governance(state)

    workflow.run(state)

    agents = [
        workflow.bootstrap_agent,
        workflow.ingestion_agent,
        workflow.schema_agent,
        workflow.business_agent,
        workflow.modeling_agent,
        workflow.validation_agent,
        workflow.mart_agent,
        workflow.kpi_agent,
        workflow.semantic_agent,
        workflow.evaluation_agent,
        workflow.product_agent,
    ]

    for agent in agents:

        assert agent.calls == 1


def test_workflow_does_not_run_repair_when_validation_passes():

    workflow = make_workflow()

    state = PlatformFactoryState(
        project_name="workflow_test"
    )

    approve_all_governance(state)

    workflow.run(state)

    assert workflow.validation_agent.calls == 1

    assert workflow.repair_agent.calls == 0


# ==========================================================
# VALIDATION → REPAIR → VALIDATION → CONTINUE
# ==========================================================


def test_workflow_repairs_failed_validation_then_continues():

    workflow = make_workflow()

    validation_agent = (
        workflow.validation_agent
    )

    repair_agent = (
        workflow.repair_agent
    )

    # First validation attempt fails.
    validation_agent.fail_first = True

    state = PlatformFactoryState(
        project_name="repair_workflow_test"
    )

    approve_all_governance(state)

    result = workflow.run(state)

    # Workflow eventually completes.
    assert result.workflow_status == (
        WorkflowStatus.COMPLETED
    )

    # Validation:
    #
    # Attempt 1 → FAIL
    # Attempt 2 → PASS
    assert validation_agent.calls == 2

    # One repair was required.
    assert repair_agent.calls == 1

    # Retry counter was incremented.
    assert result.retry_count == 1

    # Final validation passed.
    assert result.validation_report is not None

    assert (
        result.validation_report.overall_status
        == ValidationStatus.PASSED
    )

    # Workflow continued all the way through Product.
    assert result.current_stage == (
        WorkflowStage.GOVERNANCE
    )


# ==========================================================
# VALIDATION → REPAIR → MAX RETRIES → FAILED
# ==========================================================


def test_workflow_fails_after_max_repair_retries():

    workflow = make_workflow()

    validation_agent = (
        workflow.validation_agent
    )

    repair_agent = (
        workflow.repair_agent
    )

    # Every validation attempt fails.
    validation_agent.always_fail = True

    state = PlatformFactoryState(
        project_name="failed_repair_workflow_test",
        max_retries=2,
    )

    result = workflow.run(state)

    # Workflow must fail.
    assert result.workflow_status == (
        WorkflowStatus.FAILED
    )

    # Two repair attempts were allowed.
    assert result.retry_count == 2

    assert repair_agent.calls == 2

    # Validation runs:
    #
    # 1. Initial validation
    # 2. After repair #1
    # 3. After repair #2
    #
    # = 3 attempts
    assert validation_agent.calls == 3

    # Final validation remains failed.
    assert result.validation_report is not None

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )

    # Nothing downstream should execute.
    assert workflow.mart_agent.calls == 0

    assert workflow.kpi_agent.calls == 0

    assert workflow.semantic_agent.calls == 0

    assert workflow.evaluation_agent.calls == 0

    assert workflow.product_agent.calls == 0

    # Workflow should record the failure reason.
    assert any(
        "validation failed after 2 repair retries"
        in error.lower()
        for error in result.errors
    )