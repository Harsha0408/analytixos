from app.artifacts.evaluation_report import (
    EvaluationMetric,
    EvaluationReport,
    EvaluationStatus,
)

from app.artifacts.semantic_model import (
    SemanticDimension,
    SemanticEntity,
    SemanticMetric,
    SemanticModel,
)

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
# FAKE AGENTS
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


class FakeEvaluationAgent(FakeAgent):

    def __init__(self):

        super().__init__(
            name="evaluation",
            next_stage=WorkflowStage.PRODUCT,
        )

    def run(self, state):

        self.calls += 1

        state.evaluation_report = EvaluationReport(
            overall_score=1.0,
            evaluation_status=EvaluationStatus.PASSED,
            metrics=[
                EvaluationMetric(
                    metric_name="pipeline_readiness",
                    score=1.0,
                    threshold=0.80,
                    status=EvaluationStatus.PASSED,
                )
            ],
        )

        state.current_stage = (
            WorkflowStage.PRODUCT
        )

        return state


class FakeValidationAgent(FakeAgent):

    def __init__(self):

        super().__init__(
            name="validation",
            next_stage=WorkflowStage.MART,
        )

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
        # Failed validation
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
        # Successful validation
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


class FakeProductAgent(FakeAgent):

    def __init__(self):

        super().__init__(
            name="product",
            next_stage=WorkflowStage.GOVERNANCE,
        )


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

        repair_agent=FakeAgent(
            "repair",
            WorkflowStage.VALIDATION,
        ),

        mart_agent=FakeAgent(
            "mart",
            WorkflowStage.KPI,
        ),

        kpi_agent=FakeAgent(
            "kpi",
            WorkflowStage.VALIDATION,
        ),

        semantic_agent=FakeAgent(
            "semantic",
            WorkflowStage.EVALUATION,
        ),

        evaluation_agent=FakeEvaluationAgent(),

        product_agent=FakeProductAgent(),
    )


# ==========================================================
# HELPERS
# ==========================================================


def make_semantic_model():

    return SemanticModel(
        name="test_semantic_model",
        description="Test semantic model.",
        entities=[
            SemanticEntity(
                name="review",
                table="review",
                dimensions=[
                    SemanticDimension(
                        name="review_id",
                        column="review_id",
                    )
                ],
            )
        ],
        metrics=[
            SemanticMetric(
                name="review_count",
                description="Number of reviews.",
                expression="COUNT(review.review_id)",
            )
        ],
        relationships=[],
    )


def make_evaluation_report():

    return EvaluationReport(
        overall_score=1.0,
        evaluation_status=EvaluationStatus.PASSED,
        metrics=[
            EvaluationMetric(
                metric_name="pipeline_readiness",
                score=1.0,
                threshold=0.80,
                status=EvaluationStatus.PASSED,
            )
        ],
    )


def state_at_kpi_gate():

    state = PlatformFactoryState(
        project_name="governance_test",
        current_stage=WorkflowStage.VALIDATION,
    )

    state.approvals.kpi = (
        ApprovalStatus.PENDING
    )

    return state


def state_at_semantic_gate():

    state = PlatformFactoryState(
        project_name="governance_test",
        current_stage=WorkflowStage.EVALUATION,
    )

    state.semantic_model = (
        make_semantic_model()
    )

    state.approvals.semantic = (
        ApprovalStatus.PENDING
    )

    return state


def state_at_deployment_gate():

    state = PlatformFactoryState(
        project_name="governance_test",
        current_stage=WorkflowStage.PRODUCT,
    )

    state.semantic_model = (
        make_semantic_model()
    )

    state.evaluation_report = (
        make_evaluation_report()
    )

    state.approvals.deployment = (
        ApprovalStatus.PENDING
    )

    return state


# ==========================================================
# KPI GOVERNANCE
# ==========================================================


def test_kpi_gate_waits_for_approval():

    workflow = make_workflow()

    state = state_at_kpi_gate()

    result = workflow.run(state)

    assert result.workflow_status == (
        WorkflowStatus.WAITING_FOR_APPROVAL
    )

    assert result.current_stage == (
        WorkflowStage.VALIDATION
    )

    assert (
        workflow.semantic_agent.calls
        == 0
    )


def test_kpi_approval_allows_semantic_stage():

    workflow = make_workflow()

    state = state_at_kpi_gate()

    state.approvals.kpi = (
        ApprovalStatus.APPROVED
    )

    result = workflow.run(state)

    assert (
        workflow.semantic_agent.calls
        == 1
    )

    assert result.current_stage == WorkflowStage.GOVERNANCE
    assert workflow.evaluation_agent.calls == 1
    assert workflow.product_agent.calls == 1
    assert result.workflow_status == WorkflowStatus.COMPLETED


def test_kpi_rejection_fails_workflow():

    workflow = make_workflow()

    state = state_at_kpi_gate()

    state.approvals.kpi = (
        ApprovalStatus.REJECTED
    )

    result = workflow.run(state)

    assert result.workflow_status == (
        WorkflowStatus.FAILED
    )

    assert result.current_stage == (
        WorkflowStage.VALIDATION
    )

    assert (
        workflow.semantic_agent.calls
        == 0
    )

    assert any(
        "kpi approval rejected"
        in error.lower()
        for error in result.errors
    )


# ==========================================================
# SEMANTIC / DEPLOYMENT ARE AUTOMATIC GATES, NOT APPROVAL UIs
# ==========================================================


def test_semantic_gate_runs_evaluation_without_an_extra_approval():
    workflow = make_workflow()
    state = state_at_semantic_gate()
    state.approvals.semantic = ApprovalStatus.PENDING

    result = workflow.run(state)

    assert workflow.evaluation_agent.calls == 1
    assert workflow.product_agent.calls == 1
    assert result.current_stage == WorkflowStage.GOVERNANCE
    assert result.workflow_status == WorkflowStatus.COMPLETED


def test_semantic_rejection_flag_is_ignored_after_semantic_approval_removal():
    workflow = make_workflow()
    state = state_at_semantic_gate()
    state.approvals.semantic = ApprovalStatus.REJECTED

    result = workflow.run(state)

    assert workflow.evaluation_agent.calls == 1
    assert workflow.product_agent.calls == 1
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert not any("semantic approval rejected" in error.lower() for error in result.errors)


def test_product_runs_without_deployment_approval():
    workflow = make_workflow()
    state = state_at_deployment_gate()
    state.approvals.deployment = ApprovalStatus.PENDING

    result = workflow.run(state)

    assert workflow.product_agent.calls == 1
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert result.current_stage == WorkflowStage.GOVERNANCE


def test_deployment_rejection_flag_is_ignored_after_deployment_approval_removal():
    workflow = make_workflow()
    state = state_at_deployment_gate()
    state.approvals.deployment = ApprovalStatus.REJECTED

    result = workflow.run(state)

    assert workflow.product_agent.calls == 1
    assert result.workflow_status == WorkflowStatus.COMPLETED
    assert not any("deployment approval rejected" in error.lower() for error in result.errors)
