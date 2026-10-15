from __future__ import annotations

from dataclasses import dataclass

from app.agents.base.base_agent import BaseAgent
from app.state.platform_state import (
    ApprovalStatus,
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)


@dataclass
class PlatformWorkflow:
    """
    Deterministic orchestrator for the Autonomous Snowflake
    Analytics Platform.

    Responsibilities:

        - agent ordering
        - state transitions
        - validation / repair loop
        - retry handling
        - governance checkpoints
        - resumability
        - workflow failure handling
        - workflow completion

    Agents perform the actual domain-specific work.

    The workflow does not:

        - generate SQL
        - infer business meaning
        - generate KPIs
        - modify agent artifacts
        - perform LLM reasoning

    KPI-level fault tolerance is handled by the KPI execution
    stage itself.

    Infrastructure and mandatory workflow failures still fail
    the workflow.
    """

    bootstrap_agent: BaseAgent
    ingestion_agent: BaseAgent
    schema_agent: BaseAgent
    business_agent: BaseAgent
    modeling_agent: BaseAgent
    validation_agent: BaseAgent
    repair_agent: BaseAgent
    mart_agent: BaseAgent
    kpi_agent: BaseAgent
    semantic_agent: BaseAgent
    evaluation_agent: BaseAgent
    product_agent: BaseAgent

    # ==========================================================
    # MAIN WORKFLOW
    # ==========================================================

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        # ======================================================
        # FRESH WORKFLOW
        #
        # A brand-new state has no current stage.
        # Run the construction pipeline.
        # ======================================================

        if state.current_stage is None:

            state = self._run_agent(
                self.bootstrap_agent,
                state,
            )

            state = self._run_agent(
                self.ingestion_agent,
                state,
            )

            state = self._run_agent(
                self.schema_agent,
                state,
            )

            state = self._run_agent(
                self.business_agent,
                state,
            )

            state = self._run_agent(
                self.modeling_agent,
                state,
            )

            state = self._run_model_validation_loop(
                state
            )

            if (
                state.workflow_status
                == WorkflowStatus.FAILED
            ):
                return state

            state = self._run_agent(
                self.mart_agent,
                state,
            )

            state = self._run_agent(
                self.kpi_agent,
                state,
            )

        # ======================================================
        # KPI GOVERNANCE / SEMANTIC
        #
        # KPIAgent produces the KPI catalog and moves the
        # workflow to VALIDATION.
        #
        # KPI execution itself is handled separately by the
        # LangGraph KPI execution stage.
        # ======================================================

        if (
            state.current_stage
            == WorkflowStage.VALIDATION
        ):

            if not self._require_approval(
                state=state,
                approval=state.approvals.kpi,
                approval_name="KPI",
            ):
                return state

            state = self._run_agent(
                self.semantic_agent,
                state,
            )

        elif (
            state.current_stage
            == WorkflowStage.SEMANTIC
        ):

            state = self._run_agent(
                self.semantic_agent,
                state,
            )

        # ======================================================
        # SEMANTIC VALIDATION / EVALUATION
        # Semantic validation is deterministic; KPI selection is the only
        # interactive approval checkpoint.
        # ======================================================

        if state.current_stage == WorkflowStage.EVALUATION:
            state = self._run_agent(self.evaluation_agent, state)

        # ======================================================
        # PRODUCT GENERATION
        # Evaluation is the gate. There is no second deployment approval.
        # ======================================================

        if state.current_stage == WorkflowStage.PRODUCT:
            state = self._run_agent(self.product_agent, state)

        # ======================================================
        # COMPLETION
        # ======================================================

        if (
            state.current_stage
            == WorkflowStage.GOVERNANCE
        ):

            state.workflow_status = (
                WorkflowStatus.COMPLETED
            )

        return state

    # ==========================================================
    # MODEL VALIDATION / REPAIR LOOP
    # ==========================================================

    def _run_model_validation_loop(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        while True:

            state = self._run_agent(
                self.validation_agent,
                state,
            )

            # --------------------------------------------------
            # Validation passed
            # --------------------------------------------------

            if (
                state.validation_report is not None
                and state.validation_report.failed_checks == 0
            ):
                return state

            # --------------------------------------------------
            # Retry budget exhausted
            # --------------------------------------------------

            if (
                state.retry_count
                >= state.max_retries
            ):

                state.workflow_status = (
                    WorkflowStatus.FAILED
                )

                state.errors.append(
                    "Model validation failed after "
                    f"{state.max_retries} repair retries"
                )

                return state

            # --------------------------------------------------
            # Attempt repair
            # --------------------------------------------------

            state = self._run_agent(
                self.repair_agent,
                state,
            )

    # ==========================================================
    # GOVERNANCE
    # ==========================================================

    @staticmethod
    def _require_approval(
        state: PlatformFactoryState,
        approval: ApprovalStatus,
        approval_name: str,
    ) -> bool:

        # ------------------------------------------------------
        # Explicit rejection
        # ------------------------------------------------------

        if (
            approval
            == ApprovalStatus.REJECTED
        ):

            state.workflow_status = (
                WorkflowStatus.FAILED
            )

            state.errors.append(
                f"{approval_name} approval rejected"
            )

            return False

        # ------------------------------------------------------
        # Approval not yet granted
        # ------------------------------------------------------

        if (
            approval
            != ApprovalStatus.APPROVED
        ):

            state.workflow_status = (
                WorkflowStatus.WAITING_FOR_APPROVAL
            )

            return False

        # ------------------------------------------------------
        # Approved
        # ------------------------------------------------------

        return True

    # ==========================================================
    # AGENT EXECUTION
    # ==========================================================

    @staticmethod
    def _run_agent(
        agent: BaseAgent,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        try:

            result = agent.run(state)

            # --------------------------------------------------
            # Successful execution.
            #
            # Do not overwrite WAITING_FOR_APPROVAL,
            # FAILED, or COMPLETED.
            # --------------------------------------------------

            if (
                result.workflow_status
                == WorkflowStatus.NOT_STARTED
            ):

                result.workflow_status = (
                    WorkflowStatus.RUNNING
                )

            return result

        except Exception as exc:

            # --------------------------------------------------
            # IMPORTANT:
            #
            # Do NOT swallow arbitrary agent failures.
            #
            # Ingestion, schema, modeling, mart, etc. are
            # mandatory workflow stages.
            #
            # Those failures must stop the workflow.
            #
            # KPI-level failures are handled separately inside
            # the KPI execution stage.
            # --------------------------------------------------

            state.workflow_status = (
                WorkflowStatus.FAILED
            )

            state.errors.append(
                f"{agent.name} failed: {exc}"
            )

            raise
