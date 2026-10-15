from __future__ import annotations

from typing import Any

from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStatus,
)


class WorkflowAPI:
    """
    Application-facing control plane for the autonomous
    Snowflake analytics workflow.

    Responsibilities:

        - start workflow runs
        - expose workflow status
        - expose pending human approvals
        - submit human approval decisions
        - resume interrupted LangGraph executions

    LangGraph internals remain hidden from API consumers.

    External callers interact with:

        workflow_id
        workflow status
        approval payload
        approval decision

    They do NOT need to understand:

        __interrupt__
        LangGraph checkpoints
        StateSnapshot
        graph nodes
        Command(resume=...)
    """

    # ==========================================================
    # INITIALIZATION
    # ==========================================================

    def __init__(self, workflow):
        self.workflow = workflow

    # ==========================================================
    # CONFIG
    # ==========================================================

    @staticmethod
    def _config(
        workflow_id: str,
    ) -> dict:
        """
        Build LangGraph configuration for a workflow run.

        The workflow_id currently maps directly to LangGraph's
        thread_id.

        Later this can become a dedicated workflow_run_id.
        """

        return {
            "configurable": {
                "thread_id": workflow_id,
            }
        }

    # ==========================================================
    # RESULT CONVERSION
    # ==========================================================

    @staticmethod
    def _state_from_result(
        result: Any,
    ) -> PlatformFactoryState:
        """
        Convert a LangGraph result into PlatformFactoryState.

        LangGraph may return a dictionary containing:

            __interrupt__

        That field belongs to LangGraph and must never enter
        PlatformFactoryState.
        """

        if isinstance(
            result,
            PlatformFactoryState,
        ):
            return result

        if isinstance(
            result,
            dict,
        ):

            state_data = {
                key: value
                for key, value in result.items()
                if key != "__interrupt__"
            }

            return PlatformFactoryState.model_validate(
                state_data
            )

        raise TypeError(
            "Unexpected workflow result type: "
            f"{type(result).__name__}"
        )

    # ==========================================================
    # CHECKPOINT
    # ==========================================================

    def _get_checkpoint(
        self,
        workflow_id: str,
    ):
        """
        Retrieve the current LangGraph checkpoint.
        """

        config = self._config(
            workflow_id
        )

        return self.workflow.graph.get_state(
            config
        )

    # ==========================================================
    # PENDING APPROVAL
    # ==========================================================

    def get_pending_approval(
        self,
        workflow_id: str,
    ) -> dict | None:
        """
        Return the currently pending human approval.

        Returns None when the workflow is not waiting for
        human input.
        """

        checkpoint = self._get_checkpoint(
            workflow_id
        )

        if checkpoint is None:
            return None

        tasks = getattr(
            checkpoint,
            "tasks",
            None,
        )

        if not tasks:
            return None

        for task in tasks:

            interrupts = getattr(
                task,
                "interrupts",
                None,
            )

            if not interrupts:
                continue

            for pending_interrupt in interrupts:

                value = getattr(
                    pending_interrupt,
                    "value",
                    None,
                )

                if isinstance(
                    value,
                    dict,
                ):

                    return value

        return None

    # ==========================================================
    # STATUS
    # ==========================================================

    def status(
        self,
        state: PlatformFactoryState,
    ) -> dict:
        """
        Return the externally visible workflow status.
        """

        pending_approval = (
            self.get_pending_approval(
                state.project_name
            )
        )

        # ------------------------------------------------------
        # If LangGraph has a pending interrupt, the workflow is
        # semantically waiting for human input, regardless of
        # the state value stored immediately before interrupt().
        # ------------------------------------------------------

        status = (
            WorkflowStatus.WAITING_FOR_APPROVAL.value
            if pending_approval is not None
            else state.workflow_status.value
        )

        return {
            "run_id": state.project_name,
            "status": status,
            "stage": (
                state.current_stage.value
                if state.current_stage is not None
                else None
            ),
            "pending_approval": pending_approval,
            "errors": list(
                state.errors
            ),
        }

    # ==========================================================
    # WORKFLOW RUN EXECUTIONS
    # ==========================================================

    def executions(
        self,
        state: PlatformFactoryState,
    ) -> list[dict]:
        """
        Return the agent execution history for the workflow run.

        This is a read-only application-facing representation.

        The API deliberately does not expose LangGraph task
        internals. It exposes the WorkflowRun audit model only.
        """

        if state.workflow_run is None:
            return []

        return [
            execution.model_dump(
                mode="json"
            )
            for execution in (
                state.workflow_run.agent_executions
            )
        ]

    # ==========================================================
    # WORKFLOW RUN APPROVAL AUDIT
    # ==========================================================

    def audit(
        self,
        state: PlatformFactoryState,
    ) -> list[dict]:
        """
        Return the human approval audit history.

        Only actual approval decisions recorded by the
        workflow are returned.

        Pre-existing approval state is not converted into
        synthetic audit events.
        """

        if state.workflow_run is None:
            return []

        return [
            approval.model_dump(
                mode="json"
            )
            for approval in (
                state.workflow_run.approval_audit
            )
        ]

    # ==========================================================
    # WORKFLOW RUN READ MODEL
    # ==========================================================

    def run_view(
        self,
        state: PlatformFactoryState,
    ) -> dict:
        """
        Return the complete application-facing read model
        for a workflow run.

        This combines:

            - workflow status
            - current stage
            - pending approval
            - errors
            - agent executions
            - approval audit

        LangGraph internals remain hidden.
        """

        workflow_status = self.status(
            state
        )

        return {
            "run_id": workflow_status["run_id"],
            "status": workflow_status["status"],
            "stage": workflow_status["stage"],
            "pending_approval": (
                workflow_status[
                    "pending_approval"
                ]
            ),
            "errors": workflow_status["errors"],
            "executions": self.executions(
                state
            ),
            "approval_audit": self.audit(
                state
            ),
        }

    # ==========================================================
    # START
    # ==========================================================

    def start(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """
        Start the full workflow through governance and publication.

        KPI card selection is persisted by the dashboard UI and does not
        interrupt the analytical workflow. This method retains legacy pending
        checkpoint normalization for older saved runs.
        """

        config = self._config(
            state.project_name
        )

        result = self.workflow.run(
            state,
            config=config,
        )

        # ------------------------------------------------------
        # Normalize interrupted workflow state.
        # ------------------------------------------------------

        pending_approval = (
            self.get_pending_approval(
                state.project_name
            )
        )

        if pending_approval is not None:

            result.workflow_status = (
                WorkflowStatus.WAITING_FOR_APPROVAL
            )

        return result

    # ==========================================================
    # SUBMIT APPROVAL
    # ==========================================================

    def submit_approval(
        self,
        workflow_id: str,
        decision: str,
        reason: str | None = None,
    ) -> PlatformFactoryState:
        """
        Submit a human decision for a legacy pending approval checkpoint.

        Current runs do not pause for KPI card selection; pinning is a saved
        dashboard preference. This route exists only for older interrupted runs.

        Supported decisions:

            approved
            rejected

        The API delegates actual LangGraph resume mechanics
        to the workflow layer.
        """

        normalized_decision = (
            decision.strip().lower()
        )

        if normalized_decision not in {
            "approved",
            "rejected",
        }:

            raise ValueError(
                "Invalid approval decision. "
                "Expected 'approved' or 'rejected'."
            )

        # ------------------------------------------------------
        # Verify that this workflow actually has a pending
        # approval before attempting to resume it.
        # ------------------------------------------------------

        pending = (
            self.get_pending_approval(
                workflow_id
            )
        )

        if pending is None:

            raise ValueError(
                "No pending approval exists for "
                f"workflow '{workflow_id}'."
            )

        pending_type = str(pending.get("type", ""))
        if pending_type != "kpi_approval":
            raise ValueError(
                "Only KPI selection approval is supported. Semantic validation, "
                "evaluation and governance run automatically; restart this legacy "
                "workflow to use the current approval flow."
            )

        # ------------------------------------------------------
        # Resume through the workflow abstraction.
        #
        # WorkflowAPI deliberately does NOT call:
        #
        #     self.workflow.graph.invoke(...)
        #
        # LangGraph checkpoint/resume mechanics belong inside
        # LangGraphWorkflow.resume().
        # ------------------------------------------------------

        state = self.workflow.resume(
            workflow_id=workflow_id,
            decision=normalized_decision,
            reason=reason,
        )

        # ------------------------------------------------------
        # Compatibility path for saved runs created by an older release.
        # Current runs do not interrupt for optional KPI personalization.
        # ------------------------------------------------------

        next_pending_approval = (
            self.get_pending_approval(
                workflow_id
            )
        )

        if next_pending_approval is not None:

            state.workflow_status = (
                WorkflowStatus.WAITING_FOR_APPROVAL
            )

        return state

    # ==========================================================
    # APPROVE
    # ==========================================================

    def approve(
        self,
        state: PlatformFactoryState,
        approval_type: str,
    ) -> PlatformFactoryState:
        """
        Convenience method for approving the current checkpoint.
        """

        pending = (
            self.get_pending_approval(
                state.project_name
            )
        )

        if pending is None:

            raise ValueError(
                "No pending approval exists for "
                f"workflow '{state.project_name}'."
            )

        pending_type = pending.get(
            "type"
        )

        if pending_type != approval_type:

            raise ValueError(
                "Approval type mismatch. "
                f"Expected '{pending_type}', "
                f"received '{approval_type}'."
            )

        return self.submit_approval(
            workflow_id=state.project_name,
            decision="approved",
        )

    # ==========================================================
    # REJECT
    # ==========================================================

    def reject(
        self,
        state: PlatformFactoryState,
        approval_type: str,
        reason: str | None = None,
    ) -> PlatformFactoryState:
        """
        Convenience method for rejecting the current checkpoint.
        """

        pending = (
            self.get_pending_approval(
                state.project_name
            )
        )

        if pending is None:

            raise ValueError(
                "No pending approval exists for "
                f"workflow '{state.project_name}'."
            )

        pending_type = pending.get(
            "type"
        )

        if pending_type != approval_type:

            raise ValueError(
                "Approval type mismatch. "
                f"Expected '{pending_type}', "
                f"received '{approval_type}'."
            )

        return self.submit_approval(
            workflow_id=state.project_name,
            decision="rejected",
            reason=reason,
        )

    # ==========================================================
    # GENERIC DECISION
    # ==========================================================

    def decide(
        self,
        state: PlatformFactoryState,
        approval_type: str,
        decision: str,
        reason: str | None = None,
    ) -> PlatformFactoryState:
        """
        Generic approval/rejection entry point.
        """

        normalized = (
            decision.strip().lower()
        )

        if normalized == "approved":

            return self.approve(
                state,
                approval_type,
            )

        if normalized == "rejected":

            return self.reject(
                state,
                approval_type,
                reason=reason,
            )

        raise ValueError(
            "Invalid approval decision. "
            "Expected 'approved' or 'rejected'."
        )
