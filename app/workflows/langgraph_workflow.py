from __future__ import annotations
from uuid import uuid4

import sqlite3

from datetime import datetime, timezone
import time
import logging
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from app.services.observability.checkpoint_serde import build_checkpoint_serde
from app.services.observability.checkpoint_monitor import CheckpointPutMonitor
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.repositories.workflow_run_repository import (
    WorkflowRunRepository,
)

from app.agents.base.base_agent import BaseAgent

logger = logging.getLogger(__name__)

from app.artifacts.workflow_run import (
    AgentExecution,
    AgentExecutionStatus,
    ApprovalAudit,
    ApprovalDecision,
    RunStatus,
    WorkflowRun,
)

from app.artifacts.kpi_execution_result import (
    KPIExecutionResult,
    KPIExecutionStatus,
)

from app.artifacts.kpi_catalog import (
    KPIStatus,
)
from app.artifacts.visualization import VisualizationPlan
from app.services.analytics.visualization_contract import visualization_result_is_usable

from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
)

from app.artifacts.text_ai_execution_plan import (
    TextAIOperation,
)

from app.services.kpi.kpi_compiler import KPICompiler
from app.services.kpi.kpi_execution_binder import KPIExecutionBinder
from app.services.kpi.kpi_executor import KPIExecutor
from app.services.kpi.kpi_join_planner import KPIJoinPlanner
from app.services.kpi.text_ai_planner import TextAIPlanner
from app.services.kpi.text_ai_executor import TextAIExecutor

from app.state.platform_state import (
    ApprovalStatus,
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)

from app.services.curated_mart_plan_builder import (
    CuratedMartPlanBuilder,
)

from app.services.curated_mart_executor import (
    CuratedMartExecutor,
)
from app.services.analytics.capability_assessor import CortexCapabilityAssessor
from app.services.analytics.text_intelligence_service import TextIntelligenceService
from app.services.analytics.visualization_planner import VisualizationPlanner
from app.services.analytics.visualization_executor import VisualizationExecutor
from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService
from app.services.analytics.data_quality_gate import DataQualityGate
from app.services.insight_quality import InsightQualityService
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.observability.run_control import run_stage_context
from app.services.observability.run_trace import RunTrace
from app.services.observability.result_provenance import (
    attach_kpi_result_provenance, attach_visualization_result_provenance,
)
from app.services.observability.state_artifact_store import (
    MissingStateArtifactError, StateArtifactStore, StateArtifactStoreError,
)
from app.state.platform_state import StateSizeBudgetError
from app.services.observability.stage_handoff import StageHandoffValidator, PipelineIntegrityValidator
from app.release_info import RELEASE_VERSION
from app.services.semantic_validator import SemanticValidator
from app.services.evaluation_gate import evaluation_route
from app.services.semantic_model_grounder import SemanticModelGrounder
from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent

from app.services.kpi.kpi_execution_binder import (
    KPIExecutionBinder,
)

from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
)


class LangGraphPlatformWorkflow:
    """
    LangGraph-based orchestrator for the Autonomous
    Snowflake Analytics Platform.

    Responsibilities:

        - agent execution order
        - conditional routing
        - validation / repair loop
        - single KPI-selection human approval checkpoint
        - automatic semantic, evaluation and governance gates
        - workflow completion
        - workflow failure handling
        - checkpointed execution / resume
        - workflow run observability
        - agent execution audit
        - human approval audit
        - durable WorkflowRun persistence

    Agents remain responsible for domain-specific work.

    This orchestrator does NOT:

        - generate arbitrary SQL
        - perform Cortex reasoning
        - infer business meaning
        - validate business artifacts
        - modify agent artifacts

    Deterministic execution services are used for:

        - KPI execution
        - CURATED mart materialization

    LangGraph owns the workflow topology.

    PlatformFactoryState remains the source of truth.

    WorkflowRun provides observability and audit metadata
    associated with the PlatformFactoryState.

    WorkflowRunRepository provides durable persistence for
    WorkflowRun without coupling the workflow to a specific
    persistence technology.
    """

    # ==========================================================
    # INITIALIZATION
    # ==========================================================

    def __init__(
        self,
        bootstrap_agent: BaseAgent,
        ingestion_agent: BaseAgent,
        schema_agent: BaseAgent,
        business_agent: BaseAgent,
        modeling_agent: BaseAgent,
        validation_agent: BaseAgent,
        repair_agent: BaseAgent,
        mart_agent: BaseAgent,
        kpi_agent: BaseAgent,
        semantic_agent: BaseAgent,
        evaluation_agent: BaseAgent,
        product_agent: BaseAgent,
        data_preparation_agent: BaseAgent | None = None,
        workflow_run_repository: WorkflowRunRepository | None = None,
        checkpoint_db_path: str | Path | None = None,
        kpi_database: str | None = None,
        kpi_schema: str | None = None,
        kpi_executor: KPIExecutor | None = None,
        mart_database: str | None = None,
        mart_bronze_schema: str | None = None,
        cleaned_schema: str = "CLEANED",
        connection=None,
        mart_executor: CuratedMartExecutor | None = None,
        ai_config=None,
        warehouse: str | None = None,
    ):

        self.bootstrap_agent = bootstrap_agent
        self.ingestion_agent = ingestion_agent
        self.schema_agent = schema_agent
        self.data_preparation_agent = data_preparation_agent
        self.business_agent = business_agent
        self.modeling_agent = modeling_agent
        self.validation_agent = validation_agent
        self.repair_agent = repair_agent
        self.mart_agent = mart_agent
        self.kpi_agent = kpi_agent
        self.semantic_agent = semantic_agent
        self.evaluation_agent = evaluation_agent
        self.product_agent = product_agent
        self.ai_config = ai_config
        self.warehouse = warehouse
        self.cleaned_schema = cleaned_schema
        self.execution_gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

        self.kpi_execution_binder = KPIExecutionBinder()

        # ------------------------------------------------------
        # Deterministic KPI execution services.
        #
        # Cortex discovers KPI meaning.
        # These services convert an approved KPI definition
        # into controlled Snowflake execution.
        # ------------------------------------------------------

        self.kpi_compiler = KPICompiler()
        self.kpi_execution_binder = KPIExecutionBinder()

        self.kpi_join_planner = KPIJoinPlanner()

        self.text_ai_planner = TextAIPlanner(
            getattr(self.kpi_agent, "connection", None),
            gateway=self.execution_gateway,
        )
        self.text_intelligence_service = TextIntelligenceService(
            self.text_ai_planner,
            gateway=self.execution_gateway,
        )

        self.text_ai_executor = TextAIExecutor(
            getattr(self.kpi_agent, "connection", None),
            gateway=self.execution_gateway,
        )

        self.kpi_executor = (
            kpi_executor
            or KPIExecutor(
                getattr(self.kpi_agent, "connection", None),
                gateway=self.execution_gateway,
            )
        )


        self.kpi_database = kpi_database
        self.kpi_schema = kpi_schema

        # ------------------------------------------------------
        # Deterministic CURATED mart execution services.
        #
        # MartAgent creates the logical MartPlan.
        #
        # CuratedMartPlanBuilder converts the logical plan
        # into physical Snowflake source/target locations.
        #
        # CuratedMartExecutor performs controlled execution.
        # ------------------------------------------------------

        self.curated_mart_plan_builder = (
            CuratedMartPlanBuilder()
        )

        self.mart_executor = (
            mart_executor
            or CuratedMartExecutor(connection, gateway=self.execution_gateway)
        )

        self.mart_database = mart_database

        self.mart_bronze_schema = (
            mart_bronze_schema
        )

        self.cortex_capability_assessor = CortexCapabilityAssessor()
        self.visualization_planner = VisualizationPlanner(connection=connection, gateway=self.execution_gateway)
        self.visualization_executor = VisualizationExecutor(connection, gateway=self.execution_gateway)
        self.snowflake_data_quality = SnowflakeDataQualityService(connection, gateway=self.execution_gateway)
        self.data_quality_gate = DataQualityGate()
        self.semantic_validator = SemanticValidator()
        self.insight_quality = InsightQualityService(getattr(self.kpi_agent, "connection", None), gateway=self.execution_gateway)
        self.run_trace = RunTrace()

        self.workflow_run_repository = (
            workflow_run_repository
        )
        self.state_artifact_store = StateArtifactStore()

        # ------------------------------------------------------
        # Durable LangGraph checkpoint store.
        #
        # This allows an interrupted workflow to resume using
        # the same thread_id even after the workflow object or
        # Python process is restarted.
        #
        # Default:
        #
        #     outputs/workflow_checkpoints.sqlite
        #
        # A custom database path can be supplied through
        # checkpoint_db_path.
        # ------------------------------------------------------

        self.checkpoint_db_path = Path(
            checkpoint_db_path
            if checkpoint_db_path is not None
            else "outputs/workflow_checkpoints.sqlite"
        )

        self.checkpoint_db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.checkpoint_connection = sqlite3.connect(
            str(self.checkpoint_db_path),
            check_same_thread=False,
        )

        # Explicitly allowlist application-owned checkpoint DTOs. This removes
        # permissive msgpack deserialization warnings and prevents a future
        # LangGraph upgrade from blocking our own artifact classes. Unknown
        # external classes remain untrusted.
        self.checkpoint_serde = build_checkpoint_serde()
        logger.info(
            "checkpoint_serializer_configured",
            extra={
                "serializer": type(self.checkpoint_serde).__name__,
                "allowlisted_msgpack_types": len(getattr(self.checkpoint_serde, "_allowed_msgpack_modules", ()) or ()),
                "legacy_json_allowlist_configured": bool(getattr(self.checkpoint_serde, "_allowed_json_modules", None)),
            },
        )
        self.checkpointer = SqliteSaver(
            self.checkpoint_connection,
            serde=self.checkpoint_serde,
        )
        # Keep the explicit serializer attached even across saver implementations
        # that reconstruct or wrap their serializer during initialization.
        self.checkpointer.serde = self.checkpoint_serde
        if getattr(self.checkpointer, "serde", None) is not self.checkpoint_serde:
            raise RuntimeError("SqliteSaver is not using the configured application checkpoint serializer")
        self._checkpoint_put_monitor = CheckpointPutMonitor(self.checkpointer, self._observe_checkpoint_put)
        if not self._checkpoint_put_monitor.installed:
            logger.warning("checkpoint_persistence_timing_not_installed")

        # Build the graph only AFTER all execution services
        # have been initialized.
        self.graph = self._build_graph()

    def _observe_checkpoint_put(self, *, status: str, duration_ms: float, error, args, kwargs) -> None:
        """Record each checkpoint write separately from agent-stage execution."""
        config = args[0] if len(args) > 0 else kwargs.get("config", {})
        checkpoint = args[1] if len(args) > 1 else kwargs.get("checkpoint", {})
        metadata = args[2] if len(args) > 2 else kwargs.get("metadata", {})
        checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
        channel_values = checkpoint.get("channel_values", {}) if isinstance(checkpoint, dict) else {}
        channel_values = channel_values if isinstance(channel_values, dict) else {}
        metadata = metadata if isinstance(metadata, dict) else {}
        config_values = config.get("configurable", {}) if isinstance(config, dict) else {}
        thread_id = config_values.get("thread_id") if isinstance(config_values, dict) else None
        raw_stage = channel_values.get("current_stage") or metadata.get("langgraph_node") or metadata.get("source") or "workflow"
        stage_name = getattr(raw_stage, "value", raw_stage)
        allowed_stages = {item.value for item in WorkflowStage}
        stage_name = str(stage_name)
        if stage_name not in allowed_stages:
            stage_name = str(metadata.get("langgraph_node") or "workflow")

        payload = {key: value for key, value in channel_values.items() if key in PlatformFactoryState.model_fields}
        if not payload.get("project_name"):
            payload["project_name"] = str(thread_id or "workflow")
        try:
            state = PlatformFactoryState.model_validate(payload)
        except Exception:
            state = PlatformFactoryState(project_name=str(payload["project_name"]))
            state.current_stage = self._stage_for_node(stage_name) if stage_name not in allowed_stages else WorkflowStage(stage_name)
        run_id = str(
            getattr(state, "correlation_id", None)
            or getattr(getattr(state, "workflow_run", None), "run_id", None)
            or thread_id
            or state.project_name
        )
        details = {
            "phase": "checkpoint_persistence",
            "checkpoint_duration_ms": duration_ms,
            "checkpoint_step": metadata.get("step"),
            "checkpoint_source": metadata.get("source"),
            "checkpoint_node": metadata.get("langgraph_node"),
            "failure_type": type(error).__name__ if error else None,
            # The persisted log may contain a preceding stage-complete event from
            # the in-memory execution. This record is the authoritative commit
            # status for that output and explicitly invalidates success on failure.
            "invalidates_stage_success": status != "success",
        }
        if error is not None:
            details["error"] = str(error)
            state.workflow_status = WorkflowStatus.FAILED
            message = f"Checkpoint persistence failed after node output: {error}"
            if message not in state.errors:
                state.errors.append(message)
        try:
            RunTrace().emit(
                state,
                stage=stage_name,
                status="success" if status == "success" else "failed",
                event="checkpoint_persisted" if status == "success" else "checkpoint_persistence_failed",
                duration_ms=duration_ms,
                error=str(error) if error else None,
                details=details,
            )
        except Exception:
            # The observer is diagnostic only: it must never hide the real
            # saver result or replace the original persistence exception.
            logger.exception("checkpoint_persistence_trace_failed stage=%s run_id=%s", stage_name, run_id)

    def _invoke_graph_timed(self, payload, *, config, state_hint: PlatformFactoryState | None = None):
        """Measure one graph invocation segment and log end-to-end completion."""
        started = time.perf_counter()
        result = self.graph.invoke(payload, config=config)
        invoke_ms = round((time.perf_counter() - started) * 1000, 3)
        state = result if isinstance(result, PlatformFactoryState) else None
        if state is None and isinstance(result, dict):
            # LangGraph returns a mapping at this boundary. Prefer that final
            # state for the summary instead of the pre-invocation state hint;
            # otherwise terminal counters are logged as zero and failures look
            # like successful runs despite workflow_completed=false.
            payload_state = {key: value for key, value in result.items() if key != "__interrupt__"}
            try:
                state = PlatformFactoryState.model_validate(payload_state)
                if result.get("__interrupt__"):
                    state.workflow_status = WorkflowStatus.WAITING_FOR_APPROVAL
            except Exception:
                logger.exception("workflow_runtime_summary_state_reconstruction_failed")
                state = state_hint
        if state is None:
            state = state_hint
        if isinstance(state, PlatformFactoryState):
            elapsed_ms = None
            workflow_run = getattr(state, "workflow_run", None)
            if workflow_run is not None and getattr(workflow_run, "started_at", None):
                try:
                    started_at = workflow_run.started_at
                    if started_at.tzinfo is None:
                        started_at = started_at.replace(tzinfo=timezone.utc)
                    elapsed_ms = round((self._utc_now() - started_at).total_seconds() * 1000, 3)
                except Exception:
                    elapsed_ms = None
            state.state_payload_metrics = {
                **(getattr(state, "state_payload_metrics", {}) or {}),
                "last_graph_invoke_runtime_ms": invoke_ms,
                "workflow_elapsed_wall_ms": elapsed_ms,
                "last_graph_invoke_completed": True,
            }
            workflow_status = str(getattr(state.workflow_status, "value", state.workflow_status) or "unknown").casefold()
            terminal = workflow_status == WorkflowStatus.COMPLETED.value
            publication_ready = any(
                str(event.get("stage")) == WorkflowStage.GOVERNANCE.value
                and str(event.get("event")) == "stage_complete"
                and str(event.get("status", "")).casefold() in {"success", "passed"}
                and bool((event.get("details") or {}).get("completed"))
                and (event.get("details") or {}).get("integrity", {}).get("status") == "passed"
                for event in (getattr(state, "observability_events", []) or [])
            )
            trace_status = {
                WorkflowStatus.COMPLETED.value: "success",
                WorkflowStatus.FAILED.value: "failed",
                WorkflowStatus.WAITING_FOR_APPROVAL.value: "waiting",
            }.get(workflow_status, "running")
            RunTrace().emit(
                state,
                stage="workflow",
                status=trace_status,
                event="workflow_runtime_summary",
                duration_ms=invoke_ms,
                details={
                    "workflow_status": workflow_status,
                    "graph_invoke_returned": True,
                    "graph_invoke_runtime_ms": invoke_ms,
                    "workflow_elapsed_wall_ms": elapsed_ms,
                    "workflow_completed": terminal,
                    "publication_ready": publication_ready,
                    "state_bytes": state.state_size_report()["total_bytes"],
                    "checkpoint_put_timing_installed": bool(getattr(self, "_checkpoint_put_monitor", None) and self._checkpoint_put_monitor.installed),
                },
            )
        return result

    # ==========================================================
    # TIME / OBSERVABILITY HELPERS
    # ==========================================================

    @staticmethod
    def _utc_now() -> datetime:
        """
        Return the current UTC timestamp.
        """

        return datetime.now(timezone.utc)

    @classmethod
    def _ensure_workflow_run(
        cls,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """
        Ensure that PlatformFactoryState contains a
        WorkflowRun observability record.
        """

        now = cls._utc_now()

        if state.correlation_id is None:
            state.correlation_id = uuid4().hex

        if state.workflow_run is None:

            initial_stage = (
                state.current_stage.value
                if state.current_stage is not None
                else WorkflowStage.INGESTION.value
            )

            state.workflow_run = WorkflowRun(
                run_id=state.correlation_id,
                tenant_id=(state.data_scope.tenant_id if state.data_scope is not None else None),
                project_name=state.project_name,
                status=RunStatus.RUNNING,
                current_stage=initial_stage,
                started_at=now,
                updated_at=now,
            )

            return state

        if state.data_scope is not None:
            current_tenant = str(state.data_scope.tenant_id)
            if state.workflow_run.tenant_id and state.workflow_run.tenant_id != current_tenant:
                raise PermissionError("Workflow run tenant does not match the current data scope")
            state.workflow_run.tenant_id = current_tenant

        state.workflow_run.updated_at = now

        if state.current_stage is not None:
            state.workflow_run.current_stage = (
                state.current_stage.value
            )

        return state

    @classmethod
    def _set_run_status(
        cls,
        state: PlatformFactoryState,
        status: RunStatus,
    ) -> PlatformFactoryState:
        """
        Synchronize WorkflowRun with PlatformFactoryState.
        """

        state = cls._ensure_workflow_run(
            state
        )

        state.workflow_run.status = status

        if state.current_stage is not None:
            state.workflow_run.current_stage = (
                state.current_stage.value
            )

        state.workflow_run.updated_at = (
            cls._utc_now()
        )

        return state

    # ==========================================================
    # WORKFLOW RUN PERSISTENCE
    # ==========================================================

    @classmethod
    def _persist_workflow_run(
        cls,
        state: PlatformFactoryState,
        repository: WorkflowRunRepository | None,
    ) -> PlatformFactoryState:
        """
        Persist the WorkflowRun associated with the current
        PlatformFactoryState.
        """

        if repository is None:
            return state

        state = cls._ensure_workflow_run(
            state
        )

        workflow_run = state.workflow_run

        existing = repository.get(
            workflow_run.run_id
        )

        if existing is None:

            repository.create(
                workflow_run
            )

        else:

            repository.update(
                workflow_run
            )

        return state

    def _persist_state(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """
        Persist the WorkflowRun for the current workflow state.
        """

        return self._persist_workflow_run(
            state,
            self.workflow_run_repository,
        )

    @classmethod
    def _record_approval(
        cls,
        state: PlatformFactoryState,
        approval_type: str,
        decision: ApprovalDecision,
        reason: str | None = None,
    ) -> PlatformFactoryState:
        """
        Record an approval decision in the workflow audit trail.
        """

        state = cls._ensure_workflow_run(
            state
        )

        for existing in (
            state.workflow_run.approval_audit
        ):

            if (
                existing.approval_type
                == approval_type
                and existing.decision
                == decision
                and existing.reason
                == reason
            ):

                return state

        state.workflow_run.approval_audit.append(
            ApprovalAudit(
                approval_type=approval_type,
                decision=decision,
                reason=reason,
            )
        )

        state.workflow_run.updated_at = (
            cls._utc_now()
        )

        return state

    def _trace(self, state: PlatformFactoryState, *, stage: str, status: str, event: str, duration_ms: float | None = None, error: str | None = None, details: dict | None = None, validate_handoff: bool = False) -> None:
        if validate_handoff and status in {"success", "passed"}:
            handoff = StageHandoffValidator.validate(state, stage)
            state.stage_handoff_history.append(handoff)
            details = {**(details or {}), "handoff": handoff}
        self.run_trace.emit(state, stage=stage, status=status, event=event, duration_ms=duration_ms, error=error, details=details)

    def _stage_handoff_snapshot(self, state: PlatformFactoryState, stage: str) -> dict:
        return StageHandoffValidator.validate(state, stage)

    @staticmethod
    def _debug_state(state: PlatformFactoryState, label: str) -> None:
        """Print a compact, deterministic PlatformFactoryState snapshot."""
        snapshot = {
            "label": label,
            "stage": state.current_stage.value if state.current_stage else None,
            "workflow_status": state.workflow_status.value,
            "datasets": len(state.data_scope.dataset_ids) if state.data_scope else 0,
            "bronze_tables": len(state.bronze_table_map),
            "source_tables": len(state.source_profile.tables) if state.source_profile else 0,
            "entities": len(state.entity_blueprint.entities) if state.entity_blueprint else 0,
            "relationships": len(state.entity_blueprint.relationships) if state.entity_blueprint else 0,
            "model_type": state.analytical_model_plan.model_type.value if state.analytical_model_plan else None,
            "mart_objects": len(state.mart_plan.objects) if state.mart_plan else 0,
            "cortex_assessment": (
                [
                    d.capability.value
                    for d in state.cortex_capability_assessment.decisions
                    if d.available and d.needed
                ]
                if state.cortex_capability_assessment else []
            ),
            "kpis": len(state.kpi_catalog.kpis) if state.kpi_catalog else 0,
            "kpis_validated": len(state.kpi_validation_report.approved_kpis) if state.kpi_validation_report else 0,
            "kpis_rejected": len(state.kpi_validation_report.rejected_kpis) if state.kpi_validation_report else 0,
            "kpi_discovery_mode": (state.kpi_discovery_diagnostics or {}).get("mode", "not_set"),
            "kpi_discovery_fallback": bool((state.kpi_discovery_diagnostics or {}).get("fallback_used", False)),
            "kpi_results": len(state.kpi_execution_results),
            "visualizations_planned": len(state.visualization_plan.items) if state.visualization_plan else 0,
            "visualizations_executed": len(state.visualization_execution_results),
            "errors": len(state.errors),
        }
        state.state_debug_history.append(snapshot)
        logger.debug("\n========== PLATFORM FACTORY STATE ==========")
        for key, value in snapshot.items():
            logger.debug(f"{key}: {value}")
        logger.debug("===========================================\n")

    # ==========================================================
    # GRAPH CONSTRUCTION
    # ==========================================================

    def _build_graph(self):

        builder = StateGraph(
            PlatformFactoryState
        )

        # ======================================================
        # NODES
        # ======================================================

        builder.add_node(
            "bootstrap",
            self._state_artifact_boundary("bootstrap", self._run_bootstrap),
        )

        builder.add_node(
            "ingestion",
            self._state_artifact_boundary("ingestion", self._run_ingestion),
        )

        builder.add_node(
            "schema",
            self._state_artifact_boundary("schema", self._run_schema),
        )

        builder.add_node(
            "data_preparation",
            self._state_artifact_boundary("data_preparation", self._run_data_preparation),
        )

        builder.add_node(
            "prepared_quality_gate",
            self._state_artifact_boundary("prepared_quality_gate", self._run_prepared_quality_gate),
        )

        builder.add_node(
            "business",
            self._state_artifact_boundary("business", self._run_business),
        )

        builder.add_node(
            "modeling",
            self._state_artifact_boundary("modeling", self._run_modeling),
        )

        builder.add_node(
            "validation",
            self._state_artifact_boundary("validation", self._run_validation),
        )

        builder.add_node(
            "repair",
            self._state_artifact_boundary("repair", self._run_repair),
        )

        builder.add_node(
            "mart",
            self._state_artifact_boundary("mart", self._run_mart),
        )

        # Physical CURATED mart materialization node.
        builder.add_node(
            "mart_execution",
            self._state_artifact_boundary("mart_execution", self._run_mart_execution),
        )

        builder.add_node(
            "cortex_capability",
            self._state_artifact_boundary("cortex_capability", self._run_cortex_capability),
        )

        builder.add_node(
            "text_intelligence",
            self._state_artifact_boundary("text_intelligence", self._run_text_intelligence),
        )

        builder.add_node(
            "kpi",
            self._state_artifact_boundary("kpi", self._run_kpi),
        )

        builder.add_node(
            "curated_quality_gate",
            self._state_artifact_boundary("curated_quality_gate", self._run_curated_quality_gate),
        )

        builder.add_node(
            "kpi_execution",
            self._state_artifact_boundary("kpi_execution", self._run_kpi_execution),
        )

        builder.add_node(
            "insights",
            self._state_artifact_boundary("insights", self._run_insights),
        )

        builder.add_node(
            "visualization",
            self._state_artifact_boundary("visualization", self._run_visualization),
        )

        builder.add_node(
            "semantic",
            self._state_artifact_boundary("semantic", self._run_semantic),
        )

        builder.add_node(
            "evaluation",
            self._state_artifact_boundary("evaluation", self._run_evaluation),
        )

        builder.add_node(
            "product",
            self._state_artifact_boundary("product", self._run_product),
        )

        builder.add_node(
            "governance",
            self._state_artifact_boundary("governance", self._run_governance),
        )

        # ======================================================
        # CONSTRUCTION PIPELINE
        # ======================================================

        builder.add_edge(
            START,
            "bootstrap",
        )

        builder.add_edge(
            "bootstrap",
            "ingestion",
        )

        builder.add_edge(
            "ingestion",
            "schema",
        )

        builder.add_edge("schema", "data_preparation")
        builder.add_edge("data_preparation", "prepared_quality_gate")
        builder.add_edge("prepared_quality_gate", "business")

        builder.add_edge(
            "business",
            "modeling",
        )

        builder.add_edge(
            "modeling",
            "validation",
        )

        # ======================================================
        # VALIDATION / REPAIR LOOP
        # ======================================================

        builder.add_conditional_edges(
            "validation",
            self._route_validation,
        )

        builder.add_conditional_edges(
            "repair",
            self._route_repair,
        )

        # ======================================================
        # MART → MART EXECUTION → KPI
        # ======================================================

        builder.add_edge(
            "mart",
            "mart_execution",
        )

        builder.add_edge("mart_execution", "curated_quality_gate")
        builder.add_edge("curated_quality_gate", "cortex_capability")
        builder.add_edge("cortex_capability", "text_intelligence")
        builder.add_edge("text_intelligence", "kpi")

        # ======================================================
        # DRAFT ANALYSIS → GOVERN/PUBLISH → OPTIONAL USER PERSONALIZATION
        # ======================================================

        builder.add_edge("kpi", "kpi_execution")
        builder.add_edge("kpi_execution", "insights")
        builder.add_edge("insights", "visualization")
        builder.add_edge("visualization", "semantic")

        # ======================================================
        # SEMANTIC → EVALUATION → PRODUCT → GOVERNANCE
        # The graph has no customer interrupt: selection of pinned KPI cards
        # happens in the published dashboard and does not gate release.
        # ======================================================

        builder.add_edge("semantic", "evaluation")

        # ======================================================
        # EVALUATION → PRODUCT → GOVERNANCE
        # ======================================================

        # The product artifact must exist before a human is asked to
        # approve deployment. The previous order interrupted first and
        # therefore displayed an empty product artifact.
        builder.add_conditional_edges(
            "evaluation",
            self._route_evaluation,
            {
                "product": "product",
                "__end__": END,
            },
        )

        # The user-facing workflow is fully automatic through publication.
        # Choosing KPI cards is a saved dashboard preference handled by the UI;
        # it never interrupts or resumes this graph and never re-runs analysis.
        builder.add_conditional_edges(
            "product",
            self._route_product,
            {
                "governance": "governance",
                "__end__": END,
            },
        )
        builder.add_conditional_edges(
            "governance",
            self._route_governance,
            {"__end__": END},
        )

        # ======================================================
        # COMPILE WITH CHECKPOINTING
        # ======================================================

        return builder.compile(
            checkpointer=self.checkpointer,
        )

    def _state_artifact_boundary(self, node_name: str, node_fn):
        """Hydrate referenced artifacts before a node and compact before checkpoint.

        This wraps every graph node, including hand-written gate nodes that do not
        pass through ``_execute_agent``. A missing/corrupt artifact is a hard stop;
        the consumer receives no fabricated placeholder.
        """
        def wrapped(state, *args, **kwargs):
            retrieval = {"artifact_retrieval_ms": 0.0, "artifact_count_restored": 0, "artifacts_restored": []}
            try:
                if isinstance(state, PlatformFactoryState):
                    retrieval = self.state_artifact_store.hydrate_state(state)
                    # A fresh boundary call must not inherit the previous node's
                    # marker, especially when a validation node is revisited.
                    state.state_payload_metrics.pop("last_compaction_node", None)
                    state.state_payload_metrics = {
                        **(getattr(state, "state_payload_metrics", {}) or {}),
                        "last_artifact_retrieval_ms": retrieval["artifact_retrieval_ms"],
                        "last_artifact_count_restored": retrieval["artifact_count_restored"],
                    }
            except Exception as exc:
                if isinstance(state, PlatformFactoryState):
                    stage = self._stage_for_node(node_name)
                    state.workflow_status = WorkflowStatus.FAILED
                    state.current_stage = stage
                    message = f"Required state artifact unavailable before node '{node_name}': {exc}"
                    if message not in state.errors:
                        state.errors.append(message)
                    try:
                        self._record_trace(
                            state, stage.value, "failed", "state_artifact_missing",
                            error=message,
                            details={"node": node_name, "phase": "artifact_retrieval", "failure_type": type(exc).__name__},
                        )
                    except Exception:
                        logger.exception("state_artifact_failure_trace_failed node=%s", node_name)
                raise

            node_started = time.perf_counter()
            stage_progress = {
                "bootstrap": 0.02, "ingestion": 0.08, "schema": 0.16,
                "data_preparation": 0.23, "prepared_quality_gate": 0.28,
                "business": 0.34, "modeling": 0.42, "validation": 0.48,
                "repair": 0.52, "mart": 0.60, "mart_execution": 0.66,
                "cortex_capability": 0.71, "text_intelligence": 0.75,
                "kpi": 0.80, "kpi_execution": 0.84, "visualization": 0.89,
                "semantic": 0.93, "evaluation": 0.97, "product": 0.985,
                "governance": 0.995, "kpi_selection_audit": 0.999,
            }
            with run_stage_context(node_name, progress=stage_progress.get(node_name)):
                result = node_fn(state, *args, **kwargs)
            node_runtime_ms = round((time.perf_counter() - node_started) * 1000, 3)
            if isinstance(result, PlatformFactoryState):
                result.normalize_checkpoint_enums()
                try:
                    metrics = getattr(result, "state_payload_metrics", {}) or {}
                    if metrics.get("last_compaction_node") == node_name:
                        # _execute_agent already did handoff validation, externalized
                        # the payload and performed the authoritative size check.
                        compaction = {key: metrics[key] for key in ("state_bytes_before", "state_bytes_after", "state_budget_bytes", "artifacts_externalized", "artifact_write_ms", "state_compaction_ms") if key in metrics}
                    else:
                        compaction = self.state_artifact_store.compact_state(result)
                    final_bytes = result.validate_state_size()
                    result.state_payload_metrics = {
                        **(getattr(result, "state_payload_metrics", {}) or {}),
                        "last_state_bytes_validated": final_bytes,
                        "last_state_validation_budget_bytes": 2_000_000,
                        "last_node": node_name,
                        "last_node_runtime_ms": node_runtime_ms,
                        "last_compaction_node": node_name,
                        **compaction,
                    }
                    # Metrics are intentionally compact, but validate again after
                    # adding them so the checkpoint limit is authoritative.
                    result.validate_state_size()
                except Exception as exc:
                    stage = self._stage_for_node(node_name)
                    result.workflow_status = WorkflowStatus.FAILED
                    result.current_stage = stage
                    message = f"Checkpoint preparation failed after node '{node_name}': {exc}"
                    if message not in result.errors:
                        result.errors.append(message)
                    try:
                        self._record_trace(
                            result, stage.value, "failed", "checkpoint_state_compaction_failed",
                            error=message,
                            details={
                                "node": node_name,
                                "phase": "state_compaction" if isinstance(exc, StateArtifactStoreError) else "state_size_validation",
                                "failure_type": type(exc).__name__,
                                "state_size_report": getattr(exc, "report", result.state_size_report()),
                            },
                        )
                    except Exception:
                        logger.exception("state_compaction_failure_trace_failed node=%s", node_name)
                    raise
            return result
        return wrapped

    @staticmethod
    def _node_for_stage(stage: WorkflowStage) -> str:
        reverse = {
            WorkflowStage.NORMALIZATION: "data_preparation",
            WorkflowStage.DATA_QUALITY: "prepared_quality_gate",
            WorkflowStage.MART_EXECUTION: "mart_execution",
            WorkflowStage.CORTEX: "cortex_capability",
            WorkflowStage.TEXT_INTELLIGENCE: "text_intelligence",
        }
        return reverse.get(stage, stage.value)

    @staticmethod
    def _stage_for_node(node_name: str) -> WorkflowStage:
        mapping = {
            "data_preparation": WorkflowStage.NORMALIZATION,
            "prepared_quality_gate": WorkflowStage.DATA_QUALITY,
            "mart_execution": WorkflowStage.MART_EXECUTION,
            "curated_quality_gate": WorkflowStage.DATA_QUALITY,
            "cortex_capability": WorkflowStage.CORTEX,
            "text_intelligence": WorkflowStage.TEXT_INTELLIGENCE,
            "kpi_execution": WorkflowStage.KPI,
            "kpi_approval": WorkflowStage.KPI,
            "insights": WorkflowStage.KPI,
            "governance": WorkflowStage.GOVERNANCE,
        }
        try:
            return mapping.get(node_name, WorkflowStage(node_name))
        except ValueError:
            return mapping.get(node_name, WorkflowStage.BOOTSTRAP)

    # ==========================================================
    # COMMON AGENT EXECUTION
    # ==========================================================

    @classmethod
    def _record_trace(cls, state: PlatformFactoryState, stage: str, status: str, event: str, duration_ms: float | None = None, error: str | None = None, details: dict | None = None) -> None:
        # Canonicalize reloaded Enum instances before either trace serialization or
        # LangGraph checkpoint persistence can invoke Pydantic's serializer.
        state.normalize_checkpoint_enums()
        writer = RunTrace()
        details = details or {}
        # Handoff validation is authoritative before state compaction in
        # _execute_agent. Re-running it here after compaction can see default-empty
        # fields (whose full values are already stored as checksum-verified artifact
        # references) and falsely emit handoff_failed even though the handoff passed.
        existing_handoff = details.get("handoff")
        if status == "success" and event == "stage_complete":
            if not (isinstance(existing_handoff, dict) and existing_handoff.get("status") == "passed"):
                try:
                    handoff = StageHandoffValidator.validate(state, stage)
                    details = {**details, "handoff": handoff}
                except Exception as exc:
                    status = "failed"
                    error = str(exc)
                    details = {**details, "phase": "stage_handoff_validation", "failure_type": type(exc).__name__}
                    event = "handoff_failed"
        writer.emit(state, stage=stage, status=status, event=event, duration_ms=duration_ms, error=error, details=details)

    def _execute_agent(
        self,
        agent: BaseAgent,
        state: PlatformFactoryState,
        stage: WorkflowStage,
        *,
        emit_stage_complete: bool = True,
    ) -> PlatformFactoryState:
        """
        Execute an agent and record its execution lifecycle.

        Some stages (notably semantic modeling) have a mandatory post-agent
        validation gate. Those callers may defer the terminal success event until
        the gate passes, preventing a success event followed by a failure event.
        """

        state.normalize_checkpoint_enums()
        state.current_stage = stage
        self._debug_state(state, f"BEFORE {agent.name}")
        started_trace = time.perf_counter()
        self._record_trace(state, stage.value, "running", "stage_start")
        # Use the shared run trace so terminal output can identify the exact
        # stage at which state stopped moving.

        state = self._ensure_workflow_run(
            state
        )

        started_at = self._utc_now()
        started_clock = time.perf_counter()

        execution = AgentExecution(
            agent_name=agent.name,
            stage=stage.value,
            status=AgentExecutionStatus.RUNNING,
            started_at=started_at,
        )

        state.workflow_run.agent_executions.append(
            execution
        )

        # Track the latest state object returned by the agent. Some agents mutate
        # the input state, while others may return a distinct validated state. If
        # handoff/compaction/size validation then fails, attribute the failure to
        # that returned state rather than a stale pre-agent object.
        result = state
        try:

            result = agent.run(
                state
            )
            # Agent code and legacy checkpoints may return stale Enum instances;
            # normalize before state validation, trace output and checkpoint save.
            result.normalize_checkpoint_enums()
            # Size validation now occurs after required handoff evidence has been
            # checked and large fields have been durably externalized below.
            # Preserve a stage's explicit partial outcome in the terminal trace and
            # stage ledger. An agent can finish successfully while only a subset of
            # authorized datasets succeeds; reporting "passed" here would hide that.
            stage_records = [
                record for record in (getattr(result, "stage_results", []) or [])
                if str(record.get("stage", "")) == stage.value and record.get("status")
            ]
            stage_agent_status = str(stage_records[-1].get("status", "")).strip().lower() if stage_records else ""
            partial_stage = stage_agent_status in {"partial", "partially_passed", "passed_with_warnings"}
            report_status = getattr(
                getattr(getattr(result, "evaluation_report", None), "evaluation_status", None),
                "value",
                getattr(getattr(result, "evaluation_report", None), "evaluation_status", None),
            )
            is_failed_evaluation_gate = agent.name == "evaluation_agent" and str(report_status).lower() != "passed"
            if agent.name == "bootstrap_agent":
                handoff = {"stage": "bootstrap", "status": "passed", "required_artifacts": []}
            elif is_failed_evaluation_gate:
                # A failed evaluation is a valid report but not a valid release
                # handoff. Stop before enforcing product-stage requirements.
                handoff = {
                    "stage": stage.value,
                    "status": "failed",
                    "required_artifacts": list(StageHandoffValidator.REQUIREMENTS.get(stage.value, ())),
                    "evaluation_status": report_status,
                }
            else:
                try:
                    handoff = StageHandoffValidator.validate(result, stage.value)
                except Exception as handoff_exc:
                    raise ValueError(str(handoff_exc)) from handoff_exc

            # Preserve the live handoff check above, then externalize oversized
            # state before any terminal success event can be emitted. The next
            # consuming node hydrates exact typed data from checksum-verified refs.
            compaction_metrics = self.state_artifact_store.compact_state(result)
            compact_state_bytes = result.validate_state_size()
            result.state_payload_metrics = {
                **(getattr(result, "state_payload_metrics", {}) or {}),
                **compaction_metrics,
                "last_state_bytes_validated": compact_state_bytes,
                "last_state_validation_budget_bytes": 2_000_000,
                "last_state_validation_stage": stage.value,
                "last_compaction_node": self._node_for_stage(stage),
            }
            result.validate_state_size()

            if (
                result.workflow_status
                == WorkflowStatus.NOT_STARTED
            ):

                result.workflow_status = (
                    WorkflowStatus.RUNNING
                )

            execution.status = (
                AgentExecutionStatus.SUCCESS
            )

            execution.completed_at = (
                self._utc_now()
            )
            execution.duration_ms = round((time.perf_counter() - started_clock) * 1000, 3)
            result.observability_events.append({
                "event": "agent_execution",
                "agent": agent.name,
                "stage": stage.value,
                "status": "partial" if partial_stage else "success",
                "duration_ms": execution.duration_ms,
                "run_id": getattr(result.workflow_run, "run_id", result.project_name),
            })

            # Preserve the next-stage written by the agent. The graph topology
            # determines execution order; State should expose the transition.
            if result.current_stage is None:
                result.current_stage = stage

            result = self._ensure_workflow_run(
                result
            )

            result.workflow_run.current_stage = stage.value
            result.workflow_run.updated_at = self._utc_now()
            result.stage_handoff_history.append(handoff)
            self._debug_state(result, f"AFTER {agent.name}")

            evaluation_status = getattr(
                getattr(result.evaluation_report, "evaluation_status", None),
                "value",
                getattr(result.evaluation_report, "evaluation_status", None),
            )
            evaluation_failed = agent.name == "evaluation_agent" and str(evaluation_status).lower() != "passed"
            if evaluation_failed:
                # The evaluation agent ran, but its release decision did not pass.
                # Do not emit a success handoff or allow ProductAgent to run.
                reason = next(
                    (error for error in reversed(result.errors) if str(error).startswith("Evaluation gate failed:")),
                    "Evaluation gate failed or report is missing.",
                )
                result.workflow_status = WorkflowStatus.FAILED
                result.workflow_run.status = RunStatus.FAILED
                self._record_trace(
                    result, stage.value, "failed", "evaluation_gate_failed",
                    round((time.perf_counter() - started_trace) * 1000, 3),
                    error=reason,
                    details={
                        "evaluation_status": evaluation_status,
                        "failed_metrics": [
                            {"metric_name": metric.metric_name, "score": metric.score, "threshold": metric.threshold}
                            for metric in (getattr(result.evaluation_report, "metrics", []) or [])
                            if str(getattr(getattr(metric, "status", None), "value", getattr(metric, "status", None))).lower() == "failed"
                        ],
                    },
                )
                return result

            result.workflow_run.status = RunStatus.RUNNING
            if emit_stage_complete:
                # Preserve agent-specific stage records and append an explicit handoff record.
                terminal_stage_status = "partial" if partial_stage else "passed"
                result.stage_results.append({
                    "stage": stage.value, "status": terminal_stage_status, "handoff": handoff,
                    "agent_stage_status": stage_agent_status or "not_reported",
                })
                trace_status = "partial" if partial_stage else "success"
                stage_diagnostics = {}
                if stage_records:
                    last_record = stage_records[-1]
                    for key in (
                        "phase_timings_ms", "rows_before", "rows_after", "tables",
                        "datasets_failed", "dataset_failures", "relationship_discovery_status",
                        "raw_dmf_checks", "dmf_checks", "quarantined_rows",
                    ):
                        if key in last_record:
                            stage_diagnostics[key] = last_record[key]
                trace_details = {
                    "handoff": handoff,
                    "agent_stage_status": stage_agent_status or "not_reported",
                    "stage_diagnostics": stage_diagnostics,
                }
                self._record_trace(result, stage.value, trace_status, "stage_complete", round((time.perf_counter() - started_trace) * 1000, 3), details=trace_details)
            else:
                result.stage_results.append({"stage": stage.value, "status": "agent_succeeded_validation_pending", "handoff": handoff})

            return result

        except Exception as exc:
            # Use the returned result if an agent produced one before a downstream
            # handoff/compaction/size check failed. This prevents the old input
            # object (and its prior current_stage) from receiving the failure.
            failure_state = result if isinstance(result, PlatformFactoryState) else state
            execution.status = AgentExecutionStatus.FAILED
            execution.completed_at = self._utc_now()
            execution.error = str(exc)
            execution.duration_ms = round((time.perf_counter() - started_clock) * 1000, 3)

            failure_state.current_stage = stage
            failure_state.workflow_status = WorkflowStatus.FAILED
            failure_state.observability_events.append({
                "event": "agent_execution",
                "agent": agent.name,
                "stage": stage.value,
                "status": "failed",
                "duration_ms": execution.duration_ms,
                "error": str(exc),
            })
            failure_message = f"{agent.name} failed: {exc}"
            if failure_message not in failure_state.errors:
                failure_state.errors.append(failure_message)

            failure_state = self._ensure_workflow_run(failure_state)
            failure_state.workflow_run.status = RunStatus.FAILED
            failure_state.workflow_run.current_stage = stage.value
            failure_state.workflow_run.updated_at = self._utc_now()
            # If the agent returned a copy of state, make sure the matching run
            # ledger entry also becomes terminal rather than remaining RUNNING.
            for recorded_execution in reversed(failure_state.workflow_run.agent_executions):
                if recorded_execution.agent_name == agent.name and recorded_execution.stage == stage.value:
                    recorded_execution.status = AgentExecutionStatus.FAILED
                    recorded_execution.completed_at = execution.completed_at
                    recorded_execution.duration_ms = execution.duration_ms
                    recorded_execution.error = str(exc)
                    break
            # Keep an explicit failed ledger row even when a prior subphase in
            # this same stage recorded a partial result before the exception.
            failure_state.stage_results.append({
                "stage": stage.value,
                "status": "failed",
                "reason": str(exc),
                "failure_type": type(exc).__name__,
            })
            failure_phase = (
                "artifact_retrieval" if isinstance(exc, MissingStateArtifactError)
                else "state_compaction" if isinstance(exc, StateArtifactStoreError)
                else "state_size_validation" if isinstance(exc, StateSizeBudgetError)
                else "agent_or_handoff_execution"
            )
            failure_details = {"agent": agent.name, "phase": failure_phase, "failure_type": type(exc).__name__}
            if isinstance(exc, (StateSizeBudgetError, StateArtifactStoreError)) and getattr(exc, "report", None):
                failure_details["state_size_report"] = exc.report
            self._record_trace(
                failure_state, stage.value, "failed", "stage_failed",
                execution.duration_ms, error=str(exc), details=failure_details,
            )
            raise

    # ==========================================================
    # AGENT NODES
    # ==========================================================

    def _run_bootstrap(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        # Bootstrap is a distinct graph node, not the ingestion handoff. Labeling
        # it as INGESTION caused a false failed trace before the real ingestion
        # agent had populated batch and bronze_table_map.
        return self._execute_agent(
            self.bootstrap_agent,
            state,
            WorkflowStage.BOOTSTRAP,
        )

    def _run_ingestion(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.ingestion_agent,
            state,
            WorkflowStage.INGESTION,
        )

    def _run_schema(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        return self._execute_agent(self.schema_agent, state, WorkflowStage.SCHEMA)

    def _run_data_preparation(self, state: PlatformFactoryState) -> PlatformFactoryState:
        if self.data_preparation_agent is None:
            state.stage_results.append({"stage": WorkflowStage.NORMALIZATION.value, "status": "skipped", "reason": "no data preparation agent"})
            return state
        return self._execute_agent(self.data_preparation_agent, state, WorkflowStage.NORMALIZATION)

    @staticmethod
    def _dataset_token(value) -> str:
        import re
        text = str(value or "").strip().strip('"`[]').lower()
        text = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", text, flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]+", "", text)

    @staticmethod
    def _table_leaf(value) -> str:
        text = str(value or "").strip().rstrip(";")
        leaf = text.rsplit(".", 1)[-1].strip()
        if len(leaf) >= 2 and leaf[0] == '"' and leaf[-1] == '"':
            leaf = leaf[1:-1].replace('""', '"')
        return leaf.casefold()

    def _isolate_failed_quality_datasets(self, state: PlatformFactoryState, gate: dict) -> dict | None:
        """Exclude only objects whose own quality gate failed; retain other datasets.

        The exclusion is explicit in state/report artifacts. It never suppresses a
        failed check for the excluded dataset or represents it as clean.
        """
        if os.getenv("DATA_QUALITY_ISOLATE_FAILED_DATASETS", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        failed_objects = list(gate.get("failed_objects") or [])
        if not failed_objects or not state.cleaned_table_map:
            return None

        failed_leaves = {self._table_leaf(value) for value in failed_objects}
        failed_logicals = {
            logical for logical, physical in state.cleaned_table_map.items()
            if self._table_leaf(physical) in failed_leaves
        }
        # Only isolate when every failure can be mapped unambiguously to the
        # generated CLEANED catalog. Unknown/global failure scopes stay fatal.
        mapped_leaves = {self._table_leaf(state.cleaned_table_map[key]) for key in failed_logicals}
        if not failed_logicals or failed_leaves - mapped_leaves:
            return None
        surviving_logicals = set(state.cleaned_table_map) - failed_logicals
        if not surviving_logicals:
            return None

        reasons_by_object = {str(obj).lower(): list(messages) for obj, messages in (gate.get("fatal_by_object") or {}).items()}
        failed_reasons = {}
        for logical in sorted(failed_logicals):
            physical = state.cleaned_table_map[logical]
            match = next((messages for obj, messages in reasons_by_object.items() if self._table_leaf(obj) == self._table_leaf(physical)), [])
            failed_reasons[logical] = match or ["The table did not pass the prepared-data quality gate."]

        failed_bronze = {str(state.bronze_table_map.get(key, "")).casefold() for key in failed_logicals if state.bronze_table_map.get(key)}
        failed_cleaned = {str(state.cleaned_table_map[key]).casefold() for key in failed_logicals}
        failed_tokens = {self._dataset_token(key) for key in failed_logicals}

        state.cleaned_table_map = {k: v for k, v in state.cleaned_table_map.items() if k not in failed_logicals}
        state.bronze_table_map = {k: v for k, v in state.bronze_table_map.items() if self._dataset_token(k) not in failed_tokens}
        if state.source_profile is not None:
            state.source_profile.tables = [t for t in state.source_profile.tables if self._dataset_token(t.name) not in failed_tokens]
            state.source_profile.relationship_candidates = [
                rel for rel in (state.source_profile.relationship_candidates or [])
                if self._dataset_token(getattr(rel, "left_table", "")) not in failed_tokens
                and self._dataset_token(getattr(rel, "right_table", "")) not in failed_tokens
            ]
        if state.raw_source_profile is not None:
            state.raw_source_profile.tables = [t for t in state.raw_source_profile.tables if self._dataset_token(t.name) not in failed_tokens]
            state.raw_source_profile.relationship_candidates = [
                rel for rel in (state.raw_source_profile.relationship_candidates or [])
                if self._dataset_token(getattr(rel, "left_table", "")) not in failed_tokens
                and self._dataset_token(getattr(rel, "right_table", "")) not in failed_tokens
            ]

        def result_is_failed(item, leaves):
            return self._table_leaf(item.get("object", "")) in {self._table_leaf(value) for value in leaves}
        state.dmf_quality_results = [item for item in state.dmf_quality_results if not result_is_failed(item, failed_cleaned)]
        state.raw_dmf_quality_results = [item for item in state.raw_dmf_quality_results if not result_is_failed(item, failed_bronze)]
        state.column_mapping_candidates = [
            item for item in state.column_mapping_candidates
            if self._dataset_token(item.left_table) not in failed_tokens and self._dataset_token(item.right_table) not in failed_tokens
        ]
        state.cleaning_lineage = [item for item in state.cleaning_lineage if self._dataset_token(item.get("table")) not in failed_tokens]
        state.normalization_plan = [item for item in state.normalization_plan if self._dataset_token(item.get("table")) not in failed_tokens]
        state.null_handling_plan = [item for item in state.null_handling_plan if self._dataset_token(item.get("table")) not in failed_tokens]
        state.cleaning_review_required = [item for item in state.cleaning_review_required if self._dataset_token(item.get("table")) not in failed_tokens]
        state.quarantine_table_map = {k: v for k, v in state.quarantine_table_map.items() if self._dataset_token(k) not in failed_tokens}

        report = state.data_preparation_report
        if report is not None:
            report.recommendations = [r for r in report.recommendations if self._dataset_token(r.table) not in failed_tokens]
            report.review_required = [r for r in report.review_required if self._dataset_token(r.table) not in failed_tokens]
            report.column_mappings = [m for m in report.column_mappings if self._dataset_token(m.left_table) not in failed_tokens and self._dataset_token(m.right_table) not in failed_tokens]
            report.canonical_column_map = {k: v for k, v in report.canonical_column_map.items() if self._dataset_token(k) not in failed_tokens}
            report.duplicate_row_counts = {k: v for k, v in report.duplicate_row_counts.items() if self._dataset_token(k) not in failed_tokens}
            report.quarantine_row_counts = {k: v for k, v in report.quarantine_row_counts.items() if self._dataset_token(k) not in failed_tokens}
            report.near_duplicate_candidates = {k: v for k, v in report.near_duplicate_candidates.items() if self._dataset_token(k) not in failed_tokens}
            report.source_audit_summary = {k: v for k, v in report.source_audit_summary.items() if self._dataset_token(k) not in failed_tokens}
            report.quality_deltas = {k: v for k, v in report.quality_deltas.items() if self._dataset_token(k) not in failed_tokens}
            report.tables_processed = len(state.source_profile.tables) if state.source_profile else 0
            report.rows_after_cleaning = sum(int(getattr(t, "row_count", 0) or 0) for t in (state.source_profile.tables if state.source_profile else []))
            report.dataset_outcomes = dict(state.dataset_outcomes)
            for logical in failed_logicals:
                report.dataset_outcomes.setdefault(logical, {}).update({
                    "status": "excluded", "phase": "quality_gate",
                    "error": "; ".join(failed_reasons[logical]),
                })

        # Rebuild aggregate prepared quality stats over surviving prepared
        # profiles. Keep the raw/source profile independent: the two objects feed
        # different UI labels and must never be aliases of the same aggregate.
        from app.artifacts.analytics import DataQualityProfile
        surviving_profiles = [state.source_profile] if state.source_profile is not None else []
        tables = [t for profile in surviving_profiles for t in (profile.tables or [])]
        prepared_recommendations = [
            r for r in (state.cleaned_data_quality_profile.recommendations if state.cleaned_data_quality_profile else [])
            if self._dataset_token(r.table) not in failed_tokens
        ]
        prepared_cells = sum(int(getattr(t, "row_count", 0) or 0) * len(getattr(t, "columns", []) or []) for t in tables)
        prepared_nulls = sum(int(getattr(c, "null_count", 0) or 0) for t in tables for c in (getattr(t, "columns", []) or []))
        prepared_duplicates = sum(int(v) for k, v in (report.duplicate_row_counts.items() if report is not None else []))
        state.cleaned_data_quality_profile = DataQualityProfile(
            recommendations=prepared_recommendations, total_null_cells=prepared_nulls, total_cells=prepared_cells,
            duplicate_rows=prepared_duplicates, null_classification_counts={"source_missing": prepared_nulls} if prepared_nulls else {},
        )

        raw_profiles = [state.raw_source_profile] if state.raw_source_profile is not None else []
        raw_tables = [t for profile in raw_profiles for t in (profile.tables or [])]
        prior_source_quality = state.data_quality_profile
        raw_recommendations = [
            r for r in (prior_source_quality.recommendations if prior_source_quality else [])
            if self._dataset_token(r.table) not in failed_tokens
        ]
        # Modern runs have table-level raw profiles; legacy checkpoints may not.
        # In that case retain the last known source aggregate instead of falsely
        # displaying a zero-quality source merely because lineage was absent.
        raw_cells = (
            sum(int(getattr(t, "row_count", 0) or 0) * len(getattr(t, "columns", []) or []) for t in raw_tables)
            if raw_tables else int(getattr(prior_source_quality, "total_cells", 0) or 0)
        )
        raw_nulls = (
            sum(int(getattr(c, "null_count", 0) or 0) for t in raw_tables for c in (getattr(t, "columns", []) or []))
            if raw_tables else int(getattr(prior_source_quality, "total_null_cells", 0) or 0)
        )
        source_audits = (report.source_audit_summary if report is not None else {}) or {}
        audited_duplicate_counts = [
            int(audit.get("exact_duplicate_rows", 0) or 0)
            for name, audit in source_audits.items()
            if self._dataset_token(name) not in failed_tokens
            and isinstance(audit, dict) and "exact_duplicate_rows" in audit
        ]
        raw_duplicates = (
            sum(audited_duplicate_counts) if audited_duplicate_counts
            else int(getattr(prior_source_quality, "duplicate_rows", 0) or 0)
        )
        state.data_quality_profile = DataQualityProfile(
            recommendations=raw_recommendations, total_null_cells=raw_nulls, total_cells=raw_cells,
            duplicate_rows=raw_duplicates, null_classification_counts={"source_missing": raw_nulls} if raw_nulls else {},
        )

        state.dataset_outcomes = dict(state.dataset_outcomes)
        for logical in failed_logicals:
            state.dataset_outcomes.setdefault(logical, {}).update({
                "status": "excluded", "phase": "quality_gate",
                "error": "; ".join(failed_reasons[logical]),
            })
        return {
            "isolated_datasets": sorted(failed_logicals),
            "reasons": failed_reasons,
            "remaining_datasets": sorted(state.cleaned_table_map),
            "failed_objects": failed_objects,
        }

    def _run_prepared_quality_gate(self, state: PlatformFactoryState) -> PlatformFactoryState:
        self._trace(state, stage=WorkflowStage.DATA_QUALITY.value, status="running", event="stage_start")
        gate = self.data_quality_gate.assess(state=state, dmf_results=state.dmf_quality_results)
        isolation = None
        original_gate = None
        if gate["status"] == "failed":
            isolation = self._isolate_failed_quality_datasets(state, gate)
            if isolation:
                original_gate = {"fatal": list(gate.get("fatal", [])), "failed_objects": list(gate.get("failed_objects", []))}
                gate = self.data_quality_gate.assess(state=state, dmf_results=state.dmf_quality_results)
                gate["dataset_isolation"] = isolation
                gate["initial_failed_quality_gate"] = original_gate
                gate["partial_dataset_batch"] = True
        state.stage_results.append({"stage": WorkflowStage.DATA_QUALITY.value, **gate})
        trace_status = "partial" if gate.get("partial_dataset_batch") else gate["status"]
        self._trace(state, stage=WorkflowStage.DATA_QUALITY.value, status=trace_status, event="quality_gate", details=gate, validate_handoff=(gate["status"] == "passed"))
        if gate["status"] == "failed":
            raise ValueError("Prepared-data quality gate failed: " + "; ".join(gate["fatal"]))
        # Advance the latest schema baseline only after the cleaned data quality
        # gate has passed, so failed runs never poison the next comparison.
        prep_agent = self.data_preparation_agent
        if prep_agent is not None and hasattr(prep_agent, "schema_baseline") and state.raw_source_profile is not None:
            prep_agent.schema_baseline.save(
                state.require_data_scope().project_id,
                state.raw_source_profile,
                drift_report=state.schema_drift_report,
            )
        state.current_stage = WorkflowStage.BUSINESS
        return state

    def _run_business(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.business_agent,
            state,
            WorkflowStage.BUSINESS,
        )

    def _run_modeling(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.modeling_agent,
            state,
            WorkflowStage.MODELING,
        )

    def _run_validation(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.validation_agent,
            state,
            WorkflowStage.VALIDATION,
        )

    def _run_repair(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.repair_agent,
            state,
            WorkflowStage.REPAIR,
        )

    def _run_mart(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.mart_agent,
            state,
            WorkflowStage.MART,
        )

    # ==========================================================
    # CURATED MART EXECUTION
    # ==========================================================

    def _run_mart_execution(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """
        Materialize the validated logical MartPlan into
        physical Snowflake CURATED objects.

        Execution boundary:

            MartPlan
                ↓
            CuratedMartPlanBuilder
                ↓
            MartExecutionPlan
                ↓
            CuratedMartExecutor
                ↓
            Snowflake CURATED
        """

        state.current_stage = (
            WorkflowStage.MART_EXECUTION
        )
        self._trace(state, stage=WorkflowStage.MART_EXECUTION.value, status="running", event="stage_start")
        self._debug_state(state, "BEFORE mart execution")

        state = self._ensure_workflow_run(
            state
        )

        if state.mart_plan is None:

            raise ValueError(
                "Mart execution requires a MartPlan"
            )

        if state.batch is None:

            raise ValueError(
                "Mart execution requires batch metadata"
            )

        if self.mart_database is None:

            raise ValueError(
                "Mart execution database is not configured"
            )

        if self.mart_bronze_schema is None:

            raise ValueError(
                "Mart execution Bronze schema is not configured"
            )

        state.workflow_status = (
            WorkflowStatus.RUNNING
        )

        state = self._set_run_status(
            state,
            RunStatus.RUNNING,
        )

        # ------------------------------------------------------
        # Build deterministic physical execution plan.
        # ------------------------------------------------------

        scope = state.require_data_scope()

        execution_plan = (
            self.curated_mart_plan_builder.build(
                mart_plan=state.mart_plan,
                project_id=scope.project_id,
                batch_id=state.batch.batch_id,
                database=self.mart_database,
                bronze_schema=(self.cleaned_schema if state.cleaned_table_map else self.mart_bronze_schema),
                bronze_table_map=(state.cleaned_table_map if state.cleaned_table_map else state.bronze_table_map),
                warehouse=self.warehouse,
                target_lag="60 minutes" if self.warehouse else None,
            )
        )

        # ------------------------------------------------------
        # Execute only through the controlled executor.
        # ------------------------------------------------------

        execution_results = self.mart_executor.execute(
            execution_plan
        )
        from app.artifacts.snowflake_strategy import PhysicalModelMetadata, PhysicalObjectStrategy, SnowflakeObjectStrategy
        state.physical_model_metadata = PhysicalModelMetadata(
            objects=[
                PhysicalObjectStrategy(
                    object_name=result["target_table"],
                    strategy=SnowflakeObjectStrategy(result.get("strategy", "table")) if result.get("strategy", "table") in {s.value for s in SnowflakeObjectStrategy} else SnowflakeObjectStrategy.TABLE,
                    reason="Selected from the validated physical model plan.",
                    target_lag="60 minutes" if result.get("strategy") == "dynamic_table" else None,
                )
                for result in execution_results
            ],
            data_quality_strategy=SnowflakeObjectStrategy.TABLE,
        )

        logger.debug("========== MART / SNOWFLAKE EXECUTION ==========")
        for result in execution_results:
            logger.debug(result)
        logger.debug("===============================================\n")

        dmf_results = self.snowflake_data_quality.assess(
            state,
            self.mart_database,
            state.mart_plan.schema_name,
        )
        state.diagnostic_results.extend(dmf_results)
        logger.debug("========== SNOWFLAKE DMF DEBUG ==========")
        for metric in dmf_results:
            logger.debug(metric)
        if not dmf_results:
            logger.debug("No targeted DMF checks executed.")
        logger.debug("==========================================\n")
        self._debug_state(state, "AFTER mart execution")
        try:
            self._trace(state, stage=WorkflowStage.MART_EXECUTION.value, status="success", event="stage_complete", details={"objects": len(execution_results)}, validate_handoff=True)
        except Exception as exc:
            self._trace(state, stage=WorkflowStage.MART_EXECUTION.value, status="failed", event="handoff_failed", error=str(exc))
            raise

        return self._set_run_status(
            state,
            RunStatus.RUNNING,
        )

    def _run_cortex_capability(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        state.current_stage = WorkflowStage.CORTEX
        self._trace(state, stage=WorkflowStage.CORTEX.value, status="running", event="stage_start")
        if self.ai_config is not None and not state.ai_config:
            state.ai_config = {
                name: bool(getattr(self.ai_config, name, False))
                for name in ("sentiment", "classification", "executive_insights", "cortex_analyst")
            }
        self._debug_state(state, "BEFORE cortex capability assessment")
        assessment = self.cortex_capability_assessor.assess(state)
        state.cortex_capability_assessment = assessment
        logger.debug("========== CORTEX CAPABILITY ASSESSMENT ==========")
        for decision in assessment.decisions:
            logger.debug(
                f"{decision.capability.value}: available={decision.available} "
                f"needed={decision.needed} | {decision.reason}"
            )
        logger.debug("===================================================\n")
        self._debug_state(state, "AFTER cortex capability assessment")
        self._trace(state, stage=WorkflowStage.CORTEX.value, status="success", event="stage_complete", details={"decisions": len(assessment.decisions)}, validate_handoff=True)
        return state

    def _run_text_intelligence(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """Analyze discovered narrative fields with governed Cortex SQL.

        Text intelligence is an optional analytical enhancement: the service
        always records a report (including skipped/partial/failure reasons) so
        text-AI outages do not discard already completed core metrics/marts.
        """
        state.current_stage = WorkflowStage.TEXT_INTELLIGENCE
        self._trace(state, stage=WorkflowStage.TEXT_INTELLIGENCE.value, status="running", event="stage_start")
        database = self.kpi_database or self.mart_database
        schema = state.mart_plan.schema_name if state.mart_plan else None
        report = self.text_intelligence_service.run(state, database=database, schema=schema)
        state.text_intelligence_report = report
        details = {
            "report_status": report.status,
            "fields_detected": report.fields_detected,
            "fields_analyzed": report.fields_analyzed,
            "rows_analyzed": report.rows_analyzed,
            "field_statuses": [
                {"table": field.source_table, "column": field.source_column, "status": field.status,
                 "classification": field.classification_enabled, "sentiment": field.sentiment_enabled,
                 "classification_column": getattr(field, "classification_column", None),
                 "materialized_table": getattr(field, "materialized_table", None),
                 "materialization_query_id": getattr(field, "materialization_query_id", None),
                 "rows_analyzed": field.rows_analyzed, "query_id": field.query_id}
                for field in report.fields
            ],
            "warnings": report.warnings[:10],
        }
        logger.info(
            "text_intelligence_report status=%s fields_detected=%d fields_analyzed=%d rows_analyzed=%d warnings=%d",
            report.status, report.fields_detected, report.fields_analyzed, report.rows_analyzed, len(report.warnings),
        )
        # Text AI is an optional enrichment stage: record its true outcome,
        # but do not discard already-materialized core analytics when Cortex
        # text operations are unavailable or rejected by the SQL policy gate.
        trace_status = {
            "completed": "success",
            "no_applicable_fields": "success",
            "disabled": "success",
            "skipped": "skipped",
            "partial": "partial",
            "failed": "failed",
        }.get(report.status, "failed")
        self._trace(
            state,
            stage=WorkflowStage.TEXT_INTELLIGENCE.value,
            status=trace_status,
            event="stage_complete" if trace_status in {"success", "skipped", "partial"} else "stage_failed",
            error="; ".join(report.warnings[:5]) if trace_status == "failed" else None,
            details=details,
            validate_handoff=trace_status == "success",
        )
        return state

    def _run_kpi(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """Discover and validate KPIs, retaining recommendations for dashboard defaults.

        KPI execution and selection defaults are prepared automatically. The
        customer may later pin a subset through UI preferences; no graph interrupt
        or explicit KPI approval is required to publish the workspace.
        """
        state = self._execute_agent(self.kpi_agent, state, WorkflowStage.KPI)
        validation = getattr(state, "kpi_validation_report", None)
        catalog = getattr(state, "kpi_catalog", None)
        validated = {str(name).strip().casefold() for name in (getattr(validation, "approved_kpis", []) or [])}
        pool = [
            kpi.name for kpi in (getattr(catalog, "kpis", []) or [])
            if getattr(kpi, "computable", False)
            and str(kpi.name).strip().casefold() in validated
            and str(getattr(getattr(kpi, "status", None), "value", getattr(kpi, "status", ""))).casefold() != "rejected"
        ]
        if pool:
            state.kpi_draft_execution_pool = pool
            recommended = list(getattr(getattr(state, "kpi_scoring_artifact", None), "selected_kpis", []) or state.kpi_selected_portfolio or [])
            self._record_trace(
                state, "kpi", "success", "draft_execution_pool_prepared",
                details={
                    "validated_executable_kpis": len(pool),
                    "recommended_default_kpis": len(recommended),
                    "recommendations_remain_separate_from_execution_eligibility": True,
                    "draft_execution_pool_artifact": "kpi_draft_execution_pool",
                },
            )
        return state

    # ==========================================================
    # KPI EXECUTION
    # ==========================================================

    def _run_curated_quality_gate(self, state: PlatformFactoryState) -> PlatformFactoryState:
        self._trace(state, stage="curated_data_quality", status="running", event="stage_start")
        if state.mart_plan is None or not state.mart_plan.schema_name:
            raise ValueError("Curated-data quality gate requires a mart plan with a target schema")
        results = self.snowflake_data_quality.assess(
            state,
            self.kpi_database or self.mart_database,
            state.mart_plan.schema_name,
        )
        state.dmf_quality_results.extend(results)
        gate = self.data_quality_gate.assess(state=state, dmf_results=results)
        state.stage_results.append({"stage": "curated_data_quality", **gate})
        self._trace(state, stage="curated_data_quality", status=gate["status"], event="quality_gate", details=gate, validate_handoff=(gate["status"] == "passed"))
        if gate["status"] == "failed":
            raise ValueError("Curated-data quality gate failed: " + "; ".join(gate["fatal"]))
        state.current_stage = WorkflowStage.CORTEX
        return state

    def _run_insights(self, state: PlatformFactoryState) -> PlatformFactoryState:
        state.insight_portfolio = self.insight_quality.build(state)
        state.stage_results.append({"stage": "insights", "status": "passed", "insights": len(state.insight_portfolio.insights)})
        self._trace(state, stage="insights", status="success", event="stage_complete", details={"insights": len(state.insight_portfolio.insights)}, validate_handoff=True)
        return state

    def _run_kpi_execution(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """
        Execute approved, computable KPIs against Snowflake.

        Normal KPIs:

            approved KPI definition
                    ↓
               KPICompiler
                    ↓
             KPIExecutionPlan
                    ↓
             KPIJoinPlanner
                    ↓
                KPIExecutor
                    ↓
                Snowflake

        TEXT_AI KPIs:

            approved KPI definition
                    ↓
               KPICompiler
                    ↓
             KPIExecutionPlan
                    ↓
             KPIExecutionBinder
                    ↓
             KPIJoinPlanner
                    ↓
              TextAIPlanner
                    ↓
          evidence-driven planning
                    ↓
           TextAIExecutionPlan
                    ↓
             TextAIExecutor
                    ↓
                Snowflake

        TEXT_AI classification is data-driven. The planner
        samples the actual text field from the deterministic
        joined source, asks Cortex to discover reusable
        business categories, and passes those categories to
        the controlled TEXT_AI executor.
        """

        state.current_stage = WorkflowStage.KPI
        self._trace(state, stage="kpi_execution", status="running", event="stage_start")
        self._debug_state(state, "BEFORE kpi execution")

        state = self._ensure_workflow_run(
            state
        )

        # ------------------------------------------------------
        # Preconditions
        # ------------------------------------------------------
        # Fail this stage explicitly instead of raising into the outer
        # workflow exception handler, which used to collapse a specific KPI
        # blocker into the generic "analysis couldn't be completed" banner.
        # A TextAI connection is required only when an approved TEXT_AI KPI
        # is present; scalar KPIs must not be blocked by an unused adapter.

        precondition_errors: list[str] = []
        approvals = getattr(state, "approvals", None)
        draft_execution = getattr(approvals, "kpi", None) != ApprovalStatus.APPROVED
        if state.kpi_catalog is None:
            precondition_errors.append("KPI catalog is missing")
        if state.mart_plan is None:
            precondition_errors.append("analytical mart plan is missing")
        if self.kpi_database is None:
            precondition_errors.append("KPI execution database is not configured")
        if self.kpi_schema is None:
            precondition_errors.append("KPI execution schema is not configured")

        validated_names = {
            str(name).strip().casefold()
            for name in (getattr(getattr(state, "kpi_validation_report", None), "approved_kpis", []) or [])
        }
        draft_execution_names = {
            str(name).strip().casefold()
            for name in (getattr(state, "kpi_draft_execution_pool", []) or [])
        }
        selected_names = {str(name).strip().casefold() for name in (state.kpi_selected_portfolio or [])}
        execution_names = (draft_execution_names or selected_names) if draft_execution else selected_names
        approved_kpis = []
        if state.kpi_catalog is not None:
            approved_kpis = [
                kpi for kpi in state.kpi_catalog.kpis
                if getattr(kpi, "computable", False)
                and str(kpi.name).strip().casefold() in execution_names
                and (
                    getattr(kpi, "status", None) == KPIStatus.APPROVED
                    or str(kpi.name).strip().casefold() in validated_names
                )
            ]
            if not approved_kpis:
                precondition_errors.append(
                    "No validator-approved, computable KPI definitions are available for draft execution"
                )
        has_text_ai = any(
            getattr(kpi, "capability", None) == KPIExecutionOperation.TEXT_AI
            or str(getattr(getattr(kpi, "capability", None), "value", getattr(kpi, "capability", ""))).lower() == "text_ai"
            for kpi in approved_kpis
        )
        has_scalar = any(not (
            getattr(kpi, "capability", None) == KPIExecutionOperation.TEXT_AI
            or str(getattr(getattr(kpi, "capability", None), "value", getattr(kpi, "capability", ""))).lower() == "text_ai"
        ) for kpi in approved_kpis)
        if has_scalar and getattr(self.kpi_executor, "connection", None) is None:
            precondition_errors.append("Snowflake connection for KPI execution is not configured")
        if has_text_ai and getattr(self.text_ai_executor, "connection", None) is None:
            precondition_errors.append("Snowflake connection for Cortex text-AI execution is not configured")

        if precondition_errors:
            reason = "KPI execution blocked: " + "; ".join(precondition_errors)
            state.errors.append(reason)
            state.stage_results.append({
                "stage": "kpi_execution",
                "status": "failed",
                "failure_stage": "preconditions",
                "failure_reason": reason,
                "failure_details": [{"stage": "preconditions", "reason": item} for item in precondition_errors],
            })
            self._trace(state, stage="kpi_execution", status="failed", event="stage_failed", error=reason, details={"preconditions": precondition_errors})
            state.workflow_status = WorkflowStatus.FAILED
            return self._set_run_status(state, RunStatus.FAILED)

        state.workflow_status = (
            WorkflowStatus.RUNNING
        )

        state = self._set_run_status(
            state,
            RunStatus.RUNNING,
        )

        for kpi in state.kpi_catalog.kpis:

            # Only definitions in the deterministic-validator-approved draft pool
            # can execute. They do not need human approval yet; the customer will
            # choose which successful results to pin after draft analytics finish.
            if (
                not kpi.computable
                or str(kpi.name).strip().casefold() not in execution_names
                or not (
                    kpi.status == KPIStatus.APPROVED
                    or str(kpi.name).strip().casefold() in validated_names
                )
            ):
                continue

            failure_stage = "compilation"
            try:

                # ------------------------------------------------
                # Compile the approved KPI into the deterministic
                # execution contract.
                # ------------------------------------------------

                execution_plan = (
                    self.kpi_compiler.compile(
                        kpi
                    )
                )
                failure_stage = "binding"

                # ------------------------------------------------
                # Resolve physical fields from the MartPlan.
                # ------------------------------------------------

                binding = (
                    self.kpi_execution_binder.bind(
                        plan=execution_plan,
                        mart_plan=state.mart_plan,
                        database=self.kpi_database,
                        schema=self.kpi_schema,
                    )
                )

                # ------------------------------------------------
                # Join planning is required only when a KPI actually
                # references more than one logical mart object.
                #
                # A single-object KPI is already fully determined by
                # its physical field binding and must execute directly
                # against that bound physical table. Sending such a KPI
                # through the relationship graph can incorrectly fail
                # when the logical object name differs from its physical
                # Snowflake table name.
                #
                # TEXT_AI retains the existing deterministic join/source
                # path because TextAIPlanner consumes that source.
                # ------------------------------------------------

                if (
                    execution_plan.capability
                    == KPIExecutionOperation.TEXT_AI
                ):
                    # TEXT_AI currently operates on one bound text field.
                    # It does not need the relationship graph unless a future
                    # text KPI explicitly introduces cross-object filters.
                    join_plan = None
                else:
                    required_objects = {
                        field.split('.', 1)[0].strip().lower()
                        for step in execution_plan.steps
                        for field in step.fields
                    }

                    if not required_objects:
                        raise ValueError(
                            f"KPI '{execution_plan.kpi_name}' does not reference any mart objects"
                        )

                    if len(required_objects) == 1:
                        join_plan = None
                        logger.debug(
                            "KPI JOIN PLANNING: direct single-object execution ",
                            f"for {execution_plan.kpi_name}: {sorted(required_objects)}",
                        )
                    else:
                        failure_stage = "join_planning"
                        join_plan = (
                            self.kpi_join_planner.plan(
                                execution_plan=execution_plan,
                                mart_plan=state.mart_plan,
                                database=self.kpi_database,
                                schema=self.kpi_schema,
                            )
                        )

                # ==================================================
                # TEXT AI
                # ==================================================

                if (
                    execution_plan.capability
                    == KPIExecutionOperation.TEXT_AI
                ):

                    if len(kpi.required_fields) != 1:
                        raise ValueError(
                            "TEXT_AI KPI currently requires "
                            "exactly one required text field: "
                            f"{kpi.name}"
                        )

                    logical_field = (
                        kpi.required_fields[0]
                    )

                    operation = (
                        self._resolve_text_ai_operation(
                            kpi
                        )
                    )

                    # ------------------------------------------------
                    # Build a deterministic joined source.
                    #
                    # The planner sees the same physical relationship
                    # graph produced by KPIJoinPlanner rather than
                    # querying an arbitrary single table.
                    # ------------------------------------------------

                    source = (
                        self._build_text_ai_source(
                            binding=binding,
                        )
                    )

                    # ------------------------------------------------
                    # Evidence-driven TEXT_AI planning.
                    #
                    # Classification:
                    #
                    #     real text
                    #          ↓
                    #       sampling
                    #          ↓
                    #    Cortex category discovery
                    #          ↓
                    #   explicit reusable categories
                    # ------------------------------------------------

                    failure_stage = "text_ai_planning"
                    text_ai_plan = (
                        self.text_ai_planner.build(
                            kpi_name=kpi.name,
                            operation=operation,
                            logical_field=logical_field,
                            source=source,
                            source_language=getattr(kpi, "source_language", None),
                            target_language=getattr(kpi, "target_language", None),
                            prompt=getattr(kpi, "text_prompt", None),
                            extraction_schema=getattr(kpi, "extraction_schema", None),
                        )
                    )

                    # ------------------------------------------------
                    # Execute only the explicit TEXT_AI plan.
                    # ------------------------------------------------

                    failure_stage = "text_ai_compilation"
                    text_sql = (
                        self.text_ai_executor.compile_sql(
                            plan=text_ai_plan,
                            source=source,
                            binding=binding,
                        )
                    )

                    failure_stage = "text_ai_execution"
                    text_rows = (
                        self.text_ai_executor.execute(
                            plan=text_ai_plan,
                            source=source,
                            binding=binding,
                        )
                    )

                    result = KPIExecutionResult(
                        kpi_name=kpi.name,
                        value=text_rows,
                        sql=text_sql,
                        status=KPIExecutionStatus.SUCCESS,
                        query_id=getattr(self.text_ai_executor, "last_query_id", None),
                        error_message=None,
                    )

                    result = attach_kpi_result_provenance(
                        result,
                        run_id=state.correlation_id or state.workflow_run.run_id,
                        definition=kpi,
                        approved=(not draft_execution and kpi.status == KPIStatus.APPROVED),
                    )
                    state.kpi_execution_results.append(result)

                    continue

                # ==================================================
                # NORMAL KPI
                # ==================================================

                failure_stage = "execution"
                result = self.kpi_executor.execute(
                    plan=execution_plan,
                    database=self.kpi_database,
                    schema=self.kpi_schema,
                    join_plan=join_plan,
                    binding=binding,
                )

                result = attach_kpi_result_provenance(
                    result,
                    run_id=state.correlation_id or state.workflow_run.run_id,
                    definition=kpi,
                    approved=(not draft_execution and kpi.status == KPIStatus.APPROVED),
                )
                state.kpi_execution_results.append(result)

                # --------------------------------------------------
                # Do not silently continue after an execution
                # failure.
                # --------------------------------------------------

                if (
                    result.status
                    == KPIExecutionStatus.FAILED
                ):

                    state.errors.append(
                        f"KPI execution failed: "
                        f"{result.kpi_name}: "
                        f"{result.error_message}"
                    )

                    # Keep executing independent KPI definitions so a single
                    # broken KPI does not suppress valid metrics, insights, or
                    # charts. The completeness gate below still marks the run
                    # not released when any selected KPI fails.
                    continue

            except Exception as exc:
                # Convert per-KPI planning/binding/Cortex/SQL failures to a
                # durable artifact and continue with independent KPIs. This
                # avoids collapsing a partial analysis into a generic exception
                # page and preserves the exact failing phase for review.
                error_message = f"KPI {failure_stage} failed: {type(exc).__name__}: {exc}"
                state.errors.append(f"KPI execution failed: {kpi.name}: {error_message}")
                failed_result = KPIExecutionResult(
                    kpi_name=kpi.name, value=None, sql="",
                    status=KPIExecutionStatus.FAILED,
                    error_message=error_message, failure_stage=failure_stage,
                )
                state.kpi_execution_results.append(attach_kpi_result_provenance(
                    failed_result,
                    run_id=state.correlation_id or state.workflow_run.run_id,
                    definition=kpi,
                    approved=(not draft_execution and kpi.status == KPIStatus.APPROVED),
                ))
                continue

        expected_names = (
            state.kpi_draft_execution_pool
            if draft_execution and state.kpi_draft_execution_pool
            else state.kpi_selected_portfolio
        )
        expected = {str(name).lower() for name in expected_names}
        actual = {str(result.kpi_name).lower(): result for result in state.kpi_execution_results}
        missing = sorted(expected - set(actual))
        failed = sorted(name for name in expected if name in actual and actual[name].status != KPIExecutionStatus.SUCCESS)
        if missing or failed:
            result_errors = [
                {"kpi": result.kpi_name, "stage": result.failure_stage, "reason": result.error_message}
                for result in state.kpi_execution_results
                if result.status == KPIExecutionStatus.FAILED
            ]
            result_lineage = [
                {
                    "kpi_name": result.kpi_name,
                    "status": str(getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))),
                    "failure_stage": getattr(result, "failure_stage", None),
                    "capability": getattr(result, "capability", None),
                    "formula": getattr(result, "formula", None),
                    "plan_version": getattr(result, "plan_version", None),
                    "plan_fingerprint": getattr(result, "plan_fingerprint", None),
                    "definition_fingerprint": getattr(result, "definition_fingerprint", None),
                    "binding_fingerprint": getattr(result, "binding_fingerprint", None),
                    "query_id": getattr(result, "query_id", None),
                    "result_schema": getattr(result, "result_schema", []) or [],
                    "duration_ms": getattr(result, "duration_ms", None),
                }
                for result in state.kpi_execution_results
            ]
            detail = {"missing": missing, "failed": failed, "failure_details": result_errors, "kpi_lineage": result_lineage}
            reason = f"KPI execution did not complete for {len(missing)} missing and {len(failed)} failed selected KPI(s)."
            if result_errors:
                reason += " " + "; ".join(
                    f"{item['kpi']} ({item.get('stage') or 'execution'}): {item.get('reason') or 'failed'}"
                    for item in result_errors
                )
            draft_has_successes = draft_execution and any(
                getattr(result, "status", None) == KPIExecutionStatus.SUCCESS
                for result in state.kpi_execution_results
            )
            outcome_status = "partial" if draft_has_successes else "failed"
            state.stage_results.append({
                "stage": "kpi_execution", "status": outcome_status,
                "missing": missing, "failed": failed,
                "failure_details": result_errors, "failure_reason": reason,
                "draft_execution": draft_execution,
                "verified_partial_results_preserved": draft_has_successes,
            })
            self._trace(
                state, stage="kpi_execution", status=outcome_status,
                event="stage_complete" if draft_has_successes else "stage_failed",
                error=reason, details={**detail, "draft_execution": draft_execution, "verified_partial_results_preserved": draft_has_successes},
                validate_handoff=False,
            )
            if reason not in state.errors:
                state.errors.append(reason)
            if draft_has_successes:
                # Continue through insights, charts, semantic validation and evaluation.
                # Failed optional draft metrics cannot be selected for publication.
                state.workflow_status = WorkflowStatus.RUNNING
                return self._set_run_status(state, RunStatus.RUNNING)
            state.workflow_status = WorkflowStatus.FAILED
            return self._set_run_status(state, RunStatus.FAILED)
        self._debug_state(state, "AFTER kpi execution")
        self._trace(
            state, stage="kpi_execution", status="success", event="stage_complete",
            details={
                "results": len(state.kpi_execution_results),
                "kpi_lineage": [
                    {
                        "kpi_name": result.kpi_name,
                        "status": str(getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))),
                        "capability": getattr(result, "capability", None),
                        "formula": getattr(result, "formula", None),
                        "plan_version": getattr(result, "plan_version", None),
                        "plan_fingerprint": getattr(result, "plan_fingerprint", None),
                        "definition_fingerprint": getattr(result, "definition_fingerprint", None),
                        "binding_fingerprint": getattr(result, "binding_fingerprint", None),
                        "query_id": getattr(result, "query_id", None),
                        "result_schema": getattr(result, "result_schema", []) or [],
                        "duration_ms": getattr(result, "duration_ms", None),
                    }
                    for result in state.kpi_execution_results
                ],
            }, validate_handoff=True,
        )
        return self._set_run_status(
            state,
            RunStatus.RUNNING,
        )

    # ==========================================================
    # TEXT AI HELPERS
    # ==========================================================

    @staticmethod
    def _resolve_text_ai_operation(
        kpi,
    ) -> TextAIOperation:
        """
        Resolve the TEXT_AI operation declared by the approved KPI.

        The KPI definition remains the source of analytical intent.
        This method only maps that declared intent to the controlled
        TextAIOperation enum.
        """

        declared_operation = str(getattr(kpi, "text_ai_operation", None) or "").strip().lower()
        if declared_operation:
            try:
                return TextAIOperation(declared_operation)
            except ValueError as exc:
                raise ValueError(f"Unsupported declared TEXT_AI operation {declared_operation!r} for KPI {kpi.name}") from exc

        formula = (
            kpi.formula
            .strip()
            .upper()
        )

        if (
            "SENTIMENT" in formula
        ):
            return TextAIOperation.SENTIMENT

        if (
            "CLASSIF" in formula
            or "CLASSIFY" in formula
        ):
            return TextAIOperation.CLASSIFICATION

        if (
            "EXTRACT" in formula
        ):
            return TextAIOperation.EXTRACTION

        if "TRANSLAT" in formula:
            return TextAIOperation.TRANSLATION

        if (
            "SUMMAR" in formula
        ):
            return TextAIOperation.SUMMARIZATION

        if (
            "GENERAT" in formula
        ):
            return TextAIOperation.GENERATION

        raise ValueError(
            "Unable to determine TEXT_AI operation "
            f"for KPI: {kpi.name}"
        )

    @classmethod
    def _build_text_ai_source(
        cls,
        *,
        binding,
    ) -> str:
        """Build a minimal governed source for a single bound text field."""
        if binding is None or not binding.fields:
            raise ValueError("TEXT_AI source construction requires a physical binding")
        field = binding.fields[0]
        table = cls._quote_table(
            database=field.database,
            schema=field.schema_name,
            table=field.table,
        )
        column = cls._quote_identifier(field.column)
        return f"(SELECT {column} AS {column} FROM {table}) AS TEXT_AI_SOURCE"

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:
        """
        Quote one Snowflake identifier safely.
        """

        if not isinstance(
            identifier,
            str,
        ):
            raise ValueError(
                "Snowflake identifier must be a string"
            )

        identifier = identifier.strip()

        if not identifier:
            raise ValueError(
                "Snowflake identifier cannot be empty"
            )

        escaped = identifier.replace(
            '"',
            '""',
        )

        return f'"{escaped}"'

    @classmethod
    def _quote_table(
        cls,
        *,
        database: str,
        schema: str,
        table: str,
    ) -> str:
        """
        Build a fully qualified Snowflake table reference.
        """

        return (
            f"{cls._quote_identifier(database)}."
            f"{cls._quote_identifier(schema)}."
            f"{cls._quote_identifier(table)}"
        )

    @staticmethod
    def _visualization_result_usable(result) -> bool:
        """Delegate to the shared visualization output contract."""
        return visualization_result_is_usable(result)

    def _run_visualization(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        state.current_stage = WorkflowStage.VISUALIZATION
        self._trace(state, stage=WorkflowStage.VISUALIZATION.value, status="running", event="stage_start")
        self._debug_state(state, "BEFORE visualization")

        planning_error = None
        execution_error = None
        state.visualization_execution_results = []
        try:
            if not self.kpi_database or not self.kpi_schema:
                raise ValueError("Visualization requires a configured database and schema")
            state.visualization_plan = self.visualization_planner.plan(
                state, self.kpi_database, self.kpi_schema
            )
        except Exception as exc:
            planning_error = str(exc)
            state.visualization_plan = VisualizationPlan(items=[])
            logger.exception("visualization_planning_failed")

        planned_items = list(getattr(state.visualization_plan, "items", []) or [])
        # A visualization identity is stable across serialization and retries.
        # Collapse duplicate plan entries before execution so budgets, retries
        # and user-facing failure counts represent unique charts.
        unique_planned = []
        seen_chart_ids = set()
        for item in planned_items:
            chart_id = str(getattr(item, "chart_id", "") or "").strip()
            if not chart_id:
                # Compatibility path for old checkpointed plan items.
                identity = (
                    getattr(item, "title", ""),
                    str(getattr(getattr(item, "visualization_type", None), "value", getattr(item, "visualization_type", ""))),
                    getattr(item, "table", ""), getattr(item, "x_column", None),
                    getattr(item, "y_column", None), getattr(item, "aggregation", None),
                )
                chart_id = repr(identity)
            if chart_id in seen_chart_ids:
                continue
            seen_chart_ids.add(chart_id)
            unique_planned.append(item)
        planned_items = unique_planned
        if state.visualization_plan is not None:
            state.visualization_plan.items = planned_items
        logger.debug("========== VISUALIZATION PLAN ==========")
        for item in planned_items:
            logger.debug(
                "%s: %s | %s | x=%s y=%s agg=%s",
                item.visualization_type.value, item.title, item.table,
                item.x_column, item.y_column, item.aggregation,
            )
        logger.debug("========================================")

        if planning_error is None and planned_items:
            if getattr(self.visualization_executor, "connection", None) is None:
                execution_error = "No Snowflake connection is available for visualization execution."
            else:
                try:
                    state.visualization_execution_results = self.visualization_executor.execute(
                        state.visualization_plan
                    )
                except Exception as exc:
                    execution_error = str(exc)
                    logger.exception("visualization_execution_failed")
        elif planning_error is None and not planned_items:
            planning_error = (
                "The visualization planner returned an empty plan. No usable chart candidates "
                "were produced from the available analytical model and source profiles."
            )

        raw_results = list(state.visualization_execution_results or [])
        results = []
        seen_result_ids = set()
        for result in raw_results:
            result_id = str(getattr(result, "chart_id", "") or "").strip()
            if not result_id:
                result_id = repr((
                    getattr(result, "title", ""),
                    str(getattr(getattr(result, "visualization_type", None), "value", getattr(result, "visualization_type", ""))),
                    getattr(result, "sql", None),
                ))
            if result_id in seen_result_ids:
                continue
            seen_result_ids.add(result_id)
            results.append(result)
        plan_by_chart_id = {
            str(getattr(item, "chart_id", "")): item
            for item in planned_items
            if getattr(item, "chart_id", None)
        }
        run_id = state.correlation_id or (state.workflow_run.run_id if state.workflow_run else None)
        if run_id:
            traced_results = []
            for result in results:
                plan_item = plan_by_chart_id.get(str(getattr(result, "chart_id", "")))
                if plan_item is not None:
                    try:
                        result = attach_visualization_result_provenance(
                            result, run_id=run_id, plan_item=plan_item,
                        )
                    except Exception:
                        logger.exception("visualization_result_provenance_failed")
                traced_results.append(result)
            results = traced_results
        state.visualization_execution_results = results
        planned = len(planned_items)
        attempted = len(results)
        usable_results = [r for r in results if self._visualization_result_usable(r)]
        succeeded = len(usable_results)
        failed_results = [r for r in results if r not in usable_results]

        # An empty plan, missing connection, planner error, or zero usable charts is
        # never a successful Visualization stage. Partial coverage is retained as
        # partial so Evaluation can compare it against the configured threshold.
        if planned == 0 or planning_error or execution_error or succeeded == 0:
            stage_status = "failed"
        elif succeeded < planned:
            stage_status = "partial"
        else:
            stage_status = "success"

        failure_details = []
        if planning_error:
            failure_details.append({"kind": "planning", "error": planning_error})
        if execution_error:
            failure_details.append({"kind": "execution", "error": execution_error})
        for result in failed_results:
            failure_details.append({
                "kind": "chart_result",
                "chart_id": getattr(result, "chart_id", None),
                "title": getattr(result, "title", "Unnamed chart"),
                "status": str(getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))),
                "error": getattr(result, "error", None) or getattr(result, "quality_reason", None)
                    or "The result was empty or did not match its chart output contract.",
                "quality_status": getattr(result, "quality_status", None),
                "query_id": getattr(result, "query_id", None),
                "sql": getattr(result, "sql", None),
                "source_table": getattr(result, "source_table", None),
                "source_fields": getattr(result, "source_fields", []),
                "aggregation": getattr(result, "aggregation", None),
                "failure_phase": getattr(result, "failure_phase", None),
                "row_count": getattr(result, "row_count", len(getattr(result, "rows", []) or [])),
            })
        planner_diagnostics = list(getattr(state.visualization_plan, "diagnostics", []) or [])
        not_attempted = max(0, planned - attempted)
        if not_attempted:
            failure_details.append({
                "kind": "not_attempted",
                "reason": "Some planned charts did not receive an execution result.",
                "count": not_attempted,
            })
        failed_count = len(failed_results) + not_attempted
        if planning_error or execution_error:
            failure_reason = planning_error or execution_error
        elif succeeded == 0:
            failure_reason = "No planned visualization produced a usable chart."
        elif failed_count:
            failure_reason = f"{failed_count} of {planned} planned charts did not produce usable results."
        else:
            failure_reason = None
        outcome = {
            "planned": planned,
            "attempted": attempted,
            "succeeded": succeeded,
            "failed": failed_count,
            "not_attempted": not_attempted,
            "renderable": succeeded,
            "planner_diagnostics": planner_diagnostics,
            "failure_reason": failure_reason,
            "failure_details": failure_details,
        }
        state.stage_results.append({"stage": WorkflowStage.VISUALIZATION.value, "status": stage_status, **outcome})
        if stage_status == "failed":
            message = "Visualization stage failed: " + str(outcome["failure_reason"] or "No usable charts were produced.")
            if message not in state.errors:
                state.errors.append(message)

        self._debug_state(state, "AFTER visualization")
        self._trace(
            state,
            stage=WorkflowStage.VISUALIZATION.value,
            status=stage_status,
            event="stage_failed" if stage_status == "failed" else "stage_complete",
            error=outcome["failure_reason"] if stage_status in {"failed", "partial"} else None,
            details=outcome,
            validate_handoff=(stage_status == "success"),
        )
        return state

    def _run_semantic(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        state = self._execute_agent(
            self.semantic_agent,
            state,
            WorkflowStage.SEMANTIC,
            emit_stage_complete=False,
        )
        grounding_report = SemanticModelGrounder.apply(state.semantic_model, state.kpi_catalog, mart_plan=state.mart_plan, validation_report=state.kpi_validation_report)
        state.stage_results.append({"stage": WorkflowStage.SEMANTIC.value, "semantic_metric_grounding": grounding_report})
        report = self.semantic_validator.validate(state.semantic_model, state.mart_plan)
        state.stage_results.append({"stage": WorkflowStage.SEMANTIC.value, "semantic_validation": report})
        if report["status"] != "passed":
            issues_text = "; ".join(str(issue) for issue in report.get("issues", [])) or "unspecified semantic contract failure"
            error_message = "Semantic validation failed: " + issues_text
            logger.error("semantic_validation_failed score=%s issues=%s", report.get("score"), issues_text)
            state.errors.append(error_message)
            state.workflow_status = WorkflowStatus.FAILED
            state = self._set_run_status(state, RunStatus.FAILED)
            state.workflow_run.current_stage = WorkflowStage.SEMANTIC.value
            state.workflow_run.updated_at = self._utc_now()
            state.stage_results.append({"stage": WorkflowStage.SEMANTIC.value, "status": "failed", "semantic_validation": report})
            verified_kpi_results = sum(
                1 for item in (state.kpi_execution_results or [])
                if str(getattr(getattr(item, "status", None), "value", getattr(item, "status", ""))).casefold()
                in {"success", "succeeded", "passed", "usable"}
            )
            usable_charts = sum(
                1 for item in (state.visualization_execution_results or [])
                if self._visualization_result_usable(item)
            )
            partial_contract = {
                "partial_results_preserved": True,
                "verified_kpi_result_count": verified_kpi_results,
                "usable_chart_count": usable_charts,
                "release_ready": False,
                "reason": "Semantic validation failed; already validated KPI/chart artifacts are preserved, but governed semantic querying and release remain blocked.",
            }
            state.stage_results.append({
                "stage": WorkflowStage.SEMANTIC.value,
                "status": "failed",
                "semantic_validation": report,
                "partial_result_contract": partial_contract,
            })
            self._trace(
                state,
                stage=WorkflowStage.SEMANTIC.value,
                status="failed",
                event="stage_failed_partial_results_preserved",
                error=error_message,
                details={**report, "partial_result_contract": partial_contract},
            )
            # Do not raise here: the LangGraph runner should reach Evaluation so
            # the failure is explicitly recorded, while previously validated
            # KPIs/charts remain attached to state. Governance must never publish
            # this run because both semantic validation and workflow status failed.
            return state
        # The semantic stage becomes complete only after both model grounding and
        # the physical join/field contract have passed.
        state.stage_results.append({"stage": WorkflowStage.SEMANTIC.value, "status": "passed", "semantic_validation": report})
        self._trace(
            state,
            stage=WorkflowStage.SEMANTIC.value,
            status="success",
            event="stage_complete",
            details=report,
            validate_handoff=False,
        )
        return state

    def _run_evaluation(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.evaluation_agent,
            state,
            WorkflowStage.EVALUATION,
        )

    def _run_product(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        return self._execute_agent(
            self.product_agent,
            state,
            WorkflowStage.PRODUCT,
        )

    # ==========================================================
    # KPI APPROVAL NODE
    # ==========================================================

    @classmethod
    def _run_kpi_approval(
        cls,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        state = cls._ensure_workflow_run(
            state
        )

        state.current_stage = (
            WorkflowStage.KPI
        )
        cls._record_trace(state, "kpi_approval", "running", "stage_start")
        cls._debug_state(state, "BEFORE KPI approval")

        approval = state.approvals.kpi

        if approval == ApprovalStatus.REJECTED:
            # KPI selection is post-publication personalization. Declining the
            # suggestions must not revoke a workspace that already passed governance.
            state.workflow_status = WorkflowStatus.COMPLETED
            cls._record_trace(
                state, "kpi_approval", "success", "approval_decided",
                details={"decision": "rejected", "meaning": "selection_declined", "publication_preserved": True},
            )
            return cls._set_run_status(state, RunStatus.COMPLETED)

        if approval == ApprovalStatus.APPROVED:
            # A previously recorded selection is already part of the published
            # workspace state. Do not reopen or rerun the expensive pipeline.
            state.workflow_status = WorkflowStatus.COMPLETED
            return cls._set_run_status(state, RunStatus.COMPLETED)

        state.approvals.kpi = ApprovalStatus.PENDING
        state.workflow_status = WorkflowStatus.WAITING_FOR_APPROVAL
        cls._set_run_status(state, RunStatus.WAITING_FOR_APPROVAL)
        successful_results = {
            str(getattr(result, "kpi_name", "")).strip().casefold(): result
            for result in (state.kpi_execution_results or [])
            if getattr(result, "status", None) == KPIExecutionStatus.SUCCESS
        }
        cls._record_trace(
            state, "kpi_approval", "success", "approval_required",
            details={
                "publication_ready": True,
                "computed_successful_kpis": len(successful_results),
                "validated_kpis": len(getattr(getattr(state, "kpi_validation_report", None), "approved_kpis", []) or []),
                "approval_purpose": "select which successfully computed metrics to pin to Overview; publication is already complete",
            },
        )

        result_by_name = {
            str(getattr(result, "kpi_name", "")).strip().casefold(): result
            for result in (state.kpi_execution_results or [])
        }
        decision = interrupt(
            {
                "type": "kpi_approval",
                "question": "Draft analysis is ready. Choose which successfully computed metrics to pin to your Overview.",
                "artifact": {
                    "kpis": [
                        {
                            "name": kpi.name,
                            "description": kpi.description,
                            "formula": kpi.formula,
                            "confidence": kpi.confidence,
                            "computable": kpi.computable,
                            "status": kpi.status.value,
                            "draft_result_status": getattr(getattr(result_by_name.get(kpi.name.strip().casefold()), "status", None), "value", None),
                            "draft_value": getattr(result_by_name.get(kpi.name.strip().casefold()), "value", None),
                        }
                        for kpi in (state.kpi_catalog.kpis if state.kpi_catalog is not None else [])
                        if kpi.computable and kpi.name.strip().casefold() in result_by_name
                    ],
                },
            }
        )

        if isinstance(
            decision,
            dict,
        ):

            decision_value = decision.get(
                "decision"
            )

        else:

            decision_value = decision

        if (
            decision_value is True
            or decision_value == "approved"
        ):

            selected_kpis = (
                decision.get("selected_kpis")
                if isinstance(decision, dict)
                else None
            )
            # API/direct workflow approvals may only send the decision. In that
            # case, retain the AI-recommended portfolio. The Streamlit KPI approval
            # UI sends the explicit full selection chosen by the user.
            if selected_kpis is None:
                selected_kpis = list(
                    getattr(getattr(state, "kpi_scoring_artifact", None), "selected_kpis", None)
                    or state.kpi_selected_portfolio or []
                )

            if not selected_kpis:
                raise ValueError("At least one KPI must be selected for approval")

            if state.kpi_catalog is None:

                raise ValueError(
                    "KPI approval requires a KPI catalog"
                )

            selected_kpi_names = {
                name.strip().lower()
                for name in selected_kpis
            }

            validated_names = {
                name.strip().lower()
                for name in (
                    state.kpi_validation_report.approved_kpis
                    if state.kpi_validation_report is not None
                    else []
                )
            }
            successful_result_names = {
                str(getattr(result, "kpi_name", "")).strip().lower()
                for result in (state.kpi_execution_results or [])
                if getattr(result, "status", None) == KPIExecutionStatus.SUCCESS
            }
            available_kpi_names = {
                kpi.name.strip().lower()
                for kpi in state.kpi_catalog.kpis
                if kpi.computable
                and (not validated_names or kpi.name.strip().lower() in validated_names)
                and kpi.name.strip().lower() in successful_result_names
            }

            unknown_kpis = (
                selected_kpi_names
                - available_kpi_names
            )

            if unknown_kpis:

                raise ValueError(
                    "Selected KPI(s) are not available: "
                    + ", ".join(
                        sorted(
                            unknown_kpis
                        )
                    )
                )

            approved_portfolio = []
            for kpi in state.kpi_catalog.kpis:
                if kpi.name.strip().lower() in selected_kpi_names:
                    kpi.status = KPIStatus.APPROVED
                    approved_portfolio.append(kpi.name)
                else:
                    # Not pinning a metric is not the same as rejecting its valid
                    # definition; retain it as a candidate for Ask Your Data.
                    kpi.status = KPIStatus.CANDIDATE

            state.kpi_selected_portfolio = approved_portfolio
            definitions_by_name = {k.name.strip().casefold(): k for k in state.kpi_catalog.kpis}
            state.kpi_execution_results = [
                attach_kpi_result_provenance(
                    result,
                    run_id=state.correlation_id or state.workflow_run.run_id,
                    definition=definitions_by_name.get(str(result.kpi_name).strip().casefold()),
                    approved=(str(result.kpi_name).strip().casefold() in selected_kpi_names and result.status == KPIExecutionStatus.SUCCESS),
                )
                for result in (state.kpi_execution_results or [])
                if definitions_by_name.get(str(result.kpi_name).strip().casefold()) is not None
            ]

            state.approvals.kpi = (
                ApprovalStatus.APPROVED
            )

            # The workspace was published by governance before this optional
            # selection checkpoint. Completing selection preserves release status.
            state.workflow_status = WorkflowStatus.COMPLETED

            state = cls._record_approval(
                state,
                approval_type="kpi_approval",
                decision=ApprovalDecision.APPROVED,
            )
            cls._record_trace(state, "kpi_approval", "success", "approval_decided", details={"decision": "approved"})

            return cls._set_run_status(
                state,
                RunStatus.COMPLETED,
            )

        if (
            decision_value is False
            or decision_value == "rejected"
        ):

            state.approvals.kpi = (
                ApprovalStatus.REJECTED
            )

            state.workflow_status = WorkflowStatus.COMPLETED

            reason = (
                decision.get("reason")
                if isinstance(decision, dict)
                else None
            )
            state = cls._record_approval(
                state,
                approval_type="kpi_approval",
                decision=ApprovalDecision.REJECTED,
                reason=reason,
            )
            cls._record_trace(
                state, "kpi_approval", "success", "approval_decided",
                details={"decision": "rejected", "meaning": "selection_declined", "publication_preserved": True},
                error=None,
            )
            return cls._set_run_status(state, RunStatus.COMPLETED)

        raise ValueError(
            "Invalid KPI approval decision. "
            "Expected 'approved', 'rejected', "
            "True, or False."
        )

    # ==========================================================
    # Semantic validation and product creation are automatic gates; only KPI selection requires user approval.

    @staticmethod
    def _route_repair(
        state: PlatformFactoryState,
    ) -> Literal["validation", "__end__"]:
        # A repair agent is allowed to terminate the workflow. Never send a
        # failed state back into validation, otherwise LangGraph can keep
        # traversing repair/validation even after the repair agent has
        # explicitly declared the run unrecoverable.
        if state.workflow_status == WorkflowStatus.FAILED:
            return END
        return "validation"

    # ==========================================================
    # VALIDATION ROUTING
    # ==========================================================

    @classmethod
    def _route_validation(
        cls,
        state: PlatformFactoryState,
    ) -> Literal[
        "mart",
        "repair",
        "__end__",
    ]:

        if state.workflow_status == WorkflowStatus.FAILED:
            return END

        if state.validation_report is None:

            raise ValueError(
                "Validation produced no validation report"
            )

        if state.validation_report.failed_checks == 0:
            # Repair is conditional: a clean first validation means no repair
            # agent should run, but the governance trace must record why this
            # branch was legitimately skipped. Do not emit a skip after the
            # repair loop has already been entered.
            repair_attempted = any(
                str(event.get("stage")) == WorkflowStage.REPAIR.value
                and str(event.get("event", "")) in {
                    "stage_start", "stage_complete", "stage_failed", "handoff_failed"
                }
                for event in (getattr(state, "observability_events", []) or [])
            )
            if int(getattr(state, "retry_count", 0) or 0) == 0 and not repair_attempted:
                reason = "validation_passed_no_repairs_needed"
                skip_details = {
                    "reason": reason,
                    "conditional_stage": True,
                    "validation_failed_checks": int(state.validation_report.failed_checks),
                    "validation_status": str(getattr(getattr(state.validation_report, "overall_status", None), "value", getattr(state.validation_report, "overall_status", "passed"))),
                    "retry_count": int(getattr(state, "retry_count", 0) or 0),
                }
                state.stage_results.append({"stage": WorkflowStage.REPAIR.value, "status": "skipped", **skip_details})
                cls._record_trace(
                    state,
                    WorkflowStage.REPAIR.value,
                    "skipped",
                    "stage_skipped",
                    details=skip_details,
                )
            return "mart"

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

            state = cls._ensure_workflow_run(
                state
            )

            state.workflow_run.status = (
                RunStatus.FAILED
            )

            state.workflow_run.current_stage = (
                WorkflowStage.VALIDATION.value
            )

            state.workflow_run.updated_at = (
                cls._utc_now()
            )

            return END

        return "repair"

    # ==========================================================
    # KPI APPROVAL ROUTING
    # ==========================================================

    @staticmethod
    def _route_product(state: PlatformFactoryState) -> Literal["governance", "__end__"]:
        if state.workflow_status == WorkflowStatus.FAILED or state.product_definition is None:
            return END
        return "governance"

    @staticmethod
    def _route_governance(state: PlatformFactoryState) -> Literal["__end__"]:
        """End after governance; the run status exposes whether publication passed."""
        # No human interrupt after publication. Governance records the authoritative
        # integrity decision; the UI publishes only if that decision passed.
        return END

    @staticmethod
    def _route_kpi_approval(state: PlatformFactoryState) -> Literal["kpi_selection_audit", "__end__"]:
        """Selection is optional after publication; its outcome cannot revoke release."""
        if state.approvals.kpi in {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED}:
            return "kpi_selection_audit"
        raise ValueError("KPI selection node returned without a final selection decision")

    @staticmethod
    def _route_evaluation(
        state: PlatformFactoryState,
    ) -> Literal["product", "__end__"]:
        return evaluation_route(state)

    @classmethod
    def _run_governance(
        cls,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        state.current_stage = WorkflowStage.GOVERNANCE

        evaluation_status = getattr(
            getattr(getattr(state, "evaluation_report", None), "evaluation_status", None),
            "value",
            getattr(getattr(state, "evaluation_report", None), "evaluation_status", None),
        )
        if state.workflow_status == WorkflowStatus.FAILED or str(evaluation_status).lower() != "passed":
            reason = "Governance blocked release because the workflow or mandatory Evaluation gate failed."
            if reason not in state.errors:
                state.errors.append(reason)
            cls._record_trace(
                state, WorkflowStage.GOVERNANCE.value, "failed", "terminal_integrity_failed",
                error=reason, details={"evaluation_status": evaluation_status},
            )
            state.stage_results.append({"stage": WorkflowStage.GOVERNANCE.value, "status": "failed", "reason": reason})
            state.workflow_status = WorkflowStatus.FAILED
            return cls._set_run_status(state, RunStatus.FAILED)

        # Preserve the existing customer release contract: the workspace may
        # publish before optional KPI personalization, but only when every
        # release-relevant output is complete. A partial analytical run remains
        # reviewable but must not be routed into the published-workspace selector.
        stage_records = list(getattr(state, "stage_results", []) or [])

        def _stage_name(record):
            value = getattr(record.get("stage", ""), "value", record.get("stage", ""))
            return str(value or "").strip().casefold().replace(" ", "_")

        def _is_evidenced_soft_partial(record):
            """Allow documented recovery paths only when outputs actually exist.

            Fallback use is not itself a failed analysis stage. The evaluation
            gate and the completed-run integrity validator remain authoritative;
            these checks prevent a successful fallback or a few chart failures
            from being treated as an unfinished workspace after those gates pass.
            """
            stage = _stage_name(record)
            if stage == "kpi":
                diagnostics = getattr(state, "kpi_discovery_diagnostics", {}) or {}
                results = list(getattr(state, "kpi_execution_results", []) or [])
                return bool(diagnostics.get("fallback_used")) and any(
                    str(getattr(getattr(result, "status", None), "value", getattr(result, "status", ""))).casefold() == "success"
                    for result in results
                )
            if stage == "kpi_execution":
                results = list(getattr(state, "kpi_execution_results", []) or [])
                return any(
                    str(getattr(getattr(result, "status", None), "value", getattr(result, "status", ""))).casefold() == "success"
                    for result in results
                )
            if stage == "visualization":
                results = list(getattr(state, "visualization_execution_results", []) or [])
                # Evaluation must already have passed and at least one planned
                # visualization must be usable; a zero-chart run stays blocked
                # by evaluation or integrity rather than this exception.
                usable = any(
                    str(getattr(result, "status", "")).casefold() in {"success", "usable", "passed"}
                    and int(getattr(result, "row_count", 0) or len(getattr(result, "rows", []) or [])) > 0
                    for result in results
                )
                return str(evaluation_status).casefold() == "passed" and usable
            return False

        partial_records = [
            item for item in stage_records
            if str(getattr(item.get("status", ""), "value", item.get("status", ""))).casefold() in {
                "partial", "partial_success", "succeeded_with_warnings", "degraded"
            }
        ]
        accepted_soft_partials = [item for item in partial_records if _is_evidenced_soft_partial(item)]
        blocked_partial_records = [item for item in partial_records if not _is_evidenced_soft_partial(item)]
        failed_records = [
            item for item in stage_records
            if str(getattr(item.get("status", ""), "value", item.get("status", ""))).casefold()
            in {"failed", "failure", "error", "errored", "stage_failed"}
        ]
        if failed_records:
            failed_names = sorted({str(item.get("stage", "unknown")) for item in failed_records})
            reason = (
                "Governance blocked publication because one or more analytical stages failed: "
                + ", ".join(failed_names)
                + ". Review or repair the failed stages before release."
            )
            if reason not in state.errors:
                state.errors.append(reason)
            cls._record_trace(
                state, WorkflowStage.GOVERNANCE.value, "failed", "terminal_integrity_failed",
                error=reason, details={"completed": False, "publication_blocked": True, "failed_stages": failed_names},
            )
            state.stage_results.append({
                "stage": WorkflowStage.GOVERNANCE.value, "status": "failed",
                "publication_blocked": True, "failed_stages": failed_names, "reason": reason,
            })
            state.workflow_status = WorkflowStatus.FAILED
            return cls._set_run_status(state, RunStatus.FAILED)
        if blocked_partial_records:
            partial_names = sorted({str(item.get("stage", "unknown")) for item in blocked_partial_records})
            reason = (
                "Governance did not publish this workspace because one or more analytical outputs are partial: "
                + ", ".join(partial_names)
                + ". Review or repair these outputs before release."
            )
            cls._record_trace(
                state, WorkflowStage.GOVERNANCE.value, "partial", "stage_complete",
                details={"completed": False, "publication_blocked": True, "partial_stages": partial_names},
                error=reason,
            )
            state.stage_results.append({
                "stage": WorkflowStage.GOVERNANCE.value, "status": "partial",
                "publication_blocked": True, "partial_stages": partial_names, "reason": reason,
            })
            state.workflow_status = WorkflowStatus.COMPLETED
            return cls._set_run_status(state, RunStatus.COMPLETED)

        try:
            integrity = PipelineIntegrityValidator.validate_completed_run(state)
        except Exception as exc:
            state.workflow_status = WorkflowStatus.FAILED
            state.errors.append(str(exc))
            repair_diagnostics = PipelineIntegrityValidator.repair_branch_diagnostics(
                state, list(getattr(state, "observability_events", []) or [])
            )
            cls._record_trace(
                state, WorkflowStage.GOVERNANCE.value, "failed", "terminal_integrity_failed",
                error=str(exc),
                details={"release_version": RELEASE_VERSION, "repair_branch": repair_diagnostics},
            )
            state.stage_results.append({
                "stage": WorkflowStage.GOVERNANCE.value, "status": "failed", "reason": str(exc),
                "release_version": RELEASE_VERSION, "repair_branch": repair_diagnostics,
            })
            return cls._set_run_status(state, RunStatus.FAILED)

        state.workflow_status = WorkflowStatus.COMPLETED
        cls._record_trace(
            state, WorkflowStage.GOVERNANCE.value, "success", "stage_complete",
            details={
                "completed": True,
                "integrity": integrity,
                "release_version": RELEASE_VERSION,
                "accepted_evidenced_partial_stages": sorted({_stage_name(item) for item in accepted_soft_partials}),
            },
        )

        return cls._set_run_status(
            state,
            RunStatus.COMPLETED,
        )

    @classmethod
    def _run_kpi_selection_audit(cls, state: PlatformFactoryState) -> PlatformFactoryState:
        """Record optional KPI-selection evidence without changing publication readiness."""
        state.current_stage = WorkflowStage.KPI
        if state.approvals.kpi != ApprovalStatus.APPROVED:
            cls._record_trace(
                state, "kpi_selection_audit", "skipped", "stage_skipped",
                details={"reason": "customer_declined_optional_kpi_selection", "publication_preserved": True},
            )
            state.stage_results.append({
                "stage": "kpi_selection_audit", "status": "skipped",
                "reason": "customer_declined_optional_kpi_selection", "publication_preserved": True,
            })
            state.workflow_status = WorkflowStatus.COMPLETED
            return cls._set_run_status(state, RunStatus.COMPLETED)

        try:
            from app.services.analytics.kpi_reconciliation import build_kpi_reconciliation_report
            state.kpi_reconciliation_report = build_kpi_reconciliation_report(state)
            artifact = RunTrace().write_artifact(
                state, "kpi/reconciliation_report.json", state.kpi_reconciliation_report
            )
            details = {
                "artifact": artifact,
                "counts": state.kpi_reconciliation_report.get("counts", {}),
                "comparison_scope": state.kpi_reconciliation_report.get("comparison_scope"),
                "publication_gate": False,
            }
            cls._record_trace(
                state, "kpi_selection_audit", "success", "stage_complete", details=details,
            )
            logger.info("kpi_selection_audit run_id=%s counts=%s", state.correlation_id, details["counts"])
        except Exception as exc:
            # Reconciliation is advisory. Its failure must never revoke a
            # successfully governed workspace or make the pipeline run again.
            logger.warning(
                "kpi_selection_audit_unavailable run_id=%s error_type=%s",
                getattr(state, "correlation_id", None), type(exc).__name__,
            )
            state.kpi_reconciliation_report = {
                "run_id": getattr(state, "correlation_id", None),
                "status": "unavailable",
                "counts": {"matched": 0, "mismatch": 0, "not_comparable": 0},
                "warning": f"Source reconciliation unavailable: {type(exc).__name__}",
                "results": [],
            }
            cls._record_trace(
                state, "kpi_selection_audit", "partial", "stage_complete",
                details={"status": "unavailable", "publication_gate": False},
                error="Advisory KPI reconciliation was unavailable; publication is preserved.",
            )
        state.workflow_status = WorkflowStatus.COMPLETED
        return cls._set_run_status(state, RunStatus.COMPLETED)

    # ==========================================================
    # PUBLIC RESUME API
    # ==========================================================

    def resume(
        self,
        workflow_id: str,
        decision: str,
        reason: str | None = None,
        selected_kpis: list[str] | None = None,
    ) -> PlatformFactoryState:
        """
        Resume an interrupted workflow after a human decision.
        """

        normalized_decision = (
            decision.strip().lower()
        )

        if normalized_decision not in {
            "approved",
            "rejected",
        }:

            raise ValueError(
                "Invalid approval decision."
                "Expected 'approved' or 'rejected'."
            )

        resume_payload = {
            "decision": normalized_decision,
        }

        if selected_kpis is not None:

            resume_payload["selected_kpis"] = (
                selected_kpis
            )

        if (
            reason
            and normalized_decision == "rejected"
        ):

            resume_payload["reason"] = (
                reason
            )

        config = {
            "configurable": {
                "thread_id": workflow_id,
            }
        }

        # ------------------------------------------------------
        # DEBUG
        # ------------------------------------------------------

        logger.debug(
            "\n========== RESUME DEBUG =========="
        )

        logger.debug(
            "workflow_id:",
            workflow_id,
        )

        logger.debug(
            "resume_payload:",
            resume_payload,
        )

        logger.debug(
            "config:",
            config,
        )

        # ------------------------------------------------------
        # Inspect checkpoint BEFORE resume
        # ------------------------------------------------------

        checkpoint_before = (
            self.graph.get_state(
                config
            )
        )

        logger.debug(
            "checkpoint BEFORE:",
            checkpoint_before,
        )

        if checkpoint_before is not None:

            logger.debug(
                "checkpoint BEFORE tasks:",
                getattr(
                    checkpoint_before,
                    "tasks",
                    None,
                ),
            )

        # ------------------------------------------------------
        # RESUME LANGGRAPH
        # ------------------------------------------------------

        result = self._invoke_graph_timed(
            Command(resume=resume_payload), config=config, state_hint=None
        )

        logger.debug(
            "\nresult type:",
            type(result),
        )

        if isinstance(
            result,
            dict,
        ):

            logger.debug(
                "result keys:",
                result.keys(),
            )

            logger.debug(
                "result interrupt:",
                result.get(
                    "__interrupt__"
                ),
            )

            logger.debug(
                "result workflow_status:",
                result.get(
                    "workflow_status"
                ),
            )

            logger.debug(
                "result approvals:",
                result.get(
                    "approvals"
                ),
            )

        # ------------------------------------------------------
        # Inspect checkpoint AFTER resume
        # ------------------------------------------------------

        checkpoint_after = (
            self.graph.get_state(
                config
            )
        )

        logger.debug(
            "checkpoint AFTER:",
            checkpoint_after,
        )

        if checkpoint_after is not None:

            logger.debug(
                "checkpoint AFTER tasks:",
                getattr(
                    checkpoint_after,
                    "tasks",
                    None,
                ),
            )

        logger.debug(
            "==================================\n"
        )

        # ------------------------------------------------------
        # Normalize results
        # ------------------------------------------------------

        if isinstance(
            result,
            PlatformFactoryState,
        ):

            state = result

        elif isinstance(
            result,
            dict,
        ):

            state_data = {
                key: value
                for key, value in result.items()
                if key != "__interrupt__"
            }

            state = (
                PlatformFactoryState.model_validate(
                    state_data
                )
            )

        else:

            raise TypeError(
                "Unexpected Langgraph result type:"
                f"{type(result).__name__}"
            )

        # ------------------------------------------------------
        # Determine whether another approval is pending
        # ------------------------------------------------------

        interrupted = (
            "__interrupt__" in result
            and bool(
                result["__interrupt__"]
            )
            if isinstance(
                result,
                dict,
            )
            else False
        )

        if interrupted:

            state.workflow_status = (
                WorkflowStatus.WAITING_FOR_APPROVAL
            )

            state = self._set_run_status(
                state,
                RunStatus.WAITING_FOR_APPROVAL,
            )

        # ------------------------------------------------------
        # Persist
        # ------------------------------------------------------

        state = self._persist_state(
            state
        )

        return state

    # ==========================================================
    # PUBLIC EXECUTION API
    # ==========================================================

    def run(
        self,
        state: PlatformFactoryState,
        *,
        config: dict | None = None,
    ) -> PlatformFactoryState:

        run_started_clock = time.perf_counter()
        # ------------------------------------------------------
        # Every checkpointed LangGraph execution requires a
        # thread_id.
        # ------------------------------------------------------

        if config is None:

            config = {
                "configurable": {
                    "thread_id": state.project_name,
                }
            }

        # ------------------------------------------------------
        # Initialize observability before entering LangGraph.
        # ------------------------------------------------------

        state = self._ensure_workflow_run(
            state
        )

        # ------------------------------------------------------
        # Persist the initial WorkflowRun before execution.
        # ------------------------------------------------------

        state = self._persist_state(
            state
        )

        graph_invoke_started = time.perf_counter()
        try:
            result = self._invoke_graph_timed(
                state, config=config, state_hint=state
            )
        except Exception as exc:
            # Read the last durable LangGraph checkpoint so completed artifacts
            # remain available for a review-only failed run instead of vanishing
            # behind an exception-only Streamlit page.
            recovered = state
            try:
                checkpoint = self.graph.get_state(config)
                values = getattr(checkpoint, "values", None)
                if isinstance(values, PlatformFactoryState):
                    recovered = values
                elif isinstance(values, dict) and values:
                    payload = {k: v for k, v in values.items() if k != "__interrupt__"}
                    recovered = PlatformFactoryState.model_validate(payload)
            except Exception:
                logger.exception("workflow_checkpoint_recovery_failed")

            recovered.workflow_status = WorkflowStatus.FAILED
            # Failed graph invocations still need complete runtime diagnostics;
            # do not record timing only for successful end-to-end runs.
            now_clock = time.perf_counter()
            elapsed_from_start_ms = round((now_clock - run_started_clock) * 1000, 3)
            failed_invoke_ms = round((now_clock - graph_invoke_started) * 1000, 3)
            recovered.state_payload_metrics = {
                **(getattr(recovered, "state_payload_metrics", {}) or {}),
                "last_graph_invoke_runtime_ms": failed_invoke_ms,
                "workflow_elapsed_wall_ms": elapsed_from_start_ms,
                "last_graph_invoke_completed": False,
                "last_graph_invoke_error_type": type(exc).__name__,
            }
            # Prefer the last active stage_start event over a stale current_stage.
            active_stage = None
            for event in reversed(getattr(recovered, "observability_events", []) or []):
                if event.get("event") == "stage_start" and event.get("status") == "running":
                    active_stage = event.get("stage")
                    break
            if active_stage:
                try:
                    recovered.current_stage = WorkflowStage(active_stage)
                except Exception:
                    pass
            stage_name = getattr(getattr(recovered, "current_stage", None), "value", getattr(recovered, "current_stage", "workflow"))
            error_message = f"Workflow execution failed at {stage_name}: {exc}"
            if error_message not in recovered.errors:
                recovered.errors.append(error_message)
            if not any(
                str(item.get("stage", "")).lower() == str(stage_name).lower()
                and str(item.get("status", "")).lower() == "failed"
                for item in (recovered.stage_results or [])
            ):
                recovered.stage_results.append({"stage": str(stage_name), "status": "failed", "reason": str(exc)})
            try:
                RunTrace().emit(
                    recovered, stage=str(stage_name), status="failed", event="stage_failed",
                    error=str(exc), details={"exception_type": type(exc).__name__, "recovered_from_checkpoint": recovered is not state},
                )
            except Exception:
                logger.exception("workflow_failure_trace_write_failed")
            recovered = self._set_run_status(recovered, RunStatus.FAILED)
            self._persist_state(recovered)
            return recovered

        # ------------------------------------------------------
        # Normal execution.
        # ------------------------------------------------------

        if isinstance(
            result,
            PlatformFactoryState,
        ):

            result = self._persist_state(
                result
            )

            return result

        # ------------------------------------------------------
        # LangGraph returns a dictionary at the graph boundary.
        # ------------------------------------------------------

        if isinstance(
            result,
            dict,
        ):

            # --------------------------------------------------
            # Detect LangGraph interrupt.
            # --------------------------------------------------

            interrupted = (
                "__interrupt__" in result
                and bool(
                    result["__interrupt__"]
                )
            )

            # --------------------------------------------------
            # Remove LangGraph-only metadata before validating
            # against PlatformFactoryState.
            # --------------------------------------------------

            state_data = {
                key: value
                for key, value in result.items()
                if key != "__interrupt__"
            }

            domain_state = (
                PlatformFactoryState.model_validate(
                    state_data
                )
            )

            # --------------------------------------------------
            # Translate LangGraph interruption into the domain
            # workflow status.
            # --------------------------------------------------

            if interrupted:

                domain_state.workflow_status = (
                    WorkflowStatus.WAITING_FOR_APPROVAL
                )

                domain_state = (
                    self._set_run_status(
                        domain_state,
                        RunStatus.WAITING_FOR_APPROVAL,
                    )
                )

            # --------------------------------------------------
            # Persist the resulting WorkflowRun.
            # --------------------------------------------------

            domain_state = self._persist_state(
                domain_state
            )

            return domain_state

        raise TypeError(
            "Unexpected LangGraph result type: "
            f"{type(result).__name__}"
        )
