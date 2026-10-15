from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

from pathlib import Path
import os
from uuid import uuid4

import pandas as pd

from app.api.workflow_api import WorkflowAPI

from app.agents.base.bootstrap_agent import BootstrapAgent
from app.agents.business.business_agent import BusinessAgent
from app.agents.evaluation.evaluation_agent import EvaluationAgent
from app.agents.ingestion.ingestion_agent import IngestionAgent
from app.agents.kpi.kpi_agent import KPIAgent
from app.agents.mart.mart_agent import MartAgent
from app.agents.modeling.modeling_agent import ModelingAgent
from app.agents.product.product_agent import ProductAgent
from app.agents.repair.repair_agent import RepairAgent
from app.agents.schema.schema_agent import SchemaAgent
from app.agents.semantic.semantic_agent import SemanticAgent
from app.agents.validation.validation_agent import ValidationAgent

from app.artifacts.data_scope import DataScope
from app.artifacts.ingestion_request import (
    FileType,
    IngestionMode,
    IngestionRequest,
    IngestionTarget,
    SourceFile,
)

from app.config.settings import load_config

from app.services.bronze_batch_loader import (
    BronzeBatchLoader,
)
from app.services.bronze_ingestion import (
    BronzeIngestionService,
)
from app.services.ingestion_batch_registry import (
    IngestionBatchRegistry,
)
from app.services.merge_plan_builder import (
    MergePlanBuilder,
)
from app.services.snowflake_bronze_writer import (
    SnowflakeBronzeWriter,
)
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
from app.services.kpi.user_kpi import UserKPIService
from app.repositories.sqlite_workflow_run_repository import SQLiteWorkflowRunRepository
from app.services.tenant_identity import resolve_tenant_id, namespace_physical_name
from app.services.observability.run_control import RUN_CONTROL, run_control_context

from app.workflows.langgraph_workflow import (
    LangGraphPlatformWorkflow,
)


class PilotRuntime:
    """
    Production-backend runtime used by the Streamlit pilot.
    The pilot UI is single-tenant by default; production callers must supply a
    tenant identity from authentication context, never from a free-form UI field.
    """

    def __init__(self, *, tenant_id: str | None = None) -> None:

        self.tenant_id = resolve_tenant_id(tenant_id)
        self.config = load_config()

        self.connection = (
            SnowflakeConnectionFactory(
                self.config.snowflake
            ).connect()
        )

        self.workflow = None
        self.execution_gateway = SnowflakeExecutionGateway(self.connection)
        repository_db = Path(os.getenv("WORKFLOW_RUN_REPOSITORY_DB", "outputs/workflow_runs/workflow_runs.sqlite3"))
        self.workflow_run_repository = SQLiteWorkflowRunRepository(repository_db, tenant_id=self.tenant_id)
        self.last_state = None

    # ==========================================================
    # FILE TYPE
    # ==========================================================

    @staticmethod
    def _get_file_type(
        file_path: Path,
    ) -> FileType:

        suffix = file_path.suffix.lower()

        if suffix == ".csv":
            return FileType.CSV

        if suffix == ".xlsx":
            return FileType.XLSX

        raise ValueError(
            f"Unsupported file type: {suffix}"
        )

    # ==========================================================
    # TABLE NAME
    # ==========================================================

    @staticmethod
    def _derive_table_name(
        file_path: Path,
    ) -> str:

        raw_name = file_path.stem.strip()

        normalized = []

        for character in raw_name:

            if character.isalnum() or character == "_":
                normalized.append(character)
            else:
                normalized.append("_")

        table_name = "".join(
            normalized
        ).strip("_")

        if not table_name:
            table_name = "UPLOADED_DATA"

        if table_name[0].isdigit():
            table_name = f"TABLE_{table_name}"

        return table_name.upper()

    # ==========================================================
    # BUSINESS KEY INFERENCE
    # ==========================================================

    @staticmethod
    def _infer_business_key(
        file_path: Path,
        dataframe: pd.DataFrame,
    ) -> list[str]:
        """Infer a structurally safe key, never a probabilistic merge key."""
        from app.services.business_key_inference import infer_business_key

        return infer_business_key(file_path=file_path, dataframe=dataframe)

    # ==========================================================
    # REQUEST
    # ==========================================================

    def build_request(
        self,
        file_path: Path,
        *,
        namespace: str | None = None,
    ) -> IngestionRequest:

        # New uploads use INITIAL_BATCH semantics. A business key is not needed
        # to stage and analyse a source snapshot, and inferring one from a single
        # file can incorrectly reject legitimate datasets (for example monthly
        # observations or line-item tables). Key inference belongs only to an
        # explicitly requested incremental MERGE operation.
        business_key: list[str] = []

        # Uploaded tables are project-scoped to prevent two customers who upload
        # `transactions.csv` from colliding in a shared Snowflake schema.
        table_name = namespace_physical_name(self._derive_table_name(file_path), namespace)

        dataset_id = f"dataset_{table_name.lower()}"

        return IngestionRequest(
            dataset_id=dataset_id,
            file=SourceFile(
                filename=file_path.name,
                file_type=self._get_file_type(
                    file_path
                ),
                size_bytes=file_path.stat().st_size,
            ),
            target=IngestionTarget(
                table_name=table_name,
                business_key=business_key,
            ),
            ingestion_mode=(
                IngestionMode.INITIAL_BATCH
            ),
        )

    # ==========================================================
    # WORKFLOW
    # ==========================================================

    def build_workflow(
        self,
        request: IngestionRequest | list[IngestionRequest],
        file_path: Path | list[Path],
    ) -> LangGraphPlatformWorkflow:

        ingestion_service = (
            BronzeIngestionService()
        )

        requests = (
            list(request)
            if isinstance(request, (list, tuple))
            else [request]
        )

        file_paths = (
            list(file_path)
            if isinstance(file_path, (list, tuple))
            else [file_path]
        )

        ingestion_agent = IngestionAgent(
            request=requests,
            file_path=file_paths,
            connection=self.connection,
            ingestion_service=ingestion_service,
            batch_loader=BronzeBatchLoader(),
            bronze_writer=SnowflakeBronzeWriter(),
            batch_registry=(
                IngestionBatchRegistry(
                    self.connection,
                    database=self.config.snowflake.database,
                    schema=os.getenv("INGESTION_REGISTRY_SCHEMA", "BRONZE"),
                    gateway=self.execution_gateway,
                )
            ),
            merge_plan_builder=(
                MergePlanBuilder()
            ),
            merge_executor=__import__("app.services.snowflake_executor", fromlist=["SnowflakeExecutor"]).SnowflakeExecutor(self.connection, gateway=self.execution_gateway),
        )

        schema_agent = SchemaAgent(
            file_path=file_paths,
            ingestion_service=ingestion_service,
            connection=self.connection,
            database=self.config.snowflake.database,
            gateway=self.execution_gateway,
        )

        business_agent = BusinessAgent(
            connection=self.connection,
        )

        modeling_agent = ModelingAgent(
            connection=self.connection,
        )

        validation_agent = ValidationAgent(
            connection=self.connection,
            database=self.config.snowflake.database,
            schema=os.getenv("CLEANED_SCHEMA", "CLEANED"),
        )

        data_preparation_agent = DataPreparationAgent(
            file_paths=file_paths,
            connection=self.connection,
            database=self.config.snowflake.database,
            cleaned_schema=os.getenv("CLEANED_SCHEMA", "CLEANED"),
            gateway=self.execution_gateway,
        )

        repair_agent = RepairAgent(
            connection=self.connection,
        )

        curated_schema = os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED").strip()
        mart_agent = MartAgent(schema_name=curated_schema)

        kpi_agent = KPIAgent(
            connection=self.connection,
            gateway=self.execution_gateway,
        )

        semantic_agent = SemanticAgent(
            connection=self.connection,
        )

        evaluation_agent = EvaluationAgent()

        product_agent = ProductAgent()

        return LangGraphPlatformWorkflow(
            bootstrap_agent=BootstrapAgent(),
            ingestion_agent=ingestion_agent,
            schema_agent=schema_agent,
            business_agent=business_agent,
            modeling_agent=modeling_agent,
            validation_agent=validation_agent,
            repair_agent=repair_agent,
            mart_agent=mart_agent,
            kpi_agent=kpi_agent,
            semantic_agent=semantic_agent,
            evaluation_agent=evaluation_agent,
            product_agent=product_agent,
            data_preparation_agent=data_preparation_agent,
            kpi_database=(
                self.config.snowflake.database
            ),
            kpi_schema=curated_schema,
            mart_database=(
                self.config.snowflake.database
            ),
            mart_bronze_schema="BRONZE",
            cleaned_schema=os.getenv("CLEANED_SCHEMA", "CLEANED"),
            connection=self.connection,
            warehouse=self.config.snowflake.warehouse,
            workflow_run_repository=self.workflow_run_repository,
        )

    # ==========================================================
    # STATE
    # ==========================================================

    def build_state(
        self,
        project_name: str,
        dataset_id: str,
        *,
        tenant_id: str | None = None,
    ):

        from app.state.platform_state import (
            PlatformFactoryState,
        )

        return PlatformFactoryState(
            project_name=project_name,
            data_scope=DataScope(
                tenant_id=resolve_tenant_id(tenant_id or self.tenant_id),
                project_id=project_name,
                dataset_ids=[dataset_id],
            ),
            ai_config={},
        )

    # ==========================================================
    # RUN
    # ==========================================================

    def run(
        self,
        file_path: Path | list[Path],
        *,
        cleaning_overrides: dict[str, str] | None = None,
        tenant_id: str | None = None,
        correlation_id: str | None = None,
    ):

        file_paths = (
            list(file_path)
            if isinstance(file_path, (list, tuple))
            else [file_path]
        )

        if tenant_id is not None and resolve_tenant_id(tenant_id) != self.tenant_id:
            self.tenant_id = resolve_tenant_id(tenant_id)
            repository_db = Path(os.getenv("WORKFLOW_RUN_REPOSITORY_DB", "outputs/workflow_runs/workflow_runs.sqlite3"))
            self.workflow_run_repository = SQLiteWorkflowRunRepository(repository_db, tenant_id=self.tenant_id)
        project_name = f"pilot_{uuid4().hex[:12]}"
        source_namespace = f"{self.tenant_id[:20]}_{project_name}"

        requests = [
            self.build_request(path, namespace=source_namespace)
            for path in file_paths
        ]

        dataset_ids = [
            request.dataset_id
            for request in requests
        ]

        self.workflow = self.build_workflow(
            request=requests,
            file_path=file_paths,
        )

        state = self.build_state(
            project_name=project_name,
            dataset_id=dataset_ids[0],
        )

        state.data_scope.dataset_ids = dataset_ids
        state.ai_config = self.config.ai.model_dump()
        state.correlation_id = str(correlation_id or uuid4().hex)
        state.cleaning_overrides = {str(k): str(v).upper() for k, v in (cleaning_overrides or {}).items()}

        logger.debug(
            "\n========== MULTI-FILE PROJECT DEBUG =========="
        )
        logger.debug(
            f"Project: {project_name}"
        )
        logger.debug(
            f"Files: {[path.name for path in file_paths]}"
        )
        logger.debug(
            f"Datasets: {dataset_ids}"
        )
        logger.debug(
            "No relationship is assumed; relationships require evidence."
        )
        logger.debug(
            "==============================================\n"
        )

        # Retain the initial state before entering the workflow. The workflow
        # normally recovers and returns a checkpointed failed state, but if an
        # exception escapes before that happens the UI still has a state object
        # to preserve rather than discarding the user's active workspace.
        self.last_state = state
        try:
            with run_control_context(state.correlation_id):
                self.last_state = self.workflow.run(state)
                status = str(getattr(getattr(self.last_state, "workflow_status", None), "value", getattr(self.last_state, "workflow_status", "completed"))).casefold()
                if status == "waiting_for_approval":
                    RUN_CONTROL.record(state.correlation_id, status="waiting_for_approval", stage="kpi_selection")
                elif status in {"failed", "failure", "error"}:
                    RUN_CONTROL.record(state.correlation_id, status="failed", stage=str(getattr(self.last_state, "current_stage", "unknown")))
                elif status in {"completed", "complete", "success", "succeeded"}:
                    RUN_CONTROL.record(state.correlation_id, status="completed", stage="complete", progress=1.0)
            try:
                if os.getenv("ANALYTIXOS_COST_ACCOUNTING_ENABLED", "1").strip().lower() not in {"0", "false", "off", "no"}:
                    from app.services.observability.cost_accounting import CostLedger
                    CostLedger().summarize(str(state.correlation_id))
            except Exception:
                logger.warning("run_cost_summary_failed", extra={"run_id": state.correlation_id}, exc_info=True)
        except Exception:
            # Preserve the original state and diagnostic trace for support while
            # providing a stable point to inspect or retry the run.
            logger.exception("workflow_run_interrupted", extra={"run_id": state.correlation_id, "tenant_id": self.tenant_id})
            if self.last_state is None:
                self.last_state = state
            raise
        return self.last_state

    def get_run_progress(self, run_id: str) -> dict | None:
        """Return sanitized progress metadata only for a run in this tenant scope."""
        if self.workflow_run_repository.get(run_id) is None:
            return None
        return RUN_CONTROL.snapshot(run_id)

    def cancel_run(self, run_id: str) -> dict:
        """Request cancellation of a run owned by this runtime's tenant scope."""
        scoped = self.workflow_run_repository.get(run_id)
        if scoped is None:
            return {"accepted": False, "status": "not_found", "message": "No run was found in this workspace."}
        return RUN_CONTROL.cancel(run_id)

    # ==========================================================
    # RESUME
    # ==========================================================

    def resume(
        self,
        workflow_id: str,
        decision: str,
        reason: str | None = None,
        selected_kpis: list[str] | None = None,
    ):

        if self.workflow is None:

            raise RuntimeError(
                "No active workflow is available for resume."
            )

        return self.workflow.resume(
            workflow_id=workflow_id,
            decision=decision,
            reason=reason,
            selected_kpis=selected_kpis,
        )

    # ==========================================================
    # USER KPI REQUEST
    # ==========================================================

    def request_kpi(self, state, request_text: str):
        """Resolve a user KPI request through the same governed KPI path.

        Existing selected KPIs, generated-but-not-selected candidates, and
        genuinely new requests all converge on the same validation/binding/
        execution path.
        """
        from app.artifacts.kpi_catalog import KPICatalog, KPIStatus, KPIDefinition
        from app.services.kpi.kpi_validator import KPIValidator
        from app.services.kpi.kpi_compiler import KPICompiler
        from app.services.kpi.kpi_execution_binder import KPIExecutionBinder
        from app.services.kpi.kpi_join_planner import KPIJoinPlanner
        from app.services.kpi.kpi_executor import KPIExecutor

        if not request_text or not request_text.strip():
            raise ValueError("KPI request must not be empty")
        if state.mart_plan is None or state.business_ontology is None or state.entity_blueprint is None:
            raise ValueError("User KPI requests require a completed model and mart")

        service = UserKPIService(self.connection, gateway=self.execution_gateway)

        # Search the selected catalog first, then the broader candidate pool.
        candidate_defs = []
        if state.kpi_catalog is not None:
            candidate_defs.extend(state.kpi_catalog.kpis)
        existing_names = {k.name.lower() for k in candidate_defs}
        for payload in (state.kpi_candidates or []):
            try:
                candidate = KPIDefinition.model_validate(payload)
            except Exception:
                continue
            if candidate.name.lower() not in existing_names:
                candidate_defs.append(candidate)
                existing_names.add(candidate.name.lower())
        combined = KPICatalog(kpis=candidate_defs) if candidate_defs else None
        intent = service.parse_intent(request_text)
        existing = service.find_existing(request_text, combined)

        if existing is None:
            existing = service.find_existing(request_text, state.kpi_catalog)

        if existing is None:
            generated = service.generate(
                request_text,
                intent=intent,
                business_ontology=state.business_ontology,
                entity_blueprint=state.entity_blueprint,
                mart_plan=state.mart_plan,
            )
            origin = "generated"
        else:
            generated = existing
            origin = "existing"

        # Validate through the same schema-grounded deterministic contract as
        # autonomous KPIs. If Cortex's first draft is structurally recoverable,
        # give it one bounded repair attempt with the validator's exact feedback.
        validator = KPIValidator()
        report = validator.validate(catalog=KPICatalog(kpis=[generated]), mart_plan=state.mart_plan)
        if generated.name not in report.approved_kpis:
            first_feedback = [issue.message for issue in (report.issues or [])]
            try:
                generated = service.generate(
                    request_text,
                    intent=intent,
                    business_ontology=state.business_ontology,
                    entity_blueprint=state.entity_blueprint,
                    mart_plan=state.mart_plan,
                    validation_feedback=first_feedback,
                    previous_definition=generated,
                )
                report = validator.validate(catalog=KPICatalog(kpis=[generated]), mart_plan=state.mart_plan)
            except Exception as repair_exc:
                first_feedback.append(f"Correction attempt failed: {type(repair_exc).__name__}: {repair_exc}")
                report = None
            if report is None or generated.name not in report.approved_kpis:
                final_feedback = first_feedback if report is None else [issue.message for issue in (report.issues or [])]
                details = "; ".join(final_feedback) or "No deterministic validation details were returned."
                state.user_kpi_requests.append(
                    service.request_artifact(
                        request_text, existing=generated.name if origin == "existing" else None,
                        generated=generated.name if origin == "generated" else None,
                        status="rejected",
                        reason="Requested KPI failed deterministic validation after one repair attempt: " + details,
                        intent=intent,
                    )
                )
                raise ValueError("Requested KPI failed deterministic validation after one repair attempt: " + details)

        from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
        from app.artifacts.kpi_execution_plan import KPIExecutionOperation
        from app.artifacts.text_ai_execution_plan import TextAIOperation
        from app.services.kpi.text_ai_planner import TextAIPlanner
        from app.services.kpi.text_ai_executor import TextAIExecutor

        generated.status = KPIStatus.APPROVED
        failure_stage = "compilation"
        result = None
        try:
            plan = KPICompiler().compile(generated)
            mart_schema = state.mart_plan.schema_name or os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED").strip()
            failure_stage = "binding"
            binding = KPIExecutionBinder().bind(
                plan=plan, mart_plan=state.mart_plan,
                database=self.config.snowflake.database, schema=mart_schema,
            )

            if plan.capability == KPIExecutionOperation.TEXT_AI:
                failure_stage = "text_ai_planning"
                if len(generated.required_fields) != 1 or len(binding.fields) != 1:
                    raise ValueError("Text-AI KPI execution requires exactly one grounded text field.")
                formula = str(generated.formula or "").upper()
                if "SENTIMENT" in formula:
                    text_operation = TextAIOperation.SENTIMENT
                elif "CLASSIF" in formula or "CLASSIFY" in formula:
                    text_operation = TextAIOperation.CLASSIFICATION
                elif "TRANSLAT" in formula:
                    text_operation = TextAIOperation.TRANSLATION
                elif "EXTRACT" in formula:
                    text_operation = TextAIOperation.EXTRACTION
                elif "SUMMAR" in formula:
                    text_operation = TextAIOperation.SUMMARIZATION
                elif "GENERAT" in formula:
                    text_operation = TextAIOperation.GENERATION
                else:
                    raise ValueError("Unable to resolve the requested Cortex text operation from the validated formula.")

                bound = binding.fields[0]
                quote = lambda identifier: '"' + str(identifier).replace('"', '""') + '"'
                source = ".".join(quote(part) for part in (bound.database, bound.schema_name, bound.table))
                text_planner = TextAIPlanner(self.connection, gateway=self.execution_gateway)
                text_plan = text_planner.build(
                    kpi_name=generated.name, operation=text_operation,
                    logical_field=generated.required_fields[0], source=source,
                    source_language=generated.source_language, target_language=generated.target_language,
                )
                failure_stage = "text_ai_execution"
                text_executor = TextAIExecutor(self.connection, gateway=self.execution_gateway)
                text_sql = text_executor.compile_sql(plan=text_plan, source=source, binding=binding)
                text_rows = text_executor.execute(plan=text_plan, source=source, binding=binding)
                result = KPIExecutionResult(
                    kpi_name=generated.name, value=text_rows, sql=text_sql,
                    status=KPIExecutionStatus.SUCCESS, query_id=text_executor.last_query_id,
                )
            else:
                required_objects = {
                    field.split('.', 1)[0].strip().lower()
                    for step in plan.steps for field in step.fields if '.' in field
                }
                join_plan = None
                if len(required_objects) > 1:
                    failure_stage = "join_planning"
                    join_plan = KPIJoinPlanner().plan(
                        plan, state.mart_plan, self.config.snowflake.database,
                        mart_schema, project_id=state.require_data_scope().project_id,
                    )
                failure_stage = "execution"
                result = KPIExecutor(self.connection, gateway=self.execution_gateway).execute(
                    plan=plan, database=self.config.snowflake.database, schema=mart_schema,
                    join_plan=join_plan, binding=binding,
                )
        except Exception as exc:
            # A single requested KPI should leave a detailed failed artifact, not
            # turn into a generic analysis-level exception or erase prior results.
            result = KPIExecutionResult(
                kpi_name=generated.name, value=None, sql="",
                status=KPIExecutionStatus.FAILED,
                failure_stage=failure_stage,
                error_message=f"KPI {failure_stage} failed: {type(exc).__name__}: {exc}",
            )
        state.kpi_execution_results.append(result)

        if result.status.value == "success":
            if state.kpi_catalog is not None and all(k.name.lower() != generated.name.lower() for k in state.kpi_catalog.kpis):
                state.kpi_catalog.kpis.append(generated)
            if generated.name not in state.kpi_selected_portfolio:
                state.kpi_selected_portfolio.append(generated.name)
            state.user_kpi_requests.append(
                service.request_artifact(
                    request_text,
                    existing=generated.name if origin == "existing" else None,
                    generated=generated.name if origin == "generated" else None,
                    status="executed",
                    reason=(
                        "Resolved existing governed KPI and executed it through the governed path."
                        if origin == "existing"
                        else "Generated, validated, bound and executed through the governed KPI pipeline."
                    ),
                    intent=intent,
                )
            )
            return state, generated, result

        state.user_kpi_requests.append(
            service.request_artifact(
                request_text,
                existing=generated.name if origin == "existing" else None,
                generated=generated.name if origin == "generated" else None,
                status="execution_failed", reason=result.error_message or "Requested KPI execution failed.",
                intent=intent,
            )
        )
        return state, generated, result

    # ==========================================================
    # CLOSE
    # ==========================================================

    def close(self) -> None:

        if self.connection is not None:

            self.connection.close()

            self.connection = None

    # ==========================================================
    # STATUS
    # ==========================================================

    def get_status(
        self,
        state,
    ) -> dict:

        if self.workflow is None:
            return {
                "run_id": state.project_name,
                "status": state.workflow_status.value,
                "stage": (
                    state.current_stage.value
                    if state.current_stage
                    else None
                ),
                "pending_approval": None,
                "errors": list(state.errors),
            }

        api = WorkflowAPI(
            self.workflow
        )

        return api.status(
            state
        )
