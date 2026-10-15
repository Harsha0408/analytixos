from enum import Enum
from typing import Any, get_args
from datetime import datetime
from typing import Optional
import json

from pydantic import BaseModel, ConfigDict, Field

from app.artifacts.business_ontology import BusinessOntology
from app.artifacts.data_scope import DataScope
from app.artifacts.entity_blueprint import EntityBlueprint
from app.artifacts.evaluation_report import EvaluationReport
from app.artifacts.kpi_catalog import KPICatalog
from app.artifacts.kpi_execution_result import KPIExecutionResult
from app.artifacts.mart_plan import MartPlan
from app.artifacts.product_definition import ProductDefinition
from app.artifacts.semantic_model import SemanticModel
from app.artifacts.source_profile import SourceProfile
from app.artifacts.analytics import DataQualityProfile, DescriptiveProfile, DiagnosticProfile
from app.artifacts.analytical_model import AnalyticalModelPlan
from app.artifacts.cortex_capability import CortexCapabilityAssessment
from app.artifacts.text_intelligence import TextIntelligenceReport
from app.artifacts.visualization import VisualizationPlan, VisualizationExecutionResult
from app.artifacts.snowflake_strategy import PhysicalModelMetadata
from app.artifacts.validation_report import ValidationReport
from app.artifacts.kpi_validation import KPIValidationReport
from app.artifacts.workflow_run import WorkflowRun
from app.artifacts.data_preparation import DataPreparationReport, ColumnMappingCandidate
from app.artifacts.kpi_intelligence import KPIScoringArtifact, UserKPIRequest
from app.artifacts.insight import InsightPortfolio


class WorkflowStatus(str, Enum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowStage(str, Enum):
    BOOTSTRAP = "bootstrap"
    INGESTION = "ingestion"
    SCHEMA = "schema"
    PROFILE = "profile"
    DATA_QUALITY = "data_quality"
    NORMALIZATION = "normalization"
    BUSINESS = "business"
    KPI = "kpi"
    CORTEX = "cortex"
    TEXT_INTELLIGENCE = "text_intelligence"
    VISUALIZATION = "visualization"
    MODELING = "modeling"
    MART = "mart"
    MART_EXECUTION = "mart_execution"
    AI = "ai"
    VALIDATION = "validation"
    REPAIR = "repair"
    SEMANTIC = "semantic"
    EVALUATION = "evaluation"
    GOVERNANCE = "governance"
    PRODUCT = "product"


class IngestionMode(str, Enum):
    INITIAL_BATCH = "initial_batch"
    INCREMENTAL_BATCH = "incremental_batch"


class ApprovalStatus(str, Enum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class IncrementalStrategy(str, Enum):
    MERGE = "merge"


class BatchMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str = Field(min_length=1)
    previous_batch_id: Optional[str] = None

    records_received: int = Field(
        ge=0
    )

    incremental_strategy: Optional[
        IncrementalStrategy
    ] = None

    records_inserted: int = Field(
        default=0,
        ge=0,
    )

    records_updated: int = Field(
        default=0,
        ge=0,
    )

    source_max_timestamp: datetime | None = None
    late_arriving_rows: int = Field(default=0, ge=0)


class ApprovalState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpi: ApprovalStatus = (
        ApprovalStatus.NOT_REQUIRED
    )

    semantic: ApprovalStatus = (
        ApprovalStatus.NOT_REQUIRED
    )

    deployment: ApprovalStatus = (
        ApprovalStatus.NOT_REQUIRED
    )


class StateSizeBudgetError(ValueError):
    """Raised when compact serialized state still exceeds its budget."""

    def __init__(self, report: dict[str, Any], max_bytes: int):
        self.report = report
        self.max_bytes = max_bytes
        top_fields = ", ".join(
            f"{item['field']}={item['bytes']}B" for item in report.get("fields", [])[:10]
        )
        super().__init__(
            f"Workflow state exceeds checkpoint size budget: "
            f"{report.get('total_bytes', 0)} > {max_bytes} bytes. "
            f"Largest fields: {top_fields or 'no field-level contributors available'}"
        )


class PlatformFactoryState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # ==========================================================
    # PROJECT / DATA OWNERSHIP
    # ==========================================================

    project_name: str = Field(
        min_length=1
    )

    data_scope: DataScope | None = None
    ai_config: dict[str, bool] = Field(default_factory=dict)

    # ==========================================================
    # WORKFLOW
    # ==========================================================

    workflow_status: WorkflowStatus = (
        WorkflowStatus.NOT_STARTED
    )

    current_stage: Optional[
        WorkflowStage
    ] = None

    retry_count: int = Field(
        default=0,
        ge=0,
    )

    max_retries: int = Field(
        default=3,
        ge=0,
    )

    # ==========================================================
    # INGESTION
    # ==========================================================

    ingestion_mode: Optional[
        IngestionMode
    ] = None

    batch: Optional[
        BatchMetadata
    ] = None

    # All batches in a multi-file project. ``batch`` remains the
    # last/primary batch for backward compatibility.
    batches: list[BatchMetadata] = Field(default_factory=list)
    bronze_table_map: dict[str, str] = Field(default_factory=dict)

    # ==========================================================
    # DISCOVERY / MODELING
    # ==========================================================

    raw_source_profile: Optional[SourceProfile] = None
    source_profile: Optional[SourceProfile] = None
    data_quality_profile: Optional[DataQualityProfile] = None
    cleaned_data_quality_profile: Optional[DataQualityProfile] = None
    raw_dmf_quality_results: list[dict] = Field(default_factory=list)
    dmf_quality_results: list[dict] = Field(default_factory=list)
    cleaned_table_map: dict[str, str] = Field(default_factory=dict)
    column_mapping_candidates: list[ColumnMappingCandidate] = Field(default_factory=list)
    data_preparation_report: DataPreparationReport | None = None
    descriptive_profiles: list[DescriptiveProfile] = Field(default_factory=list)
    diagnostic_profiles: list[DiagnosticProfile] = Field(default_factory=list)
    normalization_plan: list[dict] = Field(default_factory=list)
    null_handling_plan: list[dict] = Field(default_factory=list)
    cleaning_overrides: dict[str, Any] = Field(default_factory=dict)
    cleaning_review_required: list[dict] = Field(default_factory=list)
    quarantine_table_map: dict[str, str] = Field(default_factory=dict)
    cleaning_lineage: list[dict] = Field(default_factory=list)
    schema_drift_report: dict = Field(default_factory=dict)
    correlation_id: str | None = None

    entity_blueprint: Optional[
        EntityBlueprint
    ] = None

    business_ontology: Optional[
        BusinessOntology
    ] = None

    analytical_model_plan: AnalyticalModelPlan | None = None

    # ==========================================================
    # MART
    # ==========================================================

    mart_plan: Optional[
        MartPlan
    ] = None
    physical_model_metadata: PhysicalModelMetadata | None = None

    # ==========================================================
    # KPI
    # ==========================================================

    kpi_catalog: Optional[
        KPICatalog
    ] = None
    kpi_candidates: list[dict] = Field(default_factory=list)
    kpi_validated_candidates: list[str] = Field(default_factory=list)
    kpi_llm_shortlist: list[str] = Field(default_factory=list)
    kpi_scoring_artifact: KPIScoringArtifact | None = None
    # The AI-recommended / customer-approved portfolio is separate from the
    # validator-approved pool whose draft outputs must be computed before approval.
    kpi_selected_portfolio: list[str] = Field(default_factory=list)
    kpi_draft_execution_pool: list[str] = Field(default_factory=list)
    # Structured evidence for Cortex KPI discovery and any deterministic recovery.
    kpi_discovery_diagnostics: dict[str, Any] = Field(default_factory=dict)
    # Source-control checks for successful KPI outputs; aggregate-only and run-scoped.
    kpi_reconciliation_report: dict[str, Any] = Field(default_factory=dict)
    user_kpi_requests: list[UserKPIRequest] = Field(default_factory=list)

    kpi_execution_results: list[
        KPIExecutionResult
    ] = Field(
        default_factory=list
    )
    kpi_validation_report: KPIValidationReport | None = None

    insight_portfolio: InsightPortfolio | None = None
    cortex_capability_assessment: CortexCapabilityAssessment | None = None
    text_intelligence_report: TextIntelligenceReport | None = None
    diagnostic_results: list[dict] = Field(default_factory=list)

    # ==========================================================
    # VALIDATION / EVALUATION
    # ==========================================================

    validation_report: Optional[
        ValidationReport
    ] = None

    evaluation_report: Optional[
        EvaluationReport
    ] = None

    visualization_plan: VisualizationPlan | None = None
    visualization_execution_results: list[VisualizationExecutionResult] = Field(default_factory=list)
    state_debug_history: list[dict] = Field(default_factory=list)

    # ==========================================================
    # SEMANTIC / PRODUCT
    # ==========================================================

    semantic_model: Optional[
        SemanticModel
    ] = None

    product_definition: Optional[
        ProductDefinition
    ] = None

    # ==========================================================
    # HUMAN APPROVAL
    # ==========================================================

    approvals: ApprovalState = Field(
        default_factory=ApprovalState
    )

    # ==========================================================
    # STAGE VALIDATION / OBSERVABILITY
    # ==========================================================

    stage_results: list[dict] = Field(default_factory=list)
    observability_events: list[dict] = Field(default_factory=list)
    # Monotonic event sequence survives checkpoint compaction/restarts; UUID event_ids
    # still provide global uniqueness if two workers resume the same run.
    trace_sequence: int = Field(default=0, ge=0)
    stage_handoff_history: list[dict] = Field(default_factory=list)

    # Large state payloads are written to durable, checksummed artifacts before
    # checkpointing. References are resolved by the consuming node; they are not
    # substitutes for the original data and missing references fail closed.
    state_artifact_refs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    state_payload_metrics: dict[str, Any] = Field(default_factory=dict)

    # ==========================================================
    # ERRORS
    # ==========================================================

    errors: list[str] = Field(
        default_factory=list
    )

    # Per-dataset outcomes preserve batch isolation: one failed file is visible
    # without erasing successful outcomes from other files in the same run.
    dataset_outcomes: dict[str, dict] = Field(default_factory=dict)

    # ==========================================================
    # OPERATIONAL WORKFLOW RUN
    # ==========================================================

    workflow_run: WorkflowRun | None = None

    # ==========================================================
    # DATA SCOPE CONTRACT
    # ==========================================================

    def normalize_checkpoint_enums(self) -> None:
        """Rebind legacy/reloaded Enum instances to the field's current Enum type.

        Streamlit reruns and durable checkpoints can keep enum instances created
        before a module reload. They have the same name/value but a different
        Python class identity, which Pydantic correctly warns about during dumps.
        Rebind only when the current field annotation declares an Enum with the
        same value; all other values are left untouched for normal validation.
        """
        from pydantic import BaseModel as _BaseModel

        def enum_types(annotation):
            found = []
            if isinstance(annotation, type):
                try:
                    if issubclass(annotation, Enum):
                        found.append(annotation)
                except TypeError:
                    pass
            for arg in get_args(annotation):
                found.extend(enum_types(arg))
            # Preserve order and avoid duplicate annotations.
            return list(dict.fromkeys(found))

        visited: set[int] = set()

        def visit(value):
            if value is None or id(value) in visited:
                return
            if isinstance(value, _BaseModel):
                visited.add(id(value))
                for field_name, field in value.__class__.model_fields.items():
                    current = getattr(value, field_name, None)
                    candidates = enum_types(field.annotation)
                    if isinstance(current, Enum) and candidates and not any(isinstance(current, item) for item in candidates):
                        for candidate_type in candidates:
                            try:
                                rebound = candidate_type(current.value)
                            except (ValueError, TypeError):
                                continue
                            setattr(value, field_name, rebound)
                            current = rebound
                            break
                    visit(current)
            elif isinstance(value, dict):
                visited.add(id(value))
                for child in value.values():
                    visit(child)
            elif isinstance(value, (list, tuple, set)):
                visited.add(id(value))
                for child in value:
                    visit(child)

        visit(self)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Canonicalize enum values before any state serialization.

        State snapshots are also created by agents and UI code, not only by the
        workflow boundary. Doing this here prevents stale Enum class identities
        left by reloads/checkpoint restoration from leaking into Pydantic dumps.
        """
        self.normalize_checkpoint_enums()
        return super().model_dump(*args, **kwargs)

    def state_size_report(self) -> dict[str, Any]:
        """Return UTF-8 serialized state bytes and largest field contributors."""
        self.normalize_checkpoint_enums()
        payload = self.model_dump(mode="json", warnings="none")
        serialized = json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        field_sizes = []
        for field_name, value in payload.items():
            try:
                field_bytes = len(json.dumps(value, default=str, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            except Exception:
                field_bytes = len(str(value).encode("utf-8", errors="replace"))
            field_sizes.append({"field": field_name, "bytes": field_bytes})
        field_sizes.sort(key=lambda item: item["bytes"], reverse=True)
        return {
            "total_bytes": len(serialized),
            "field_count": len(field_sizes),
            "fields": field_sizes,
        }

    def validate_state_size(self, max_chars: int = 2_000_000) -> int:
        """Validate compact JSON size in UTF-8 bytes (keeps legacy arg name).

        A structured exception retains the full field-level report so the
        workflow can attribute the failure without losing the original cause.
        """
        report = self.state_size_report()
        if report["total_bytes"] > max_chars:
            raise StateSizeBudgetError(report, max_chars)
        return report["total_bytes"]

    def require_data_scope(self) -> DataScope:
        """
        Return the workflow's ownership context.

        Any workflow execution that processes user data
        must have an explicit tenant, project, and dataset
        scope.
        """

        if self.data_scope is None:
            raise ValueError(
                "Workflow execution requires a DataScope"
            )

        return self.data_scope