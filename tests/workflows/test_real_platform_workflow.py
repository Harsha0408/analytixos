from pathlib import Path

import pandas as pd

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

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)

from app.artifacts.data_scope import DataScope

from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
)

from app.artifacts.ingestion_request import (
    FileType,
    IngestionMode as RequestIngestionMode,
    IngestionRequest,
    IngestionTarget,
    SourceFile,
)

from app.artifacts.kpi_capability import (
    KPICapability,
)
from app.artifacts.kpi_intelligence import KPIScore

from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
    KPIStatus,
)

from app.artifacts.semantic_model import (
    SemanticDimension,
    SemanticEntity,
    SemanticMetric,
    SemanticModel,
)

from app.services.evaluation_service import (
    EvaluationService,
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
# FAKE BUSINESS REASONER
# ==========================================================


class FakeBusinessReasoner:

    def infer_business_ontology(
        self,
        source_profile,
    ):

        return BusinessOntology(
            concepts=[
                BusinessConcept(
                    name="review",
                    description="Customer review.",
                    confidence=0.99,
                )
            ],
            processes=[
                BusinessProcess(
                    name="review_submission",
                    description=(
                        "Customer submits a review."
                    ),
                    involved_entities=[
                        "review",
                    ],
                    confidence=0.95,
                )
            ],
        )


# ==========================================================
# FAKE MODELING REASONER
# ==========================================================


class FakeModelingReasoner:

    def infer_entity_blueprint(
        self,
        source_profile,
        business_ontology,
    ):

        return EntityBlueprint(
            entities=[
                EntityDefinition(
                    name="review",
                    source_table="reviews",
                    entity_type="review",
                    primary_keys=[
                        "review_id",
                    ],
                    confidence=0.99,
                )
            ],
            relationships=[],
        )


# ==========================================================
# FAKE KPI REASONER
# ==========================================================


class FakeKPIReasoner:

    def infer_kpi_catalog(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
    ):

        return KPICatalog(
            kpis=[
                KPIDefinition(
                    name="average_review_rating",
                    description=(
                        "Average rating across "
                        "customer reviews."
                    ),
                    formula="AVG(review.rating)",
                    required_fields=[
                        "review.rating",
                    ],
                    capability=KPICapability.AVG,
                    status=KPIStatus.APPROVED,
                    confidence=0.98,
                    computable=True,
                )
            ]
        )


class FakeKPIIntelligence:
    """Deterministic selection stub for this offline workflow test."""

    def filter_with_llm(self, candidates, *, context):
        return list(candidates)

    def score_with_slm(self, candidates, *, context):
        return [
            KPIScore(
                kpi_name=candidate.name,
                business_relevance=0.9,
                decision_impact=0.9,
                actionability=0.9,
                interpretability=0.9,
                novelty=0.8,
                redundancy=0.1,
                analytical_coverage=0.8,
                overall_score=0.9,
                rationale="Deterministic test fixture score.",
            )
            for candidate in candidates
        ]

    def select_portfolio_with_llm(self, candidates, scores, *, context):
        score_by_name = {score.kpi_name.lower(): score for score in scores}
        return [
            candidate.name for candidate in candidates
            if score_by_name.get(candidate.name.lower()) is not None
            and score_by_name[candidate.name.lower()].overall_score >= 0.55
        ]


# ==========================================================
# FAKE SEMANTIC REASONER
# ==========================================================


class FakeSemanticReasoner:

    def infer_semantic_model(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
        kpi_catalog,
    ):

        return SemanticModel(
            name="review_analytics",
            description=(
                "Semantic model for review analytics."
            ),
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
                    name="average_review_rating",
                    description=(
                        "Average customer review rating."
                    ),
                    expression=(
                        "AVG(review.rating)"
                    ),
                )
            ],
            relationships=[],
        )


# ==========================================================
# FAKE EVALUATION SERVICE
# ==========================================================


class FakeEvaluationService:
    """Return a passing report for the workflow-topology test only.

    Evaluation scoring is covered separately by the artifact-pipeline test;
    this legacy PlatformWorkflow fixture does not execute DMFs or KPI SQL.
    """

    def evaluate(self, metrics):
        from app.artifacts.evaluation_report import (
            EvaluationMetric, EvaluationReport, EvaluationStatus,
        )

        names = [str(item.get("metric_name", "fixture_metric")) for item in metrics]
        return EvaluationReport(
            overall_score=1.0,
            evaluation_status=EvaluationStatus.PASSED,
            metrics=[
                EvaluationMetric(
                    metric_name=name,
                    score=1.0,
                    threshold=float(__import__("os").getenv("EVALUATION_THRESHOLD", "0.80")),
                    status=EvaluationStatus.PASSED,
                )
                for name in (names or ["fixture_metric"])
            ],
        )


# ==========================================================
# FAKE REPAIR REASONER
# ==========================================================


class FakeRepairReasoner:

    def repair_entity_blueprint(
        self,
        source_profile,
        business_ontology,
        entity_blueprint,
        validation_report,
    ):

        return entity_blueprint


# ==========================================================
# FAKE FILE INGESTION SERVICE
# ==========================================================


class FakeIngestionService:

    def read_file(self, file_path):

        return pd.DataFrame(
            {
                "review_id": [1, 2, 3],
                "rating": [5, 4, 5],
            }
        )


# ==========================================================
# FAKE BATCH LOADER
# ==========================================================


class FakeBatchLoader:

    def prepare_dataframe(
        self,
        dataframe,
    ):

        return dataframe


# ==========================================================
# FAKE BRONZE WRITER
# ==========================================================


class FakeBronzeWriter:

    def build_table_name(
        self,
        target_table,
        batch_id,
    ):

        return (
            f"{target_table}_{batch_id}"
        )

    def write(
        self,
        connection,
        dataframe,
        table_name,
        batch_id,
    ):

        return {
            "success": True,
            "rows_written": len(dataframe),
        }


# ==========================================================
# FAKE BATCH REGISTRY
# ==========================================================


class FakeBatchRegistry:

    def next_batch_id(
        self,
        project_id,
        dataset_id,
        target_table,
        source_filename,
        ingestion_mode,
    ):

        return "batch_001"

    def register(
        self,
        project_id,
        dataset_id,
        target_table,
        batch_id,
        source_filename,
        ingestion_mode,
        records_received,
    ):

        return None


# ==========================================================
# INGESTION REQUEST
# ==========================================================


def make_ingestion_request():

    return IngestionRequest(
        dataset_id="dataset_reviews",
        file=SourceFile(
            filename="reviews.csv",
            file_type=FileType.CSV,
            size_bytes=100,
        ),
        target=IngestionTarget(
            table_name="reviews",
            business_key=[
                "review_id",
            ],
        ),
        ingestion_mode=(
            RequestIngestionMode.INITIAL_BATCH
        ),
    )


# ==========================================================
# WORKFLOW DATA SCOPE
# ==========================================================


def make_data_scope():

    return DataScope(
        tenant_id="tenant_test",
        project_id="project_test",
        dataset_ids=[
            "dataset_reviews",
        ],
    )


# ==========================================================
# REAL WORKFLOW
# ==========================================================


def make_workflow():

    business_agent = BusinessAgent(
        connection=None,
        reasoner=FakeBusinessReasoner(),
    )

    modeling_agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    kpi_agent = KPIAgent(
        connection=None,
        reasoner=FakeKPIReasoner(),
        intelligence=FakeKPIIntelligence(),
    )

    semantic_agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    repair_agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    evaluation_agent = EvaluationAgent(
        evaluation_service=(
            FakeEvaluationService()
        )
    )

    ingestion_agent = IngestionAgent(
        request=make_ingestion_request(),
        file_path=Path(
            "tests/data/reviews.csv"
        ),
        connection=None,
        ingestion_service=(
            FakeIngestionService()
        ),
        batch_loader=(
            FakeBatchLoader()
        ),
        bronze_writer=(
            FakeBronzeWriter()
        ),
        batch_registry=(
            FakeBatchRegistry()
        ),
    )

    schema_agent = SchemaAgent(
        file_path=Path(
            "tests/data/reviews.csv"
        ),
        ingestion_service=(
            FakeIngestionService()
        ),
    )

    return PlatformWorkflow(
        bootstrap_agent=BootstrapAgent(),

        ingestion_agent=ingestion_agent,

        schema_agent=schema_agent,

        business_agent=business_agent,

        modeling_agent=modeling_agent,

        validation_agent=ValidationAgent(),

        repair_agent=repair_agent,

        mart_agent=MartAgent(),

        kpi_agent=kpi_agent,

        semantic_agent=semantic_agent,

        evaluation_agent=evaluation_agent,

        product_agent=ProductAgent(),
    )


# ==========================================================
# END-TO-END STATE CONTRACT
# ==========================================================


def test_real_platform_workflow_completes():

    workflow = make_workflow()

    state = PlatformFactoryState(
        project_name="real_workflow_test",
        data_scope=make_data_scope(),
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

    result = workflow.run(state)

    # ------------------------------------------------------
    # Workflow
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
    # Data ownership
    # ------------------------------------------------------

    assert result.data_scope is not None

    assert (
        result.data_scope.tenant_id
        == "tenant_test"
    )

    assert (
        result.data_scope.project_id
        == "project_test"
    )

    assert (
        "dataset_reviews"
        in result.data_scope.dataset_ids
    )

    # ------------------------------------------------------
    # Ingestion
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
    # Source profile
    # ------------------------------------------------------

    assert (
        result.source_profile
        is not None
    )

    assert len(
        result.source_profile.tables
    ) == 1

    assert (
        result.source_profile.tables[0].name
        == "reviews"
    )

    # ------------------------------------------------------
    # Business ontology
    # ------------------------------------------------------

    assert (
        result.business_ontology
        is not None
    )

    assert len(
        result.business_ontology.concepts
    ) == 1

    # ------------------------------------------------------
    # Entity blueprint
    # ------------------------------------------------------

    assert (
        result.entity_blueprint
        is not None
    )

    assert len(
        result.entity_blueprint.entities
    ) == 1

    assert (
        result.entity_blueprint.entities[0].name
        == "review"
    )

    # ------------------------------------------------------
    # Validation
    # ------------------------------------------------------

    assert (
        result.validation_report
        is not None
    )

    assert (
        result.validation_report.overall_status
        .value
        == "passed"
    )

    assert (
        result.validation_report.failed_checks
        == 0
    )

    # ------------------------------------------------------
    # Mart plan
    # ------------------------------------------------------

    assert (
        result.mart_plan
        is not None
    )

    assert len(
        result.mart_plan.objects
    ) == 1

    assert (
        result.mart_plan.objects[0].name
        == "review"
    )

    # ------------------------------------------------------
    # KPI catalog
    # ------------------------------------------------------

    assert (
        result.kpi_catalog
        is not None
    )

    assert len(
        result.kpi_catalog.kpis
    ) == 1

    assert (
        result.kpi_catalog.kpis[0].name
        == "average_review_rating"
    )

    # ------------------------------------------------------
    # Semantic model
    # ------------------------------------------------------

    assert (
        result.semantic_model
        is not None
    )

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
    # Evaluation
    # ------------------------------------------------------

    assert (
        result.evaluation_report
        is not None
    )

    assert (
        result.evaluation_report.overall_score
        == 1.0
    )

    # ------------------------------------------------------
    # Product
    # ------------------------------------------------------

    assert (
        result.product_definition
        is not None
    )

    assert (
        result.product_definition.status
        == "ready"
    )

    assert (
        "average_review_rating"
        in result.product_definition.exposed_metrics
    )