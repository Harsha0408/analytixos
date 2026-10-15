from app.agents.evaluation.evaluation_agent import EvaluationAgent
from app.agents.product.product_agent import ProductAgent
from app.agents.semantic.semantic_agent import SemanticAgent

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.evaluation_report import (
    EvaluationStatus, EvaluationMetric,
)
from app.artifacts.validation_report import (
    ValidationCheck, ValidationReport, ValidationSeverity, ValidationStatus,
)
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.kpi_intelligence import KPIScore, KPIScoringArtifact
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
)
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
    KPIStatus,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.artifacts.semantic_model import (
    SemanticDimension,
    SemanticEntity,
    SemanticMetric,
    SemanticModel,
)
from app.artifacts.visualization import VisualizationExecutionResult, VisualizationPlan, VisualizationPlanItem, VisualizationType
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


# ==========================================================
# FIXTURES
# ==========================================================


def make_business_ontology():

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
                description="Customer submits a review.",
                involved_entities=["review"],
                confidence=0.95,
            )
        ],
    )


def make_entity_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["review_id"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def make_mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="reviews",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="review_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["review_id"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def make_kpi_catalog():

    return KPICatalog(
        kpis=[
            KPIDefinition(
                name="average_review_rating",
                description=(
                    "Average rating across customer reviews."
                ),
                formula="AVG(review.rating)",
                required_fields=[
                    "review.rating"
                ],
                capability=KPICapability.AVG,
                status=KPIStatus.APPROVED,
                confidence=0.98,
                computable=True,
            )
        ]
    )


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

        assert business_ontology is not None
        assert entity_blueprint is not None
        assert mart_plan is not None
        assert kpi_catalog is not None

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
                    expression="AVG(review.rating)",
                )
            ],
            relationships=[],
        )


# ==========================================================
# FAKE EVALUATION SERVICE
# ==========================================================


class FakeEvaluationService:

    def evaluate(self, metrics):

        from app.services.evaluation_service import (
            EvaluationService,
        )

        return EvaluationService().evaluate(
            metrics=metrics
        )


# ==========================================================
# BUILD INITIAL STATE
# ==========================================================


def make_state():

    return PlatformFactoryState(
        project_name="artifact_pipeline_test",
        current_stage=WorkflowStage.SEMANTIC,
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
        kpi_catalog=make_kpi_catalog(),
    )


# ==========================================================
# INTEGRATION TEST
# ==========================================================


def test_kpi_to_semantic_to_evaluation_to_product():

    state = make_state()
    # Evaluation scores the state evidence, not just the semantic-to-product
    # segment. Seed all prerequisite evidence for this focused downstream test.
    state.stage_results = [{"stage": "ingestion", "status": "passed"}]
    state.dmf_quality_results = [{"metric": "ROW_COUNT", "status": "success"}]
    state.validation_report = ValidationReport(
        overall_status=ValidationStatus.PASSED,
        checks=[ValidationCheck(
            check_name="fixture_model_validation",
            status=ValidationStatus.PASSED,
            message="Fixture is validated.",
            severity=ValidationSeverity.INFO,
        )],
        failed_checks=0,
    )
    state.kpi_execution_results = [KPIExecutionResult(
        kpi_name="average_review_rating",
        status=KPIExecutionStatus.SUCCESS,
        value=4.5,
        sql="SELECT AVG(RATING)",
        query_id="fixture-query",
    )]
    state.kpi_scoring_artifact = KPIScoringArtifact(
        shortlisted_kpis=["average_review_rating"],
        scores=[KPIScore(
            kpi_name="average_review_rating",
            business_relevance=1.0,
            decision_impact=1.0,
            actionability=1.0,
            interpretability=1.0,
            novelty=1.0,
            redundancy=0.0,
            analytical_coverage=1.0,
            overall_score=1.0,
            rationale="Passing fixture evidence.",
        )],
        selected_kpis=["average_review_rating"],
        selection_rationale="Passing fixture evidence.",
    )

    # ------------------------------------------------------
    # STEP 1
    # KPI Catalog already exists.
    # ------------------------------------------------------

    assert state.kpi_catalog is not None

    assert len(
        state.kpi_catalog.kpis
    ) == 1

    assert (
        state.kpi_catalog.kpis[0].status
        == KPIStatus.APPROVED
    )

    # ------------------------------------------------------
    # STEP 2
    # Semantic Agent consumes KPI Catalog.
    # ------------------------------------------------------

    semantic_agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = semantic_agent.run(state)

    assert state.semantic_model is not None

    assert (
        state.semantic_model.name
        == "review_analytics"
    )

    assert len(
        state.semantic_model.metrics
    ) == 1

    assert (
        state.semantic_model.metrics[0].name
        == "average_review_rating"
    )

    assert (
        state.current_stage
        == WorkflowStage.EVALUATION
    )

    # ------------------------------------------------------
    # STEP 3
    # Evaluation Agent evaluates the analytical platform. The fixture includes
    # one usable chart because a missing Visualization stage must fail release.
    # ------------------------------------------------------
    state.visualization_plan = VisualizationPlan(items=[VisualizationPlanItem(
        title="Average rating by category", visualization_type=VisualizationType.BAR,
        database="TEST_DB", schema_name="CURATED", table="REVIEW_FACT",
        x_column="CATEGORY", y_column="RATING", aggregation="avg",
        reason="Fixture chart validates the mandatory visualization gate.",
    )])
    state.visualization_execution_results = [VisualizationExecutionResult(
        title="Average rating by category", visualization_type=VisualizationType.BAR,
        status="success", quality_status="passed",
        rows=[{"DIMENSION": "A", "VALUE": 4.0}, {"DIMENSION": "B", "VALUE": 4.5}],
        sql="SELECT CATEGORY AS DIMENSION, AVG(RATING) AS VALUE FROM REVIEW_FACT GROUP BY 1",
        query_id="fixture-visualization-query",
    )]
    state.stage_results.append({"stage": "visualization", "status": "success", "planned": 1, "attempted": 1, "succeeded": 1})

    evaluation_agent = EvaluationAgent(
        evaluation_service=FakeEvaluationService()
    )

    state = evaluation_agent.run(state)

    assert state.evaluation_report is not None

    assert (
        state.evaluation_report.overall_score
        == 1.0
    )

    # Evaluation now hands control to the deployment
    # governance checkpoint at PRODUCT.
    assert (
        state.current_stage
        == WorkflowStage.PRODUCT
    )

    # ------------------------------------------------------
    # STEP 4
    # Product Agent consumes SemanticModel +
    # EvaluationReport.
    # ------------------------------------------------------

    product_agent = ProductAgent()

    state = product_agent.run(state)

    assert state.product_definition is not None

    assert (
        state.product_definition.name
        == "review_analytics"
    )

    assert (
        state.product_definition.semantic_model_name
        == "review_analytics"
    )

    assert (
        "average_review_rating"
        in state.product_definition.exposed_metrics
    )

    assert (
        state.product_definition.status
        == "ready"
    )

    assert (
        state.current_stage
        == WorkflowStage.GOVERNANCE
    )