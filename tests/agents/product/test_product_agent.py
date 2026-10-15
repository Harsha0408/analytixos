import pytest

from app.agents.product.product_agent import (
    ProductAgent,
)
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
from app.artifacts.product_definition import (
    ProductType,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


def semantic_model():

    return SemanticModel(
        name="restaurant_analytics",
        description=(
            "Restaurant analytical semantic model."
        ),
        entities=[
            SemanticEntity(
                name="restaurant",
                table="restaurant",
                dimensions=[
                    SemanticDimension(
                        name="restaurant_id",
                        column="restaurant_id",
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
            ),
            SemanticMetric(
                name="review_volume",
                description=(
                    "Number of customer reviews."
                ),
                expression=(
                    "COUNT(review.review_id)"
                ),
            ),
        ],
        relationships=[],
    )


def passed_evaluation():

    return EvaluationReport(
        overall_score=0.95,
        evaluation_status=EvaluationStatus.PASSED,
        metrics=[
            EvaluationMetric(
                metric_name="kpi_coverage",
                score=0.95,
                threshold=0.80,
                status=EvaluationStatus.PASSED,
            )
        ],
    )


def failed_evaluation():

    return EvaluationReport(
        overall_score=0.60,
        evaluation_status=EvaluationStatus.FAILED,
        metrics=[
            EvaluationMetric(
                metric_name="kpi_coverage",
                score=0.60,
                threshold=0.80,
                status=EvaluationStatus.FAILED,
            )
        ],
    )


def make_state():

    return PlatformFactoryState(
        project_name="test_project",
        current_stage=WorkflowStage.PRODUCT,
        semantic_model=semantic_model(),
        evaluation_report=passed_evaluation(),
    )


def test_product_agent_creates_product_definition():

    agent = ProductAgent()

    state = make_state()

    result = agent.run(state)

    assert result.product_definition is not None

    assert (
        result.product_definition.name
        == "restaurant_analytics"
    )

    assert (
        result.product_definition.product_type
        == ProductType.DASHBOARD
    )

    assert (
        result.product_definition.status
        == "ready"
    )


def test_product_agent_exposes_semantic_metrics():

    agent = ProductAgent()

    state = make_state()

    result = agent.run(state)

    assert (
        result.product_definition.exposed_metrics
        == [
            "average_review_rating",
            "review_volume",
        ]
    )


def test_product_agent_uses_semantic_model_name():

    agent = ProductAgent()

    state = make_state()

    result = agent.run(state)

    assert (
        result.product_definition.semantic_model_name
        == "restaurant_analytics"
    )


def test_product_agent_updates_workflow_stage():

    agent = ProductAgent()

    state = make_state()

    result = agent.run(state)

    assert (
        result.current_stage
        == WorkflowStage.GOVERNANCE
    )


def test_product_agent_requires_semantic_model():

    agent = ProductAgent()

    state = make_state()
    state.semantic_model = None

    with pytest.raises(ValueError) as exc:

        agent.run(state)

    assert (
        "semantic model"
        in str(exc.value)
    )


def test_product_agent_requires_evaluation_report():

    agent = ProductAgent()

    state = make_state()
    state.evaluation_report = None

    with pytest.raises(ValueError) as exc:

        agent.run(state)

    assert (
        "evaluation report"
        in str(exc.value)
    )


def test_product_agent_rejects_failed_evaluation():

    agent = ProductAgent()

    state = make_state()
    state.evaluation_report = failed_evaluation()

    with pytest.raises(ValueError) as exc:

        agent.run(state)

    assert (
        "passed evaluation report"
        in str(exc.value)
    )


def test_product_agent_requires_metrics():

    agent = ProductAgent()

    state = make_state()

    state.semantic_model.metrics = []

    with pytest.raises(ValueError) as exc:

        agent.run(state)

    assert (
        "semantic metric"
        in str(exc.value)
    )