from app.agents.semantic.semantic_agent import (
    SemanticAgent,
)
from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
)
from app.artifacts.kpi_catalog import (
    KPICatalog,
    KPIDefinition,
    KPIStatus,
)
from app.artifacts.kpi_capability import (
    KPICapability,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.artifacts.semantic_model import (
    SemanticModel,
    SemanticEntity,
    SemanticDimension,
    SemanticMetric,
    SemanticRelationship,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class FakeSemanticReasoner:

    def infer_semantic_model(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
        kpi_catalog,
    ):

        return SemanticModel(
            name="test_semantic_model",
            description="Test semantic model.",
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
                    name="average_rating",
                    description="Average review rating.",
                    expression="AVG(review.rating)",
                )
            ],
            relationships=[],
        )


def business_ontology():

    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="restaurant",
                description="Restaurant entity.",
                confidence=0.99,
            )
        ],
        processes=[
            BusinessProcess(
                name="review",
                description="Customer review process.",
                involved_entities=[
                    "restaurant"
                ],
                confidence=0.95,
            )
        ],
    )


def entity_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["restaurant_id"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="restaurant",
                object_type=MartObjectType.TABLE,
                source_table="restaurants",
                columns=[
                    MartColumn(
                        name="restaurant_id",
                        source_column="restaurant_id",
                        data_type="NUMBER",
                        nullable=False,
                    )
                ],
                primary_keys=[
                    "restaurant_id"
                ],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def kpi_catalog():

    return KPICatalog(
        kpis=[
            KPIDefinition(
                name="average_rating",
                description="Average review rating.",
                formula="AVG(review.rating)",
                required_fields=[
                    "review.rating"
                ],
                capability=KPICapability.AVG,
                status=KPIStatus.APPROVED,
                confidence=0.95,
                computable=True,
            )
        ]
    )


def make_state():

    return PlatformFactoryState(
        project_name="test_project",
        current_stage=WorkflowStage.SEMANTIC,
        business_ontology=business_ontology(),
        entity_blueprint=entity_blueprint(),
        mart_plan=mart_plan(),
        kpi_catalog=kpi_catalog(),
    )


def test_semantic_agent_produces_semantic_model():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()

    result = agent.run(state)

    assert result.semantic_model is not None

    assert (
        result.semantic_model.name
        == "test_semantic_model"
    )


def test_semantic_agent_updates_workflow_stage():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()

    result = agent.run(state)

    assert (
        result.current_stage
        == WorkflowStage.EVALUATION
    )


def test_semantic_agent_requires_business_ontology():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()
    state.business_ontology = None

    try:
        agent.run(state)
        assert False
    except ValueError as exc:
        assert "business ontology" in str(exc)


def test_semantic_agent_requires_entity_blueprint():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()
    state.entity_blueprint = None

    try:
        agent.run(state)
        assert False
    except ValueError as exc:
        assert "entity blueprint" in str(exc)


def test_semantic_agent_requires_mart_plan():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()
    state.mart_plan = None

    try:
        agent.run(state)
        assert False
    except ValueError as exc:
        assert "mart plan" in str(exc)


def test_semantic_agent_requires_kpi_catalog():

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=FakeSemanticReasoner(),
    )

    state = make_state()
    state.kpi_catalog = None

    try:
        agent.run(state)
        assert False
    except ValueError as exc:
        assert "KPI catalog" in str(exc)


def test_semantic_agent_uses_reasoner():

    class RecordingReasoner:

        def __init__(self):
            self.called = False
            self.arguments = None

        def infer_semantic_model(
            self,
            business_ontology,
            entity_blueprint,
            mart_plan,
            kpi_catalog,
        ):

            self.called = True

            self.arguments = (
                business_ontology,
                entity_blueprint,
                mart_plan,
                kpi_catalog,
            )

            return SemanticModel(
                name="recorded_model",
                description="Recorded model.",
                entities=[
                    SemanticEntity(
                        name="restaurant",
                        table="restaurant",
                        dimensions=[],
                    )
                ],
                metrics=[
                    SemanticMetric(
                        name="metric",
                        description="Test metric.",
                        expression="COUNT(*)",
                    )
                ],
                relationships=[],
            )

    reasoner = RecordingReasoner()

    agent = SemanticAgent(
        connection=None,
        semantic_reasoner=reasoner,
    )

    state = make_state()

    result = agent.run(state)

    assert reasoner.called is True

    assert (
        reasoner.arguments[0]
        is state.business_ontology
    )

    assert (
        reasoner.arguments[1]
        is state.entity_blueprint
    )

    assert (
        reasoner.arguments[2]
        is state.mart_plan
    )

    assert (
        reasoner.arguments[3]
        is state.kpi_catalog
    )

    assert (
        result.semantic_model.name
        == "recorded_model"
    )