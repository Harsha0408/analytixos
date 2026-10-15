from app.agents.modeling.modeling_agent import ModelingAgent
from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
)
from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class FakeModelingReasoner:

    def infer_entity_blueprint(
        self,
        source_profile,
        business_ontology,
    ):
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


def test_modeling_agent_name():
    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    assert agent.name == "modeling_agent"


def test_modeling_agent_creates_entity_blueprint():
    profile = SourceProfile(
        source_type="restaurant",
        tables=[
            TableProfile(
                name="restaurants",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="restaurant_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )

    ontology = BusinessOntology(
        concepts=[
            BusinessConcept(
                name="restaurant",
                description="Restaurant entity.",
                confidence=0.99,
            )
        ],
        processes=[
            BusinessProcess(
                name="restaurant_operation",
                description="Restaurant operation.",
                involved_entities=["restaurant"],
                confidence=0.90,
            )
        ],
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=profile,
        business_ontology=ontology,
    )

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    result = agent.run(state)

    assert result.entity_blueprint is not None
    assert len(result.entity_blueprint.entities) == 1
    assert (
        result.entity_blueprint.entities[0].name
        == "restaurant"
    )


def test_modeling_agent_requires_source_profile():
    state = PlatformFactoryState(
        project_name="test_project",
        business_ontology=None,
    )

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "source profile" in str(exc)


def test_modeling_agent_requires_business_ontology():
    profile = SourceProfile(
        source_type="restaurant",
        tables=[
            TableProfile(
                name="restaurants",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="restaurant_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=profile,
        business_ontology=None,
    )

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "business ontology" in str(exc)