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

    def __init__(self):
        self.calls = 0
        self.received_source_profile = None
        self.received_business_ontology = None

    def infer_entity_blueprint(
        self,
        source_profile,
        business_ontology,
    ):
        self.calls += 1

        self.received_source_profile = (
            source_profile
        )

        self.received_business_ontology = (
            business_ontology
        )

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


def make_source_profile():

    return SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="reviews",
                row_count=3,
                columns=[
                    ColumnProfile(
                        name="review_id",
                        data_type="NUMBER",
                        nullable=False,
                        null_count=0,
                        distinct_count=3,
                    ),
                    ColumnProfile(
                        name="rating",
                        data_type="NUMBER",
                        nullable=True,
                        null_count=0,
                        distinct_count=3,
                        min_value="1",
                        max_value="5",
                        avg_value=4.67,
                    ),
                ],
            )
        ],
    )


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


def test_modeling_agent_requires_source_profile():

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    state = PlatformFactoryState(
        project_name="modeling_contract_test",
        business_ontology=make_business_ontology(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "source profile" in str(exc).lower()


def test_modeling_agent_requires_business_ontology():

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=FakeModelingReasoner(),
    )

    state = PlatformFactoryState(
        project_name="modeling_contract_test",
        source_profile=make_source_profile(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "business ontology" in str(exc).lower()


def test_modeling_agent_consumes_required_artifacts():

    reasoner = FakeModelingReasoner()

    agent = ModelingAgent(
        connection=None,
        modeling_reasoner=reasoner,
    )

    source_profile = make_source_profile()
    business_ontology = make_business_ontology()

    state = PlatformFactoryState(
        project_name="modeling_contract_test",
        source_profile=source_profile,
        business_ontology=business_ontology,
    )

    result = agent.run(state)

    assert reasoner.calls == 1

    assert (
        reasoner.received_source_profile
        is source_profile
    )

    assert (
        reasoner.received_business_ontology
        is business_ontology
    )

    assert result.entity_blueprint is not None

    assert (
        result.entity_blueprint.entities[0].name
        == "review"
    )

    assert (
        result.current_stage
        == WorkflowStage.VALIDATION
    )