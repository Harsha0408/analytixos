from app.agents.business.business_agent import BusinessAgent
from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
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


class FakeReasoner:
    def __init__(self, ontology):
        self.ontology = ontology
        self.received_profile = None

    def infer_business_ontology(self, source_profile):
        self.received_profile = source_profile
        return self.ontology


def valid_profile():
    return SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="name",
                        data_type="VARCHAR",
                        nullable=True,
                        null_count=1,
                    ),
                ],
            ),
        ],
    )


def valid_ontology():
    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="customer",
                description=(
                    "A business entity represented by customer data."
                ),
                confidence=0.91,
            )
        ],
        processes=[
            BusinessProcess(
                name="customer_activity",
                description=(
                    "Activity associated with customer records."
                ),
                involved_entities=["customer"],
                confidence=0.72,
            )
        ],
    )


def test_business_agent_name():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    assert agent.name == "business_agent"


def test_business_agent_requires_source_profile():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "SourceProfile" in str(exc)


def test_business_agent_calls_reasoner():
    reasoner = FakeReasoner(valid_ontology())

    agent = BusinessAgent(
        connection=None,
        reasoner=reasoner,
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=valid_profile(),
    )

    result = agent.run(state)

    assert reasoner.received_profile is state.source_profile


def test_business_agent_stores_ontology():
    ontology = valid_ontology()

    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(ontology),
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=valid_profile(),
    )

    result = agent.run(state)

    assert result.business_ontology is ontology


def test_business_agent_moves_to_modeling():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=valid_profile(),
    )

    result = agent.run(state)

    assert result.current_stage == WorkflowStage.MODELING


def test_business_agent_preserves_project_state():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=valid_profile(),
    )

    result = agent.run(state)

    assert result.project_name == "test_project"


def test_business_agent_accepts_unknown_domain():
    profile = SourceProfile(
        source_type="json",
        tables=[
            TableProfile(
                name="bookings",
                row_count=500,
                columns=[
                    ColumnProfile(
                        name="guest_ref",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="arrival",
                        data_type="DATE",
                        nullable=False,
                        null_count=0,
                    ),
                ],
            )
        ],
    )

    ontology = BusinessOntology(
        concepts=[
            BusinessConcept(
                name="booking",
                description=(
                    "A reservation represented by booking data."
                ),
                confidence=0.88,
            )
        ],
        processes=[
            BusinessProcess(
                name="reservation_activity",
                description=(
                    "Activity associated with a booking."
                ),
                involved_entities=["booking"],
                confidence=0.74,
            )
        ],
    )

    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(ontology),
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=profile,
    )

    result = agent.run(state)

    assert result.business_ontology.concepts[0].name == "booking"


def test_business_agent_does_not_contain_domain_rules():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    assert not hasattr(agent, "concept_rules")


def test_business_agent_returns_platform_state():
    agent = BusinessAgent(
        connection=None,
        reasoner=FakeReasoner(valid_ontology()),
    )

    state = PlatformFactoryState(
        project_name="test_project",
        source_profile=valid_profile(),
    )

    result = agent.run(state)

    assert isinstance(result, PlatformFactoryState)
