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


class FakeBusinessReasoner:

    def __init__(self):
        self.calls = 0
        self.received_source_profile = None

    def infer_business_ontology(
        self,
        source_profile,
    ):
        self.calls += 1

        self.received_source_profile = (
            source_profile
        )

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


def test_business_agent_requires_source_profile():

    agent = BusinessAgent(
        connection=None,
        reasoner=FakeBusinessReasoner(),
    )

    state = PlatformFactoryState(
        project_name="business_contract_test",
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "SourceProfile" in str(exc)


def test_business_agent_consumes_source_profile():

    reasoner = FakeBusinessReasoner()

    agent = BusinessAgent(
        connection=None,
        reasoner=reasoner,
    )

    source_profile = make_source_profile()

    state = PlatformFactoryState(
        project_name="business_contract_test",
        source_profile=source_profile,
    )

    result = agent.run(state)

    assert reasoner.calls == 1

    assert (
        reasoner.received_source_profile
        is source_profile
    )

    assert result.business_ontology is not None

    assert (
        result.business_ontology.concepts[0].name
        == "review"
    )

    assert (
        result.current_stage
        == WorkflowStage.MODELING
    )