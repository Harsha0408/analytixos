from app.agents.validation.validation_agent import (
    ValidationAgent,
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

from app.artifacts.validation_report import (
    ValidationStatus,
)

from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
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


def make_valid_blueprint():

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


def make_invalid_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["does_not_exist"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


def test_validation_agent_requires_source_profile():

    agent = ValidationAgent()

    state = PlatformFactoryState(
        project_name="validation_contract_test",
        entity_blueprint=make_valid_blueprint(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "source profile" in str(exc).lower()


def test_validation_agent_requires_entity_blueprint():

    agent = ValidationAgent()

    state = PlatformFactoryState(
        project_name="validation_contract_test",
        source_profile=make_source_profile(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "entity blueprint" in str(exc).lower()


def test_validation_agent_accepts_valid_blueprint():

    agent = ValidationAgent()

    state = PlatformFactoryState(
        project_name="validation_contract_test",
        source_profile=make_source_profile(),
        entity_blueprint=make_valid_blueprint(),
    )

    result = agent.run(state)

    assert result.validation_report is not None

    assert (
        result.validation_report.overall_status
        == ValidationStatus.PASSED
    )

    assert (
        result.validation_report.failed_checks
        == 0
    )

    assert (
        result.current_stage
        == WorkflowStage.MART
    )


def test_validation_agent_rejects_invalid_primary_key():

    agent = ValidationAgent()

    state = PlatformFactoryState(
        project_name="validation_contract_test",
        source_profile=make_source_profile(),
        entity_blueprint=make_invalid_blueprint(),
    )

    result = agent.run(state)

    assert result.validation_report is not None

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )

    assert (
        result.validation_report.failed_checks
        > 0
    )

    assert (
        result.current_stage
        == WorkflowStage.REPAIR
    )