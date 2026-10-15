import pytest

from app.agents.repair.repair_agent import RepairAgent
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
from app.artifacts.validation_report import (
    ValidationCheck,
    ValidationReport,
    ValidationSeverity,
    ValidationStatus,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class FakeRepairReasoner:

    def repair_entity_blueprint(
        self,
        source_profile,
        business_ontology,
        entity_blueprint,
        validation_report,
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


def profile():
    return SourceProfile(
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


def ontology():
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
                name="restaurant_operation",
                description="Restaurant operation.",
                involved_entities=["restaurant"],
                confidence=0.90,
            )
        ],
    )


def blueprint():
    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["wrong_id"],
                confidence=0.90,
            )
        ],
        relationships=[],
    )


def failed_validation():
    return ValidationReport(
        overall_status=ValidationStatus.FAILED,
        checks=[
            ValidationCheck(
                check_name="primary_key_validation",
                status=ValidationStatus.FAILED,
                message="Invalid primary key.",
                severity=ValidationSeverity.ERROR,
            )
        ],
        failed_checks=1,
    )


def valid_state():
    return PlatformFactoryState(
        project_name="test_project",
        source_profile=profile(),
        business_ontology=ontology(),
        entity_blueprint=blueprint(),
        validation_report=failed_validation(),
    )


def test_repair_agent_name():

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    assert agent.name == "repair_agent"


def test_repair_agent_repairs_blueprint():

    state = valid_state()

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    result = agent.run(state)

    assert result.entity_blueprint is not None

    assert (
        result.entity_blueprint
        .entities[0]
        .primary_keys
        == ["restaurant_id"]
    )


def test_repair_agent_increments_retry_count():

    state = valid_state()

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    result = agent.run(state)

    assert result.retry_count == 1


def test_repair_agent_returns_to_validation():

    state = valid_state()

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    result = agent.run(state)

    assert (
        result.current_stage
        == WorkflowStage.VALIDATION
    )


def test_repair_agent_requires_validation_report():

    state = valid_state()
    state.validation_report = None

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    with pytest.raises(ValueError):

        agent.run(state)


def test_repair_agent_requires_failed_validation():

    state = valid_state()

    state.validation_report = ValidationReport(
        overall_status=ValidationStatus.PASSED,
        checks=[
            ValidationCheck(
                check_name="valid",
                status=ValidationStatus.PASSED,
                message="Everything passed.",
                severity=ValidationSeverity.INFO,
            )
        ],
        failed_checks=0,
    )

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    with pytest.raises(ValueError):

        agent.run(state)


def test_repair_agent_stops_after_max_retries():

    state = valid_state()

    state.retry_count = 3
    state.max_retries = 3

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    result = agent.run(state)

    assert result.retry_count == 3

    assert (
        "Maximum repair retries exceeded"
        in result.errors
    )