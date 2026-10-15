from app.agents.validation.validation_agent import (
    ValidationAgent,
)
from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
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
)


def source_profile():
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
                    ),
                    ColumnProfile(
                        name="name",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    ),
                ],
            ),
            TableProfile(
                name="reservations",
                row_count=500,
                columns=[
                    ColumnProfile(
                        name="reservation_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="restaurant_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    ),
                ],
            ),
        ],
    )


def business_ontology():
    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="restaurant",
                description="Restaurant business entity.",
                confidence=0.99,
            ),
            BusinessConcept(
                name="reservation",
                description="Restaurant reservation.",
                confidence=0.98,
            ),
        ],
        processes=[
            BusinessProcess(
                name="reservation_booking",
                description="Reservation booking process.",
                involved_entities=[
                    "restaurant",
                    "reservation",
                ],
                confidence=0.97,
            )
        ],
    )


def valid_blueprint():
    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["restaurant_id"],
                confidence=0.99,
            ),
            EntityDefinition(
                name="reservation",
                source_table="reservations",
                entity_type="reservation",
                primary_keys=["reservation_id"],
                confidence=0.98,
            ),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="restaurant",
                target_entity="reservation",
                relationship_type=RelationshipType.ONE_TO_MANY,
                confidence=0.96,
            )
        ],
    )


def build_state(
    blueprint=None,
):
    return PlatformFactoryState(
        project_name="test_project",
        source_profile=source_profile(),
        business_ontology=business_ontology(),
        entity_blueprint=(
            blueprint or valid_blueprint()
        ),
    )


def test_validation_agent_name():
    agent = ValidationAgent()

    assert agent.name == "validation_agent"


def test_valid_blueprint_passes():
    agent = ValidationAgent()

    state = build_state()

    result = agent.run(state)

    assert result.validation_report is not None

    assert (
        result.validation_report.overall_status
        == ValidationStatus.PASSED
    )

    assert (
        result.validation_report.failed_checks == 0
    )


def test_missing_source_table_fails():
    blueprint = valid_blueprint()

    blueprint.entities[0].source_table = (
        "unknown_table"
    )

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )

    assert (
        result.validation_report.failed_checks
        >= 1
    )


def test_missing_primary_key_fails():
    blueprint = valid_blueprint()

    blueprint.entities[0].primary_keys = [
        "does_not_exist"
    ]

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )


def test_relationship_with_unknown_entity_fails():
    blueprint = valid_blueprint()

    blueprint.relationships[0].target_entity = (
        "unknown_entity"
    )

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )


def test_duplicate_entities_fail():
    blueprint = valid_blueprint()

    blueprint.entities.append(
        EntityDefinition(
            name="restaurant",
            source_table="restaurants",
            entity_type="restaurant",
            primary_keys=["restaurant_id"],
            confidence=0.80,
        )
    )

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )


def test_duplicate_relationships_fail():
    blueprint = valid_blueprint()

    blueprint.relationships.append(
        blueprint.relationships[0].model_copy()
    )

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    assert (
        result.validation_report.overall_status
        == ValidationStatus.FAILED
    )


def test_all_checks_are_recorded():
    agent = ValidationAgent()

    result = agent.run(
        build_state()
    )

    assert len(
        result.validation_report.checks
    ) == 7


def test_failed_checks_are_counted():
    blueprint = valid_blueprint()

    blueprint.entities[0].source_table = (
        "missing_table"
    )

    agent = ValidationAgent()

    result = agent.run(
        build_state(blueprint)
    )

    failed = [
        check
        for check
        in result.validation_report.checks
        if check.status == ValidationStatus.FAILED
    ]

    assert (
        result.validation_report.failed_checks
        == len(failed)
    )


def test_relationship_source_evidence_supported():
    state = build_state()

    check = (
        ValidationAgent()
        ._check_relationship_source_evidence(
            state
        )
    )

    assert (
        check.status
        == ValidationStatus.PASSED
    )


def test_relationship_source_evidence_missing_fk():
    state = build_state()

    reservations_table = next(
        table
        for table in state.source_profile.tables
        if table.name == "reservations"
    )

    reservations_table.columns = [
        column
        for column in reservations_table.columns
        if column.name != "restaurant_id"
    ]

    check = (
        ValidationAgent()
        ._check_relationship_source_evidence(
            state
        )
    )

    # Missing a potential FK makes this conceptual edge non-executable, but it
    # should not invalidate unrelated source tables or independently usable KPIs.
    assert check.status == ValidationStatus.PASSED
    assert "excluded" in check.message.lower()