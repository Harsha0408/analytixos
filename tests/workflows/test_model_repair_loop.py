from app.agents.repair.repair_agent import RepairAgent
from app.agents.validation.validation_agent import ValidationAgent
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


class FakeRepairReasoner:
    """
    Simulates Cortex correcting the blueprint after
    deterministic validation identifies the problem.
    """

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
            )
        ],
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
                name="restaurant_operation",
                description="Restaurant operation.",
                involved_entities=["restaurant"],
                confidence=0.90,
            )
        ],
    )


def broken_blueprint():
    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="restaurant",
                source_table="restaurants",
                entity_type="restaurant",
                primary_keys=["does_not_exist"],
                confidence=0.90,
            )
        ],
        relationships=[],
    )


def build_state():
    return PlatformFactoryState(
        project_name="model_repair_loop_test",
        source_profile=source_profile(),
        business_ontology=business_ontology(),
        entity_blueprint=broken_blueprint(),
        max_retries=3,
    )


def test_failed_validation_triggers_repair_then_passes():
    state = build_state()

    validator = ValidationAgent()

    repairer = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    # --------------------------------------------------
    # STEP 1: Validate the intentionally broken model
    # --------------------------------------------------

    state = validator.run(state)

    assert (
        state.validation_report.overall_status.value
        == "failed"
    )

    assert state.validation_report.failed_checks >= 1

    # --------------------------------------------------
    # STEP 2: Repair using the validation feedback
    # --------------------------------------------------

    state = repairer.run(state)

    assert state.retry_count == 1

    assert (
        state.current_stage
        == WorkflowStage.VALIDATION
    )

    assert (
        state.entity_blueprint.entities[0].primary_keys
        == ["restaurant_id"]
    )

    # --------------------------------------------------
    # STEP 3: Validate the repaired model AGAIN
    # --------------------------------------------------

    state = validator.run(state)

    assert (
        state.validation_report.overall_status.value
        == "passed"
    )

    assert state.validation_report.failed_checks == 0

    assert (
        state.current_stage
        == WorkflowStage.MART
    )


def test_repair_loop_preserves_retry_count():
    state = build_state()

    validator = ValidationAgent()

    repairer = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    state = validator.run(state)

    assert state.retry_count == 0

    state = repairer.run(state)

    assert state.retry_count == 1

    state = validator.run(state)

    assert state.retry_count == 1


def test_repair_loop_replaces_invalid_blueprint():
    state = build_state()

    validator = ValidationAgent()

    repairer = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    original_key = (
        state.entity_blueprint
        .entities[0]
        .primary_keys[0]
    )

    assert original_key == "does_not_exist"

    state = validator.run(state)
    state = repairer.run(state)

    repaired_key = (
        state.entity_blueprint
        .entities[0]
        .primary_keys[0]
    )

    assert repaired_key == "restaurant_id"

    assert repaired_key != original_key
