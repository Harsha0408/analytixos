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

    def __init__(self):
        self.calls = 0
        self.received_blueprint = None
        self.received_validation_report = None

    def repair_entity_blueprint(
        self,
        source_profile,
        business_ontology,
        entity_blueprint,
        validation_report,
    ):
        self.calls += 1

        self.received_blueprint = (
            entity_blueprint
        )

        self.received_validation_report = (
            validation_report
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


def make_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["bad_key"],
                confidence=0.50,
            )
        ],
        relationships=[],
    )


def make_failed_validation_report():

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


def test_repair_agent_requires_validation_report():

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    state = PlatformFactoryState(
        project_name="repair_contract_test",
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_blueprint(),
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "validation report" in str(exc).lower()


def test_repair_agent_requires_failed_validation():

    agent = RepairAgent(
        connection=None,
        repair_reasoner=FakeRepairReasoner(),
    )

    passed_report = ValidationReport(
        overall_status=ValidationStatus.PASSED,
        checks=[
            ValidationCheck(
                check_name="test",
                status=ValidationStatus.PASSED,
                message="Passed.",
                severity=ValidationSeverity.INFO,
            )
        ],
        failed_checks=0,
    )

    state = PlatformFactoryState(
        project_name="repair_contract_test",
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_blueprint(),
        validation_report=passed_report,
    )

    try:
        agent.run(state)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "validation passed" in str(exc).lower()


def test_repair_agent_consumes_validation_failure():

    reasoner = FakeRepairReasoner()

    agent = RepairAgent(
        connection=None,
        repair_reasoner=reasoner,
    )

    source_profile = make_source_profile()
    business_ontology = make_business_ontology()
    blueprint = make_blueprint()
    validation_report = (
        make_failed_validation_report()
    )

    state = PlatformFactoryState(
        project_name="repair_contract_test",
        source_profile=source_profile,
        business_ontology=business_ontology,
        entity_blueprint=blueprint,
        validation_report=validation_report,
    )

    result = agent.run(state)

    assert reasoner.calls == 1

    assert (
        reasoner.received_blueprint
        is blueprint
    )

    assert (
        reasoner.received_validation_report
        is validation_report
    )

    assert result.entity_blueprint is not None

    assert (
        result.entity_blueprint.entities[0].primary_keys
        == ["review_id"]
    )

    assert result.retry_count == 1

    assert (
        result.current_stage
        == WorkflowStage.VALIDATION
    )