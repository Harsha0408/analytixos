import pytest

from app.agents.mart.mart_agent import MartAgent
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
from app.artifacts.analytics import RelationshipCandidate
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
                        data_type="NUMBER",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="name",
                        data_type="TEXT",
                        nullable=True,
                        null_count=0,
                    ),
                ],
            ),
            TableProfile(
                name="reviews",
                row_count=500,
                columns=[
                    ColumnProfile(
                        name="review_id",
                        data_type="NUMBER",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="restaurant_id",
                        data_type="NUMBER",
                        nullable=False,
                        null_count=0,
                    ),
                    ColumnProfile(
                        name="rating",
                        data_type="NUMBER",
                        nullable=True,
                        null_count=0,
                    ),
                ],
            ),
        ],
        relationship_candidates=[
            RelationshipCandidate(
                left_table="restaurants", left_column="restaurant_id",
                right_table="reviews", right_column="restaurant_id",
                confidence=0.99, overlap_rate=1.0, cardinality="one_to_many", validated=True,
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
            ),
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=["review_id"],
                confidence=0.98,
            ),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="restaurant",
                target_entity="review",
                relationship_type=(
                    RelationshipType.ONE_TO_MANY
                ),
                confidence=0.97,
            )
        ],
    )


def validation_report(
    status=ValidationStatus.PASSED,
):
    return ValidationReport(
        overall_status=status,
        checks=[
            ValidationCheck(
                check_name="model_validation",
                status=status,
                message="Validation completed.",
                severity=(
                    ValidationSeverity.INFO
                    if status
                    == ValidationStatus.PASSED
                    else ValidationSeverity.ERROR
                ),
            )
        ],
        failed_checks=(
            0
            if status == ValidationStatus.PASSED
            else 1
        ),
    )


def build_state(
    validation_status=ValidationStatus.PASSED,
):
    return PlatformFactoryState(
        project_name="restaurant_project",
        source_profile=source_profile(),
        entity_blueprint=entity_blueprint(),
        validation_report=validation_report(
            validation_status
        ),
    )


def test_mart_agent_name():
    agent = MartAgent()

    assert agent.name == "mart_agent"


def test_valid_blueprint_creates_mart_plan():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    assert result.mart_plan is not None
    assert result.mart_plan.schema_name == "CURATED"


def test_mart_objects_created():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    assert len(
        result.mart_plan.objects
    ) == 2


def test_restaurant_object_created():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    restaurant = next(
        obj
        for obj in result.mart_plan.objects
        if obj.name == "restaurant"
    )

    assert (
        restaurant.source_table
        == "restaurants"
    )

    assert restaurant.primary_keys == [
        "restaurant_id"
    ]


def test_source_columns_are_preserved():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    restaurant = next(
        obj
        for obj in result.mart_plan.objects
        if obj.name == "restaurant"
    )

    column_names = [
        column.name
        for column in restaurant.columns
    ]

    assert column_names == [
        "restaurant_id",
        "name",
    ]


def test_relationship_created():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    assert len(
        result.mart_plan.relationships
    ) == 1

    relationship = (
        result.mart_plan.relationships[0]
    )

    assert (
        relationship.source_object
        == "restaurant"
    )

    assert (
        relationship.target_object
        == "review"
    )

    assert (
        relationship.relationship_type
        == "one_to_many"
    )


def test_relationship_keys_inferred():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    relationship = (
        result.mart_plan.relationships[0]
    )

    assert relationship.source_key == [
        "restaurant_id"
    ]

    assert relationship.target_key == [
        "restaurant_id"
    ]


def test_stage_moves_to_ai():
    agent = MartAgent()

    result = agent.run(
        build_state()
    )

    assert (
        result.current_stage
        == WorkflowStage.MART_EXECUTION
    )


def test_missing_source_profile_rejected():
    agent = MartAgent()

    state = build_state()
    state.source_profile = None

    with pytest.raises(ValueError):
        agent.run(state)


def test_missing_entity_blueprint_rejected():
    agent = MartAgent()

    state = build_state()
    state.entity_blueprint = None

    with pytest.raises(ValueError):
        agent.run(state)


def test_missing_validation_report_rejected():
    agent = MartAgent()

    state = build_state()
    state.validation_report = None

    with pytest.raises(ValueError):
        agent.run(state)


def test_failed_validation_rejected():
    agent = MartAgent()

    state = build_state(
        ValidationStatus.FAILED
    )

    with pytest.raises(ValueError):
        agent.run(state)


def test_missing_relationship_target_key_rejected():
    agent = MartAgent()

    state = build_state()

    reviews = next(
        table
        for table in state.source_profile.tables
        if table.name == "reviews"
    )

    reviews.columns = [
        column
        for column in reviews.columns
        if column.name != "restaurant_id"
    ]

    result = agent.run(state)
    assert result.mart_plan.relationships == []
    assert any(item.get("status") == "excluded" for item in result.mart_plan.relationship_diagnostics)


def test_mart_agent_uses_explicit_relationship_keys():
    state = build_state()
    relationship = state.entity_blueprint.relationships[0]
    relationship.source_key = ["restaurant_id"]
    relationship.target_key = ["restaurant_ref"]

    reviews = next(
        table for table in state.source_profile.tables
        if table.name == "reviews"
    )
    reviews.columns.append(
        type(reviews.columns[0])(
            name="restaurant_ref",
            data_type="NUMBER",
            nullable=False,
            null_count=0,
        )
    )
    state.source_profile.relationship_candidates.append(
        RelationshipCandidate(
            left_table="restaurants", left_column="restaurant_id",
            right_table="reviews", right_column="restaurant_ref",
            confidence=0.97, overlap_rate=1.0, cardinality="one_to_many", validated=True,
        )
    )

    result = MartAgent().run(state)
    mart_relationship = result.mart_plan.relationships[0]

    assert mart_relationship.source_key == ["restaurant_id"]
    assert mart_relationship.target_key == ["restaurant_ref"]


def test_production_analytical_model_does_not_duplicate_same_source_relation():
    from app.artifacts.analytical_model import AnalyticalModelPlan, ModelRole, ModelTable, AnalyticalModelType
    from app.artifacts.source_profile import SourceProfile, TableProfile, ColumnProfile
    from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition, RelationshipDefinition, RelationshipType
    from app.artifacts.validation_report import ValidationReport, ValidationCheck, ValidationSeverity, ValidationStatus
    from app.state.platform_state import PlatformFactoryState

    profile = SourceProfile(
        source_type="csv",
        tables=[TableProfile(
            name="events", row_count=3,
            columns=[
                ColumnProfile(name="EVENT_ID", data_type="object", nullable=False, null_count=0, distinct_count=3),
                ColumnProfile(name="CUSTOMER_ID", data_type="object", nullable=False, null_count=0, distinct_count=2),
                ColumnProfile(name="CHANNEL", data_type="object", nullable=False, null_count=0, distinct_count=2),
                ColumnProfile(name="AMOUNT", data_type="int64", nullable=False, null_count=0, distinct_count=3),
            ],
        )],
    )
    blueprint = EntityBlueprint(
        entities=[
            EntityDefinition(name="Event", source_table="events", entity_type="event", primary_keys=["EVENT_ID"], confidence=.9),
            EntityDefinition(name="Customer", source_table="events", entity_type="customer", primary_keys=["CUSTOMER_ID"], confidence=.8),
            EntityDefinition(name="Channel", source_table="events", entity_type="channel", primary_keys=["CHANNEL"], confidence=.8),
        ],
        relationships=[
            RelationshipDefinition(source_entity="Customer", target_entity="Event", relationship_type=RelationshipType.ONE_TO_MANY, source_key=["CUSTOMER_ID"], target_key=["CUSTOMER_ID"], confidence=.9),
        ],
    )
    model = AnalyticalModelPlan(
        model_type=AnalyticalModelType.SEPARATE,
        tables=[
            ModelTable(logical_name="Event", source_table="events", role=ModelRole.FACT, grain="one row per event", confidence=.9),
            ModelTable(logical_name="Customer", source_table="events", role=ModelRole.DIMENSION, grain="one row per customer", confidence=.8),
            ModelTable(logical_name="Channel", source_table="events", role=ModelRole.DIMENSION, grain="one row per channel", confidence=.8),
        ], rationale="single source", confidence=.85, relationship_count=1,
    )
    state = PlatformFactoryState(
        project_name="p",
        source_profile=profile,
        entity_blueprint=blueprint,
        analytical_model_plan=model,
        validation_report=ValidationReport(
            overall_status=ValidationStatus.PASSED,
            checks=[ValidationCheck(check_name="ok", status=ValidationStatus.PASSED, message="ok", severity=ValidationSeverity.INFO)],
            failed_checks=0,
        ),
    )
    state.data_scope = type("Scope", (), {"project_id": "P"})()
    result = MartAgent().run(state)
    assert len(result.mart_plan.objects) == 1
    assert set(result.mart_plan.objects[0].logical_aliases) == {"Customer", "Channel"}
    assert result.mart_plan.relationships == []


def test_mart_agent_uses_configured_curated_schema(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_CURATED_SCHEMA", "ANALYTICS_OUTPUT")
    state = build_state()
    result = MartAgent().run(state)
    assert result.mart_plan.schema_name == "ANALYTICS_OUTPUT"


def test_mart_agent_rejects_invalid_configured_schema(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_CURATED_SCHEMA", 'CURATED; DROP SCHEMA')
    with pytest.raises(ValueError, match="Invalid curated schema identifier"):
        MartAgent()


def test_mart_agent_excludes_name_only_relationship_without_value_evidence():
    state = build_state()
    state.source_profile.relationship_candidates = []
    result = MartAgent().run(state)
    assert result.mart_plan.relationships == []
    assert any(item.get("status") == "excluded" for item in result.mart_plan.relationship_diagnostics)
