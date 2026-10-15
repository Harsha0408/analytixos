import json

import pytest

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
from app.services.cortex.cortex_repair_reasoner import (
    CortexRepairReasoner,
)


# ==========================================================
# FAKE SNOWFLAKE CURSOR
# ==========================================================


class FakeCursor:

    def __init__(self, response):
        self.response = response
        self.executed_sql = None
        self.executed_params = None
        self.closed = False

    def execute(self, sql, params):
        self.executed_sql = sql
        self.executed_params = params

    def fetchone(self):
        return (self.response,)

    def close(self):
        self.closed = True


class FakeConnection:

    def __init__(self, response):
        self.cursor_instance = FakeCursor(
            response
        )

    def cursor(self):
        return self.cursor_instance


# ==========================================================
# SOURCE PROFILE
# ==========================================================


def make_source_profile():

    return SourceProfile(
        source_type="snowflake",
        tables=[
            TableProfile(
                name="reviews",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="review_id",
                        data_type="NUMBER",
                        nullable=False,
                        null_count=0,
                        distinct_count=100,
                    ),
                    ColumnProfile(
                        name="rating",
                        data_type="NUMBER",
                        nullable=True,
                        null_count=2,
                        distinct_count=5,
                    ),
                ],
            )
        ],
    )


# ==========================================================
# BUSINESS ONTOLOGY
# ==========================================================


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
                description=(
                    "Customer submits a review."
                ),
                involved_entities=[
                    "review"
                ],
                confidence=0.95,
            )
        ],
    )


# ==========================================================
# CURRENT ENTITY BLUEPRINT
# ==========================================================


def make_entity_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="customer_review",
                primary_keys=[
                    "review_id"
                ],
                confidence=0.99,
            )
        ],
        relationships=[],
    )


# ==========================================================
# VALIDATION FAILURE
# ==========================================================


def make_validation_report():

    return ValidationReport(
        overall_status=ValidationStatus.FAILED,
        checks=[
            ValidationCheck(
                check_name="primary_key_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Primary-key column was not found."
                ),
                severity=ValidationSeverity.ERROR,
            )
        ],
        failed_checks=1,
    )


# ==========================================================
# VALID CORTEX RESPONSE
# ==========================================================


def make_repair_response():

    return {
        "structured_output": [
            {
                "raw_message": {
                    "entities": [
                        {
                            "name": "review",
                            "source_table": "reviews",
                            "entity_type": "customer_review",
                            "primary_keys": [
                                "review_id"
                            ],
                            "confidence": 0.99,
                        }
                    ],
                    "relationships": [],
                },
                "type": "json",
            }
        ],
        "usage": {
            "prompt_tokens": 300,
            "completion_tokens": 100,
        },
    }


# ==========================================================
# VALID RESPONSE
# ==========================================================


def test_repair_reasoner_returns_entity_blueprint():

    connection = FakeConnection(
        make_repair_response()
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    result = (
        reasoner.repair_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            validation_report=make_validation_report(),
        )
    )

    assert isinstance(
        result,
        EntityBlueprint,
    )

    assert len(
        result.entities
    ) == 1

    entity = result.entities[0]

    assert entity.name == "review"

    assert (
        entity.source_table
        == "reviews"
    )

    assert (
        entity.primary_keys
        == ["review_id"]
    )

    assert (
        entity.entity_type
        == "customer_review"
    )

    assert (
        result.relationships
        == []
    )


# ==========================================================
# CORTEX EXECUTION CONTRACT
# ==========================================================


def test_repair_reasoner_executes_ai_complete():

    connection = FakeConnection(
        make_repair_response()
    )

    reasoner = CortexRepairReasoner(
        connection=connection,
        model="test-model",
    )

    reasoner.repair_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        validation_report=make_validation_report(),
    )

    cursor = connection.cursor_instance

    assert cursor.executed_sql is not None

    assert (
        "AI_COMPLETE"
        in cursor.executed_sql
    )

    assert (
        cursor.executed_params
        is not None
    )

    assert (
        cursor.executed_params[0]
        == "test-model"
    )


# ==========================================================
# PROMPT CONTRACT
# ==========================================================


def test_repair_reasoner_prompt_contains_required_evidence():

    connection = FakeConnection(
        make_repair_response()
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    reasoner.repair_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        validation_report=make_validation_report(),
    )

    prompt = (
        connection
        .cursor_instance
        .executed_params[1]
    )

    assert (
        "SOURCE PROFILE"
        in prompt
    )

    assert (
        "BUSINESS ONTOLOGY"
        in prompt
    )

    assert (
        "PREVIOUS ENTITY BLUEPRINT"
        in prompt
    )

    assert (
        "VALIDATION REPORT"
        in prompt
    )

    assert (
        "primary_key_validation"
        in prompt
    )


# ==========================================================
# RESPONSE FORMAT CONTRACT
# ==========================================================


def test_repair_reasoner_sends_entity_blueprint_schema():

    connection = FakeConnection(
        make_repair_response()
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    reasoner.repair_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        validation_report=make_validation_report(),
    )

    params = (
        connection
        .cursor_instance
        .executed_params
    )

    response_format = json.loads(
        params[3]
    )

    assert (
        response_format["type"]
        == "json"
    )

    schema = (
        response_format["schema"]
    )

    assert (
        "entities"
        in schema["properties"]
    )

    assert (
        "relationships"
        in schema["properties"]
    )


# ==========================================================
# EMPTY STRUCTURED OUTPUT
# ==========================================================


def test_repair_reasoner_rejects_empty_structured_output():

    connection = FakeConnection(
        {
            "structured_output": []
        }
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="empty structured_output",
    ):
        reasoner.repair_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            validation_report=make_validation_report(),
        )


# ==========================================================
# INVALID RESPONSE
# ==========================================================


def test_repair_reasoner_rejects_invalid_response():

    connection = FakeConnection(
        []
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="invalid response",
    ):
        reasoner.repair_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            validation_report=make_validation_report(),
        )


# ==========================================================
# MALFORMED JSON
# ==========================================================


def test_repair_reasoner_rejects_malformed_json():

    connection = FakeConnection(
        "{not-valid-json"
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    with pytest.raises(
        json.JSONDecodeError
    ):
        reasoner.repair_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
            entity_blueprint=make_entity_blueprint(),
            validation_report=make_validation_report(),
        )


# ==========================================================
# CURSOR CLEANUP
# ==========================================================


def test_repair_reasoner_closes_cursor():

    connection = FakeConnection(
        make_repair_response()
    )

    reasoner = CortexRepairReasoner(
        connection=connection
    )

    reasoner.repair_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        validation_report=make_validation_report(),
    )

    assert (
        connection.cursor_instance.closed
        is True
    )