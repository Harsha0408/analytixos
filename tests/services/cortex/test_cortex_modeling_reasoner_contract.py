import json

import pytest

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
)
from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)
from app.services.cortex.cortex_modeling_reasoner import (
    CortexModelingReasoner,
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
# VALID CORTEX RESPONSE
# ==========================================================


def make_modeling_response():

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
            "prompt_tokens": 200,
            "completion_tokens": 100,
        },
    }


# ==========================================================
# VALID RESPONSE
# ==========================================================


def test_modeling_reasoner_returns_entity_blueprint():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    result = reasoner.infer_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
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
        entity.confidence
        == 0.99
    )

    assert (
        result.relationships
        == []
    )


# ==========================================================
# CORTEX EXECUTION CONTRACT
# ==========================================================


def test_modeling_reasoner_executes_ai_complete():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection,
        model="test-model",
    )

    reasoner.infer_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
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

    assert (
        cursor.executed_params[1]
        != ""
    )


# ==========================================================
# RESPONSE FORMAT CONTRACT
# ==========================================================


def test_modeling_reasoner_sends_entity_blueprint_schema():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    reasoner.infer_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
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
# REQUIRED INPUT CONTRACT
# ==========================================================


def test_modeling_reasoner_requires_source_profile():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    with pytest.raises(
        Exception
    ):
        reasoner.infer_entity_blueprint(
            source_profile=None,
            business_ontology=make_business_ontology(),
        )


def test_modeling_reasoner_requires_business_ontology():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    with pytest.raises(
        Exception
    ):
        reasoner.infer_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=None,
        )


# ==========================================================
# EMPTY STRUCTURED OUTPUT
# ==========================================================


def test_modeling_reasoner_rejects_empty_structured_output():

    connection = FakeConnection(
        {
            "structured_output": []
        }
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="empty structured_output",
    ):
        reasoner.infer_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
        )


# ==========================================================
# INVALID RESPONSE
# ==========================================================


def test_modeling_reasoner_rejects_invalid_response():

    connection = FakeConnection(
        []
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="invalid response|must be a dictionary",
    ):
        reasoner.infer_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
        )


# ==========================================================
# MALFORMED JSON
# ==========================================================


def test_modeling_reasoner_rejects_malformed_json():

    connection = FakeConnection(
        "{not-valid-json"
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    with pytest.raises(
        json.JSONDecodeError
    ):
        reasoner.infer_entity_blueprint(
            source_profile=make_source_profile(),
            business_ontology=make_business_ontology(),
        )


# ==========================================================
# CURSOR CLEANUP
# ==========================================================


def test_modeling_reasoner_closes_cursor():

    connection = FakeConnection(
        make_modeling_response()
    )

    reasoner = CortexModelingReasoner(
        connection=connection
    )

    reasoner.infer_entity_blueprint(
        source_profile=make_source_profile(),
        business_ontology=make_business_ontology(),
    )

    assert (
        connection.cursor_instance.closed
        is True
    )