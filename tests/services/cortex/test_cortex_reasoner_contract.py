import json

import pytest

from app.artifacts.business_ontology import (
    BusinessOntology,
)
from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)
from app.services.cortex.cortex_reasoner import (
    CortexReasoner,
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
        self.cursor_instance = FakeCursor(response)

    def cursor(self):
        return self.cursor_instance


# ==========================================================
# FIXTURES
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


def make_business_response():

    return {
        "structured_output": [
            {
                "raw_message": {
                    "concepts": [
                        {
                            "name": "review",
                            "description": (
                                "Customer review."
                            ),
                            "confidence": 0.99,
                        }
                    ],
                    "processes": [
                        {
                            "name": "review_submission",
                            "description": (
                                "Customer submits a review."
                            ),
                            "involved_entities": [
                                "review"
                            ],
                            "confidence": 0.95,
                        }
                    ],
                },
                "type": "json",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
        },
    }


# ==========================================================
# VALID RESPONSE
# ==========================================================


def test_business_reasoner_returns_business_ontology():

    connection = FakeConnection(
        make_business_response()
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    result = reasoner.infer_business_ontology(
        make_source_profile()
    )

    assert isinstance(
        result,
        BusinessOntology,
    )

    assert len(result.concepts) == 1

    assert (
        result.concepts[0].name
        == "review"
    )

    assert len(result.processes) == 1

    assert (
        result.processes[0].name
        == "review_submission"
    )


# ==========================================================
# CORTEX EXECUTION CONTRACT
# ==========================================================


def test_business_reasoner_executes_ai_complete():

    connection = FakeConnection(
        make_business_response()
    )

    reasoner = CortexReasoner(
        connection=connection,
        model="test-model",
    )

    reasoner.infer_business_ontology(
        make_source_profile()
    )

    cursor = connection.cursor_instance

    assert cursor.executed_sql is not None

    assert "AI_COMPLETE" in (
        cursor.executed_sql
    )

    assert cursor.executed_params is not None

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


def test_business_reasoner_sends_response_schema():

    connection = FakeConnection(
        make_business_response()
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    reasoner.infer_business_ontology(
        make_source_profile()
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

    assert (
        "concepts"
        in response_format["schema"]["properties"]
    )

    assert (
        "processes"
        in response_format["schema"]["properties"]
    )


# ==========================================================
# EMPTY STRUCTURED OUTPUT
# ==========================================================


def test_business_reasoner_rejects_empty_structured_output():

    response = {
        "structured_output": []
    }

    connection = FakeConnection(
        response
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="empty structured_output",
    ):
        reasoner.infer_business_ontology(
            make_source_profile()
        )


# ==========================================================
# INVALID RESPONSE
# ==========================================================


def test_business_reasoner_rejects_invalid_response():

    connection = FakeConnection(
        []
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    with pytest.raises(
        ValueError,
        match="invalid response",
    ):
        reasoner.infer_business_ontology(
            make_source_profile()
        )


# ==========================================================
# MALFORMED JSON
# ==========================================================


def test_business_reasoner_rejects_malformed_json():

    connection = FakeConnection(
        "{not-valid-json"
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    with pytest.raises(
        json.JSONDecodeError
    ):
        reasoner.infer_business_ontology(
            make_source_profile()
        )


# ==========================================================
# CONNECTION CLEANUP
# ==========================================================


def test_business_reasoner_closes_cursor():

    connection = FakeConnection(
        make_business_response()
    )

    reasoner = CortexReasoner(
        connection=connection
    )

    reasoner.infer_business_ontology(
        make_source_profile()
    )

    assert (
        connection.cursor_instance.closed
        is True
    )