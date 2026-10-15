import json

import pytest

from app.services.cortex.cortex_reasoner import CortexReasoner


class FakeCursor:
    def __init__(self, response):
        self.response = response
        self.executed = None

    def execute(self, sql, params):
        self.executed = (sql, params)

    def fetchone(self):
        return (self.response,)

    def close(self):
        pass


class FakeConnection:
    def __init__(self, response):
        self.cursor_instance = FakeCursor(response)

    def cursor(self):
        return self.cursor_instance


def valid_cortex_response():
    return json.dumps(
        {
            "structured_output": {
                "concepts": [
                    {
                        "name": "customer",
                        "description": (
                            "An entity represented by customer data."
                        ),
                        "confidence": 0.91,
                    }
                ],
                "processes": [
                    {
                        "name": "customer_activity",
                        "description": (
                            "Activity associated with customer records."
                        ),
                        "involved_entities": ["customer"],
                        "confidence": 0.72,
                    }
                ],
            },
            "model": "claude-sonnet-4-6",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }
    )


def test_cortex_reasoner_returns_business_ontology():
    connection = FakeConnection(
        valid_cortex_response()
    )

    reasoner = CortexReasoner(connection)

    source_profile = {
        "source_type": "csv",
        "tables": [
            {
                "name": "customers",
                "row_count": 100,
                "columns": [
                    {
                        "name": "customer_id",
                        "data_type": "VARCHAR",
                        "nullable": False,
                        "null_count": 0,
                    }
                ],
            }
        ],
    }

    # Use the real Pydantic SourceProfile contract.
    from app.artifacts.source_profile import (
        ColumnProfile,
        SourceProfile,
        TableProfile,
    )

    profile = SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )

    result = reasoner.infer_business_ontology(profile)

    assert result.concepts[0].name == "customer"
    assert result.processes[0].name == "customer_activity"


def test_cortex_reasoner_uses_ai_complete():
    connection = FakeConnection(
        valid_cortex_response()
    )

    reasoner = CortexReasoner(connection)

    from app.artifacts.source_profile import (
        ColumnProfile,
        SourceProfile,
        TableProfile,
    )

    profile = SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )

    reasoner.infer_business_ontology(profile)

    sql, params = connection.cursor_instance.executed

    assert "AI_COMPLETE" in sql
    assert params[0] == "claude-sonnet-4-6"


def test_cortex_reasoner_rejects_invalid_response():
    connection = FakeConnection(
        json.dumps(
            {
                "structured_output": {
                    "concepts": [],
                    "processes": [],
                }
            }
        )
    )

    reasoner = CortexReasoner(connection)

    from app.artifacts.source_profile import (
        ColumnProfile,
        SourceProfile,
        TableProfile,
    )

    profile = SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="VARCHAR",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )

    with pytest.raises(Exception):
        reasoner.infer_business_ontology(profile)
