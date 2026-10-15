import json

import pytest

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import EntityBlueprint
from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)
from app.services.cortex.cortex_modeling_reasoner import (
    CortexModelingReasoner,
)


class FakeCursor:
    def __init__(self, response):
        self.response = response

    def execute(self, *args, **kwargs):
        return None

    def fetchone(self):
        return (self.response,)

    def close(self):
        pass


class FakeConnection:
    def __init__(self, response):
        self.response = response

    def cursor(self):
        return FakeCursor(self.response)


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
                description="A restaurant business entity.",
                confidence=0.99,
            ),
            BusinessConcept(
                name="reservation",
                description="A restaurant reservation.",
                confidence=0.98,
            ),
        ],
        processes=[
            BusinessProcess(
                name="reservation_booking",
                description="Booking a reservation.",
                involved_entities=[
                    "restaurant",
                    "reservation",
                ],
                confidence=0.97,
            )
        ],
    )


def valid_response():
    return {
        "structured_output": [
            {
                "raw_message": {
                    "entities": [
                        {
                            "name": "restaurant",
                            "source_table": "restaurants",
                            "entity_type": "restaurant",
                            "primary_keys": [
                                "restaurant_id"
                            ],
                            "confidence": 0.99,
                        },
                        {
                            "name": "reservation",
                            "source_table": "reservations",
                            "entity_type": "reservation",
                            "primary_keys": [
                                "reservation_id"
                            ],
                            "confidence": 0.98,
                        },
                    ],
                    "relationships": [
                        {
                            "source_entity": "restaurant",
                            "target_entity": "reservation",
                            "relationship_type": "one_to_many",
                            "confidence": 0.96,
                        }
                    ],
                },
                "type": "json",
            }
        ]
    }


def test_modeling_reasoner_returns_entity_blueprint():
    reasoner = CortexModelingReasoner(
        FakeConnection(valid_response())
    )

    result = reasoner.infer_entity_blueprint(
        source_profile(),
        business_ontology(),
    )

    assert isinstance(result, EntityBlueprint)
    assert len(result.entities) == 2
    assert len(result.relationships) == 1


def test_modeling_reasoner_supports_domain_specific_entities():
    reasoner = CortexModelingReasoner(
        FakeConnection(valid_response())
    )

    result = reasoner.infer_entity_blueprint(
        source_profile(),
        business_ontology(),
    )

    assert result.entities[0].entity_type == "restaurant"
    assert result.entities[1].entity_type == "reservation"


def test_invalid_cortex_response_rejected():
    reasoner = CortexModelingReasoner(
        FakeConnection(
            {
                "structured_output": []
            }
        )
    )

    with pytest.raises(ValueError):
        reasoner.infer_entity_blueprint(
            source_profile(),
            business_ontology(),
        )