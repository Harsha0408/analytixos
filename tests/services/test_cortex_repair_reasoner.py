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


def validation_report():
    return ValidationReport(
        overall_status=ValidationStatus.FAILED,
        checks=[
            ValidationCheck(
                check_name="primary_key_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Primary-key column wrong_id was not "
                    "found in restaurants."
                ),
                severity=ValidationSeverity.ERROR,
            )
        ],
        failed_checks=1,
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
                        }
                    ],
                    "relationships": [],
                },
                "type": "json",
            }
        ]
    }


def test_repair_reasoner_returns_blueprint():

    reasoner = CortexRepairReasoner(
        FakeConnection(valid_response())
    )

    result = reasoner.repair_entity_blueprint(
        source_profile(),
        ontology(),
        blueprint(),
        validation_report(),
    )

    assert isinstance(
        result,
        EntityBlueprint,
    )

    assert (
        result.entities[0].primary_keys
        == ["restaurant_id"]
    )


def test_repair_reasoner_can_parse_structured_output():

    reasoner = CortexRepairReasoner(
        FakeConnection(valid_response())
    )

    result = reasoner.repair_entity_blueprint(
        source_profile(),
        ontology(),
        blueprint(),
        validation_report(),
    )

    assert result.entities[0].name == "restaurant"


def test_invalid_repair_response_rejected():

    reasoner = CortexRepairReasoner(
        FakeConnection(
            {
                "structured_output": []
            }
        )
    )

    with pytest.raises(ValueError):

        reasoner.repair_entity_blueprint(
            source_profile(),
            ontology(),
            blueprint(),
            validation_report(),
        )