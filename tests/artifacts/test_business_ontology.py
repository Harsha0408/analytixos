import pytest
from pydantic import ValidationError

from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)


def valid_concept():
    return BusinessConcept(
        name="customer",
        description="An individual who purchases products.",
        confidence=0.95,
    )


def valid_process():
    return BusinessProcess(
        name="purchase_journey",
        description="The process from customer order through purchase completion.",
        involved_entities=["customer", "order", "payment"],
        confidence=0.91,
    )


def test_valid_business_ontology():
    ontology = BusinessOntology(
        concepts=[valid_concept()],
        processes=[valid_process()],
    )

    assert ontology.concepts[0].name == "customer"
    assert ontology.processes[0].name == "purchase_journey"


def test_empty_concepts_rejected():
    with pytest.raises(ValidationError):
        BusinessOntology(
            concepts=[],
            processes=[valid_process()],
        )


def test_empty_processes_rejected():
    with pytest.raises(ValidationError):
        BusinessOntology(
            concepts=[valid_concept()],
            processes=[],
        )


def test_empty_concept_name_rejected():
    with pytest.raises(ValidationError):
        BusinessConcept(
            name="",
            description="Customer concept.",
            confidence=0.9,
        )


def test_empty_concept_description_rejected():
    with pytest.raises(ValidationError):
        BusinessConcept(
            name="customer",
            description="",
            confidence=0.9,
        )


def test_empty_involved_entities_rejected():
    with pytest.raises(ValidationError):
        BusinessProcess(
            name="purchase",
            description="Purchase process.",
            involved_entities=[],
            confidence=0.9,
        )


def test_invalid_confidence_rejected():
    with pytest.raises(ValidationError):
        BusinessConcept(
            name="customer",
            description="Customer concept.",
            confidence=1.1,
        )


def test_negative_confidence_rejected():
    with pytest.raises(ValidationError):
        BusinessProcess(
            name="purchase",
            description="Purchase process.",
            involved_entities=["customer"],
            confidence=-0.1,
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        BusinessConcept(
            name="customer",
            description="Customer concept.",
            confidence=0.9,
            hallucinated_field="bad",
        )


def test_multiple_process_entities_supported():
    process = BusinessProcess(
        name="order_fulfillment",
        description="The process of fulfilling a customer order.",
        involved_entities=[
            "customer",
            "order",
            "product",
            "seller",
            "payment",
        ],
        confidence=0.87,
    )

    assert len(process.involved_entities) == 5


def test_confidence_boundaries_allowed():
    low = BusinessConcept(
        name="customer",
        description="Customer concept.",
        confidence=0.0,
    )

    high = BusinessConcept(
        name="order",
        description="Order concept.",
        confidence=1.0,
    )

    assert low.confidence == 0.0
    assert high.confidence == 1.0
