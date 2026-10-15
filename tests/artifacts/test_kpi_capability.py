import pytest
from pydantic import ValidationError

from app.artifacts.kpi_capability import (
    KPICapability,
)

from app.artifacts.kpi_catalog import (
    KPIStatus,
    KPIDefinition,
    KPICatalog,
)


def valid_kpi():
    return KPIDefinition(
        name="average_order_value",
        description="Average revenue generated per order.",
        formula="total_revenue / order_count",
        required_fields=[
            "order_id",
            "revenue",
        ],
        capability=KPICapability.AVG,
        status=KPIStatus.CANDIDATE,
        confidence=0.94,
        computable=True,
    )


def test_valid_kpi_catalog():

    catalog = KPICatalog(
        kpis=[
            valid_kpi()
        ]
    )

    assert (
        catalog.kpis[0].name
        == "average_order_value"
    )

    assert (
        catalog.kpis[0].status
        == KPIStatus.CANDIDATE
    )

    assert (
        catalog.kpis[0].capability
        == KPICapability.AVG
    )


def test_empty_kpi_catalog_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPICatalog(
            kpis=[]
        )


def test_empty_kpi_name_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="",
            description="Average revenue per order.",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=0.9,
            computable=True,
        )


def test_empty_description_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=0.9,
            computable=True,
        )


def test_empty_formula_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=0.9,
            computable=True,
        )


def test_empty_required_fields_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="revenue / orders",
            required_fields=[],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=0.9,
            computable=True,
        )


def test_invalid_status_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status="invalid",
            confidence=0.9,
            computable=True,
        )


def test_confidence_above_one_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=1.1,
            computable=True,
        )


def test_negative_confidence_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=-0.1,
            computable=True,
        )


def test_unknown_field_rejected():

    with pytest.raises(
        ValidationError
    ):
        KPIDefinition(
            name="aov",
            description="Average order value.",
            formula="revenue / orders",
            required_fields=[
                "revenue"
            ],
            capability=KPICapability.AVG,
            status=KPIStatus.CANDIDATE,
            confidence=0.9,
            computable=True,
            hallucinated_field="bad",
        )


def test_duplicate_kpi_names_rejected_case_insensitive():

    with pytest.raises(
        ValidationError
    ):
        KPICatalog(
            kpis=[
                valid_kpi(),
                KPIDefinition(
                    name="Average_Order_Value",
                    description=(
                        "Same KPI with different casing."
                    ),
                    formula="revenue / orders",
                    required_fields=[
                        "revenue"
                    ],
                    capability=KPICapability.AVG,
                    status=KPIStatus.CANDIDATE,
                    confidence=0.8,
                    computable=True,
                ),
            ]
        )


def test_approved_kpi_supported():

    kpi = valid_kpi()

    kpi.status = (
        KPIStatus.APPROVED
    )

    assert (
        kpi.status
        == KPIStatus.APPROVED
    )


def test_rejected_kpi_supported():

    kpi = valid_kpi()

    kpi.status = (
        KPIStatus.REJECTED
    )

    assert (
        kpi.status
        == KPIStatus.REJECTED
    )


def test_non_computable_kpi_supported():

    kpi = valid_kpi()

    kpi.computable = False

    assert (
        kpi.computable
        is False
    )


def test_confidence_boundaries_allowed():

    low = valid_kpi()

    low.confidence = 0.0

    high = valid_kpi()

    high.confidence = 1.0

    assert (
        low.confidence
        == 0.0
    )

    assert (
        high.confidence
        == 1.0
    )