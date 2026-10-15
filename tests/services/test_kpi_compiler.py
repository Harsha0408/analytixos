import pytest

from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPIStatus,
)
from app.services.kpi.kpi_compiler import KPICompiler
from app.artifacts.kpi_execution_plan import KPIExecutionOperation


def make_kpi(
    capability,
    formula,
    required_fields,
):
    return KPIDefinition(
        name="test_kpi",
        description="Test KPI.",
        formula=formula,
        required_fields=required_fields,
        capability=capability,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=True,
    )


def test_count_compiles():
    kpi = make_kpi(
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.kpi_name == "test_kpi"
    assert plan.capability == KPICapability.COUNT.value
    assert len(plan.steps) == 1
    assert plan.steps[0].operation.value == "count"
    assert plan.steps[0].fields == ["review.review_id"]


def test_count_distinct_compiles():
    kpi = make_kpi(
        KPICapability.COUNT_DISTINCT,
        "COUNT(DISTINCT customer.customer_id)",
        ["customer.customer_id"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "count_distinct"


def test_sum_compiles():
    kpi = make_kpi(
        KPICapability.SUM,
        "SUM(order.revenue)",
        ["order.revenue"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "sum"


def test_avg_compiles():
    kpi = make_kpi(
        KPICapability.AVG,
        "AVG(review.rating)",
        ["review.rating"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "avg"


def test_min_compiles():
    kpi = make_kpi(
        KPICapability.MIN,
        "MIN(order.amount)",
        ["order.amount"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "min"


def test_max_compiles():
    kpi = make_kpi(
        KPICapability.MAX,
        "MAX(order.amount)",
        ["order.amount"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "max"


def test_conditional_count_compiles():
    kpi = make_kpi(
        KPICapability.CONDITIONAL_COUNT,
        "COUNT_IF(review.rating <= 2)",
        ["review.rating"],
    )

    plan = KPICompiler().compile(kpi)

    assert (
        plan.steps[0].operation.value
        == "conditional_count"
    )

    assert (
        plan.steps[0].condition
        == "review.rating <= 2"
    )


def test_ratio_compiles():
    kpi = make_kpi(
        KPICapability.RATIO,
        "SUM(order.revenue) / COUNT(order.order_id)",
        [
            "order.revenue",
            "order.order_id",
        ],
    )

    plan = KPICompiler().compile(kpi)

    assert len(plan.steps) == 2
    assert plan.capability == KPICapability.RATIO.value


def test_derived_compiles():
    kpi = make_kpi(
        KPICapability.DERIVED,
        "(revenue - cost) / revenue",
        [
            "revenue",
            "cost",
        ],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "derived"
    assert plan.steps[0].expression == (
        "(revenue - cost) / revenue"
    )


def test_text_ai_compiles():
    kpi = make_kpi(
        KPICapability.TEXT_AI,
        "AI_CLASSIFY(review.text, ['positive', 'negative'])",
        ["review.text"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].operation.value == "text_ai"


def test_empty_required_fields_rejected():
    with pytest.raises(ValueError):
        make_kpi(
            KPICapability.COUNT,
            "COUNT(review.review_id)",
            [],
        )


def test_non_computable_kpi_rejected():
    kpi = make_kpi(
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    kpi.computable = False

    with pytest.raises(ValueError):
        KPICompiler().compile(kpi)



def test_placeholder_conditional_ratio_compiles_to_grouped_aggregation():
    kpi = make_kpi(
        KPICapability.CONDITIONAL_RATIO,
        "COUNT_IF(CHANNEL = <channel_value>) / COUNT(DISPUTE_ID)",
        [
            "Dispute.CHANNEL",
            "Dispute.DISPUTE_ID",
        ],
    )

    plan = KPICompiler().compile(kpi)

    assert (
        plan.capability.value
        == "grouped_aggregation"
    )
    assert len(plan.steps) == 1
    assert plan.steps[0].group_by == [
        "Dispute.CHANNEL"
    ]
    assert plan.steps[0].fields == [
        "Dispute.CHANNEL",
        "Dispute.DISPUTE_ID",
    ]


def test_grouped_count_by_dimension_compiles_without_placeholder():
    kpi = KPIDefinition(
        name="orders_by_category",
        description="Order count by category.",
        formula="COUNT(order.order_id) grouped by order.category",
        required_fields=["order.order_id", "order.category"],
        capability=KPICapability.GROUPED_AGGREGATION,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=True,
    )

    plan = KPICompiler().compile(kpi)

    assert plan.capability == KPIExecutionOperation.GROUPED_AGGREGATION
    assert plan.steps[0].group_by == ["order.category"]
    assert plan.steps[0].aggregation == KPIExecutionOperation.COUNT
    assert plan.steps[0].expression is None


def test_grouped_sum_by_dimension_compiles():
    kpi = KPIDefinition(
        name="revenue_by_region",
        description="Revenue by region.",
        formula="SUM(order.revenue) by order.region",
        required_fields=["order.revenue", "order.region"],
        capability=KPICapability.GROUPED_AGGREGATION,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=True,
    )

    plan = KPICompiler().compile(kpi)

    assert plan.steps[0].group_by == ["order.region"]
    assert plan.steps[0].aggregation == KPIExecutionOperation.SUM


def test_grouped_share_uses_dimension_and_count_measure():
    kpi = make_kpi(
        KPICapability.CONDITIONAL_RATIO,
        "COUNT_IF(order.channel = <channel_value>) / COUNT(order.order_id)",
        ["order.channel", "order.order_id"],
    )

    plan = KPICompiler().compile(kpi)

    assert plan.capability == KPIExecutionOperation.GROUPED_AGGREGATION
    assert plan.steps[0].group_by == ["order.channel"]
    assert plan.steps[0].fields == ["order.channel", "order.order_id"]
    assert plan.steps[0].aggregation == KPIExecutionOperation.COUNT
    assert plan.steps[0].expression == "share"


def test_compiled_plan_preserves_intent_and_has_stable_fingerprints():
    kpi = KPIDefinition(
        name="Failed Transaction Amount",
        description="Sum the amount for failed transactions.",
        formula="SUM_IF(transaction.amount, transaction.status = 'FAILED')",
        required_fields=["transaction.amount", "transaction.status"],
        capability=KPICapability.CONDITIONAL_SUM,
        status=KPIStatus.CANDIDATE, confidence=0.95, computable=True,
        metric_type="currency", unit="source_currency", measure_concept="amount",
        requested_aggregation="sum", intent_filters=["status is FAILED"], dimensions=["transaction.status"],
    )
    compiler = KPICompiler()
    first = compiler.compile(kpi)
    second = compiler.compile(kpi)
    assert first.definition_fingerprint
    assert first.fingerprint == second.fingerprint
    assert first.plan_version == 1
    assert first.operator_registry_version
    assert first.metric_type == "currency"
    assert first.measure_concept == "amount"
    assert first.requested_aggregation == "sum"
    assert first.intent_filters == ["status is FAILED"]


def test_plan_fingerprint_changes_when_formula_changes():
    kpi = make_kpi(KPICapability.AVG, "AVG(review.rating)", ["review.rating"])
    compiler = KPICompiler()
    before = compiler.compile(kpi)
    changed = kpi.model_copy(update={"formula": "SUM(review.rating)", "capability": KPICapability.SUM})
    after = compiler.compile(changed)
    assert before.fingerprint != after.fingerprint
    assert before.definition_fingerprint != after.definition_fingerprint
