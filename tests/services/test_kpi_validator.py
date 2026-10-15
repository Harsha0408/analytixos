import pytest

from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
    KPIStatus,
)
from app.artifacts.kpi_validation import KPIValidationStatus
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
)
from app.services.kpi.kpi_validator import KPIValidator


def mart_plan():
    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="restaurant",
                object_type=MartObjectType.TABLE,
                source_table="restaurants",
                columns=[
                    MartColumn(
                        name="restaurant_id",
                        source_column="restaurant_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="name",
                        source_column="name",
                        data_type="TEXT",
                        nullable=True,
                    ),
                ],
                primary_keys=["restaurant_id"],
                confidence=0.99,
            ),
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="reviews",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="review_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                    MartColumn(
                        name="review_text",
                        source_column="review_text",
                        data_type="TEXT",
                        nullable=True,
                    ),
                ],
                primary_keys=["review_id"],
                confidence=0.98,
            ),
        ],
        relationships=[],
    )


def make_kpi(
    name,
    capability,
    formula,
    required_fields,
    computable=True,
):
    return KPIDefinition(
        name=name,
        description=f"{name} KPI.",
        formula=formula,
        required_fields=required_fields,
        capability=capability,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=computable,
    )


def catalog(*kpis):
    return KPICatalog(kpis=list(kpis))


@pytest.mark.parametrize(
    "formula",
    [
        "COUNT(DISTINCT Sales Transaction.transaction_id)",
        'COUNT(DISTINCT "Sales Transaction"."transaction_id")',
    ],
)
def test_overlapping_entity_alias_is_grounded_once(formula):
    """A short alias must not be reapplied inside a longer canonical name."""
    plan = MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="Sales Transaction",
                object_type=MartObjectType.TABLE,
                source_table="sales_transaction_source",
                logical_aliases=["Transaction"],
                columns=[
                    MartColumn(
                        name="transaction_id",
                        source_column="transaction_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="quantity",
                        source_column="quantity",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["transaction_id"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )
    kpi = make_kpi(
        "distinct_transaction_count",
        KPICapability.COUNT_DISTINCT,
        formula,
        ["Transaction.transaction_id"],
    )

    report = KPIValidator().validate(catalog(kpi), plan)

    assert report.overall_status == KPIValidationStatus.PASSED
    assert report.approved_kpis == ["distinct_transaction_count"]
    assert kpi.required_fields == ["Sales Transaction.transaction_id"]
    assert kpi.formula == "COUNT(DISTINCT Sales Transaction.transaction_id)"


def test_valid_avg_kpi_passes():
    kpi = make_kpi(
        "average_rating",
        KPICapability.AVG,
        "AVG(review.rating)",
        ["review.rating"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.PASSED
    assert report.approved_kpis == [
        "average_rating"
    ]
    assert report.rejected_kpis == []


def test_missing_field_fails():
    kpi = make_kpi(
        "average_rating",
        KPICapability.AVG,
        "AVG(review.rating)",
        ["review.missing_rating"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED
    assert report.rejected_kpis == [
        "average_rating"
    ]

    assert any(
        "does not exist"
        in issue.message
        for issue in report.issues
    )


def test_avg_on_text_field_fails():
    kpi = make_kpi(
        "average_name",
        KPICapability.AVG,
        "AVG(restaurant.name)",
        ["restaurant.name"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED
    assert report.rejected_kpis == [
        "average_name"
    ]


def test_count_on_text_field_passes():
    kpi = make_kpi(
        "review_count",
        KPICapability.COUNT,
        "COUNT(review.review_text)",
        ["review.review_text"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.PASSED


def test_count_distinct_on_text_field_passes():
    kpi = make_kpi(
        "distinct_names",
        KPICapability.COUNT_DISTINCT,
        "COUNT(DISTINCT restaurant.name)",
        ["restaurant.name"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.PASSED


def test_sum_on_text_field_fails():
    kpi = make_kpi(
        "sum_names",
        KPICapability.SUM,
        "SUM(restaurant.name)",
        ["restaurant.name"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED


def test_min_on_numeric_field_passes():
    kpi = make_kpi(
        "minimum_rating",
        KPICapability.MIN,
        "MIN(review.rating)",
        ["review.rating"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.PASSED


def test_text_ai_on_text_field_passes():
    kpi = make_kpi(
        "review_classification",
        KPICapability.TEXT_AI,
        "AI_CLASSIFY(review.review_text)",
        ["review.review_text"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.PASSED


def test_text_ai_on_numeric_field_fails():
    kpi = make_kpi(
        "rating_classification",
        KPICapability.TEXT_AI,
        "AI_CLASSIFY(review.rating)",
        ["review.rating"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED


def test_non_computable_kpi_fails():
    kpi = make_kpi(
        "review_count",
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
        computable=False,
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED


def test_formula_missing_required_field_fails():
    kpi = make_kpi(
        "bad_formula",
        KPICapability.AVG,
        "AVG(review.rating)",
        ["review.review_id"],
    )

    report = KPIValidator().validate(
        catalog(kpi),
        mart_plan(),
    )

    assert report.overall_status == KPIValidationStatus.FAILED


def test_equivalent_kpis_fail():
    first = make_kpi(
        "review_count",
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    second = make_kpi(
        "number_of_reviews",
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    report = KPIValidator().validate(
        catalog(first, second),
        mart_plan(),
    )

    assert report.overall_status == (
        KPIValidationStatus.FAILED
    )

    assert report.approved_kpis == [
        "review_count"
    ]

    assert report.rejected_kpis == [
        "number_of_reviews"
    ]

    assert any(
        "computationally equivalent"
        in issue.message
        for issue in report.issues
    )

def test_multiple_valid_kpis_are_approved():
    avg = make_kpi(
        "average_rating",
        KPICapability.AVG,
        "AVG(review.rating)",
        ["review.rating"],
    )

    count = make_kpi(
        "review_count",
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    report = KPIValidator().validate(
        catalog(avg, count),
        mart_plan(),
    )

    assert report.overall_status == (
        KPIValidationStatus.PASSED
    )

    assert set(report.approved_kpis) == {
        "average_rating",
        "review_count",
    }

    assert report.rejected_kpis == []


def test_validator_requires_mart_plan():
    kpi = make_kpi(
        "review_count",
        KPICapability.COUNT,
        "COUNT(review.review_id)",
        ["review.review_id"],
    )

    with pytest.raises(ValueError):
        KPIValidator().validate(
            catalog(kpi),
            None,
        )

def test_count_ratio_on_text_identifiers_passes():
    kpi = make_kpi(
        "disputes_per_customer",
        KPICapability.RATIO,
        "COUNT(dispute.dispute_id) / COUNT_DISTINCT(dispute.customer_id)",
        ["dispute.dispute_id", "dispute.customer_id"],
    )
    report = KPIValidator().validate(catalog(kpi), MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="dispute",
            object_type=MartObjectType.TABLE,
            source_table="disputes",
            columns=[
                MartColumn(name="dispute_id", source_column="dispute_id", data_type="TEXT", nullable=False),
                MartColumn(name="customer_id", source_column="customer_id", data_type="TEXT", nullable=False),
            ],
            primary_keys=["dispute_id"],
            confidence=0.99,
        )],
        relationships=[],
    ))
    assert report.overall_status == KPIValidationStatus.PASSED


def test_user_formula_with_unqualified_column_is_grounded_from_the_mart_schema():
    """Cortex may omit a table alias; a unique schema match can be canonicalized safely."""
    kpi = make_kpi(
        "total_rating",
        KPICapability.SUM,
        "SUM(rating)",
        ["reviews.rating"],
    )
    report = KPIValidator().validate(catalog(kpi), mart_plan())
    assert report.approved_kpis == ["total_rating"]
    assert kpi.required_fields == ["review.rating"]
    assert kpi.formula == "SUM(review.rating)"


def test_parameterized_snowflake_numeric_types_are_accepted_for_numeric_aggregations():
    from app.artifacts.mart_plan import MartPlan, MartObject, MartColumn, MartObjectType

    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="payment", object_type=MartObjectType.TABLE, source_table="payments",
            columns=[MartColumn(name="amount", source_column="amount", data_type="NUMBER(38, 2)", nullable=False)],
            primary_keys=["amount"], confidence=0.95,
        )], relationships=[],
    )
    kpi = make_kpi("average_amount", KPICapability.AVG, "AVG(amount)", ["payments.amount"])
    report = KPIValidator().validate(catalog(kpi), plan)
    assert report.approved_kpis == ["average_amount"]
    assert kpi.required_fields == ["payment.amount"]


def test_ambiguous_unqualified_column_fails_with_actionable_reason():
    from app.artifacts.mart_plan import MartPlan, MartObject, MartColumn, MartObjectType
    plan = MartPlan(schema_name="CURATED", objects=[
        MartObject(name="left_record", object_type=MartObjectType.TABLE, source_table="left.csv",
            columns=[MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=False)],
            primary_keys=["customer_id"], confidence=0.9),
        MartObject(name="right_record", object_type=MartObjectType.TABLE, source_table="right.csv",
            columns=[MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=False)],
            primary_keys=["customer_id"], confidence=0.9),
    ], relationships=[])
    kpi = make_kpi("ambiguous_customer_count", KPICapability.COUNT, "COUNT(customer_id)", ["customer_id"])
    report = KPIValidator().validate(catalog(kpi), plan)
    assert report.rejected_kpis == ["ambiguous_customer_count"]
    assert any("ambiguous" in issue.message for issue in report.issues)


def test_all_five_generic_requested_kpi_patterns_validate_against_dynamic_mart_schema():
    from app.artifacts.mart_plan import MartPlan, MartObject, MartColumn, MartObjectType

    plan = MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(name="Dispute", object_type=MartObjectType.TABLE, source_table="disputes.csv",
                columns=[
                    MartColumn(name="dispute_id", source_column="dispute_id", data_type="VARCHAR", nullable=False),
                    MartColumn(name="amount", source_column="amount", data_type="NUMBER(38,0)", nullable=False),
                    MartColumn(name="txn_type", source_column="txn_type", data_type="VARCHAR", nullable=False),
                    MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=False),
                ], primary_keys=["dispute_id"], confidence=0.95),
            MartObject(name="Transaction", object_type=MartObjectType.TABLE, source_table="transactions.csv",
                columns=[
                    MartColumn(name="txn_id", source_column="txn_id", data_type="VARCHAR", nullable=False),
                    MartColumn(name="amount", source_column="amount", data_type="NUMBER(38,0)", nullable=False),
                    MartColumn(name="status", source_column="status", data_type="VARCHAR", nullable=False),
                    MartColumn(name="channel", source_column="channel", data_type="VARCHAR", nullable=False),
                ], primary_keys=["txn_id"], confidence=0.95),
        ], relationships=[],
    )
    kpis = [
        make_kpi("Total Disputes", KPICapability.COUNT_DISTINCT, "COUNT(DISTINCT dispute_id)", ["Dispute.dispute_id"]),
        make_kpi("Total Disputed Amount", KPICapability.SUM, "SUM(amount)", ["Dispute.amount"]),
        make_kpi("Average Dispute Amount", KPICapability.AVG, "AVG(amount)", ["Dispute.amount"]),
        make_kpi("Failed Transaction Count", KPICapability.CONDITIONAL_COUNT,
                 "COUNT_IF(status = 'FAILED')", ["Transaction.status", "Transaction.txn_id"]),
        make_kpi("Transaction Success Rate", KPICapability.CONDITIONAL_RATIO,
                 "COUNT_IF(status = 'SUCCESS') / COUNT(txn_id)", ["Transaction.status", "Transaction.txn_id"]),
    ]
    validator = KPIValidator()
    for kpi in kpis:
        report = validator.validate(catalog(kpi), plan)
        assert report.approved_kpis == [kpi.name], (kpi.name, [i.message for i in report.issues])


def test_unknown_object_alias_is_grounded_only_when_column_is_unique():
    kpi = make_kpi(
        "average_rating", KPICapability.AVG,
        "AVG(PILOT_UNKNOWN_FACT.rating)", ["PILOT_UNKNOWN_FACT.rating"],
    )
    # rating exists on exactly one object, so the bad qualifier is safely recoverable.
    report = KPIValidator().validate(catalog(kpi), mart_plan())
    assert report.approved_kpis == ["average_rating"]
    assert kpi.required_fields == ["review.rating"]


def test_count_star_uses_only_a_schema_declared_non_null_primary_key():
    kpi = make_kpi("review_rows", KPICapability.COUNT, "COUNT(*)", ["review.rating"])
    report = KPIValidator().validate(catalog(kpi), mart_plan())
    assert report.approved_kpis == ["review_rows"]
    assert kpi.required_fields[0] == "review.review_id"
    assert kpi.formula == "COUNT(review.review_id)"


def test_formula_capability_mismatch_rejects_amount_sum_declared_as_count():
    kpi = make_kpi(
        "failed_transaction_amount", KPICapability.COUNT,
        "COUNT(transaction.status)", ["transaction.status"],
    )
    kpi.metric_type = "currency"
    # Supply a compatible schema fixture with numeric amount and categorical status.
    plan = mart_plan()
    plan.objects.append(MartObject(
        name="transaction", object_type=MartObjectType.TABLE, source_table="transactions",
        columns=[
            MartColumn(name="transaction_id", source_column="transaction_id", data_type="NUMBER", nullable=False),
            MartColumn(name="status", source_column="status", data_type="TEXT", nullable=False),
            MartColumn(name="amount", source_column="amount", data_type="NUMBER(38,2)", nullable=False),
        ], primary_keys=["transaction_id"], confidence=0.95,
    ))
    report = KPIValidator().validate(catalog(kpi), plan)
    assert report.overall_status == KPIValidationStatus.FAILED
    assert any("Metric type 'currency' is incompatible" in issue.message for issue in report.issues)


def test_declared_sum_cannot_execute_count_formula():
    kpi = make_kpi(
        "total_transaction_amount", KPICapability.SUM,
        "COUNT(transaction.amount)", ["transaction.amount"],
    )
    plan = mart_plan()
    plan.objects.append(MartObject(
        name="transaction", object_type=MartObjectType.TABLE, source_table="transactions",
        columns=[
            MartColumn(name="transaction_id", source_column="transaction_id", data_type="NUMBER", nullable=False),
            MartColumn(name="amount", source_column="amount", data_type="NUMBER(38,2)", nullable=False),
        ],
        primary_keys=["transaction_id"], confidence=0.95,
    ))
    report = KPIValidator().validate(catalog(kpi), plan)
    assert report.overall_status == KPIValidationStatus.FAILED
    assert any("Formula/capability mismatch" in issue.message for issue in report.issues)


def test_requested_aggregation_is_preserved_and_must_match_generated_definition():
    kpi = make_kpi(
        "average_rating", KPICapability.AVG, "AVG(review.rating)", ["review.rating"]
    )
    kpi.requested_aggregation = "sum"
    report = KPIValidator().validate(catalog(kpi), mart_plan())
    assert report.overall_status == KPIValidationStatus.FAILED
    assert any("Requested aggregation 'sum' conflicts" in issue.message for issue in report.issues)


def test_parsed_filter_intent_cannot_be_dropped_from_execution_formula():
    kpi = make_kpi(
        "failed_transaction_count",
        KPICapability.COUNT,
        "COUNT(transaction.transaction_id)",
        ["transaction.transaction_id"],
    )
    kpi.intent_filters = ["status equals FAILED"]
    error = KPIValidator._formula_contract_error(kpi)
    assert error is not None
    assert "Parsed filter intent is present" in error


def test_parsed_filter_intent_accepts_explicit_conditional_count():
    kpi = make_kpi(
        "failed_transaction_count",
        KPICapability.CONDITIONAL_COUNT,
        "COUNT_IF(transaction.status = 'FAILED')",
        ["transaction.status"],
    )
    kpi.intent_filters = ["status equals FAILED"]
    assert KPIValidator._formula_contract_error(kpi) is None


def test_quoted_kaggle_identifiers_with_punctuation_are_grounded_and_validated():
    """A generated metric must validate when source column names need SQL quoting."""
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="Sales-Data", object_type=MartObjectType.TABLE, source_table="sales-data.csv",
            columns=[
                MartColumn(name="Sale ID", source_column="Sale ID", data_type="TEXT", nullable=False),
                MartColumn(name="Net Sales ($)", source_column="Net Sales ($)", data_type="NUMBER(38,2)", nullable=True),
            ], primary_keys=["Sale ID"], confidence=0.95,
        )], relationships=[],
    )
    kpi = make_kpi(
        "average_net_sales", KPICapability.AVG,
        'AVG("Sales-Data"."Net Sales ($)")',
        ["Sales-Data.Net Sales ($)"],
    )
    report = KPIValidator().validate(catalog(kpi), plan)
    assert report.approved_kpis == ["average_net_sales"], [issue.message for issue in report.issues]
    assert KPIValidator._extract_formula_fields(kpi.formula) == {"sales-data.net sales ($)"}


def test_formula_field_parser_handles_escaped_quoted_identifiers():
    formula = 'SUM("Order ""Value"""."Revenue-$")'
    assert KPIValidator._extract_formula_fields(formula) == {'order "value".revenue-$'}


def test_cortex_function_namespace_is_not_treated_as_a_schema_field():
    formula_fields = KPIValidator._extract_formula_fields(
        "SNOWFLAKE.CORTEX.SENTIMENT(Feedback.body)"
    )
    assert formula_fields == {"feedback.body"}


@pytest.mark.parametrize(
    ("operation", "formula"),
    [
        ("sentiment", "SENTIMENT(Feedback.body)"),
        ("classification", "AI_CLASSIFY(Feedback.body)"),
        ("translation", "AI_TRANSLATE(Feedback.body)"),
        ("extraction", "AI_EXTRACT(Feedback.body)"),
        ("summarization", "AI_SUMMARIZE(Feedback.body)"),
        ("generation", "AI_COMPLETE(Feedback.body)"),
    ],
)
def test_every_declared_text_ai_operation_has_a_matching_formula_contract(operation, formula):
    from app.artifacts.kpi_capability import KPICapability

    kpi = KPIDefinition(
        name=f"{operation} result", description="Schema-grounded text operation.",
        formula=formula, required_fields=["Feedback.body"],
        capability=KPICapability.TEXT_AI, status=KPIStatus.CANDIDATE,
        confidence=0.9, computable=True, text_ai_operation=operation,
        target_language="fr" if operation == "translation" else None,
        extraction_schema={"type": "object", "properties": {"topic": {"type": "string"}}} if operation == "extraction" else None,
    )
    assert KPIValidator._formula_contract_error(kpi) is None


def test_text_ai_operation_mismatch_is_rejected():
    from app.artifacts.kpi_capability import KPICapability

    kpi = KPIDefinition(
        name="Generated answer", description="Typed generation KPI.",
        formula="SENTIMENT(Feedback.body)", required_fields=["Feedback.body"],
        capability=KPICapability.TEXT_AI, status=KPIStatus.CANDIDATE,
        confidence=0.9, computable=True, text_ai_operation="generation",
    )
    assert "operation/formula mismatch" in KPIValidator._formula_contract_error(kpi)


def test_sum_of_non_additive_field_is_rejected_by_generic_schema_role():
    from app.services.kpi.kpi_validator import KPIValidator
    from app.artifacts.kpi_catalog import KPIDefinition, KPICapability, KPIStatus
    candidate = KPIDefinition(
        name="Total Risk Score", description="Total of a numeric field.",
        formula="SUM(metrics.risk_score)", required_fields=["metrics.risk_score"],
        entity="metrics", analytical_type="descriptive", metric_type="numeric",
        requested_aggregation="sum", capability=KPICapability.SUM,
        status=KPIStatus.CANDIDATE, confidence=0.7, computable=True,
    )
    issue = KPIValidator._sum_semantics_error(candidate)
    assert issue is not None
    assert "non-additive" in issue
