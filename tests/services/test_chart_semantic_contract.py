from app.services.analytics.chart_semantic_contract import assess_chart_semantics, canonical_chart_title


def test_financial_exposure_title_cannot_plot_a_count_measure():
    assessment = assess_chart_semantics(
        title="Daily dispute exposure trend", x_column="dispute_date",
        y_column="dispute_count", aggregation="none", chart_type="line",
    )
    assert not assessment.valid
    assert "financial exposure" in assessment.message
    assert "dispute_count" in assessment.message


def test_count_title_cannot_plot_summed_financial_amount():
    assessment = assess_chart_semantics(
        title="Daily dispute count", x_column="dispute_date",
        y_column="total_disputed_amount", aggregation="Sum", chart_type="bar",
    )
    assert not assessment.valid


def test_matching_financial_measure_passes_and_table_is_not_blocked():
    assessment = assess_chart_semantics(
        title="Daily dispute exposure trend", x_column="dispute_date",
        y_column="total_disputed_amount", aggregation="sum", chart_type="line",
    )
    assert assessment.valid
    assert assess_chart_semantics(title="Dispute exposure", x_column="ID", y_column=None, chart_type="table").valid


def test_default_chart_title_uses_actual_measure_and_dimension():
    assert canonical_chart_title(x_column="CHANNEL", y_column="DISPUTED_AMOUNT", aggregation="sum", chart_type="bar") == "Total Disputed Amount by Channel"


def test_sales_object_name_does_not_misclassify_an_age_chart_as_financial():
    assessment = assess_chart_semantics(
        title="Average customer_age in Sales Transaction by loyalty_member",
        x_column="loyalty_member", y_column="customer_age",
        aggregation="avg", chart_type="bar",
    )
    assert assessment.valid


def test_canonical_titles_use_measure_semantics_without_domain_specific_rules():
    assert canonical_chart_title(
        x_column="LOYALTY_MEMBER", y_column="DISCOUNT_PERCENTAGE", aggregation="avg", chart_type="bar"
    ) == "Average Discount Percentage by Loyalty Member"
    assert canonical_chart_title(
        x_column="CATEGORY", y_column="CUSTOMER_AGE", aggregation="avg", chart_type="bar"
    ) == "Average Customer Age by Category"
    assert canonical_chart_title(
        x_column="CHANNEL", y_column="QUANTITY", aggregation="sum", chart_type="bar"
    ) == "Total Quantity by Channel"
