from types import SimpleNamespace

from app.services.analytics.semantic_presentation import humanize_identifier, measure_display_label
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.analytics.suggested_questions import suggest_schema_questions
from app.state.platform_state import PlatformFactoryState


def test_metric_label_uses_semantics_and_only_explicit_units():
    assert measure_display_label(column_name="net_amount", aggregation="avg") == "Average Net Amount"
    assert measure_display_label(metric_name="Average Order Value", column_name="amount", aggregation="avg") == "Average Order Value"
    assert measure_display_label(column_name="net_amount", aggregation="sum", metadata={"currency_code": "USD"}) == "Total Net Amount (USD)"
    assert humanize_identifier("eventCreatedAt") == "Event Created At"


def test_suggested_questions_avoid_identifier_columns_and_use_profiled_roles():
    table = TableProfile(
        name="records", row_count=100,
        columns=[
            ColumnProfile(name="record_id", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=100),
            ColumnProfile(name="amount", data_type="NUMBER", nullable=False, null_count=0, distinct_count=60),
            ColumnProfile(name="category", data_type="VARCHAR", nullable=True, null_count=0, distinct_count=3),
            ColumnProfile(name="created_at", data_type="TIMESTAMP_NTZ", nullable=True, null_count=0, distinct_count=40),
        ],
    )
    state = PlatformFactoryState(
        project_name="generic", source_profile=SourceProfile(source_type="csv", tables=[table]),
    )
    questions = suggest_schema_questions(state)
    assert questions
    assert any("Amount by Category" in question for question in questions)
    assert all("record_id" not in question.casefold() for question in questions)
    assert all("by Record Id" not in question for question in questions)
    assert all(" in records" not in question.casefold() for question in questions)


def test_suggested_questions_do_not_expose_tenant_or_generated_dataset_handles():
    table = TableProfile(
        name="pilot_tenant_pilot_18c2f4fe887d_bakery_synthetic_dataset_csv_1_cleaned",
        row_count=100,
        columns=[
            ColumnProfile(name="total_bill", data_type="NUMBER", nullable=False, null_count=0, distinct_count=70),
            ColumnProfile(name="category", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=5),
        ],
    )
    state = PlatformFactoryState(
        project_name="generic", source_profile=SourceProfile(source_type="csv", tables=[table]),
    )
    questions = suggest_schema_questions(state)
    assert questions
    assert all("pilot_tenant" not in question.casefold() for question in questions)
    assert all("18c2f4fe887d" not in question for question in questions)
    assert all("bakery_synthetic_dataset" not in question.casefold() for question in questions)


def test_explicit_unit_metadata_is_not_limited_to_a_currency_whitelist():
    assert measure_display_label(
        column_name="gross_amount", aggregation="sum", metadata={"currency_code": "XTS"}
    ) == "Total Gross Amount (XTS)"
