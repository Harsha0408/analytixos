from types import SimpleNamespace

from app.artifacts.analytics import RelationshipCandidate
from app.artifacts.cortex_capability import CortexCapability
from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.analytics.capability_assessor import CortexCapabilityAssessor
from app.services.analytics.text_intelligence_service import TextIntelligenceService
from app.services.security.snowflake_execution_gateway import SQLExecutionResult
from app.state.platform_state import PlatformFactoryState


NARRATIVE = [
    "A customer was charged twice for one purchase",
    "Payment failed but money was not refunded",
    "I do not recognize this transaction on my account",
    "The payment was successful and I appreciate the quick service",
]


def make_state():
    state = PlatformFactoryState(
        project_name="generic_text_test",
        ai_config={"sentiment": True, "classification": True, "executive_insights": True, "cortex_analyst": True},
        source_profile=SourceProfile(
            source_type="multi_file",
            tables=[
                TableProfile(
                    name="records_source",
                    row_count=4,
                    columns=[ColumnProfile(name="memo_payload", data_type="object", nullable=True, null_count=0, sample_values=NARRATIVE)],
                ),
            ],
        ),
        mart_plan=MartPlan(
            schema_name="CURATED",
            objects=[MartObject(
                name="RecordEntity",
                physical_name="PROJECT_RECORD_ENTITY",
                object_type=MartObjectType.TABLE,
                source_table="records_source",
                columns=[MartColumn(name="memo_payload", source_column="memo_payload", data_type="VARCHAR", nullable=True)],
                primary_keys=["memo_payload"],
                confidence=0.99,
                logical_aliases=[],
            )],
            relationships=[],
        ),
    )
    state.cortex_capability_assessment = CortexCapabilityAssessor.assess(state)
    return state


class Planner:
    connection = object()
    gateway = None

    def __init__(self, categories=None, error=None):
        self.categories = categories or ["duplicate_charge", "payment_failure", "unrecognized_payment", "positive_experience"]
        self.error = error
        self.calls = []

    def build(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(categories=self.categories)


class Gateway:
    def __init__(self, rows=None, error=None):
        self.rows = rows or [
            ("duplicate_charge", 2, -0.70, 2, 0, 0),
            ("payment_failure", 1, -0.45, 0, 1, 0),
            ("positive_experience", 1, 0.80, 0, 0, 1),
        ]
        self.error = error
        self.calls = []

    def execute(self, sql, **kwargs):
        self.calls.append((sql, kwargs))
        if self.error:
            raise self.error
        return SQLExecutionResult(
            query_id="text-ai-query-1",
            rows=self.rows,
            columns=["CATEGORY", "RECORD_COUNT", "AVERAGE_SENTIMENT", "NEGATIVE_COUNT", "NEUTRAL_COUNT", "POSITIVE_COUNT"],
            rowcount=len(self.rows),
            duration_ms=10,
        )


def test_capability_assessor_enables_classification_and_sentiment_from_narrative_samples_without_name_rules():
    state = make_state()
    assert state.cortex_capability_assessment.is_needed(CortexCapability.AI_CLASSIFY)
    assert state.cortex_capability_assessment.is_needed(CortexCapability.SENTIMENT)


def test_text_intelligence_materializes_ai_classify_then_uses_column_in_governed_cte_aggregation():
    state = make_state()
    planner = Planner()
    gateway = Gateway()
    service = TextIntelligenceService(planner, gateway=gateway, max_rows=100)

    report = service.run(state, database="TEST_DB", schema="CURATED")

    assert report.status == "completed"
    assert report.fields_detected == 1
    assert report.fields_analyzed == 1
    field = report.fields[0]
    assert field.classification_enabled and field.sentiment_enabled
    assert field.rows_analyzed == 4
    assert field.categories == planner.categories
    assert field.query_id == "text-ai-query-1"
    assert field.classification_column
    assert field.materialized_table
    assert field.materialization_query_id == "text-ai-query-1"
    assert len(gateway.calls) == 2
    materialize_sql, materialize_kwargs = gateway.calls[0]
    aggregate_sql, aggregate_kwargs = gateway.calls[1]
    assert "CREATE OR REPLACE TRANSIENT TABLE" in materialize_sql
    assert "AI_CLASSIFY" in materialize_sql
    assert '"TEST_DB"."CURATED"."PROJECT_RECORD_ENTITY"' in materialize_sql
    assert materialize_kwargs["allowed_statement_types"] == {"CREATE"}
    assert materialize_kwargs["allowed_tables"]
    assert "WITH source_sample AS" in aggregate_sql
    assert "AI_CLASSIFY" not in aggregate_sql
    assert "SNOWFLAKE.CORTEX.SENTIMENT" in aggregate_sql
    assert field.classification_column in aggregate_sql
    assert planner.calls[0]["logical_field"] == "RecordEntity.memo_payload"
    assert aggregate_kwargs["allowed_statement_types"] == {"SELECT"}
    assert aggregate_kwargs["allowed_tables"]
    mart_object = state.mart_plan.objects[0]
    assert mart_object.physical_name == field.materialized_table
    assert any(column.name == field.classification_column for column in mart_object.columns)


def test_failed_category_discovery_does_not_block_sentiment_or_invent_labels():
    state = make_state()
    planner = Planner(error=RuntimeError("category discovery unavailable"))
    gateway = Gateway()
    report = TextIntelligenceService(planner, gateway=gateway).run(state, database="TEST_DB")
    field = report.fields[0]
    assert field.sentiment_enabled
    assert not field.classification_enabled
    assert field.categories == []
    assert "AI_CLASSIFY" not in gateway.calls[0][0]
    assert "SNOWFLAKE.CORTEX.SENTIMENT" in gateway.calls[0][0]
    assert report.status == "partial"


def test_single_discovered_category_is_not_used_as_an_ai_classify_label_set():
    state = make_state()
    planner = Planner(categories=["only-one"])
    gateway = Gateway()
    report = TextIntelligenceService(planner, gateway=gateway).run(state, database="TEST_DB")
    field = report.fields[0]
    assert not field.classification_enabled
    assert field.sentiment_enabled
    assert "AI_CLASSIFY" not in gateway.calls[0][0]
    assert any("fewer than two" in warning for warning in field.warnings)


def test_text_query_failure_is_reported_as_partial_artifact_not_swallowed():
    state = make_state()
    report = TextIntelligenceService(Planner(), gateway=Gateway(error=RuntimeError("privilege missing"))).run(state, database="TEST_DB")
    assert report.status == "failed"
    assert report.fields[0].status == "failed"
    assert any("privilege missing" in warning for warning in report.warnings)


def test_text_intelligence_registers_virtual_cte_columns_with_governed_catalog():
    state = make_state()
    gateway = Gateway()
    report = TextIntelligenceService(Planner(), gateway=gateway, max_rows=100).run(
        state, database="TEST_DB", schema="CURATED"
    )
    assert report.status == "completed"
    assert len(gateway.calls) == 2
    sql, kwargs = gateway.calls[1]
    catalog = kwargs["table_columns"]
    assert catalog["source_sample"] == {"text_value", "classification_category"}
    assert catalog["row_ai"] == {"classification_category", "sentiment_score"}
    assert "category" in catalog["aggregate_by_category"]
    assert "aggregate_by_category.category" in sql
    assert "row_ai.classification_category" in sql
    assert "source_data.\"MEMO_PAYLOAD_AI_CATEGORY_5E2895\"" in sql
