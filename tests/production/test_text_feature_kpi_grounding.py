from __future__ import annotations

from types import SimpleNamespace

from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan
from app.services.analytics.text_intelligence_service import TextIntelligenceService
from app.services.kpi.kpi_validator import KPIValidator


class _FakeGateway:
    def __init__(self):
        self.calls = []

    def execute(self, sql, **kwargs):
        self.calls.append((sql, kwargs))
        return SimpleNamespace(query_id="query-ai-materialization")


def test_materialized_classification_column_is_a_distinct_governed_field():
    gateway = _FakeGateway()
    service = TextIntelligenceService(planner=None, gateway=gateway)
    obj = MartObject(
        name="Review",
        physical_name="FACT_REVIEW",
        object_type=MartObjectType.TABLE,
        source_table="reviews.csv",
        columns=[
            MartColumn(name="review_id", source_column="review_id", data_type="NUMBER", nullable=False),
            MartColumn(name="review_text", source_column="review_text", data_type="VARCHAR", nullable=True),
        ],
        primary_keys=["review_id"],
        confidence=0.99,
    )
    target_table, category_column, query_id = service._materialize_classification_column(
        database="ANALYTICS_DB",
        schema="CURATED",
        source_table='"ANALYTICS_DB"."CURATED"."FACT_REVIEW"',
        target_base_name="FACT_REVIEW",
        logical_object="Review",
        source_column="review_text",
        categories=["positive experience", "negative experience", "neutral experience"],
        mart_object=obj,
    )

    assert query_id == "query-ai-materialization"
    # TextIntelligenceService.run updates the object's physical table after the
    # materialization helper returns; mirror that integration step here.
    obj.physical_name = target_table
    materialized = [column for column in obj.columns if column.name == category_column]
    assert len(materialized) == 1
    assert materialized[0].source_column == category_column

    # The original text field must remain unambiguous while the derived feature
    # is independently available for ordinary aggregate KPIs.
    plan = MartPlan(schema_name="CURATED", objects=[obj], relationships=[])
    kpi = KPIDefinition(
        name="Distinct classified review categories",
        description="Counts distinct categories in the materialized feature column.",
        formula=f'COUNT(DISTINCT Review."{category_column}")',
        required_fields=[f'Review."{category_column}"'],
        entity="Review",
        capability=KPICapability.COUNT_DISTINCT,
        status=KPIStatus.CANDIDATE,
        confidence=0.9,
        computable=True,
        metric_type="count",
        requested_aggregation="count_distinct",
    )
    report = KPIValidator().validate(KPICatalog(kpis=[kpi]), plan)
    assert report.approved_kpis == [kpi.name]
    assert report.rejected_kpis == []


def test_materialized_classification_is_in_kpi_evidence_as_an_ordinary_dimension():
    from types import SimpleNamespace
    from app.artifacts.text_intelligence import TextFieldInsight, TextIntelligenceReport
    from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner

    mart_plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="Feedback",
            physical_name="FACT_FEEDBACK_AI_XYZ",
            object_type=MartObjectType.TABLE,
            source_table="feedback.csv",
            columns=[
                MartColumn(name="record_id", source_column="record_id", data_type="NUMBER", nullable=False),
                MartColumn(name="body", source_column="body", data_type="VARCHAR", nullable=True),
                MartColumn(name="BODY_AI_CATEGORY_XYZ", source_column="BODY_AI_CATEGORY_XYZ", data_type="VARCHAR", nullable=True),
            ],
            primary_keys=["record_id"], confidence=0.99,
        )], relationships=[],
    )
    report = TextIntelligenceReport(
        status="completed", fields_detected=1, fields_analyzed=1, rows_analyzed=50,
        fields=[TextFieldInsight(
            source_table="feedback", source_column="body", physical_table="FACT_FEEDBACK_AI_XYZ",
            status="success", classification_enabled=True, sentiment_enabled=True,
            categories=["topic_one", "topic_two"], rows_analyzed=50,
            classification_column="BODY_AI_CATEGORY_XYZ", materialized_table="FACT_FEEDBACK_AI_XYZ",
            materialization_query_id="classify-query-123",
        )],
    )
    ontology = SimpleNamespace(model_dump=lambda **kwargs: {"concepts": [], "processes": []})
    blueprint = SimpleNamespace(model_dump=lambda **kwargs: {"entities": [], "relationships": []})
    evidence = CortexKPIReasoner._build_compact_evidence(
        business_ontology=ontology, entity_blueprint=blueprint,
        mart_plan=mart_plan, text_intelligence_report=report,
    )
    assert evidence["text_ai_features"] == [{
        "logical_object": "Feedback",
        "logical_source_field": "Feedback.body",
        "logical_classification_field": "Feedback.BODY_AI_CATEGORY_XYZ",
        "source_table": "feedback", "source_column": "body",
        "classification_column": "BODY_AI_CATEGORY_XYZ",
        "materialized_table": "FACT_FEEDBACK_AI_XYZ",
        "categories": ["topic_one", "topic_two"], "rows_analyzed": 50,
        "classification_enabled": True, "sentiment_enabled": True,
        "materialization_query_id": "classify-query-123",
    }]
    prompt = CortexKPIReasoner(connection=None)._build_candidate_prompt(evidence=evidence)
    assert "Use each `logical_classification_field` as an ordinary categorical dimension" in prompt


def test_text_ai_discovery_does_not_reclassify_an_already_materialized_source(monkeypatch):
    from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner

    reasoner = CortexKPIReasoner(connection=None)
    reasoner.last_discovery_diagnostics = {"attempt_events": []}
    monkeypatch.setattr(reasoner, "_execute_cortex", lambda **kwargs: {"candidates": [
        {"name": "Repeat category classification", "description": "Redundant reclassification.",
         "capability": "text_ai", "primary_field": "Feedback.body", "group_by": [],
         "text_ai_operation": "classification"},
        {"name": "Feedback sentiment", "description": "Sentiment of the original narrative.",
         "capability": "text_ai", "primary_field": "Feedback.body", "group_by": [],
         "text_ai_operation": "sentiment"},
    ]})
    result = reasoner._discover_text_ai_candidates({
        "mart_objects": [],
        "text_ai_features": [{"logical_source_field": "Feedback.body", "classification_enabled": True,
                              "logical_classification_field": "Feedback.BODY_AI_CATEGORY_XYZ"}],
    })
    assert [item["text_ai_operation"] for item in result] == ["sentiment"]
    assert reasoner.last_discovery_diagnostics["attempt_events"][-1]["status"] == "filtered_redundant_classification"


def test_general_candidate_discovery_filters_repeated_materialized_classification_only():
    from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner

    evidence = {
        "text_ai_features": [{
            "logical_source_field": '"Feedback"."body"',
            "logical_classification_field": 'Feedback.BODY_AI_CATEGORY',
            "classification_enabled": True,
        }]
    }
    candidates = [
        {"name": "Repeat source classification", "capability": "text_ai",
         "text_ai_operation": "classification", "primary_field": "Feedback.body"},
        {"name": "Sentiment of feedback", "capability": "text_ai",
         "text_ai_operation": "sentiment", "primary_field": "Feedback.body"},
        {"name": "Average feedback rating", "capability": "avg",
         "primary_field": "Feedback.rating"},
    ]
    kept, filtered = CortexKPIReasoner._filter_materialized_classification_duplicates(candidates, evidence)
    assert filtered == ["Repeat source classification"]
    assert [item["name"] for item in kept] == ["Sentiment of feedback", "Average feedback rating"]
