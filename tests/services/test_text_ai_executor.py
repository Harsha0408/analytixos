from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
    KPIFieldBinding,
)
from app.artifacts.text_ai_execution_plan import (
    TextAIExecutionPlan,
    TextAIOperation,
)
from app.services.kpi.text_ai_executor import TextAIExecutor


def make_binding():
    return KPIExecutionBinding(
        kpi_name="dispute_description_sentiment",
        fields=[
            KPIFieldBinding(
                logical_field="Dispute.DESCRIPTION",
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table="DISPUTE",
                column="DESCRIPTION",
            )
        ],
    )


def test_text_ai_bound_field_uses_text_ai_source():

    binding = make_binding()

    result = TextAIExecutor._bound_field(
        logical_field="Dispute.DESCRIPTION",
        binding=binding,
    )

    assert result == '"TEXT_AI_SOURCE"."DESCRIPTION"'
    assert '"DISPUTE"."DESCRIPTION"' not in result


def test_sentiment_sql_uses_text_ai_source():

    executor = TextAIExecutor(
        connection=None
    )

    plan = TextAIExecutionPlan(
        kpi_name="dispute_description_sentiment",
        operation=TextAIOperation.SENTIMENT,
        logical_field="Dispute.DESCRIPTION",
    )

    sql = executor.compile_sql(
        plan=plan,
        source='(SELECT t0."DESCRIPTION" AS "DESCRIPTION" FROM "AUTO_ANALYTICS_DB"."CURATED"."DISPUTE" AS t0) AS TEXT_AI_SOURCE',
        binding=make_binding(),
    )

    assert '"TEXT_AI_SOURCE"."DESCRIPTION"' in sql
    assert '"DISPUTE"."DESCRIPTION"' not in sql
    assert "SNOWFLAKE.CORTEX.SENTIMENT" in sql


def test_translation_uses_ai_translate_with_explicit_languages():
    executor = TextAIExecutor(connection=None)
    plan = TextAIExecutionPlan(
        kpi_name="description_translation",
        operation=TextAIOperation.TRANSLATION,
        logical_field="Dispute.DESCRIPTION",
        source_language="",
        target_language="hi",
    )
    sql = executor.compile_sql(
        plan=plan,
        source='(SELECT t0."DESCRIPTION" AS "DESCRIPTION" FROM "AUTO_ANALYTICS_DB"."CURATED"."DISPUTE" AS t0) AS TEXT_AI_SOURCE',
        binding=make_binding(),
    )
    assert "AI_TRANSLATE(" in sql
    assert "'hi'" in sql
    assert "''" in sql


def test_translation_requires_explicit_target_language():
    executor = TextAIExecutor(connection=None)
    plan = TextAIExecutionPlan(
        kpi_name="description_translation",
        operation=TextAIOperation.TRANSLATION,
        logical_field="Dispute.DESCRIPTION",
    )
    try:
        executor.compile_sql(
            plan=plan,
            source='(SELECT t0."DESCRIPTION" AS "DESCRIPTION" FROM "AUTO_ANALYTICS_DB"."CURATED"."DISPUTE" AS t0) AS TEXT_AI_SOURCE',
            binding=make_binding(),
        )
    except ValueError as exc:
        assert "target_language" in str(exc)
    else:
        raise AssertionError("Translation without a target language should fail closed.")


import pytest


@pytest.mark.parametrize(
    ("operation", "expected_sql", "extras"),
    [
        (TextAIOperation.SENTIMENT, "SNOWFLAKE.CORTEX.SENTIMENT", {}),
        (TextAIOperation.CLASSIFICATION, "AI_CLASSIFY(", {"categories": ["topic_a", "topic_b"]}),
        (TextAIOperation.TRANSLATION, "AI_TRANSLATE(", {"target_language": "fr", "source_language": "en"}),
        (TextAIOperation.EXTRACTION, "AI_COMPLETE(", {"extraction_schema": {"type": "object", "properties": {"topic": {"type": "string"}}}, "prompt": "Extract the topic."}),
        (TextAIOperation.SUMMARIZATION, "AI_COMPLETE(", {"prompt": "Summarize the text."}),
        (TextAIOperation.GENERATION, "AI_COMPLETE(", {"prompt": "Produce a concise grounded transformation."}),
    ],
)
def test_all_supported_text_ai_operations_compile_from_typed_plans(operation, expected_sql, extras):
    executor = TextAIExecutor(connection=None)
    plan = TextAIExecutionPlan(
        kpi_name="Text result",
        operation=operation,
        logical_field="Feedback.body",
        **extras,
    )
    binding = KPIExecutionBinding(
        kpi_name="Text result",
        fields=[KPIFieldBinding(
            logical_field="Feedback.body",
            database="ANALYTICS_DB",
            schema_name="CURATED",
            table="FEEDBACK",
            column="BODY",
        )],
    )
    sql = executor.compile_sql(
        plan=plan,
        source='(SELECT t0."BODY" AS "BODY" FROM "ANALYTICS_DB"."CURATED"."FEEDBACK" AS t0) AS TEXT_AI_SOURCE',
        binding=binding,
    )
    assert expected_sql in sql
    assert '"TEXT_AI_SOURCE"."BODY"' in sql


def test_text_ai_plan_passes_prompt_and_extraction_schema_through_planner():
    from app.services.kpi.text_ai_planner import TextAIPlanner

    planner = TextAIPlanner(connection=None)
    prompt = "Extract the principal topic and a short rationale."
    schema = {"type": "object", "properties": {"topic": {"type": "string"}}}
    plan = planner.build(
        kpi_name="Extracted topic",
        operation=TextAIOperation.EXTRACTION,
        logical_field="Feedback.body",
        source='"ANALYTICS_DB"."CURATED"."FEEDBACK"',
        prompt=prompt,
        extraction_schema=schema,
    )
    assert plan.prompt == prompt
    assert plan.extraction_schema == schema


def test_text_ai_planner_fails_closed_for_missing_translation_target_and_extraction_schema():
    from app.services.kpi.text_ai_planner import TextAIPlanner

    planner = TextAIPlanner(connection=None)
    with pytest.raises(ValueError, match="target_language"):
        planner.build(
            kpi_name="Translate feedback", operation=TextAIOperation.TRANSLATION,
            logical_field="Feedback.body", source='"ANALYTICS_DB"."CURATED"."FEEDBACK"',
        )
    with pytest.raises(ValueError, match="extraction_schema"):
        planner.build(
            kpi_name="Extract feedback", operation=TextAIOperation.EXTRACTION,
            logical_field="Feedback.body", source='"ANALYTICS_DB"."CURATED"."FEEDBACK"',
        )
