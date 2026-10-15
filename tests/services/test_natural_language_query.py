import json

from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan
from app.artifacts.semantic_model import SemanticDimension, SemanticEntity, SemanticMetric, SemanticModel
from app.services.natural_language_query import NaturalLanguageQueryService
from app.state.platform_state import PlatformFactoryState
from app.artifacts.data_scope import DataScope


def make_state():
    state = PlatformFactoryState(
        project_name="project_test",
        data_scope=DataScope(tenant_id="pilot", project_id="project_test", dataset_ids=["dataset_test"]),
    )
    state.mart_plan = MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="training",
                physical_name="PROJECT_TEST_TRAINING",
                object_type=MartObjectType.TABLE,
                source_table="TRAINING",
                columns=[
                    MartColumn(name="EMPLOYEE_ID", source_column="EMPLOYEE_ID", data_type="VARCHAR", nullable=False),
                    MartColumn(name="SCORE", source_column="SCORE", data_type="NUMBER", nullable=True),
                    MartColumn(name="STATUS", source_column="STATUS", data_type="TEXT", nullable=True),
                ],
                primary_keys=["EMPLOYEE_ID"],
                confidence=0.99,
            )
        ],
        relationships=[],
    )
    state.semantic_model = SemanticModel(
        name="training_analytics",
        description="Analytics for the observed dataset.",
        entities=[SemanticEntity(name="training", table="PROJECT_TEST_TRAINING", dimensions=[SemanticDimension(name="status", column="STATUS")])],
        metrics=[SemanticMetric(name="average_score", description="Average observed score", expression="AVG(training.SCORE)")],
        relationships=[],
    )
    state.kpi_catalog = KPICatalog(kpis=[KPIDefinition(name="average_score", description="Average score", formula="AVG(training.SCORE)", required_fields=["training.SCORE"], capability=KPICapability.AVG, status=KPIStatus.APPROVED, confidence=0.9, computable=True)])
    state.kpi_execution_results = [KPIExecutionResult(kpi_name="average_score", status=KPIExecutionStatus.SUCCESS, value=72.5, sql="SELECT AVG(\"SCORE\")", query_id="q1")]
    return state


class FakeCursor:
    def __init__(self, responses):
        self.responses = list(responses)
        self.executed = []
        self.description = [("ANSWER",)]
        self.sfqid = "q2"

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        return (self.responses.pop(0),)

    def fetchmany(self, n):
        return [(72.5,)]

    def close(self):
        pass


class FakeConnection:
    def __init__(self, responses):
        self.cursor_instance = FakeCursor(responses)

    def cursor(self):
        return self.cursor_instance


def test_sql_chat_generates_and_executes_read_only_query():
    state = make_state()
    connection = FakeConnection([
        {"structured_output": {"sql": 'SELECT "STATUS", COUNT(*) AS "COUNT" FROM "AUTO_ANALYTICS_DB"."CURATED"."PROJECT_TEST_TRAINING" GROUP BY "STATUS"', "reasoning": "Group observed records by status.", "use_kpi_results": False}},
        "There are records across the observed statuses.",
    ])
    service = NaturalLanguageQueryService(connection)
    result = service.answer("How many records are there by status?", state=state, database="AUTO_ANALYTICS_DB")
    assert result["mode"] == "sql"
    assert "SELECT" in result["sql"]
    assert result["columns"] == ["ANSWER"]
    assert result["query_id"] == "q2"


def test_sql_chat_rejects_write_sql():
    service = NaturalLanguageQueryService(FakeConnection([]))
    try:
        service._validate_sql("DELETE FROM X")
    except ValueError as exc:
        assert "Only SELECT" in str(exc) or "write" in str(exc)
    else:
        raise AssertionError("write SQL was accepted")


def test_natural_language_query_retries_compilation_failure_once_with_revalidated_sql():
    service = NaturalLanguageQueryService(connection=None)
    service.MAX_SQL_REPAIR_ATTEMPTS = 1
    attempts = []

    def validate(sql, catalog=None):
        attempts.append(("validate", sql))
        if '"AMOUNT"' in sql:
            raise ValueError("invalid identifier 'AMOUNT'")
        return sql

    def execute(sql, catalog=None):
        attempts.append(("execute", sql))
        return [{"TOTAL": 123}], ["TOTAL"], "query-fixed"

    def repair(**kwargs):
        assert "invalid identifier 'AMOUNT'" in kwargs["error"]
        assert "amount" in str(kwargs["catalog"]).lower()
        return 'SELECT SUM("DISPUTE_AMOUNT") AS TOTAL FROM "DB"."SCHEMA"."DISPUTES"'

    service._validate_sql = validate
    service._execute_sql = execute
    service._repair_query_sql = repair
    sql, rows, columns, query_id, records = service._execute_with_repair(
        question="total amount", initial_sql='SELECT SUM("AMOUNT") FROM "DB"."SCHEMA"."DISPUTES"',
        catalog={"objects": [{"columns": [{"name": "dispute_amount"}]}]}, conversation=[]
    )
    assert sql == 'SELECT SUM("DISPUTE_AMOUNT") AS TOTAL FROM "DB"."SCHEMA"."DISPUTES"'
    assert rows == [{"TOTAL": 123}]
    assert columns == ["TOTAL"]
    assert query_id == "query-fixed"
    assert [record["status"] for record in records] == ["failed", "success"]
    assert attempts[-1][0] == "execute"


def test_natural_language_query_does_not_retry_unboundedly_after_repair_failure():
    from app.services.natural_language_query import NaturalLanguageQueryError
    service = NaturalLanguageQueryService(connection=None)
    service.MAX_SQL_REPAIR_ATTEMPTS = 1
    service._validate_sql = lambda sql, catalog=None: sql
    service._execute_sql = lambda sql, catalog=None: (_ for _ in ()).throw(ValueError("compile failed"))
    service._repair_query_sql = lambda **kwargs: "SELECT 1"
    try:
        service._execute_with_repair(question="question", initial_sql="SELECT bad", catalog={}, conversation=[])
    except NaturalLanguageQueryError as exc:
        assert len(exc.sql_attempts) == 2
        assert exc.sql_attempts[0]["status"] == "failed"
        assert exc.sql_attempts[1]["status"] == "failed"
    else:
        raise AssertionError("Unsuccessful SQL should fail after the configured bounded retry")


def _relationship_catalog():
    return {
        "objects": [
            {
                "logical_name": "customers",
                "physical_name": "P_CUSTOMERS",
                "table": '"DB"."CURATED"."P_CUSTOMERS"',
                "columns": [{"name": "customer_id"}, {"name": "customer_name"}],
            },
            {
                "logical_name": "orders",
                "physical_name": "P_ORDERS",
                "table": '"DB"."CURATED"."P_ORDERS"',
                "columns": [{"name": "order_id"}, {"name": "customer_id"}, {"name": "amount"}],
            },
        ],
        "relationships": [
            {
                "source_object": "customers",
                "target_object": "orders",
                "relationship_type": "one_to_many",
                "source_key": ["customer_id"],
                "target_key": ["customer_id"],
                "confidence": 0.99,
            }
        ],
    }


def test_nl_sql_accepts_declared_relationship_join_keys():
    catalog = _relationship_catalog()
    sql = ('SELECT c."CUSTOMER_NAME", SUM(o."AMOUNT") AS TOTAL '
           'FROM "DB"."CURATED"."P_CUSTOMERS" c '
           'JOIN "DB"."CURATED"."P_ORDERS" o '
           'ON c."CUSTOMER_ID" = o."CUSTOMER_ID" GROUP BY c."CUSTOMER_NAME"')
    NaturalLanguageQueryService._validate_declared_joins(sql, catalog)


def test_nl_sql_rejects_undeclared_relationship_join_keys():
    catalog = _relationship_catalog()
    sql = ('SELECT c."CUSTOMER_NAME", SUM(o."AMOUNT") AS TOTAL '
           'FROM "DB"."CURATED"."P_CUSTOMERS" c '
           'JOIN "DB"."CURATED"."P_ORDERS" o '
           'ON c."CUSTOMER_NAME" = o."AMOUNT" GROUP BY c."CUSTOMER_NAME"')
    try:
        NaturalLanguageQueryService._validate_declared_joins(sql, catalog)
    except ValueError as exc:
        assert "declared relationship key" in str(exc)
    else:
        raise AssertionError("Undeclared table join was accepted")


def test_zero_row_result_gets_one_schema_aware_retry():
    service = NaturalLanguageQueryService(connection=None)
    service.MAX_SQL_REPAIR_ATTEMPTS = 1
    service._validate_sql = lambda sql, catalog=None: sql
    calls = {"execute": 0, "repair": 0}

    def execute(sql, catalog=None):
        calls["execute"] += 1
        if calls["execute"] == 1:
            return [], ["CHANNEL", "TOTAL"], "query-empty"
        return [{"CHANNEL": "CARD", "TOTAL": 3}], ["CHANNEL", "TOTAL"], "query-fixed"

    def repair(**kwargs):
        calls["repair"] += 1
        assert "zero rows" in kwargs["error"].lower()
        assert "observed values" in kwargs["error"].lower()
        return 'SELECT "TXN_TYPE" AS CHANNEL, COUNT(*) AS TOTAL FROM "DB"."SCHEMA"."DISPUTES" GROUP BY "TXN_TYPE"'

    service._execute_sql = execute
    service._repair_query_sql = repair
    sql, rows, columns, query_id, records = service._execute_with_repair(
        question="count cases by card", initial_sql="SELECT 1 WHERE 1 = 0", catalog={}, conversation=[]
    )
    assert calls == {"execute": 2, "repair": 1}
    assert rows == [{"CHANNEL": "CARD", "TOTAL": 3}]
    assert query_id == "query-fixed"
    assert records[0]["status"] == "zero_rows"
    assert records[1]["status"] == "success"
    assert records[0]["repair_reason"] == "schema_aware_zero_row_retry"


def test_catalog_exposes_profiled_values_for_dynamic_low_cardinality_dimensions():
    from types import SimpleNamespace

    column = SimpleNamespace(name="txn_type", source_column="txn_type", data_type="VARCHAR", nullable=True)
    mart_obj = SimpleNamespace(
        name="disputes", physical_name="PROJ_DISPUTES", source_table="disputes(9)",
        primary_keys=["dispute_id"], grain="one row per dispute", model_role="fact",
        columns=[column],
    )
    profiled_column = SimpleNamespace(name="txn_type", distinct_count=3, sample_values=["NEFT", "CARD", "UPI"])
    profile_table = SimpleNamespace(name="disputes", columns=[profiled_column])
    source_profile = SimpleNamespace(tables=[profile_table])
    state = SimpleNamespace(
        mart_plan=SimpleNamespace(objects=[mart_obj], relationships=[], schema_name="CURATED"),
        source_profile=source_profile, raw_source_profile=None, data_preparation_report=None,
        kpi_selected_portfolio=[],
    )
    service = NaturalLanguageQueryService(connection=None)
    catalog = service._build_catalog(
        state=state, semantic_model=SimpleNamespace(metrics=[]), kpi_catalog=None, kpi_results=[],
        project_id="PROJ", database="DB", schema="CURATED",
    )
    found = catalog["objects"][0]["columns"][0]
    assert found["observed_values"] == ["NEFT", "CARD", "UPI"]
    assert found["observed_distinct_count"] == 3


def test_zero_row_summary_does_not_claim_dataset_is_empty():
    service = NaturalLanguageQueryService(connection=None)
    answer = service._summarize("count by category", [], ["CATEGORY", "TOTAL"], None, [])
    assert "returned zero rows" in answer
    assert "does not automatically mean" in answer


def _grounded_breakdown_catalog(*, include_second_source=False):
    objects = [{
        "logical_name": "payments",
        "physical_name": "P_PAYMENTS",
        "table": '"DB"."CURATED"."P_PAYMENTS"',
        "columns": [
            {"name": "PAYMENT_CHANNEL", "type": "VARCHAR", "observed_values": ["NEFT", "CARD", "UPI"]},
            {"name": "PAYMENT_AMOUNT", "type": "NUMBER", "observed_values": []},
            {"name": "PAYMENT_ID", "type": "VARCHAR", "observed_values": []},
        ],
    }]
    if include_second_source:
        objects.append({
            "logical_name": "refunds", "physical_name": "P_REFUNDS",
            "table": '"DB"."CURATED"."P_REFUNDS"',
            "columns": [
                {"name": "CHANNEL", "type": "VARCHAR", "observed_values": ["NEFT", "CARD", "UPI"]},
                {"name": "AMOUNT", "type": "NUMBER", "observed_values": []},
            ],
        })
    return {"objects": objects}


def test_grounded_breakdown_compiles_amount_by_observed_categories_without_domain_columns():
    catalog = _grounded_breakdown_catalog()
    sql = NaturalLanguageQueryService._build_grounded_breakdown_sql(
        "Give me total amount by NEFT, card and UPI", catalog
    )
    assert sql is not None
    assert '"PAYMENT_CHANNEL" AS DIMENSION' in sql
    assert 'SUM("PAYMENT_AMOUNT") AS VALUE' in sql
    assert '"DB"."CURATED"."P_PAYMENTS"' in sql
    assert "GROUP BY 1" in sql
    assert "UPPER(CAST(\"PAYMENT_CHANNEL\" AS VARCHAR)) IN ('NEFT', 'CARD', 'UPI')" in sql


def test_grounded_breakdown_compiles_count_by_observed_categories():
    sql = NaturalLanguageQueryService._build_grounded_breakdown_sql(
        "How many cases by NEFT, card and UPI?", _grounded_breakdown_catalog()
    )
    assert sql is not None
    assert "COUNT(*) AS VALUE" in sql
    assert '"PAYMENT_CHANNEL" AS DIMENSION' in sql


def test_grounded_breakdown_declines_ambiguous_multi_source_question():
    sql = NaturalLanguageQueryService._build_grounded_breakdown_sql(
        "Give me total amount by NEFT, card and UPI", _grounded_breakdown_catalog(include_second_source=True)
    )
    assert sql is None


def test_grounded_breakdown_is_still_validated_and_executed_through_standard_sql_path():
    service = NaturalLanguageQueryService(connection=None)
    state = make_state()
    service._build_catalog = lambda *args, **kwargs: _grounded_breakdown_catalog()
    validated = []
    executed = []
    service._validate_sql = lambda sql, catalog=None: validated.append(sql) or sql
    service._execute_sql = lambda sql, catalog=None: executed.append(sql) or (
        [{"DIMENSION": "NEFT", "VALUE": 4}, {"DIMENSION": "CARD", "VALUE": 3}, {"DIMENSION": "UPI", "VALUE": 2}],
        ["DIMENSION", "VALUE"], "governed-query-1",
    )
    service._summarize = lambda question, rows, columns, reasoning, kpis: "Grouped values returned from the governed query."
    result = service.answer(
        "Give me total amount by NEFT, card and UPI", state=state,
        database="DB", schema="CURATED", project_id="project_test",
    )
    assert len(validated) == 1 and len(executed) == 1
    assert result["query_id"] == "governed-query-1"
    assert len(result["rows"]) == 3
    assert "SUM(\"PAYMENT_AMOUNT\")" in result["sql"]


def test_grounded_breakdown_recognizes_count_cases_with_observed_categories():
    catalog = {"objects": [{
        "table": '"DB"."CURATED"."CASES"',
        "columns": [
            {"name": "CASE_ID", "type": "NUMBER", "observed_values": [1, 2, 3]},
            {"name": "PAYMENT_TYPE", "type": "VARCHAR", "observed_values": ["NEFT", "CARD", "UPI"]},
            {"name": "AMOUNT", "type": "NUMBER", "observed_values": [100, 200, 300]},
        ],
    }]}
    sql = NaturalLanguageQueryService._build_grounded_breakdown_sql(
        "how many cases with NEFT, card and UPI", catalog
    )
    assert sql is not None
    assert '"PAYMENT_TYPE" AS DIMENSION' in sql
    assert "COUNT(*) AS VALUE" in sql
    assert '"AMOUNT" AS DIMENSION' not in sql


def test_filter_constrained_query_keeps_execution_evidence_when_kpi_fallback_is_available():
    from types import SimpleNamespace

    service = NaturalLanguageQueryService(connection=None)
    catalog = {
        "objects": [{
            "logical_name": "records", "physical_name": "P_RECORDS",
            "columns": [{"name": "amount", "type": "NUMBER"}],
        }]
    }
    service._build_catalog = lambda *args, **kwargs: catalog
    service._build_grounded_breakdown_sql = lambda *args, **kwargs: None
    service._generate_query = lambda *args, **kwargs: {
        "sql": "SELECT SUM(amount) AS total FROM P_RECORDS",
        "reasoning": "test", "use_kpi_results": True,
    }
    expected_attempts = [{"attempt": 1, "status": "success", "query_id": "query-filtered"}]

    def execute_with_repair(**kwargs):
        assert kwargs["required_constraints"]
        return "SELECT SUM(amount) AS total FROM P_RECORDS WHERE amount > 5", [{"TOTAL": 8}], ["TOTAL"], "query-filtered", expected_attempts

    service._execute_with_repair = execute_with_repair
    service._summarize = lambda *args, **kwargs: "One filtered result."
    result = service.answer(
        "Show rows where amount is greater than 5",
        semantic_model=SimpleNamespace(metrics=[]), kpi_catalog=None,
        kpi_results=[object()], project_id="project", database="DB", schema="SCHEMA",
    )
    assert result["query_id"] == "query-filtered"
    assert result["sql_attempts"] == expected_attempts


def test_summarizer_returns_cortex_answer_without_numeric_claim_gate():
    service = NaturalLanguageQueryService(connection=None)
    captured = {}

    class FakeGateway:
        def execute(self, sql, params=None, **kwargs):
            captured["sql"] = sql
            captured["prompt"] = params[1]
            return type("Result", (), {"rows": [("Product A has the highest average discount at 25%.",)]})()

    service.gateway = FakeGateway()
    answer = service._summarize(
        "Which product has the highest average discount?",
        [{"PRODUCT": "Product A", "AVG_DISCOUNT_PERCENTAGE": 15}],
        ["PRODUCT", "AVG_DISCOUNT_PERCENTAGE"], None, [],
    )
    assert answer == "Product A has the highest average discount at 25%."
    assert "SELECT AI_COMPLETE" in captured["sql"]
    assert "RESULT ROWS" in captured["prompt"]
    assert "Do not invent values" in captured["prompt"]
    assert "Return ONLY one valid JSON object" not in captured["prompt"]


def test_summarizer_uses_actual_result_rows_in_prompt():
    service = NaturalLanguageQueryService(connection=None)
    captured = {}

    class FakeGateway:
        def execute(self, sql, params=None, **kwargs):
            captured["prompt"] = params[1]
            return type("Result", (), {"rows": [("Product B is highest at 30%.",)]})()

    service.gateway = FakeGateway()
    answer = service._summarize(
        "What is the most discounted product?",
        [
            {"PRODUCT": "Product A", "AVG_DISCOUNT_PERCENTAGE": 15},
            {"PRODUCT": "Product B", "AVG_DISCOUNT_PERCENTAGE": 30},
        ],
        ["PRODUCT", "AVG_DISCOUNT_PERCENTAGE"], "Rank by average discount percentage", [],
    )
    assert answer == "Product B is highest at 30%."
    assert '"PRODUCT": "Product A"' in captured["prompt"]
    assert '"AVG_DISCOUNT_PERCENTAGE": 30' in captured["prompt"]


def test_kpi_summarizer_returns_natural_language_without_claim_validation():
    service = NaturalLanguageQueryService(connection=None)
    captured = {}

    class FakeGateway:
        def execute(self, sql, params=None, **kwargs):
            captured["prompt"] = params[1]
            return type("Result", (), {"rows": [("Total sales were 125,000.",)]})()

    service.gateway = FakeGateway()
    answer = service._summarize_kpi_results(
        "Summarize sales", [{"KPI": "Total Sales", "STATUS": "success", "VALUE": 125000}]
    )
    assert answer == "Total sales were 125,000."
    assert "actual values calculated by the governed KPI execution pipeline" in captured["prompt"]
    assert "Return a useful answer for a business user" in captured["prompt"]


def test_failed_cortex_summary_uses_plain_deterministic_fallback():
    service = NaturalLanguageQueryService(connection=None)

    class BrokenGateway:
        def execute(self, sql, params=None, **kwargs):
            raise RuntimeError("Cortex unavailable")

    service.gateway = BrokenGateway()
    response = service._summarize(
        "What is the highest discount?",
        [{"PRODUCT": "Product A", "AVG_DISCOUNT": 15}],
        ["PRODUCT", "AVG_DISCOUNT"], None, [],
    )
    assert response == ""
    fallback = service._deterministic_summary(
        "What is the highest discount?",
        [{"PRODUCT": "Product A", "AVG_DISCOUNT": 15}],
        ["PRODUCT", "AVG_DISCOUNT"],
    )
    assert "could not be verified" not in fallback.lower()
    assert "Product A" in fallback
    assert "15" in fallback
