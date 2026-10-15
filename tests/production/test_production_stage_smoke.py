from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.agents.business.business_agent import BusinessAgent
from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
from app.agents.evaluation.evaluation_agent import EvaluationAgent
from app.agents.kpi.kpi_agent import KPIAgent
from app.agents.mart.mart_agent import MartAgent
from app.agents.modeling.modeling_agent import ModelingAgent
from app.agents.product.product_agent import ProductAgent
from app.agents.schema.schema_agent import SchemaAgent
from app.agents.semantic.semantic_agent import SemanticAgent
from app.agents.validation.validation_agent import ValidationAgent
from app.artifacts.analytical_model import AnalyticalModelPlan, AnalyticalModelType, ModelRole, ModelTable
from app.artifacts.business_ontology import BusinessConcept, BusinessOntology, BusinessProcess
from app.artifacts.data_scope import DataScope
from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition
from app.artifacts.evaluation_report import EvaluationStatus
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus, KPICatalog
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.validation_report import ValidationCheck, ValidationReport, ValidationSeverity, ValidationStatus
from app.artifacts.visualization import VisualizationExecutionResult, VisualizationPlan, VisualizationPlanItem, VisualizationType
from app.artifacts.semantic_model import SemanticDimension, SemanticEntity, SemanticMetric, SemanticModel
from app.services.analytics.data_quality_gate import DataQualityGate
from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService
from app.services.analytics.data_preparation import DataPreparationService
from app.services.insight_quality import InsightQualityService
from app.services.security.sql_guard import SQLGuard
from app.services.kpi.kpi_validator import KPIValidator
from app.services.kpi.kpi_intelligence import KPIIntelligenceService
from app.state.platform_state import PlatformFactoryState


class FakePreparedWriter:
    def __init__(self):
        self.tables = {}

    def table_name(self, project_id, target_table):
        return f"{project_id}_{target_table}_CLEANED".upper()

    def write(self, dataframe, *, database, schema, project_id, target_table):
        name = self.table_name(project_id, target_table)
        self.tables[name] = dataframe.copy()
        return {"success": True, "table_name": name, "rows_written": len(dataframe)}


class FakeDMF:
    def __init__(self):
        self.calls = []

    def assess_tables(self, tables, **kwargs):
        self.calls.append((tables, kwargs))
        return [
            {"object": next(iter(tables.values())), "metric": "ROW_COUNT", "value": 3, "status": "success", "is_primary_key": False},
            {"object": next(iter(tables.values())), "metric": "NULL_PERCENT", "value": 0, "status": "success", "is_primary_key": False},
        ]


class FakeBusinessReasoner:
    def infer_business_ontology(self, source_profile):
        return BusinessOntology(
            concepts=[BusinessConcept(name="Order", description="A recorded business order", confidence=0.95)],
            processes=[BusinessProcess(name="Ordering", description="The ordering activity", involved_entities=["Order"], confidence=0.95)],
        )


class FakeModelingReasoner:
    def infer_entity_blueprint(self, source_profile, business_ontology):
        return EntityBlueprint(
            entities=[EntityDefinition(name="Orders", source_table="orders", entity_type="transaction", primary_keys=["ORDER_ID"], confidence=0.95)],
            relationships=[],
        )


class FakeKPIReasoner:
    def infer_kpi_catalog(self, business_ontology, entity_blueprint, mart_plan, capability_assessment=None):
        return KPICatalog(kpis=[
            KPIDefinition(
                name="Total Order Amount",
                description="Total amount across orders",
                formula="SUM(Orders.TOTAL_AMOUNT)",
                required_fields=["Orders.TOTAL_AMOUNT"], entity="Orders", capability=KPICapability.SUM,
                status=KPIStatus.CANDIDATE, confidence=0.95, computable=True,
            ),
            KPIDefinition(
                name="Total Orders",
                description="Distinct order count",
                formula="COUNT(DISTINCT Orders.ORDER_ID)",
                required_fields=["Orders.ORDER_ID"], entity="Orders", capability=KPICapability.COUNT_DISTINCT,
                status=KPIStatus.CANDIDATE, confidence=0.95, computable=True,
            ),
        ])


class FakeKPIIntelligence:
    def filter_with_llm(self, candidates, *, context):
        return list(candidates)

    def score_with_slm(self, candidates, *, context):
        from app.artifacts.kpi_intelligence import KPIScore
        return [KPIScore(
            kpi_name=c.name, business_relevance=0.9, decision_impact=0.9,
            actionability=0.9, interpretability=0.9, novelty=0.8,
            redundancy=0.1, analytical_coverage=0.8, overall_score=0.9,
            rationale="Smoke-test evidence score.",
        ) for c in candidates]

    def select_portfolio(self, candidates, scores, context=None):
        return [c.name for c in candidates]

    def select_portfolio_with_llm(self, candidates, scores, *, context):
        return [c.name for c in candidates]


class FakeSemanticReasoner:
    def infer_semantic_model(self, business_ontology, entity_blueprint, mart_plan, kpi_catalog):
        return SemanticModel(
            name="smoke_semantic_model",
            description="Smoke-test semantic model",
            entities=[SemanticEntity(name="Orders", table=mart_plan.objects[0].physical_name, dimensions=[SemanticDimension(name="Order ID", column="ORDER_ID")])],
            metrics=[SemanticMetric(name=k.name, description=k.description, expression=k.formula) for k in kpi_catalog.kpis],
            relationships=[],
        )


def test_two_file_preparation_standardizes_semantic_aliases(tmp_path):
    left = tmp_path / "customers.xlsx.csv"
    right = tmp_path / "orders.csv"
    left.write_text("customer_name,amount\n Alice ,10\nBob,20\nCarol,30\n")
    right.write_text("c_name,order_amount\nAlice,10\nBob,20\nCarol,30\n")

    service = DataPreparationService()
    frames = {
        "customers": pd.read_csv(left),
        "orders": pd.read_csv(right),
    }
    prepared = {k: service.prepare(k, v)[0] for k, v in frames.items()}
    candidates = service.mapping_candidates(prepared)
    mapped, canonical_map = service.canonicalize_cross_file_columns(prepared, candidates)

    assert "customer_name" in mapped["customers"].columns
    assert "customer_name" in mapped["orders"].columns
    assert canonical_map["orders"]["c_name"] == "customer_name"
    assert any(c.left_column == "customer_name" and c.right_column == "c_name" for c in candidates)


def test_data_preparation_agent_runs_raw_and_clean_quality_stages(tmp_path):
    file_path = tmp_path / "orders.csv"
    file_path.write_text("ORDER_ID,TOTAL_AMOUNT\n1,10\n2,20\n3,30\n")
    state = PlatformFactoryState(
        project_name="project_test",
        data_scope=DataScope(tenant_id="tenant", project_id="project_test", dataset_ids=["dataset"]),
        bronze_table_map={"orders": "PROJECT_TEST_ORDERS_BATCH_001"},
    )
    agent = DataPreparationAgent([file_path], connection=None, database="TEST_DB")
    agent.writer = FakePreparedWriter()
    agent.dmf = FakeDMF()
    result = agent.run(state)
    assert result.current_stage.value == "business"
    assert result.raw_dmf_quality_results
    assert result.dmf_quality_results
    assert result.cleaned_table_map["orders"].endswith("_CLEANED")


def test_snowflake_dmf_stage_uses_native_system_functions(monkeypatch):
    monkeypatch.setenv("DATA_QUALITY_MEASUREMENT_MODE", "legacy")
    class Cursor:
        def __init__(self, owner):
            self.owner = owner
            self.description = None
            self.rowcount = 1
            self.sfqid = "q"
        def execute(self, sql, params=None):
            self.owner.sql.append(sql)
        def fetchone(self):
            return (0,)
        def close(self):
            pass

    class Connection:
        def __init__(self):
            self.sql = []
        def cursor(self):
            return Cursor(self)

    conn = Connection()
    source_profile = type("Profile", (), {})()
    source_profile.tables = [type("T", (), {
        "name": "orders",
        "columns": [
            type("C", (), {"name": "ORDER_ID", "data_type": "int64"})(),
            type("C", (), {"name": "TOTAL_AMOUNT", "data_type": "float64"})(),
            type("C", (), {"name": "CUSTOMER_NAME", "data_type": "VARCHAR"})(),
            type("C", (), {"name": "ORDER_DATE", "data_type": "datetime64[ns]"})(),
        ],
    })()]
    results = SnowflakeDataQualityService(conn).assess_tables({"orders": '"DB"."CLEANED"."ORDERS"'}, source_profile=source_profile, primary_keys={"orders": ["ORDER_ID"]})
    metrics = {r["metric"] for r in results}
    assert "NULL_PERCENT" in metrics
    assert "DUPLICATE_COUNT" in metrics
    assert "OUTLIER_IQR_PERCENT" in metrics
    assert "BLANK_PERCENT" in metrics
    assert "FUTURE_TIMESTAMP_PERCENT" in metrics
    assert any("SNOWFLAKE.CORE.NULL_PERCENT" in sql for sql in conn.sql)


def test_primary_key_duplicate_dmf_is_fatal():
    state = PlatformFactoryState(project_name="x")
    result = DataQualityGate().assess(state=state, dmf_results=[
        {"metric": "DUPLICATE_COUNT", "value": 2, "status": "success", "object": "T", "is_primary_key": True}
    ])
    assert result["status"] == "failed"
    assert result["fatal"]


def test_kpi_intelligence_is_llm_then_slm_and_not_fixed_to_eight():
    calls = []

    class Client:
        def __init__(self, label):
            self.label = label
        def complete(self, *args, **kwargs):
            calls.append(self.label)
            if self.label == "llm":
                if kwargs.get("max_tokens") == 2500:
                    return {"selected_kpis": ["A", "B", "C"], "rationale": "complementary portfolio"}
                return {"keep": ["A", "B", "C"], "rationale": "keep distinct candidates"}
            return {"scores": [{
                "kpi_name": name, "business_relevance": 0.9, "decision_impact": 0.9,
                "actionability": 0.9, "interpretability": 0.9, "novelty": 0.9,
                "redundancy": 0.1, "analytical_coverage": 0.9, "overall_score": 0.9,
                "rationale": "scored from evidence",
            } for name in ["A", "B", "C"]]}

    from app.artifacts.kpi_catalog import KPIDefinition
    candidates = [KPIDefinition(
        name=name, description=f"Metric {name}", formula=f"SUM(Orders.{name}_AMOUNT)",
        required_fields=[f"Orders.{name}_AMOUNT"], entity="Orders", capability=KPICapability.SUM,
        status=KPIStatus.CANDIDATE, confidence=0.9, computable=True,
    ) for name in ["A", "B", "C"]]
    service = KPIIntelligenceService(connection=object(), llm_client=Client("llm"), slm_client=Client("slm"))
    artifact = service.build_artifact(candidates, context={"business": "generic"})
    assert calls == ["llm", "slm", "llm"]
    assert artifact.selected_kpis == ["A", "B", "C"]


def test_sql_guard_rejects_table_outside_project_catalog():
    guard = SQLGuard()
    try:
        guard.validate(
            "SELECT * FROM OTHER_DB.OTHER_SCHEMA.SECRET_TABLE",
            allowed_tables={"DB.CURATED.PROJECT_FACT"},
            database="DB",
            schema="CURATED",
            allowed_statement_types={"SELECT"},
        )
    except ValueError as exc:
        assert "outside" in str(exc).lower()
    else:
        raise AssertionError("Out-of-catalog SQL unexpectedly passed")


def test_full_stage_contract_smoke(tmp_path):
    file_path = tmp_path / "orders.csv"
    file_path.write_text("ORDER_ID,TOTAL_AMOUNT\n1,10\n2,20\n3,30\n")

    state = PlatformFactoryState(
        project_name="project_test",
        data_scope=DataScope(tenant_id="tenant", project_id="project_test", dataset_ids=["dataset"]),
        bronze_table_map={"orders": "PROJECT_TEST_ORDERS_BATCH_001"},
    )

    # Schema stage
    state = SchemaAgent(file_path).run(state)
    state.stage_results.append({"stage": "schema", "status": "passed"})

    # Data preparation + quality
    prep = DataPreparationAgent([file_path], connection=None, database="TEST_DB")
    prep.writer = FakePreparedWriter()
    prep.dmf = FakeDMF()
    state = prep.run(state)
    state.stage_results.append({"stage": "normalization", "status": "passed"})
    state.stage_results.append({"stage": "data_quality", "status": "passed"})

    # Business understanding
    state = BusinessAgent(connection=None, reasoner=FakeBusinessReasoner()).run(state)
    state.stage_results.append({"stage": "business", "status": "passed"})

    # Modeling
    state = ModelingAgent(connection=None, modeling_reasoner=FakeModelingReasoner()).run(state)
    state.stage_results.append({"stage": "modeling", "status": "passed"})

    # Deterministic validation
    state = ValidationAgent(connection=None).run(state)
    assert state.validation_report.overall_status == ValidationStatus.PASSED
    state.stage_results.append({"stage": "validation", "status": "passed"})

    # Mart logical + physical contract
    state = MartAgent().run(state)
    state.stage_results.append({"stage": "mart", "status": "passed"})

    # KPI generation → validation → LLM → SLM → portfolio
    state = KPIAgent(connection=None, reasoner=FakeKPIReasoner(), intelligence=FakeKPIIntelligence()).run(state)
    assert state.kpi_candidates
    assert state.kpi_llm_shortlist
    assert state.kpi_selected_portfolio
    for kpi in state.kpi_catalog.kpis:
        kpi.status = KPIStatus.APPROVED
    state.approvals.kpi = "approved"
    state.stage_results.append({"stage": "kpi", "status": "passed"})

    # KPI execution result contract (live execution is tested separately).
    state.kpi_execution_results = [
        KPIExecutionResult(kpi_name=name, status=KPIExecutionStatus.SUCCESS, value=100, sql="SELECT 100", query_id=f"q-{i}")
        for i, name in enumerate(state.kpi_selected_portfolio)
    ]
    state.stage_results.append({"stage": "kpi_execution", "status": "passed"})

    state.insight_portfolio = InsightQualityService().build(state)
    assert state.insight_portfolio.insights
    state.stage_results.append({"stage": "insights", "status": "passed"})

    # Semantic layer + deterministic semantic validation.
    state = SemanticAgent(connection=None, semantic_reasoner=FakeSemanticReasoner()).run(state)
    from app.services.semantic_validator import SemanticValidator
    semantic_report = SemanticValidator().validate(state.semantic_model, state.mart_plan)
    assert semantic_report["status"] == "passed", semantic_report
    state.stage_results.append({"stage": "semantic", "status": "passed", "semantic_validation": semantic_report})

    # Evaluation + product packaging. A passing release fixture must include
    # an actually usable chart result; missing charts are intentionally a hard gate.
    state.visualization_plan = VisualizationPlan(items=[VisualizationPlanItem(
        title="Total amount by category", visualization_type=VisualizationType.BAR,
        database="TEST_DB", schema_name="CURATED", table="TEST_FACT",
        x_column="CATEGORY", y_column="TOTAL_AMOUNT", aggregation="sum",
        reason="Fixture chart validates the release visualization contract.",
    )])
    state.visualization_execution_results = [VisualizationExecutionResult(
        title="Total amount by category", visualization_type=VisualizationType.BAR,
        status="success", quality_status="passed",
        rows=[{"DIMENSION": "A", "VALUE": 10}, {"DIMENSION": "B", "VALUE": 20}],
        sql="SELECT CATEGORY AS DIMENSION, SUM(TOTAL_AMOUNT) AS VALUE FROM TEST_FACT GROUP BY 1",
        query_id="fixture-visualization-query",
    )]
    state.stage_results.append({"stage": "visualization", "status": "success", "planned": 1, "attempted": 1, "succeeded": 1})
    state.dmf_quality_results = [{"metric": "ROW_COUNT", "status": "success", "value": 3}]
    state = EvaluationAgent().run(state)
    assert state.evaluation_report.evaluation_status == EvaluationStatus.PASSED, state.evaluation_report
    state.stage_results.append({"stage": "evaluation", "status": "passed"})

    state = ProductAgent().run(state)
    assert state.product_definition.status == "ready"


def test_execution_gateway_enforces_catalog_and_executes_allowed_select():
    from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

    class Cursor:
        def __init__(self, owner):
            self.owner = owner
            self.description = [("COUNT",)]
            self.rowcount = 1
            self.sfqid = "gateway-q"
        def execute(self, sql, params=None):
            self.owner.sql.append((sql, params))
        def fetchall(self):
            return [(3,)]
        def close(self):
            pass

    class Connection:
        def __init__(self):
            self.sql = []
        def cursor(self):
            return Cursor(self)

    conn = Connection()
    gateway = SnowflakeExecutionGateway(conn)
    result = gateway.execute(
        'SELECT COUNT(*) FROM "DB"."CURATED"."PROJECT_FACT"',
        allowed_tables={'DB.CURATED.PROJECT_FACT'},
        database='DB', schema='CURATED', allowed_statement_types={'SELECT'},
    )
    assert result.rows == [(3,)]
    assert result.query_id == 'gateway-q'
    assert result.duration_ms >= 0
    try:
        gateway.execute(
            'SELECT COUNT(*) FROM "DB"."CURATED"."OTHER_TABLE"',
            allowed_tables={'DB.CURATED.PROJECT_FACT'},
            database='DB', schema='CURATED', allowed_statement_types={'SELECT'},
        )
    except ValueError as exc:
        assert 'outside approved catalog' in str(exc)
    else:
        raise AssertionError('Gateway allowed an out-of-catalog table')


def test_cortex_client_uses_execution_gateway_when_supplied():
    from app.services.cortex.cortex_ai_client import CortexAIClient
    from app.services.security.snowflake_execution_gateway import SQLExecutionResult

    class Gateway:
        def __init__(self):
            self.calls = []
        def execute(self, sql, **kwargs):
            self.calls.append((sql, kwargs))
            return SQLExecutionResult(
                query_id='cortex-q', rows=[('{"value":{"ok":true}}',)],
                columns=['AI_COMPLETE'], rowcount=1, duration_ms=4.2,
            )

    gateway = Gateway()
    client = CortexAIClient(object(), 'test-model', gateway=gateway)
    result = client.complete('return json', {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}, 'required': ['ok']}, max_tokens=20)
    assert result == {'ok': True}
    assert client.last_query_id == 'cortex-q'
    assert gateway.calls


def test_langgraph_pipeline_topology_places_quality_before_analytics_and_selection_before_visuals():
    source = Path("app/workflows/langgraph_workflow.py").read_text()
    ordered_markers = [
        'builder.add_edge("schema", "data_preparation")',
        'builder.add_edge("data_preparation", "prepared_quality_gate")',
        'builder.add_edge("prepared_quality_gate", "business")',
        'builder.add_edge("mart_execution", "curated_quality_gate")',
        'builder.add_edge("curated_quality_gate", "cortex_capability")',
        'builder.add_edge("cortex_capability", "text_intelligence")',
        'builder.add_edge("text_intelligence", "kpi")',
        'builder.add_edge("kpi_execution", "insights")',
        'builder.add_edge("insights", "visualization")',
        'builder.add_edge("visualization", "semantic")',
    ]
    positions = [source.find(marker) for marker in ordered_markers]
    assert all(position >= 0 for position in positions)
    assert positions == sorted(positions)


def test_data_preparation_flags_partially_numeric_text_without_destructive_cast(tmp_path):
    from app.services.analytics.data_preparation import DataPreparationService
    frame = pd.DataFrame({'amount': ['10', '20', 'N/A', '30']})
    cleaned, recommendations = DataPreparationService().prepare('orders', frame)
    assert cleaned['amount'].dtype == object
    assert any(r.action.value == 'flag_invalid_values' and not r.applied for r in recommendations)


def test_cleaning_override_is_explicit_and_preserves_raw():
    frame = pd.DataFrame({"amount": [1.0, None, 3.0], "name": [" A ", " B ", " C "]})
    service = DataPreparationService()
    prepared, _ = service.prepare("orders", frame)
    cleaned, applied, review = service.apply_quality_fixes("orders", prepared, overrides={"orders.amount": "MEDIAN"})
    assert cleaned["amount"].isna().sum() == 0
    assert not cleaned["name"].iloc[0].startswith(" ")
    assert any(r.column == "amount" and r.applied for r in applied)
    assert review is not None
    assert frame.loc[0, "name"] == " A "


def test_many_to_many_relationship_creates_bridge_candidate():
    from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition, RelationshipDefinition, RelationshipType
    state = PlatformFactoryState(
        project_name="bridge",
        data_scope=DataScope(tenant_id="t", project_id="bridge", dataset_ids=["d"]),
        source_profile=__import__("app.artifacts.source_profile", fromlist=["SourceProfile","TableProfile","ColumnProfile"]).SourceProfile(
            source_type="file",
            tables=[
                __import__("app.artifacts.source_profile", fromlist=["TableProfile","ColumnProfile"]).TableProfile(
                    name="a", row_count=2, columns=[__import__("app.artifacts.source_profile", fromlist=["ColumnProfile"]).ColumnProfile(name="A_ID", data_type="int64", nullable=False, null_count=0, distinct_count=1)]
                ),
                __import__("app.artifacts.source_profile", fromlist=["TableProfile","ColumnProfile"]).TableProfile(
                    name="b", row_count=2, columns=[__import__("app.artifacts.source_profile", fromlist=["ColumnProfile"]).ColumnProfile(name="B_ID", data_type="int64", nullable=False, null_count=0, distinct_count=1)]
                ),
            ],
            relationship_candidates=[__import__("app.artifacts.analytics", fromlist=["RelationshipCandidate"]).RelationshipCandidate(
                left_table="a", left_column="A_ID", right_table="b", right_column="B_ID",
                confidence=0.85, overlap_rate=1.0, cardinality="many_to_many", validated=True,
            )],
        ),
        entity_blueprint=EntityBlueprint(
            entities=[
                EntityDefinition(name="A", source_table="a", entity_type="event", primary_keys=["A_ID"], confidence=0.9),
                EntityDefinition(name="B", source_table="b", entity_type="event", primary_keys=["B_ID"], confidence=0.9),
            ],
            relationships=[RelationshipDefinition(source_entity="A", target_entity="B", relationship_type=RelationshipType.MANY_TO_MANY, source_key=["A_ID"], target_key=["B_ID"], confidence=0.9)],
        ),
    )
    from app.services.analytics.model_planner import AnalyticalModelPlanner
    plan = AnalyticalModelPlanner().plan(state)
    assert plan.bridge_candidates
    assert plan.bridge_candidates[0]["source_entity"] == "A"


def test_recovery_supports_backfill_execution_and_late_arrivals():
    from datetime import datetime, timedelta, timezone
    from app.services.ingestion_recovery import IngestionRecoveryService
    service = IngestionRecoveryService()
    plan = service.plan_backfill(batch_id="batch_007", source_table="orders", reason="correction")
    result = service.execute_backfill(plan, lambda p: {"rows": 10, "batch": p.batch_id})
    assert result["status"] == "completed"
    now = datetime.now(timezone.utc)
    assessment = service.assess_arrival([now - timedelta(days=1), now + timedelta(days=1)], now)
    assert assessment.late_rows == 1


def test_no_direct_sql_cursor_execution_outside_gateway():
    root = Path("app")
    offenders = []
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts or path.name == "snowflake_execution_gateway.py":
            continue
        if "cursor.execute(" in path.read_text():
            offenders.append(str(path))
    assert offenders == []


def test_data_preparation_does_not_auto_impute_identifier_like_columns():
    service = DataPreparationService()
    frame = pd.DataFrame({
        "customer_id": ["c1", "c2", None, "c4", "c5"],
        "amount": [10.0, None, 30.0, 40.0, 50.0],
    })
    # Build a recommendation explicitly for the test so the service's generic
    # guard is exercised without embedding any customer/domain rule.
    cleaned, applied, review = service.apply_quality_fixes(
        "customers",
        frame,
        overrides={},
    )
    assert cleaned["customer_id"].isna().sum() == 1
    assert any(r.column == "customer_id" and not r.applied for r in review)


def test_dmf_gate_fails_closed_when_required_but_measurements_are_missing(monkeypatch):
    monkeypatch.setenv("DATA_QUALITY_REQUIRE_DMF", "1")
    state = PlatformFactoryState(project_name="quality_test")
    result = DataQualityGate().assess(state=state, dmf_results=[])
    assert result["status"] == "failed"
    assert result["dmf_required"] is True


def test_curated_dmf_profile_uses_mart_columns_when_logical_name_differs():
    class Cursor:
        def __init__(self, owner):
            self.owner = owner
            self.description = None
            self.rowcount = 1
            self.sfqid = "q"
        def execute(self, sql, params=None):
            self.owner.sql.append(sql)
        def fetchone(self):
            return (0,)
        def fetchall(self):
            return []
        def close(self):
            pass

    class Connection:
        def __init__(self):
            self.sql = []
        def cursor(self):
            return Cursor(self)

    from app.artifacts.mart_plan import MartPlan, MartObject, MartObjectType, MartColumn
    conn = Connection()
    state = PlatformFactoryState(project_name="curated")
    state.mart_plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="Orders",
            physical_name="CURATED_FACT_ORDERS",
            object_type=MartObjectType.TABLE,
            source_table="orders",
            columns=[MartColumn(name="ORDER_ID", source_column="ORDER_ID", data_type="NUMBER", nullable=False)],
            primary_keys=["ORDER_ID"],
            confidence=0.99,
        )],
        relationships=[],
    )
    results = SnowflakeDataQualityService(conn).assess(state, "DB", "CURATED")
    assert any(r["metric"] == "NULL_PERCENT" and r["column"] == "ORDER_ID" for r in results)


def test_stage_trace_records_start_and_terminal_handoffs(tmp_path):
    from app.services.observability.run_trace import RunTrace
    from app.services.observability.stage_handoff import StageHandoffValidator
    state = PlatformFactoryState(
        project_name="trace_project",
        data_scope=DataScope(tenant_id="t", project_id="p", dataset_ids=["d"]),
    )
    state.correlation_id = "trace-test"
    trace = RunTrace(directory=tmp_path)
    trace.console = False
    trace.emit(state, stage="ingestion", status="running", event="stage_start")
    state.batch = type("Batch", (), {})()
    state.bronze_table_map = {"orders": "ORDERS_BATCH_001"}
    trace.emit(state, stage="ingestion", status="success", event="stage_complete")
    records = (tmp_path / "trace-test.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 2
    assert '"event":"stage_start"' in records[0]
    assert '"event":"stage_complete"' in records[1]


def test_kpi_portfolio_guard_preserves_distinct_measures_but_removes_equivalent_metrics():
    from app.artifacts.kpi_catalog import KPIDefinition
    candidates = [
        KPIDefinition(name="Sales", description="Total sales", formula="SUM(Orders.SALES)", required_fields=["Orders.SALES"], entity="Orders", capability=KPICapability.SUM, status=KPIStatus.CANDIDATE, confidence=0.9, computable=True),
        KPIDefinition(name="Revenue", description="Total revenue", formula="SUM(Orders.SALES)", required_fields=["Orders.SALES"], entity="Orders", capability=KPICapability.SUM, status=KPIStatus.CANDIDATE, confidence=0.9, computable=True),
        KPIDefinition(name="Units", description="Units sold", formula="SUM(Orders.UNITS)", required_fields=["Orders.UNITS"], entity="Orders", capability=KPICapability.SUM, status=KPIStatus.CANDIDATE, confidence=0.9, computable=True),
    ]
    from app.artifacts.kpi_intelligence import KPIScore
    scores = [KPIScore(kpi_name=c.name, business_relevance=0.9, decision_impact=0.9, actionability=0.9, interpretability=0.9, novelty=0.9, redundancy=0.1, analytical_coverage=0.8, overall_score=0.9, rationale="test") for c in candidates]
    service = KPIIntelligenceService(connection=object(), llm_client=type("L", (), {"complete": lambda *a, **k: {}})(), slm_client=type("S", (), {"complete": lambda *a, **k: {}})())
    selected = service._guard_selected_portfolio(candidates, scores)
    assert "Units" in [c.name for c in selected]
    assert len([c for c in selected if c.name in {"Sales", "Revenue"}]) == 1


def test_user_kpi_intent_is_passed_to_definition_prompt(monkeypatch):
    from app.services.kpi.user_kpi import UserKPIService
    class Client:
        def __init__(self):
            self.prompt = ""
        def complete(self, prompt, schema, max_tokens):
            self.prompt = prompt
            return {"value": {
                "name":"Customer Value","description":"User requested metric","formula":"SUM(Orders.VALUE)",
                "required_fields":["Orders.VALUE"],"entity":"Orders","related_entities":[],"dimensions":[],
                "analytical_type":"descriptive","diagnostic_dimensions":[],"group_by":[],"capability":"sum","confidence":0.9
            }}
    client = Client()
    service = UserKPIService(object(), llm_client=client) if False else None
    # Constructor is intentionally bypassed so the unit test remains independent
    # from a live Cortex client.
    service = UserKPIService.__new__(UserKPIService)
    service.client = client
    result = service.generate(
        "customer value", intent={"measure_concept":"customer value"},
        business_ontology=type("O", (), {"model_dump": lambda self, **k: {}})(),
        entity_blueprint=type("E", (), {"model_dump": lambda self, **k: {}})(),
        mart_plan=type("M", (), {"model_dump": lambda self, **k: {}})(),
    )
    assert "customer value" in client.prompt.lower()
    assert "measure_concept" in client.prompt
    assert result.name == "Customer Value"


def test_data_preparation_reads_bronze_output_not_original_upload(tmp_path):
    file_path = tmp_path / "orders.csv"
    # This deliberately differs from the persisted Bronze rows. The Bronze rows
    # must be the input used by the cleaning stage once ingestion has run.
    file_path.write_text("ORDER_ID,TOTAL_AMOUNT\n999,9999\n")

    class BronzeGateway:
        def __init__(self):
            self.sql = []
        def execute(self, sql, **kwargs):
            self.sql.append(sql)
            return type("Result", (), {
                "rows": [(1, 10), (2, 20), (3, 30)],
                "columns": ["ORDER_ID", "TOTAL_AMOUNT"],
            })()

    state = PlatformFactoryState(
        project_name="project_bronze_flow",
        data_scope=DataScope(tenant_id="tenant", project_id="project_bronze_flow", dataset_ids=["orders"]),
        bronze_table_map={"orders": "PROJECT_BRONZE_FLOW_ORDERS_BATCH_001"},
    )
    agent = DataPreparationAgent([file_path], connection=object(), database="TEST_DB", gateway=BronzeGateway())
    agent.writer = FakePreparedWriter()
    agent.dmf = FakeDMF()
    result = agent.run(state)
    assert result.data_preparation_report.rows_processed == 3
    assert result.data_preparation_report.rows_processed != 1
    assert agent.gateway.sql and '"BRONZE"' in agent.gateway.sql[0]


def test_bootstrap_has_its_own_trace_stage_not_ingestion():
    from pathlib import Path

    source = Path("app/workflows/langgraph_workflow.py").read_text(encoding="utf-8")
    method = source.split("def _run_bootstrap(", 1)[1].split("def _run_ingestion(", 1)[0]
    assert "WorkflowStage.BOOTSTRAP" in method
    assert "WorkflowStage.INGESTION" not in method
