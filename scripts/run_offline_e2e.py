from __future__ import annotations

import argparse
import sys
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from app.artifacts.business_ontology import BusinessConcept, BusinessOntology, BusinessProcess
from app.artifacts.data_scope import DataScope
from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition
from app.artifacts.analytical_model import AnalyticalModelPlan, AnalyticalModelType, ModelRole, ModelTable
from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus, KPICatalog
from app.artifacts.kpi_validation import KPIValidationReport, KPIValidationIssue, KPIValidationStatus
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_execution_result import KPIExecutionResult, KPIExecutionStatus
from app.artifacts.mart_plan import MartPlan, MartObject, MartObjectType, MartColumn
from app.artifacts.semantic_model import SemanticModel, SemanticEntity, SemanticDimension, SemanticMetric
from app.artifacts.insight import InsightPortfolio, InsightCandidate
from app.artifacts.evaluation_report import EvaluationStatus, EvaluationReport, EvaluationMetric
from app.artifacts.product_definition import ProductDefinition
from app.artifacts.validation_report import ValidationReport, ValidationStatus, ValidationCheck, ValidationSeverity
from app.services.observability.run_trace import RunTrace
from app.services.observability.stage_handoff import StageHandoffValidator, PipelineIntegrityValidator
from app.state.platform_state import PlatformFactoryState, WorkflowStatus, BatchMetadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline full-pipeline stage contract and trace test")
    parser.add_argument("--trace-dir", default="outputs/observability")
    args = parser.parse_args()

    trace = RunTrace(args.trace_dir)
    trace.console = os.getenv("PLATFORM_TRACE_CONSOLE", "1") != "0"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        csv = tmp / "orders.csv"
        pd.DataFrame({"ORDER_ID":[1,2,3],"CUSTOMER_NAME":["Alice","Bob","Alice"],"TOTAL_AMOUNT":[10,20,30]}).to_csv(csv, index=False)

        state = PlatformFactoryState(
            project_name="offline_e2e",
            data_scope=DataScope(tenant_id="tenant", project_id="offline_e2e", dataset_ids=["orders"]),
            batch=BatchMetadata(batch_id="batch_001", records_received=3),
            bronze_table_map={"orders":"OFFLINE_E2E_ORDERS_BATCH_001"},
        )
        state.correlation_id = "offline-e2e"

        def emit(stage, status="success", event="stage_complete", details=None):
            # Validate contracts at the moment each stage hands state forward.
            # Terminal-only validation can hide an artifact that was created by
            # a later stage, which is exactly the class of regression this test
            # is intended to catch.
            if status in {"success", "passed"} and event in {"stage_complete", "quality_gate"}:
                StageHandoffValidator.validate(state, stage)
            trace.emit(state, stage=stage, status=status, event=event, details=details or {})

        # Construct the same handoff artifacts the production nodes guarantee.
        from app.agents.data_preparation.data_preparation_agent import DataPreparationAgent
        prep = DataPreparationAgent([csv], connection=None, database="TEST_DB")
        class Writer:
            def table_name(self, project_id, target_table): return f"{project_id}_{target_table}_CLEANED".upper()
            def write(self, dataframe, **kwargs): return {"success":True,"rows_written":len(dataframe),"table_name":self.table_name(kwargs["project_id"], kwargs["target_table"])}
        class DMF:
            def assess_tables(self, tables, **kwargs): return [{"object":next(iter(tables.values())),"metric":"ROW_COUNT","value":3,"status":"success","required_measurement":True},{"object":next(iter(tables.values())),"metric":"NULL_PERCENT","value":0,"status":"success","required_measurement":True}]
        prep.writer=Writer(); prep.dmf=DMF()
        emit("ingestion")
        from app.agents.schema.schema_agent import SchemaAgent
        state = SchemaAgent(csv).run(state); emit("schema")
        state = prep.run(state); emit("normalization"); emit("data_quality", event="quality_gate")
        state.business_ontology=BusinessOntology(concepts=[BusinessConcept(name="Order",description="Order",confidence=.95)], processes=[BusinessProcess(name="Ordering",description="Ordering",involved_entities=["Order"],confidence=.95)]); emit("business")
        state.entity_blueprint=EntityBlueprint(entities=[EntityDefinition(name="Orders",source_table="orders",entity_type="transaction",primary_keys=["ORDER_ID"],confidence=.95)],relationships=[])
        state.analytical_model_plan=AnalyticalModelPlan(model_type=AnalyticalModelType.SEPARATE,tables=[ModelTable(logical_name="Orders",source_table="orders",role=ModelRole.STANDALONE,grain="one row per source record",confidence=.95)],rationale="offline",confidence=.95,relationship_count=0,bridge_candidates=[])
        emit("modeling")
        state.validation_report=ValidationReport(overall_status=ValidationStatus.PASSED,checks=[ValidationCheck(check_name="offline_contract",status=ValidationStatus.PASSED,message="Offline stage contract passed",severity=ValidationSeverity.INFO)],failed_checks=0)
        # This fixture follows the clean first-pass branch. Repair is conditional,
        # so it must not be fabricated as an executed stage when validation passed.
        emit("validation")
        state.mart_plan=MartPlan(schema_name="CURATED",objects=[MartObject(name="Orders",physical_name="OFFLINE_E2E_FACT_ORDERS",object_type=MartObjectType.TABLE,source_table="orders",columns=[MartColumn(name="ORDER_ID",source_column="ORDER_ID",data_type="NUMBER",nullable=False),MartColumn(name="TOTAL_AMOUNT",source_column="TOTAL_AMOUNT",data_type="NUMBER",nullable=False)],primary_keys=["ORDER_ID"],confidence=.95)],relationships=[]); emit("mart")
        from app.artifacts.snowflake_strategy import PhysicalModelMetadata
        state.physical_model_metadata=PhysicalModelMetadata(); emit("mart_execution"); state.dmf_quality_results += [{"object":"CURATED.ORDERS","metric":"ROW_COUNT","value":3,"status":"success","required_measurement":True}]; emit("curated_data_quality",event="quality_gate");
        from app.artifacts.cortex_capability import CortexCapabilityAssessment, CortexCapabilityDecision, CortexCapability
        state.cortex_capability_assessment=CortexCapabilityAssessment(decisions=[CortexCapabilityDecision(capability=CortexCapability.MODEL_REASONING,available=True,needed=True,reason="offline contract",confidence=1.0)]); emit("cortex")
        from app.artifacts.text_intelligence import TextIntelligenceReport
        state.text_intelligence_report=TextIntelligenceReport(status="no_applicable_fields", fields_detected=0, fields_analyzed=0, rows_analyzed=0, warnings=["Offline fixture contains no narrative field requiring Cortex text analysis."])
        emit("text_intelligence", details={"report_status": state.text_intelligence_report.status, "fields_analyzed": 0, "rows_analyzed": 0})
        k=KPIDefinition(name="Total Order Amount",description="Total amount",formula="SUM(Orders.TOTAL_AMOUNT)",required_fields=["Orders.TOTAL_AMOUNT"],entity="Orders",capability=KPICapability.SUM,status=KPIStatus.APPROVED,confidence=.9,computable=True)
        state.kpi_catalog=KPICatalog(kpis=[k]); state.kpi_candidates=[k.model_dump(mode="json")]; state.kpi_validated_candidates=[k.name]; state.kpi_llm_shortlist=[k.name]
        state.kpi_validation_report = KPIValidationReport(
            overall_status=KPIValidationStatus.PASSED,
            issues=[KPIValidationIssue(kpi_name=k.name, status=KPIValidationStatus.PASSED, message="Offline fixture KPI passed deterministic validation.")],
            approved_kpis=[k.name], rejected_kpis=[],
        )
        from app.artifacts.kpi_intelligence import KPIScoringArtifact, KPIScore
        state.kpi_scoring_artifact=KPIScoringArtifact(shortlisted_kpis=[k.name],scores=[KPIScore(kpi_name=k.name,business_relevance=.9,decision_impact=.9,actionability=.9,interpretability=.9,novelty=.9,redundancy=.1,analytical_coverage=.9,overall_score=.9,rationale="offline")],selected_kpis=[k.name],selection_rationale="offline"); state.kpi_selected_portfolio=[k.name]; state.kpi_draft_execution_pool=[k.name]; emit("kpi")
        state.kpi_execution_results=[KPIExecutionResult(kpi_name=k.name,status=KPIExecutionStatus.SUCCESS,value=60,sql="SELECT 60",query_id="offline")]; emit("kpi_execution")
        state.insight_portfolio=InsightPortfolio(insights=[InsightCandidate(title="Order amount",statement="Total order amount is 60.",supporting_kpis=[k.name],significance=.9,cluster_key="order amount")]); emit("insights")
        from app.artifacts.visualization import (
            VisualizationPlan,
            VisualizationPlanItem,
            VisualizationType,
            VisualizationExecutionResult,
        )
        state.visualization_plan = VisualizationPlan(items=[
            VisualizationPlanItem(
                title="Total amount by order",
                visualization_type=VisualizationType.BAR,
                database="TEST_DB",
                schema_name="CURATED",
                table="OFFLINE_E2E_FACT_ORDERS",
                x_column="ORDER_ID",
                y_column="TOTAL_AMOUNT",
                aggregation="sum",
                grain="order",
                reason="Offline fixture verifies the visualization handoff and dashboard payload.",
                priority=1,
                kpi_name=k.name,
            )
        ])
        state.visualization_execution_results = [
            VisualizationExecutionResult(
                title="Total amount by order",
                visualization_type=VisualizationType.BAR,
                status="success",
                rows=[
                    {"DIMENSION": "1", "VALUE": 10},
                    {"DIMENSION": "2", "VALUE": 20},
                    {"DIMENSION": "3", "VALUE": 30},
                ],
                sql="SELECT ORDER_ID AS DIMENSION, SUM(TOTAL_AMOUNT) AS VALUE FROM TEST_DB.CURATED.OFFLINE_E2E_FACT_ORDERS GROUP BY ORDER_ID",
                query_id="offline-viz-001",
            )
        ]
        assert state.visualization_plan.items, "Offline E2E must plan at least one chart"
        assert any(r.status == "success" and r.rows for r in state.visualization_execution_results), "Offline E2E must include a successful chart result"
        emit("visualization", details={"planned": len(state.visualization_plan.items), "executed": len(state.visualization_execution_results)})
        state.semantic_model=SemanticModel(name="offline",description="offline",entities=[SemanticEntity(name="Orders",table="OFFLINE_E2E_FACT_ORDERS",dimensions=[SemanticDimension(name="Order ID",column="ORDER_ID")])],metrics=[SemanticMetric(name=k.name,description=k.description,expression=k.formula)],relationships=[]); emit("semantic")
        state.evaluation_report=EvaluationReport(overall_score=1.0,evaluation_status=EvaluationStatus.PASSED,metrics=[EvaluationMetric(metric_name="offline_contract",score=1.0,threshold=0.8,status=EvaluationStatus.PASSED)]); emit("evaluation")
        state.product_definition=ProductDefinition(name="Offline Analytics Product",description="Offline contract test product",product_type="dashboard",semantic_model_name="offline",exposed_metrics=[k.name],status="ready"); emit("product")
        # The human selection happens only after the draft analytics, charts,
        # semantic model, evaluation and product artifacts are ready.
        emit("kpi_approval",event="approval_decided")
        state.workflow_status=WorkflowStatus.COMPLETED
        emit("governance")
        result=PipelineIntegrityValidator.validate_completed_run(state)
        print(json.dumps(result, indent=2))
        print(f"TRACE_FILE={Path(args.trace_dir) / 'offline-e2e.jsonl'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
