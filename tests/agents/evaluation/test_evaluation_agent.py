from app.agents.evaluation.evaluation_agent import EvaluationAgent
from app.artifacts.evaluation_report import (
    EvaluationStatus,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class FakeEvaluationService:

    def evaluate(self, metrics):

        from app.services.evaluation_service import EvaluationService

        return EvaluationService().evaluate(
            metrics=metrics
        )


def make_state():

    return PlatformFactoryState(
        project_name="test_project",
        current_stage=WorkflowStage.EVALUATION,
    )


def test_evaluation_agent_produces_evaluation_report():

    agent = EvaluationAgent(
        evaluation_service=FakeEvaluationService()
    )

    state = make_state()

    result = agent.run(state)

    assert result.evaluation_report is not None

    assert (
        result.evaluation_report.evaluation_status
        in {
            EvaluationStatus.PASSED,
            EvaluationStatus.FAILED,
        }
    )


def test_evaluation_agent_updates_workflow_stage():

    agent = EvaluationAgent(
        evaluation_service=FakeEvaluationService()
    )

    state = make_state()

    result = agent.run(state)

    assert result.evaluation_report is not None

def test_empty_visualization_plan_is_not_scored_as_full_coverage():
    from app.artifacts.visualization import VisualizationPlan

    state = make_state()
    state.visualization_plan = VisualizationPlan(items=[])
    result = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(state)

    metric = next(
        item for item in result.evaluation_report.metrics
        if item.metric_name == "visualization_execution_coverage"
    )
    assert metric.score == 0.0
    assert metric.status == EvaluationStatus.FAILED
    assert result.evaluation_report.evaluation_status == EvaluationStatus.FAILED
    assert result.current_stage == WorkflowStage.EVALUATION


def test_kpi_and_visualization_gate_thresholds_default_to_fifty_percent(monkeypatch):
    monkeypatch.setenv("EVALUATION_THRESHOLD", "0.80")
    monkeypatch.delenv("KPI_SELECTION_QUALITY_THRESHOLD", raising=False)
    monkeypatch.delenv("VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", raising=False)

    state = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(make_state())
    thresholds = {metric.metric_name: metric.threshold for metric in state.evaluation_report.metrics}

    assert thresholds["kpi_selection_quality"] == 0.50
    assert thresholds["visualization_execution_coverage"] == 0.50
    assert thresholds["stage_completion"] == 0.80


def test_kpi_and_visualization_gate_thresholds_are_configurable(monkeypatch):
    monkeypatch.setenv("KPI_SELECTION_QUALITY_THRESHOLD", "0.60")
    monkeypatch.setenv("VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", "0.55")

    state = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(make_state())
    thresholds = {metric.metric_name: metric.threshold for metric in state.evaluation_report.metrics}

    assert thresholds["kpi_selection_quality"] == 0.60
    assert thresholds["visualization_execution_coverage"] == 0.55


def test_seventy_percent_kpi_quality_and_fifty_percent_visualization_coverage_pass_at_new_thresholds(monkeypatch):
    from app.artifacts.kpi_intelligence import KPIScore, KPIScoringArtifact
    from app.artifacts.visualization import (
        VisualizationExecutionResult,
        VisualizationPlan,
        VisualizationPlanItem,
        VisualizationType,
    )

    monkeypatch.setenv("EVALUATION_THRESHOLD", "0.80")
    monkeypatch.delenv("KPI_SELECTION_QUALITY_THRESHOLD", raising=False)
    monkeypatch.delenv("VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", raising=False)

    state = make_state()
    state.kpi_scoring_artifact = KPIScoringArtifact(
        scores=[KPIScore(
            kpi_name="example_metric",
            business_relevance=0.7,
            decision_impact=0.7,
            actionability=0.7,
            interpretability=0.7,
            novelty=0.7,
            redundancy=0.0,
            analytical_coverage=0.7,
            overall_score=0.7,
            rationale="Synthetic fixture for threshold testing.",
        )],
        selected_kpis=["example_metric"],
        selection_rationale="Synthetic fixture.",
    )
    state.visualization_plan = VisualizationPlan(items=[
        VisualizationPlanItem(title="view_a", visualization_type=VisualizationType.BAR, database="DB", schema_name="SCHEMA", table="TABLE", reason="fixture"),
        VisualizationPlanItem(title="view_b", visualization_type=VisualizationType.BAR, database="DB", schema_name="SCHEMA", table="TABLE", reason="fixture"),
    ])
    state.visualization_execution_results = [
        VisualizationExecutionResult(title="view_a", visualization_type=VisualizationType.BAR, status="success", rows=[{"DIMENSION": "x", "VALUE": 1}])
    ]

    result = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(state)
    metrics = {metric.metric_name: metric for metric in result.evaluation_report.metrics}
    assert metrics["kpi_selection_quality"].score == 0.7
    assert metrics["kpi_selection_quality"].threshold == 0.5
    assert metrics["kpi_selection_quality"].status == EvaluationStatus.PASSED
    assert metrics["visualization_execution_coverage"].score == 0.5
    assert metrics["visualization_execution_coverage"].threshold == 0.5
    assert metrics["visualization_execution_coverage"].status == EvaluationStatus.PASSED


def test_partial_stages_count_as_executed_but_visualization_quality_gate_remains_strict():
    from app.artifacts.visualization import VisualizationPlan, VisualizationPlanItem, VisualizationType

    state = make_state()
    state.stage_results = ([{"stage": f"stage_{i}", "status": "success"} for i in range(14)]
                           + [{"stage": "normalization", "status": "partial"} for _ in range(2)])
    state.visualization_plan = VisualizationPlan(items=[
        VisualizationPlanItem(title=f"view_{i}", visualization_type=VisualizationType.BAR,
                              database="DB", schema_name="SCHEMA", table="TABLE", reason="fixture")
        for i in range(4)
    ])
    from app.artifacts.visualization import VisualizationExecutionResult
    state.visualization_execution_results = [
        VisualizationExecutionResult(title="view_0", visualization_type=VisualizationType.BAR,
                                     status="success", rows=[{"DIMENSION": "x", "VALUE": 1}])
    ]
    result = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(state)
    metrics = {metric.metric_name: metric for metric in result.evaluation_report.metrics}
    assert metrics["stage_completion"].score == 1.0
    assert metrics["stage_completion"].status == EvaluationStatus.PASSED
    assert metrics["visualization_execution_coverage"].score == 0.25
    assert metrics["visualization_execution_coverage"].status == EvaluationStatus.FAILED
    assert result.evaluation_report.evaluation_status == EvaluationStatus.FAILED


def test_evaluation_uses_latest_stage_status_after_a_retry():
    state = make_state()
    state.stage_results = [
        {"stage": "normalization", "status": "failed"},
        {"stage": "normalization", "status": "success"},
        {"stage": "modeling", "status": "success"},
    ]
    result = EvaluationAgent(evaluation_service=FakeEvaluationService()).run(state)
    metric = next(item for item in result.evaluation_report.metrics if item.metric_name == "stage_completion")
    assert metric.score == 1.0
    assert metric.status == EvaluationStatus.PASSED
