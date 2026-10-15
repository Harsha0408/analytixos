from app.agents.base.base_agent import BaseAgent
from app.artifacts.evaluation_report import EvaluationStatus
from app.services.evaluation_service import EvaluationService
from app.services.analytics.visualization_contract import visualization_result_is_usable
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)
from app.artifacts.workflow_run import RunStatus


class EvaluationAgent(BaseAgent):
    """
    Evaluates the analytical platform using deterministic
    evaluation metrics.

    The agent performs no business reasoning.

    It delegates metric evaluation to EvaluationService and
    stores the resulting EvaluationReport in platform state.

    The evaluation stage is followed by a deployment
    governance checkpoint before ProductAgent executes.
    """

    def __init__(
        self,
        evaluation_service: EvaluationService | None = None,
    ):
        self.evaluation_service = (
            evaluation_service
            or EvaluationService()
        )

    @property
    def name(self) -> str:
        return "evaluation_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        import os

        # Keep the general release threshold strict while allowing the two
        # explicitly user-configured quality gates to use their requested 50%
        # minimum. These remain real pass/fail checks; they are not bypassed.
        threshold = float(os.getenv("EVALUATION_THRESHOLD", "0.80"))
        kpi_selection_threshold = float(
            os.getenv("KPI_SELECTION_QUALITY_THRESHOLD", "0.50")
        )
        visualization_coverage_threshold = float(
            os.getenv("VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", "0.50")
        )

        # Retries and repair loops may emit multiple results for one stage.
        # Score the latest recorded outcome per stage so an earlier failed attempt
        # does not dilute a later successful retry or appear as a second stage.
        latest_status_by_stage = {}
        for item in (state.stage_results or []):
            stage = str(item.get("stage", "")).strip().lower()
            status = str(item.get("status", "")).strip().lower()
            if stage and status:
                latest_status_by_stage[stage] = status
        stage_statuses = list(latest_status_by_stage.items())
        # This metric measures whether the stage ran to a recorded conclusion,
        # not whether every output was perfect. Partial stages count as executed;
        # output quality is still enforced by dedicated KPI, model, and
        # visualization gates below, so this does not bypass a quality failure.
        completed_statuses = {"passed", "success", "partial", "partially_passed", "passed_with_warnings"}
        completed_stage_score = (
            sum(status in completed_statuses for _, status in stage_statuses)
            / max(1, len(stage_statuses))
        )
        # Mandatory execution failures are hard gates, not just one item in an
        # average. Visualization in particular must not be masked by many other
        # successful stages.
        mandatory_failed = any(
            stage in {"visualization", "semantic", "mart_execution", "kpi_execution", "validation"}
            and status in {"failed", "failure", "error", "errored"}
            for stage, status in stage_statuses
        )
        if mandatory_failed:
            completed_stage_score = 0.0

        dmf = state.dmf_quality_results or []
        dmf_available = [r for r in dmf if r.get("status") == "success"]
        dmf_score = len(dmf_available) / max(1, len(dmf))

        kpi_results = state.kpi_execution_results or []
        kpi_success = [r for r in kpi_results if r.status.value == "success"]
        kpi_score = len(kpi_success) / max(1, len(kpi_results))

        semantic_score = 1.0
        semantic_checks = [
            item for item in (state.stage_results or [])
            if item.get("stage") == WorkflowStage.SEMANTIC.value
        ]
        if semantic_checks:
            semantic_score = float(semantic_checks[-1].get("semantic_validation", {}).get("score", 0.0))

        model_score = 1.0 if state.validation_report and state.validation_report.failed_checks == 0 else 0.0

        scoring = state.kpi_scoring_artifact
        selection_score = 0.0
        if scoring and scoring.scores:
            selected = {str(name).lower() for name in scoring.selected_kpis}
            selected_scores = [s for s in scoring.scores if s.kpi_name.lower() in selected]
            if selected_scores:
                selection_score = sum(float(s.overall_score) for s in selected_scores) / len(selected_scores)

        insight_score = 1.0
        if state.insight_portfolio is not None:
            successful_names = {str(r.kpi_name).lower() for r in kpi_success}
            insights = state.insight_portfolio.insights
            if insights:
                supported = [i for i in insights if any(str(k).lower() in successful_names for k in i.supporting_kpis)]
                insight_score = len(supported) / len(insights)

        visualization_score = 0.0
        visualization_plan = getattr(state, "visualization_plan", None)
        planned_items = list(getattr(visualization_plan, "items", []) or []) if visualization_plan is not None else []
        visualization_results = list(getattr(state, "visualization_execution_results", []) or [])
        usable_visualizations = [r for r in visualization_results if visualization_result_is_usable(r)]
        if planned_items:
            visualization_score = min(1.0, len(usable_visualizations) / len(planned_items))
        # Empty/absent plans and successful SQL that produced unusable data are
        # zero coverage. Never use the absence of a plan as a perfect score.

        metrics = [
            {"metric_name": "stage_completion", "score": completed_stage_score, "threshold": threshold},
            {"metric_name": "data_quality_measurement_coverage", "score": dmf_score, "threshold": threshold},
            {"metric_name": "model_validation", "score": model_score, "threshold": threshold},
            {"metric_name": "kpi_execution_success", "score": kpi_score, "threshold": threshold},
            {"metric_name": "kpi_selection_quality", "score": selection_score, "threshold": kpi_selection_threshold},
            {"metric_name": "insight_evidence_coverage", "score": insight_score, "threshold": threshold},
            {"metric_name": "visualization_execution_coverage", "score": visualization_score, "threshold": visualization_coverage_threshold},
            {"metric_name": "semantic_contract_quality", "score": semantic_score, "threshold": threshold},
        ]

        report = self.evaluation_service.evaluate(metrics=metrics)

        state.evaluation_report = report
        failed_metrics = [
            {"metric_name": metric.metric_name, "score": metric.score, "threshold": metric.threshold}
            for metric in report.metrics
            if metric.status == EvaluationStatus.FAILED
        ]
        state.stage_results.append({
            "stage": WorkflowStage.EVALUATION.value,
            "status": "passed" if report.evaluation_status == EvaluationStatus.PASSED else "failed",
            "overall_score": report.overall_score,
            "evaluation_status": report.evaluation_status.value,
            "failed_metrics": failed_metrics,
            "metrics": [metric.model_dump(mode="json") for metric in report.metrics],
        })

        # Only passing reports may advance to product packaging. A failed
        # evaluation is a terminal release gate, not a successful stage handoff.
        if report.evaluation_status == EvaluationStatus.PASSED:
            state.current_stage = WorkflowStage.PRODUCT
        else:
            state.current_stage = WorkflowStage.EVALUATION
            state.workflow_status = WorkflowStatus.FAILED
            failure = "Evaluation gate failed: " + "; ".join(
                f"{item['metric_name']}={item['score']:.1%} (required {item['threshold']:.1%})"
                for item in failed_metrics
            )
            if failure not in state.errors:
                state.errors.append(failure)
            if state.workflow_run is not None:
                state.workflow_run.status = RunStatus.FAILED
                state.workflow_run.current_stage = WorkflowStage.EVALUATION.value

        return state