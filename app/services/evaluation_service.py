from __future__ import annotations

from app.artifacts.evaluation_report import (
    EvaluationMetric,
    EvaluationReport,
    EvaluationStatus,
)


class EvaluationService:
    """
    Deterministically evaluates platform metrics.

    The service does not generate metrics and does not infer
    business meaning.

    Inputs:
        - metric_name
        - score
        - threshold

    Outputs:
        - metric-level pass/fail
        - normalized overall score
        - overall evaluation status
    """

    def evaluate(
        self,
        metrics: list[dict],
    ) -> EvaluationReport:

        if not metrics:
            raise ValueError(
                "Evaluation requires at least one metric"
            )

        evaluation_metrics = []

        for metric in metrics:

            if not isinstance(metric, dict):
                raise ValueError(
                    "Evaluation metrics must be dictionaries"
                )

            try:
                metric_name = metric["metric_name"]
                score = metric["score"]
                threshold = metric["threshold"]
            except KeyError as exc:
                raise ValueError(
                    "Evaluation metric is missing "
                    f"required field: {exc.args[0]}"
                ) from exc

            evaluation_metric = EvaluationMetric(
                metric_name=metric_name,
                score=score,
                threshold=threshold,
                status=(
                    EvaluationStatus.PASSED
                    if score >= threshold
                    else EvaluationStatus.FAILED
                ),
            )

            evaluation_metrics.append(
                evaluation_metric
            )

        overall_score = round(
            sum(
                metric.score
                for metric in evaluation_metrics
            )
            / len(evaluation_metrics),
            10,
        )

        evaluation_status = (
            EvaluationStatus.PASSED
            if all(
                metric.status
                == EvaluationStatus.PASSED
                for metric in evaluation_metrics
            )
            else EvaluationStatus.FAILED
        )

        return EvaluationReport(
            overall_score=overall_score,
            evaluation_status=evaluation_status,
            metrics=evaluation_metrics,
        )
