import pytest
from pydantic import ValidationError

from app.artifacts.evaluation_report import (
    EvaluationMetric,
    EvaluationReport,
    EvaluationStatus,
)


def valid_metric():
    return EvaluationMetric(
        metric_name="kpi_quality",
        score=0.94,
        threshold=0.80,
        status=EvaluationStatus.PASSED,
    )


def valid_report():
    return EvaluationReport(
        overall_score=0.92,
        evaluation_status=EvaluationStatus.PASSED,
        metrics=[valid_metric()],
    )


def test_valid_evaluation_report():
    report = valid_report()

    assert report.overall_score == 0.92
    assert report.evaluation_status == EvaluationStatus.PASSED
    assert len(report.metrics) == 1


def test_empty_metrics_rejected():
    with pytest.raises(ValidationError):
        EvaluationReport(
            overall_score=0.9,
            evaluation_status=EvaluationStatus.PASSED,
            metrics=[],
        )


def test_empty_metric_name_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="",
            score=0.9,
            threshold=0.8,
            status=EvaluationStatus.PASSED,
        )


def test_score_above_one_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=1.1,
            threshold=0.8,
            status=EvaluationStatus.PASSED,
        )


def test_negative_score_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=-0.1,
            threshold=0.8,
            status=EvaluationStatus.PASSED,
        )


def test_threshold_above_one_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=0.9,
            threshold=1.1,
            status=EvaluationStatus.PASSED,
        )


def test_negative_threshold_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=0.9,
            threshold=-0.1,
            status=EvaluationStatus.PASSED,
        )


def test_invalid_status_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=0.9,
            threshold=0.8,
            status="invalid",
        )


def test_failed_evaluation_supported():
    report = EvaluationReport(
        overall_score=0.61,
        evaluation_status=EvaluationStatus.FAILED,
        metrics=[
            EvaluationMetric(
                metric_name="semantic_coverage",
                score=0.61,
                threshold=0.80,
                status=EvaluationStatus.FAILED,
            )
        ],
    )

    assert report.evaluation_status == EvaluationStatus.FAILED


def test_boundary_scores_allowed():
    metric = EvaluationMetric(
        metric_name="boundary",
        score=1.0,
        threshold=0.0,
        status=EvaluationStatus.PASSED,
    )

    assert metric.score == 1.0
    assert metric.threshold == 0.0


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        EvaluationMetric(
            metric_name="quality",
            score=0.9,
            threshold=0.8,
            status=EvaluationStatus.PASSED,
            hallucinated_field="bad",
        )
