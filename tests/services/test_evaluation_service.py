from app.artifacts.evaluation_report import (
    EvaluationReport,
    EvaluationStatus,
)
from app.services.evaluation_service import EvaluationService

def test_evaluation_passes_when_all_metrics_meet_thresholds():

    service = EvaluationService()

    report = service.evaluate(
        metrics=[
            {
                "metric_name": "kpi_coverage",
                "score": 0.95,
                "threshold": 0.80,
            },
            {
                "metric_name": "structural_validity",
                "score": 1.00,
                "threshold": 0.90,
            },
            {
                "metric_name": "computability",
                "score": 0.90,
                "threshold": 0.80,
            },
        ]
    )

    assert isinstance(report, EvaluationReport)
    assert report.evaluation_status == EvaluationStatus.PASSED
    assert report.overall_score == 0.95

    assert len(report.metrics) == 3

    for metric in report.metrics:
        assert metric.status == EvaluationStatus.PASSED


def test_evaluation_fails_when_metric_is_below_threshold():

    service = EvaluationService()

    report = service.evaluate(
        metrics=[
            {
                "metric_name": "kpi_coverage",
                "score": 0.60,
                "threshold": 0.80,
            },
            {
                "metric_name": "structural_validity",
                "score": 1.00,
                "threshold": 0.90,
            },
        ]
    )

    assert report.evaluation_status == EvaluationStatus.FAILED

    failed_metrics = [
        metric
        for metric in report.metrics
        if metric.status == EvaluationStatus.FAILED
    ]

    assert len(failed_metrics) == 1
    assert failed_metrics[0].metric_name == "kpi_coverage"


def test_evaluation_calculates_average_score():

    service = EvaluationService()

    report = service.evaluate(
        metrics=[
            {
                "metric_name": "metric_a",
                "score": 0.80,
                "threshold": 0.70,
            },
            {
                "metric_name": "metric_b",
                "score": 1.00,
                "threshold": 0.90,
            },
        ]
    )

    assert report.overall_score == 0.90


def test_evaluation_rejects_empty_metrics():

    service = EvaluationService()

    try:
        service.evaluate(metrics=[])
        assert False
    except ValueError as exc:
        assert "metric" in str(exc).lower()


def test_evaluation_rejects_invalid_score():

    service = EvaluationService()

    try:
        service.evaluate(
            metrics=[
                {
                    "metric_name": "metric_a",
                    "score": 1.5,
                    "threshold": 0.80,
                }
            ]
        )
        assert False
    except ValueError:
        assert True