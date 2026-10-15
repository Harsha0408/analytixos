from app.artifacts.evaluation_report import EvaluationStatus
from app.services.evaluation_service import EvaluationService
from app.state.platform_state import PlatformFactoryState
from app.services.evaluation_gate import evaluation_route


def _report(score: float):
    return EvaluationService().evaluate([
        {"metric_name": "release_gate", "score": score, "threshold": 0.8}
    ])


def test_evaluation_router_allows_product_only_for_passed_report():
    passed = PlatformFactoryState(project_name="gate-passed", evaluation_report=_report(1.0))
    failed = PlatformFactoryState(project_name="gate-failed", evaluation_report=_report(0.2))
    missing = PlatformFactoryState(project_name="gate-missing")

    assert passed.evaluation_report.evaluation_status == EvaluationStatus.PASSED
    assert evaluation_route(passed) == "product"
    assert evaluation_route(failed) == "__end__"
    assert evaluation_route(missing) == "__end__"
