from dataclasses import dataclass, field

from app.services.kpi.kpi_intelligence import KPIIntelligenceService


@dataclass
class Candidate:
    name: str
    description: str = "meaningful measure"
    formula: str = "SUM(orders.amount)"
    required_fields: list[str] = field(default_factory=lambda: ["orders.amount"])
    dimensions: list[str] = field(default_factory=list)
    analytical_type: str = "aggregate"
    capability: str = "sum"
    confidence: float = 0.5


class BrokenClient:
    def complete(self, *args, **kwargs):
        raise TimeoutError("model timeout")


class EmptyClient:
    def complete(self, *args, **kwargs):
        return {"keep": [], "rationale": "No candidates survive"}


def test_llm_filter_failure_does_not_broaden_back_to_all_candidates():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    service.llm = BrokenClient()
    candidates = [Candidate("Total Sales"), Candidate("Order Count")]
    assert service.filter_with_llm(candidates, context={}) == []
    assert service.last_filter_status == "error"
    assert "TimeoutError" in service.last_filter_error


def test_explicit_empty_llm_shortlist_is_distinguished_from_provider_failure():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    service.llm = EmptyClient()
    candidates = [Candidate("Total Sales")]
    assert service.filter_with_llm(candidates, context={}) == []
    assert service.last_filter_status == "model_empty"
    assert service.last_filter_error is None


def test_deterministic_portfolio_selects_only_from_supplied_validated_candidates():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    candidates = [Candidate("Generic Measure", description="A supported business measure")]

    selected, scores, rationale = service.select_deterministic_portfolio(
        candidates,
        reason="semantic filtering unavailable",
    )

    assert selected == ["Generic Measure"]
    assert [score.kpi_name for score in scores] == ["Generic Measure"]
    assert "pending the normal KPI approval gate" in rationale


def test_deterministic_portfolio_can_retain_top_valid_candidate_for_review_below_soft_floor():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    candidates = [Candidate("Metric", description="x", formula="COUNT(*)", required_fields=["events.id"], confidence=0.0)]

    selected, scores, rationale = service.select_deterministic_portfolio(
        candidates,
        reason="portfolio scorer returned no selection",
    )

    assert selected == ["Metric"]
    assert scores[0].overall_score < service.MIN_SCORE
    assert "top evidenced candidate" in rationale
    assert "human approval" in rationale
