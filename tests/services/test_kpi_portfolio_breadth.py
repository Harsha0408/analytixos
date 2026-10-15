from dataclasses import dataclass, field

from app.artifacts.kpi_intelligence import KPIScore
from app.services.kpi.kpi_intelligence import KPIIntelligenceService


@dataclass
class Candidate:
    name: str
    description: str
    formula: str
    required_fields: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    analytical_type: str = "aggregate"
    capability: str = "sum"


class NarrowPortfolioClient:
    """Simulates an LLM returning only a tiny subset of a broad valid pool."""
    def complete(self, prompt, schema, max_tokens=2500):
        return {"selected_kpis": ["Measure 01"], "rationale": "Model preferred one metric."}


def _candidate(index: int) -> Candidate:
    return Candidate(
        name=f"Measure {index:02d}",
        description=f"Evidence-backed metric for distinct measure {index}.",
        formula=f"SUM(entity.measure_{index:02d})",
        required_fields=[f"entity.measure_{index:02d}"],
        capability="sum",
    )


def _score(candidate: Candidate) -> KPIScore:
    return KPIScore(
        kpi_name=candidate.name,
        business_relevance=0.8,
        decision_impact=0.8,
        actionability=0.8,
        interpretability=0.9,
        novelty=0.8,
        redundancy=0.1,
        analytical_coverage=0.8,
        overall_score=0.8,
        rationale="Candidate has a distinct validated field and formula.",
    )


def test_llm_narrow_selection_is_supplemented_then_capped_to_dashboard_default_of_eight():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    service.llm = NarrowPortfolioClient()
    candidates = [_candidate(index) for index in range(1, 11)]
    scores = [_score(candidate) for candidate in candidates]

    selected = service.select_portfolio_with_llm(candidates, scores, context={})

    assert len(selected) == 8
    assert selected[0] == "Measure 01"
    assert set(selected).issubset({candidate.name for candidate in candidates})
    assert service.last_portfolio_status == "success"


def test_portfolio_still_respects_configured_maximum():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    service.llm = NarrowPortfolioClient()
    service.MAX_FINAL_KPIS = 5
    candidates = [_candidate(index) for index in range(1, 11)]
    scores = [_score(candidate) for candidate in candidates]

    selected = service.select_portfolio_with_llm(candidates, scores, context={})

    assert len(selected) == 5
    assert selected[0] == "Measure 01"
