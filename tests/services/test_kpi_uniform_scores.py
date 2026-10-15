from dataclasses import dataclass, field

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
    confidence: float = 0.8
    group_by: list[str] = field(default_factory=list)


class UniformScoreSLM:
    def complete(self, prompt, schema, max_tokens=4000):
        import json
        candidates = json.loads(prompt.split("CANDIDATES:\n", 1)[1])
        return {"scores": [{
            "kpi_name": item["name"],
            "business_relevance": 0.83,
            "decision_impact": 0.83,
            "actionability": 0.83,
            "interpretability": 0.83,
            "novelty": 0.83,
            "redundancy": 0.17,
            "analytical_coverage": 0.83,
            "overall_score": 0.83,
            "rationale": "same generic score",
        } for item in candidates]}


def test_uniform_slm_overall_scores_use_evidence_based_fallback():
    service = KPIIntelligenceService.__new__(KPIIntelligenceService)
    service.slm = UniformScoreSLM()
    candidates = [
        Candidate("Total Amount", "Sum of values", "SUM(t.amount)", ["t.amount"], confidence=0.9),
        Candidate("Distinct Events", "Distinct event count", "COUNT(DISTINCT t.event_id)", ["t.event_id"], dimensions=["t.channel"], confidence=0.7),
        Candidate("Average Delay", "Average elapsed duration", "AVG(t.delay)", ["t.delay"], dimensions=["t.day", "t.region"], confidence=0.6),
    ]
    scores = service.score_with_slm(candidates, context={"evidence": "test"})
    assert service.last_score_status == "deterministic_fallback"
    assert "same overall score" in service.last_score_error.lower()
    assert len(scores) == 3
    assert len({round(score.overall_score, 4) for score in scores}) > 1
