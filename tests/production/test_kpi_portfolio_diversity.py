from __future__ import annotations

from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus
from app.artifacts.kpi_intelligence import KPIScore
from app.services.kpi.kpi_intelligence import KPIIntelligenceService


class _NoCallClient:
    def complete(self, *args, **kwargs):
        raise AssertionError("This test exercises deterministic selection, not model calls")


def _candidate(name, capability, formula, field, *, entity="EntityA", dimensions=None, analytical_type="descriptive"):
    return KPIDefinition(
        name=name,
        description=f"Generic analytical measure {name}.",
        formula=formula,
        required_fields=[field],
        entity=entity,
        dimensions=dimensions or [],
        analytical_type=analytical_type,
        capability=capability,
        status=KPIStatus.APPROVED,
        confidence=0.9,
        computable=True,
    )


def _score(candidate, value=0.8):
    return KPIScore(
        kpi_name=candidate.name,
        business_relevance=value,
        decision_impact=value,
        actionability=value,
        interpretability=value,
        novelty=value,
        redundancy=0.1,
        analytical_coverage=value,
        overall_score=value,
        rationale="Uniform fixture score ensures diversity guards resolve ties.",
    )


def test_default_portfolio_avoids_operator_only_variants_and_preserves_diversity():
    candidates = [
        _candidate("Amount Sum", KPICapability.SUM, "SUM(Orders.amount)", "Orders.amount"),
        _candidate("Amount Average", KPICapability.AVG, "AVG(Orders.amount)", "Orders.amount"),
        _candidate("Amount Minimum", KPICapability.MIN, "MIN(Orders.amount)", "Orders.amount"),
        _candidate("Amount Maximum", KPICapability.MAX, "MAX(Orders.amount)", "Orders.amount"),
        _candidate("Amount Count", KPICapability.COUNT, "COUNT(Orders.amount)", "Orders.amount"),
        _candidate("Customer Count", KPICapability.COUNT_DISTINCT, "COUNT(DISTINCT Orders.customer_id)", "Orders.customer_id"),
        _candidate("Conditional Count", KPICapability.CONDITIONAL_COUNT, "COUNT_IF(Orders.status = 'active')", "Orders.status", analytical_type="comparative"),
        _candidate("Amount Ratio", KPICapability.RATIO, "SUM(Orders.amount) / COUNT(Orders.amount)", "Orders.amount", analytical_type="diagnostic"),
        _candidate("Event Count", KPICapability.COUNT_DISTINCT, "COUNT(DISTINCT Events.event_id)", "Events.event_id", entity="Events"),
        _candidate("Lagged Amount", KPICapability.WINDOW, "LAG(Orders.amount) OVER (ORDER BY Orders.event_date)", "Orders.amount", dimensions=["Orders.event_date"], analytical_type="trend"),
        _candidate("Review Classifications", KPICapability.TEXT_AI, "AI_CLASSIFY(Feedback.description, labels)", "Feedback.description", entity="Feedback", analytical_type="distribution"),
    ]
    scores = [_score(candidate) for candidate in candidates]
    service = KPIIntelligenceService(None, llm_client=_NoCallClient(), slm_client=_NoCallClient())
    selected_names = service.select_portfolio(candidates, scores)

    assert 1 <= len(selected_names) <= service.MAX_FINAL_KPIS
    scalar_variants = {"Amount Sum", "Amount Average", "Amount Minimum", "Amount Maximum", "Amount Count"}
    assert len(set(selected_names) & scalar_variants) <= 1
    # A diverse candidate pool should not collapse to only scalar aggregates.
    selected_by_name = {candidate.name: candidate for candidate in candidates if candidate.name in selected_names}
    families = {service._capability_family(candidate) for candidate in selected_by_name.values()}
    assert len(families) >= 3
    # Selection only returns names from the supplied validated universe; it never deletes catalogue candidates.
    assert set(selected_names).issubset({candidate.name for candidate in candidates})
