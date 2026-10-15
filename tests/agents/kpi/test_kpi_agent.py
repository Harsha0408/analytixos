from app.agents.kpi.kpi_agent import KPIAgent
from app.services.kpi.kpi_intelligence import KPIIntelligenceService
from app.artifacts.business_ontology import (
    BusinessConcept,
    BusinessOntology,
    BusinessProcess,
)
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
)
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
    KPIStatus,
)
from app.artifacts.kpi_capability import (
    KPICapability,
)
from app.artifacts.kpi_validation import (
    KPIValidationStatus,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class FakeReasoner:

    def infer_kpi_catalog(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
    ):

        return KPICatalog(
            kpis=[
                KPIDefinition(
                    name="average_review_rating",
                    description=(
                        "Average rating across reviews."
                    ),
                    formula="AVG(review.rating)",
                    required_fields=[
                        "review.rating"
                    ],
                    capability=KPICapability.AVG,
                    status=KPIStatus.CANDIDATE,
                    confidence=0.95,
                    computable=True,
                )
            ]
        )


class FakeIntelligence:
    def filter_with_llm(self, candidates, *, context):
        return list(candidates)

    def score_with_slm(self, candidates, *, context):
        return []

    def select_portfolio_with_llm(self, candidates, scores, *, context):
        return [candidate.name for candidate in candidates]

    def select_deterministic_portfolio(self, candidates, *, reason):
        return [candidate.name for candidate in candidates[:8]], [], f"test deterministic selection: {reason}"


class FakeValidator:

    def validate(
        self,
        catalog,
        mart_plan,
    ):

        from app.artifacts.kpi_validation import (
            KPIValidationReport,
        )

        return KPIValidationReport(
            overall_status=KPIValidationStatus.PASSED,
            issues=[],
            approved_kpis=[
                "average_review_rating"
            ],
            rejected_kpis=[],
        )


def make_business_ontology():

    return BusinessOntology(
        concepts=[
            BusinessConcept(
                name="review",
                description="Customer review.",
                confidence=0.95,
            )
        ],
        processes=[
            BusinessProcess(
                name="review submission",
                description="Review submission process.",
                involved_entities=[
                    "review"
                ],
                confidence=0.90,
            )
        ],
    )


def make_entity_blueprint():

    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="review",
                source_table="reviews",
                entity_type="review",
                primary_keys=[
                    "review_id"
                ],
                confidence=0.95,
            )
        ],
        relationships=[],
    )


def make_mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="reviews",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="review_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=[
                    "review_id"
                ],
                confidence=0.95,
            )
        ],
        relationships=[],
    )


def make_state():

    return PlatformFactoryState(
        project_name="test_project",
        current_stage=WorkflowStage.KPI,
        business_ontology=make_business_ontology(),
        entity_blueprint=make_entity_blueprint(),
        mart_plan=make_mart_plan(),
    )


def test_kpi_agent_discovers_kpis():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()

    result = agent.run(state)

    assert result.kpi_catalog is not None
    assert len(result.kpi_catalog.kpis) == 1

    assert (
        result.kpi_catalog.kpis[0].name
        == "average_review_rating"
    )


def test_kpi_agent_does_not_require_domain_vocabulary():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()

    result = agent.run(state)

    assert result.kpi_catalog is not None

    assert (
        result.kpi_catalog.kpis[0].capability
        == KPICapability.AVG
    )


def test_kpi_agent_requires_business_ontology():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()
    state.business_ontology = None

    try:
        agent.run(state)
        assert False

    except ValueError as exc:
        assert (
            "business ontology"
            in str(exc).lower()
        )


def test_kpi_agent_requires_entity_blueprint():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()
    state.entity_blueprint = None

    try:
        agent.run(state)
        assert False

    except ValueError as exc:
        assert (
            "entity blueprint"
            in str(exc).lower()
        )


def test_kpi_agent_requires_mart_plan():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()
    state.mart_plan = None

    try:
        agent.run(state)
        assert False

    except ValueError as exc:
        assert (
            "mart plan"
            in str(exc).lower()
        )


def test_kpi_agent_preserves_candidate_status():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()

    result = agent.run(state)

    assert (
        result.kpi_catalog.kpis[0].status
        == KPIStatus.CANDIDATE
    )


def test_kpi_agent_moves_to_next_stage():

    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=FakeIntelligence(),
    )

    state = make_state()

    result = agent.run(state)

    assert result.current_stage == WorkflowStage.VALIDATION

class EmptySemanticClient:
    def complete(self, prompt, schema, max_tokens):
        return {"keep": [], "rationale": "No semantic shortlist returned"}


class BrokenSemanticClient:
    def complete(self, prompt, schema, max_tokens):
        raise TimeoutError("semantic triage unavailable")


def test_kpi_agent_continues_with_validated_pool_when_semantic_shortlist_is_empty():
    intelligence = KPIIntelligenceService(
        connection=None,
        llm_client=EmptySemanticClient(),
        slm_client=BrokenSemanticClient(),
    )
    agent = KPIAgent(
        connection=None,
        reasoner=FakeReasoner(),
        validator=FakeValidator(),
        intelligence=intelligence,
    )
    state = make_state()

    result = agent.run(state)

    assert result.kpi_llm_shortlist == []
    assert result.kpi_selected_portfolio == ["average_review_rating"]
    assert result.kpi_catalog.kpis[0].status == KPIStatus.CANDIDATE
    assert result.kpi_scoring_artifact.selection_mode == "deterministic_validated_pool"
    assert "pending the normal KPI approval gate" in result.kpi_scoring_artifact.selection_rationale


class MultiKPIReasoner:
    def infer_kpi_catalog(self, business_ontology, entity_blueprint, mart_plan):
        return KPICatalog(kpis=[
            KPIDefinition(
                name="average_review_rating",
                description="Average rating across reviews.",
                formula="AVG(review.rating)", required_fields=["review.rating"],
                capability=KPICapability.AVG, status=KPIStatus.CANDIDATE,
                confidence=0.95, computable=True,
            ),
            KPIDefinition(
                name="total_review_count",
                description="Count of review records.",
                formula="COUNT(review.review_id)", required_fields=["review.review_id"],
                capability=KPICapability.COUNT, status=KPIStatus.CANDIDATE,
                confidence=0.91, computable=True,
            ),
        ])


class MultiKPIValidator:
    def validate(self, catalog, mart_plan):
        from app.artifacts.kpi_validation import KPIValidationReport
        return KPIValidationReport(
            overall_status=KPIValidationStatus.PASSED,
            issues=[],
            approved_kpis=[kpi.name for kpi in catalog.kpis],
            rejected_kpis=[],
        )


class RecommendOneIntelligence(FakeIntelligence):
    def select_portfolio_with_llm(self, candidates, scores, *, context):
        return [candidates[0].name] if candidates else []


def test_kpi_agent_keeps_all_validator_approved_candidates_visible_for_kpi_approval():
    agent = KPIAgent(
        connection=None,
        reasoner=MultiKPIReasoner(),
        validator=MultiKPIValidator(),
        intelligence=RecommendOneIntelligence(),
    )
    result = agent.run(make_state())

    assert [kpi.name for kpi in result.kpi_catalog.kpis] == [
        "average_review_rating", "total_review_count"
    ]
    # AI recommendations remain a preference signal, not the visible-catalog allowlist.
    assert result.kpi_selected_portfolio == ["average_review_rating"]
    assert all(kpi.status == KPIStatus.CANDIDATE for kpi in result.kpi_catalog.kpis)


def test_kpi_agent_preserves_rejected_candidates_and_run_artifacts(tmp_path, monkeypatch):
    import json
    import pytest
    from app.artifacts.kpi_validation import KPIValidationIssue, KPIValidationReport

    class RejectAllValidator:
        def validate(self, catalog, mart_plan):
            return KPIValidationReport(
                overall_status=KPIValidationStatus.FAILED,
                issues=[KPIValidationIssue(
                    kpi_name=kpi.name, status=KPIValidationStatus.FAILED,
                    message="synthetic field contract rejection for regression test",
                ) for kpi in catalog.kpis],
                approved_kpis=[], rejected_kpis=[kpi.name for kpi in catalog.kpis],
            )

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    monkeypatch.setenv("PLATFORM_TRACE_DIR", str(tmp_path / "observability"))
    monkeypatch.setenv("PLATFORM_RUNS_DIR", str(tmp_path / "runs"))
    agent = KPIAgent(
        connection=None, reasoner=FakeReasoner(), validator=RejectAllValidator(),
        intelligence=FakeIntelligence(),
    )
    state = make_state()
    with pytest.raises(ValueError, match="Candidates recorded=1"):
        agent.run(state)

    assert len(state.kpi_candidates) == 1
    assert state.kpi_candidates[0]["name"] == "average_review_rating"
    assert state.kpi_validation_report.rejected_kpis == ["average_review_rating"]
    assert state.kpi_discovery_diagnostics["candidate_count"] == 1
    assert len(state.kpi_discovery_diagnostics["validation_attempts"]) == 1

    run_root = tmp_path / "runs" / "test_project"
    discovered = json.loads((run_root / "artifacts" / "kpi" / "candidates_discovered.json").read_text())
    validation = json.loads((run_root / "artifacts" / "kpi" / "kpi_validation_final.json").read_text())
    assert discovered["candidates"][0]["name"] == "average_review_rating"
    assert validation["approved_kpis"] == []
    assert validation["rejected_kpis"] == ["average_review_rating"]
    events = [json.loads(line) for line in (run_root / "events.jsonl").read_text().splitlines()]
    event_names = [record["event"] for record in events]
    assert "kpi_candidates_discovered" in event_names
    assert "kpi_validation_completed" in event_names
    assert "kpi_stage_blocked_no_valid_definitions" in event_names


def test_kpi_agent_fallback_discovery_to_validation_is_end_to_end_for_dynamic_schema(tmp_path, monkeypatch):
    """Exercise real evidence construction, fallback definitions, validator and trace handoffs offline."""
    import json
    from app.services.cortex.cortex_kpi_reasoner import CortexKPIReasoner
    from app.services.kpi.kpi_validator import KPIValidator

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    monkeypatch.setenv("PLATFORM_TRACE_DIR", str(tmp_path / "observability"))
    monkeypatch.setenv("PLATFORM_RUNS_DIR", str(tmp_path / "runs"))

    class SchemaFallbackReasoner(CortexKPIReasoner):
        def _discover_candidates(self, *, evidence, capability_assessment=None):
            self.last_discovery_diagnostics.update({
                "mode": "deterministic_schema_fallback", "fallback_used": True,
                "attempts": 2, "attempt_events": [
                    {"phase": "candidate_discovery", "attempt": 1, "status": "contract_error"},
                    {"phase": "candidate_discovery", "attempt": 2, "status": "contract_error"},
                    {"phase": "candidate_discovery", "attempt": 3, "status": "completed", "strategy": "deterministic_schema_fallback"},
                ],
            })
            self.observed_evidence = evidence
            return self._build_deterministic_candidate_fallback(evidence, self._allowed_capabilities(capability_assessment))

    reasoner = SchemaFallbackReasoner(connection=None)
    state = make_state()
    agent = KPIAgent(
        connection=None, reasoner=reasoner, validator=KPIValidator(), intelligence=FakeIntelligence(),
    )
    result = agent.run(state)

    assert reasoner.observed_evidence["mart_objects"]
    assert result.kpi_candidates, "Candidates must be persisted to PlatformFactoryState before validation"
    assert result.kpi_validation_report.approved_kpis, "At least schema-supported fallback candidates should validate"
    assert result.kpi_discovery_diagnostics["fallback_used"] is True
    assert result.kpi_discovery_diagnostics["candidate_count"] == len(result.kpi_candidates)
    assert result.kpi_validated_candidates
    assert result.kpi_selected_portfolio

    run_root = tmp_path / "runs" / "test_project"
    evidence_file = run_root / "artifacts" / "kpi" / "analytical_evidence.json"
    candidates_file = run_root / "artifacts" / "kpi" / "candidates_discovered.json"
    validation_file = run_root / "artifacts" / "kpi" / "kpi_validation_final.json"
    assert evidence_file.exists() and candidates_file.exists() and validation_file.exists()
    evidence_on_disk = json.loads(evidence_file.read_text())
    candidates_on_disk = json.loads(candidates_file.read_text())
    validation_on_disk = json.loads(validation_file.read_text())
    assert evidence_on_disk == reasoner.observed_evidence
    assert len(candidates_on_disk["candidates"]) == len(result.kpi_candidates)
    assert set(validation_on_disk["approved_kpis"]) == set(result.kpi_validated_candidates)

    events = [json.loads(line) for line in (run_root / "events.jsonl").read_text().splitlines()]
    event_names = [item["event"] for item in events]
    for expected in (
        "kpi_evidence_ready", "kpi_candidates_discovered", "kpi_validation_completed",
        "kpi_candidates_validated", "kpi_selection_completed",
    ):
        assert expected in event_names
    indices = [event_names.index(name) for name in (
        "kpi_evidence_ready", "kpi_candidates_discovered", "kpi_validation_completed",
        "kpi_candidates_validated", "kpi_selection_completed",
    )]
    assert indices == sorted(indices), "Trace must preserve the evidence -> discover -> validate -> select order"
