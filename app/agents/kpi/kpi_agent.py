from __future__ import annotations
import hashlib
import json
import logging

logger = logging.getLogger(__name__)

from app.agents.base.base_agent import BaseAgent
from app.artifacts.kpi_catalog import KPIStatus

from app.services.cortex.cortex_kpi_reasoner import (
    CortexKPIReasoner,
)

from app.services.kpi.kpi_validator import (
    KPIValidator,
)
from app.services.kpi.kpi_intelligence import KPIIntelligenceService
from app.services.observability.run_trace import RunTrace
from app.services.observability.run_control import RUN_CONTROL, current_run_id

from app.state.platform_state import (
    ApprovalStatus,
    PlatformFactoryState,
    WorkflowStage,
)


class KPIAgent(BaseAgent):
    """
    Discovers KPI definitions through Cortex and validates them
    deterministically.

    Cortex:
        - reasons over supplied analytical evidence
        - proposes KPI meaning

    Validator:
        - checks fields
        - checks formulas
        - checks datatypes
        - checks computational uniqueness

    This agent does not:
        - generate SQL
        - execute SQL
        - infer joins
        - mutate mart structures
    """

    def __init__(
        self,
        connection,
        reasoner: CortexKPIReasoner | None = None,
        validator: KPIValidator | None = None,
        intelligence: KPIIntelligenceService | None = None,
        gateway=None,
    ):

        self.connection = connection
        self.gateway = gateway

        self.reasoner = (
            reasoner
            or CortexKPIReasoner(
                connection
            )
        )

        self.validator = (
            validator
            or KPIValidator()
        )
        self.intelligence = (
            intelligence
            or KPIIntelligenceService(connection, gateway=gateway)
        )

    @property
    def name(self) -> str:
        return "kpi_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        # ======================================================
        # PRECONDITIONS
        # ======================================================

        if state.business_ontology is None:
            raise ValueError(
                "KPIAgent requires a business ontology"
            )

        if state.entity_blueprint is None:
            raise ValueError(
                "KPIAgent requires an entity blueprint"
            )

        if state.mart_plan is None:
            raise ValueError(
                "KPIAgent requires a mart plan"
            )

        logger.debug(
            "\n"
            "=================================================="
        )

        logger.debug(
            "KPI AGENT START"
        )

        logger.debug(
            "Project:",
            state.project_name,
        )

        logger.debug(
            "Mart objects:",
            [
                obj.name
                for obj in state.mart_plan.objects
            ],
        )

        logger.debug(
            "==================================================\n"
        )

        # A trace is initialized per agent invocation, but shares the workflow run
        # identity with LangGraph so candidate JSON can be followed across state
        # compaction, checkpoints, and later consumers.
        trace = RunTrace()

        def trace_phase(event: str, status: str, *, details: dict | None = None, error: str | None = None) -> None:
            try:
                trace.emit(state, stage=WorkflowStage.KPI.value, status=status, event=event, details=details or {}, error=error)
            except Exception as trace_exc:  # observability must not mask the primary KPI result
                logger.warning("kpi_trace_emit_failed event=%s error=%s", event, trace_exc)
            # Progress is updated at useful KPI sub-phase boundaries. This keeps
            # the customer progress fragment alive during a long Cortex stage
            # instead of showing a frozen generic label for the entire operation.
            run_id = current_run_id() or getattr(state, "correlation_id", None)
            phase_labels = {
                "kpi_evidence_build_started": "kpi_evidence",
                "kpi_evidence_ready": "kpi_discovery",
                "kpi_candidates_discovered": "kpi_validation",
                "kpi_validation_started": "kpi_validation",
                "kpi_validation_completed": "kpi_selection",
                "kpi_candidates_validated": "kpi_selection",
                "kpi_selection_started": "kpi_selection",
                "kpi_selection_completed": "kpi_ready",
            }
            phase = phase_labels.get(event)
            if run_id and phase:
                try:
                    RUN_CONTROL.record(run_id, status="running", stage=phase)
                except Exception as progress_exc:
                    logger.debug("kpi_progress_update_skipped event=%s error=%s", event, progress_exc)

        def write_artifact(name: str, payload) -> dict | None:
            try:
                return trace.write_artifact(state, name, payload)
            except Exception as artifact_exc:
                logger.warning("kpi_artifact_write_failed artifact=%s error=%s", name, artifact_exc)
                return None

        # Clear stale per-attempt outputs before a fresh discovery pass. A resumed
        # checkpoint must not make prior-run candidates look like current results.
        state.kpi_candidates = []
        state.kpi_validated_candidates = []
        state.kpi_llm_shortlist = []
        state.kpi_discovery_diagnostics = {}
        state.kpi_validation_report = None

        # ======================================================
        # 1. ANALYTICAL EVIDENCE -> CORTEX DISCOVERY
        # ======================================================
        trace_phase(
            "kpi_evidence_build_started", "running",
            details={"inputs": [
                {"artifact": "business_ontology", "present": state.business_ontology is not None},
                {"artifact": "entity_blueprint", "present": state.entity_blueprint is not None},
                {"artifact": "mart_plan", "present": state.mart_plan is not None},
            ]},
        )
        evidence_payload = None
        evidence_ref = None
        build_evidence = getattr(self.reasoner, "_build_compact_evidence", None)
        if callable(build_evidence):
            try:
                evidence_kwargs = {
                    "business_ontology": state.business_ontology,
                    "entity_blueprint": state.entity_blueprint,
                    "mart_plan": state.mart_plan,
                }
                if isinstance(self.reasoner, CortexKPIReasoner):
                    evidence_kwargs["text_intelligence_report"] = getattr(state, "text_intelligence_report", None)
                evidence_payload = build_evidence(**evidence_kwargs)
                encoded_evidence = json.dumps(evidence_payload, default=str, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                evidence_fingerprint = hashlib.sha256(encoded_evidence).hexdigest()
                evidence_ref = write_artifact("kpi/analytical_evidence.json", evidence_payload)
                trace_phase(
                    "kpi_evidence_ready", "success",
                    details={
                        "content_fingerprint": evidence_fingerprint,
                        "summary": {
                            "business_concepts": len(evidence_payload.get("business_concepts", []) or []),
                            "business_processes": len(evidence_payload.get("business_processes", []) or []),
                            "entities": len(evidence_payload.get("entities", []) or []),
                            "relationships": len(evidence_payload.get("relationships", []) or []),
                            "mart_objects": len(evidence_payload.get("mart_objects", []) or []),
                            "mart_columns": sum(len(obj.get("columns", []) or []) for obj in (evidence_payload.get("mart_objects", []) or []) if isinstance(obj, dict)),
                            "materialized_text_ai_features": len(evidence_payload.get("text_ai_features", []) or []),
                        },
                        "outputs": [evidence_ref] if evidence_ref else [{"artifact": "kpi/analytical_evidence.json", "status": "not_persisted"}],
                    },
                )
            except Exception as evidence_exc:
                # Do not fabricate an evidence object. The reasoner remains the
                # owner of discovery and will raise its real error if evidence
                # construction itself is impossible.
                trace_phase("kpi_evidence_summary_unavailable", "partial", error=str(evidence_exc), details={"phase": "diagnostic_evidence_serialization"})

        discovery_kwargs = {
            "business_ontology": state.business_ontology,
            "entity_blueprint": state.entity_blueprint,
            "mart_plan": state.mart_plan,
        }
        if state.cortex_capability_assessment is not None:
            discovery_kwargs["capability_assessment"] = state.cortex_capability_assessment
        # Pass the exact evidence object that was just written to the run bundle
        # into the real Cortex reasoner. Test doubles/other reasoners retain their
        # existing public contract and build/consume evidence in their own way.
        if evidence_payload is not None and isinstance(self.reasoner, CortexKPIReasoner):
            discovery_kwargs["evidence_payload"] = evidence_payload
        try:
            catalog = self.reasoner.infer_kpi_catalog(**discovery_kwargs)
        except Exception as discovery_exc:
            failed_diagnostics = dict(getattr(self.reasoner, "last_discovery_diagnostics", {}) or {})
            # Even when enrichment cannot form a valid KPI catalog, preserve the
            # discovered candidate evidence in PlatformFactoryState and the run bundle.
            # These are explicitly raw/normalized candidates, not executable KPIs.
            discovered = getattr(self.reasoner, "last_discovered_candidates", []) or []
            state.kpi_candidates = [dict(item) for item in discovered if isinstance(item, dict)]
            failed_candidate_bytes = json.dumps(state.kpi_candidates, default=str, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            failed_diagnostics.update({
                "status": "failed",
                "failure_phase": "candidate_discovery_or_enrichment",
                "failure_type": type(discovery_exc).__name__,
                "failure_reason": str(discovery_exc),
                "evidence_artifact": evidence_ref,
                "candidate_count": len(state.kpi_candidates),
                "candidate_names": [item.get("name") for item in state.kpi_candidates],
                "candidate_fingerprint": hashlib.sha256(failed_candidate_bytes).hexdigest(),
            })
            state.kpi_discovery_diagnostics = failed_diagnostics
            failed_candidate_ref = write_artifact("kpi/candidates_discovered_before_failure.json", {
                "run_context": {"project": state.project_name, "stage": WorkflowStage.KPI.value},
                "discovery": failed_diagnostics,
                "candidates": state.kpi_candidates,
                "executable_definitions_created": False,
            })
            failure_artifact = write_artifact("kpi/kpi_discovery_failure.json", {
                "failure_type": type(discovery_exc).__name__,
                "failure_reason": str(discovery_exc),
                "diagnostics": failed_diagnostics,
                "evidence_artifact": evidence_ref,
                "candidate_artifact": failed_candidate_ref,
            })
            trace_phase(
                "kpi_discovery_failed", "failed",
                details={
                    "failure_phase": "candidate_discovery_or_enrichment",
                    "failure_type": type(discovery_exc).__name__,
                    "evidence_fingerprint": failed_diagnostics.get("evidence_fingerprint"),
                    "inputs": [evidence_ref] if evidence_ref else [],
                    "outputs": [ref for ref in (failed_candidate_ref, failure_artifact) if ref] or [],
                    "candidate_count": len(state.kpi_candidates),
                    "candidate_names": failed_diagnostics.get("candidate_names", [])[:40],
                    "attempt_events": failed_diagnostics.get("attempt_events", []),
                    "execution_attempts": failed_diagnostics.get("execution_attempts", []),
                }, error=str(discovery_exc),
            )
            raise

        # Persist the exact candidate contract to PlatformFactoryState BEFORE
        # validation. Previously the zero-approved branch raised first, erasing the
        # candidates from counters, checkpoints, and the user's run trace.
        discovery_diagnostics = dict(getattr(self.reasoner, "last_discovery_diagnostics", {}) or {})
        if evidence_ref:
            discovery_diagnostics["evidence_artifact"] = evidence_ref
        if evidence_payload is not None:
            discovery_diagnostics["evidence_fingerprint"] = hashlib.sha256(
                json.dumps(evidence_payload, default=str, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        candidate_payload = [k.model_dump(mode="json") for k in catalog.kpis]
        state.kpi_catalog = catalog
        state.kpi_candidates = candidate_payload
        discovery_diagnostics["candidate_count"] = len(candidate_payload)
        discovery_diagnostics["candidate_names"] = [item.get("name") for item in candidate_payload]
        candidate_bytes = json.dumps(candidate_payload, default=str, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        discovery_diagnostics["candidate_fingerprint"] = hashlib.sha256(candidate_bytes).hexdigest()
        state.kpi_discovery_diagnostics = discovery_diagnostics
        candidate_ref = write_artifact("kpi/candidates_discovered.json", {
            "run_context": {"project": state.project_name, "stage": WorkflowStage.KPI.value},
            "discovery": discovery_diagnostics,
            "candidates": candidate_payload,
        })
        state.kpi_discovery_diagnostics["candidate_artifact"] = candidate_ref
        trace_phase(
            "kpi_candidates_discovered", "success" if candidate_payload else "failed",
            details={
                "candidate_count": len(candidate_payload),
                "discovery_mode": discovery_diagnostics.get("mode", "unknown"),
                "fallback_used": bool(discovery_diagnostics.get("fallback_used")),
                "content_fingerprint": discovery_diagnostics["candidate_fingerprint"],
                "inputs": [evidence_ref] if evidence_ref else [{"artifact": "business_ontology/entity_blueprint/mart_plan", "status": "referenced_from_state"}],
                "outputs": [candidate_ref] if candidate_ref else [{"artifact": "kpi/candidates_discovered.json", "status": "not_persisted"}],
                "candidate_names": discovery_diagnostics["candidate_names"][:40],
                "attempt_events": discovery_diagnostics.get("attempt_events", []),
                "execution_attempts": discovery_diagnostics.get("execution_attempts", []),
            },
            error="Discovery returned no candidates" if not candidate_payload else None,
        )
        logger.info(
            "kpi_candidates_discovered count=%d mode=%s fallback=%s fingerprint=%s",
            len(candidate_payload), discovery_diagnostics.get("mode"), discovery_diagnostics.get("fallback_used", False), discovery_diagnostics["candidate_fingerprint"],
        )
        if discovery_diagnostics.get("fallback_used"):
            state.stage_results.append({
                "stage": WorkflowStage.KPI.value,
                "status": "partial",
                "reason": "Cortex candidate discovery could not satisfy the response contract; schema-grounded simple KPIs were generated and remain subject to deterministic validation and user approval.",
                "discovery": discovery_diagnostics,
            })

        # ======================================================
        # 2. DISPLAY DISCOVERED CATALOG
        # ======================================================

        logger.debug(
            "\n========== KPI CATALOG FROM CORTEX =========="
        )

        for index, kpi in enumerate(
            catalog.kpis,
            start=1,
        ):

            logger.debug(
                f"{index}. {kpi.name}"
            )

            logger.debug(
                "   capability:",
                kpi.capability.value
                if hasattr(
                    kpi.capability,
                    "value",
                )
                else kpi.capability,
            )

            logger.debug(
                "   formula:",
                kpi.formula,
            )

            logger.debug(
                "   required_fields:",
                kpi.required_fields,
            )

            logger.debug(
                "   confidence:",
                kpi.confidence,
            )

            logger.debug(
                "   computable:",
                kpi.computable,
            )

        logger.debug(
            "=============================================\n"
        )

        # ======================================================
        # 3. DETERMINISTIC VALIDATION
        # ======================================================

        trace_phase(
            "kpi_validation_started", "running",
            details={"candidate_count": len(catalog.kpis), "inputs": [candidate_ref] if candidate_ref else []},
        )
        validation_report = self.validator.validate(catalog=catalog, mart_plan=state.mart_plan)
        validation_attempts = [{
            "attempt": 1,
            "candidate_count": len(catalog.kpis),
            "approved_count": len(validation_report.approved_kpis),
            "rejected_count": len(validation_report.rejected_kpis),
            "issues": [issue.model_dump(mode="json") for issue in validation_report.issues],
        }]
        state.kpi_validation_report = validation_report
        validation_ref = write_artifact("kpi/kpi_validation_attempt_1.json", validation_report)
        trace_phase(
            "kpi_validation_completed", "success" if validation_report.approved_kpis else "failed",
            details={
                "candidate_count": len(catalog.kpis),
                "approved_count": len(validation_report.approved_kpis),
                "rejected_count": len(validation_report.rejected_kpis),
                "issues": [issue.model_dump(mode="json") for issue in validation_report.issues],
                "inputs": [candidate_ref] if candidate_ref else [],
                "outputs": [validation_ref] if validation_ref else [],
            },
            error=None if validation_report.approved_kpis else "No discovered KPI passed deterministic validation",
        )
        logger.info(
            "kpi_validation_result candidates=%d approved=%d rejected=%d issues=%d",
            len(catalog.kpis), len(validation_report.approved_kpis), len(validation_report.rejected_kpis), len(validation_report.issues),
        )
        for issue in validation_report.issues:
            logger.warning("kpi_validation_issue candidate=%s status=%s reason=%s", issue.kpi_name, issue.status.value, issue.message)

        # Bounded recovery: if AI-enriched candidates all fail, try one fresh batch
        # of simple schema-grounded definitions and run the SAME validator again.
        # This never bypasses governance and never retries the identical candidates.
        if not validation_report.approved_kpis:
            fallback_candidates = []
            try:
                fallback_builder = getattr(self.reasoner, "_build_deterministic_candidate_fallback", None)
                evidence_builder = getattr(self.reasoner, "_build_compact_evidence", None)
                definition_builder = getattr(self.reasoner, "_deterministic_kpi_definition", None)
                allowed_builder = getattr(self.reasoner, "_allowed_capabilities", None)
                if all(callable(fn) for fn in (fallback_builder, evidence_builder, definition_builder, allowed_builder)):
                    if evidence_payload is not None:
                        recovery_evidence = evidence_payload
                    else:
                        recovery_kwargs = {
                            "business_ontology": state.business_ontology,
                            "entity_blueprint": state.entity_blueprint,
                            "mart_plan": state.mart_plan,
                        }
                        if isinstance(self.reasoner, CortexKPIReasoner):
                            recovery_kwargs["text_intelligence_report"] = getattr(state, "text_intelligence_report", None)
                        recovery_evidence = evidence_builder(**recovery_kwargs)
                    allowed = allowed_builder(state.cortex_capability_assessment)
                    raw_fallback = fallback_builder(recovery_evidence, allowed)
                    known_names = {item.name.strip().casefold() for item in catalog.kpis}
                    for candidate in raw_fallback:
                        try:
                            definition = definition_builder(candidate)
                        except Exception as definition_exc:
                            logger.warning("kpi_recovery_candidate_build_failed name=%s error=%s", candidate.get("name"), definition_exc)
                            continue
                        if definition.name.strip().casefold() not in known_names:
                            fallback_candidates.append(definition)
                            known_names.add(definition.name.strip().casefold())
            except Exception as recovery_exc:
                logger.warning("kpi_validation_recovery_unavailable error_type=%s error=%s", type(recovery_exc).__name__, recovery_exc)
                state.kpi_discovery_diagnostics["validation_recovery_error"] = f"{type(recovery_exc).__name__}: {recovery_exc}"

            if fallback_candidates:
                from app.artifacts.kpi_catalog import KPICatalog
                recovery_catalog = KPICatalog(kpis=[*catalog.kpis, *fallback_candidates])
                recovery_payload = [item.model_dump(mode="json") for item in fallback_candidates]
                state.kpi_candidates = [*state.kpi_candidates, *recovery_payload]
                recovery_ref = write_artifact("kpi/kpi_validation_recovery_candidates.json", {
                    "recovery_reason": "Initial candidate set had no validator-approved KPI",
                    "initial_candidate_count": len(catalog.kpis),
                    "recovery_candidate_count": len(fallback_candidates),
                    "candidates": recovery_payload,
                })
                trace_phase(
                    "kpi_validation_recovery_started", "running",
                    details={
                        "initial_approved_count": 0, "recovery_candidate_count": len(fallback_candidates),
                        "strategy": "fresh_deterministic_schema_fallback_then_same_validator",
                        "inputs": [validation_ref] if validation_ref else [],
                        "outputs": [recovery_ref] if recovery_ref else [],
                    },
                )
                recovery_report = self.validator.validate(catalog=recovery_catalog, mart_plan=state.mart_plan)
                validation_attempts.append({
                    "attempt": 2, "strategy": "deterministic_schema_fallback",
                    "candidate_count": len(recovery_catalog.kpis),
                    "recovery_candidate_count": len(fallback_candidates),
                    "approved_count": len(recovery_report.approved_kpis),
                    "rejected_count": len(recovery_report.rejected_kpis),
                    "issues": [issue.model_dump(mode="json") for issue in recovery_report.issues],
                })
                recovery_validation_ref = write_artifact("kpi/kpi_validation_attempt_2.json", recovery_report)
                trace_phase(
                    "kpi_validation_recovery_completed", "success" if recovery_report.approved_kpis else "failed",
                    details={
                        "candidate_count": len(recovery_catalog.kpis),
                        "recovery_candidate_count": len(fallback_candidates),
                        "approved_count": len(recovery_report.approved_kpis),
                        "rejected_count": len(recovery_report.rejected_kpis),
                        "issues": [issue.model_dump(mode="json") for issue in recovery_report.issues],
                        "inputs": [recovery_ref] if recovery_ref else [],
                        "outputs": [recovery_validation_ref] if recovery_validation_ref else [],
                    },
                    error=None if recovery_report.approved_kpis else "Schema-grounded recovery definitions also failed validation",
                )
                if recovery_report.approved_kpis:
                    catalog = recovery_catalog
                    validation_report = recovery_report
                    state.kpi_catalog = catalog
                    state.kpi_validation_report = validation_report
                    discovery_diagnostics = dict(state.kpi_discovery_diagnostics)
                    discovery_diagnostics["validation_recovery_used"] = True
                    state.kpi_discovery_diagnostics = discovery_diagnostics
                    state.stage_results.append({
                        "stage": WorkflowStage.KPI.value, "status": "partial",
                        "reason": "Initial KPI candidates failed validation; a fresh schema-grounded candidate set passed the same deterministic validator.",
                    })
            else:
                trace_phase(
                    "kpi_validation_recovery_skipped", "partial",
                    details={"reason": "No novel schema-grounded candidates were available beyond the already-tested set", "initial_candidate_count": len(catalog.kpis)},
                )

        state.kpi_discovery_diagnostics["validation_attempts"] = validation_attempts
        final_validation_ref = write_artifact("kpi/kpi_validation_final.json", validation_report)
        state.kpi_discovery_diagnostics["validation_final_artifact"] = final_validation_ref
        if not validation_report.approved_kpis:
            failure_issues = "; ".join(
                f"{issue.kpi_name}: {issue.message}" for issue in validation_report.issues[:12]
            ) or "validator did not return candidate-level issue details"
            trace_phase(
                "kpi_stage_blocked_no_valid_definitions", "failed",
                details={
                    "attempt_count": len(validation_attempts), "candidate_count": len(state.kpi_candidates),
                    "approved_count": 0, "validation_attempts": validation_attempts,
                    "inputs": [final_validation_ref] if final_validation_ref else [],
                },
                error=f"No executable KPI contract remained. {failure_issues}",
            )
            logger.error("kpi_stage_blocked_no_valid_definitions candidates=%d attempts=%d reasons=%s", len(state.kpi_candidates), len(validation_attempts), failure_issues)
            raise ValueError(
                "KPI validation rejected every discovered and recovery candidate; no executable analytical contract remains. "
                f"Candidates recorded={len(state.kpi_candidates)}; validation attempts={len(validation_attempts)}; issues: {failure_issues}"
            )

        trace_phase(
            "kpi_candidates_validated", "success",
            details={
                "candidate_count": len(state.kpi_candidates),
                "approved_count": len(validation_report.approved_kpis),
                "rejected_count": len(validation_report.rejected_kpis),
                "approved_names": list(validation_report.approved_kpis),
                "inputs": [candidate_ref] if candidate_ref else [],
                "outputs": [final_validation_ref] if final_validation_ref else [],
            },
        )

        # ======================================================
        # 4. LLM-FIRST KPI INTELLIGENCE SELECTION
        # ======================================================
        trace_phase("kpi_selection_started", "running", details={"approved_candidate_count": len(validation_report.approved_kpis), "inputs": [final_validation_ref] if final_validation_ref else []})

        approved_candidates = [
            kpi for kpi in catalog.kpis
            if kpi.name in set(validation_report.approved_kpis)
        ]
        state.kpi_validated_candidates = list(validation_report.approved_kpis)
        state.kpi_llm_shortlist = []
        context = {
            "business_ontology": state.business_ontology.model_dump(mode="json"),
            "entity_blueprint": state.entity_blueprint.model_dump(mode="json"),
            "analytical_model": state.analytical_model_plan.model_dump(mode="json") if state.analytical_model_plan else {},
            "data_quality": state.cleaned_data_quality_profile.model_dump(mode="json") if state.cleaned_data_quality_profile else {},
        }
        discovery_fallback = bool((state.kpi_discovery_diagnostics or {}).get("fallback_used"))
        if discovery_fallback:
            llm_shortlist = []
            filter_status = "skipped_after_schema_fallback"
            filter_error = "Cortex structured candidate discovery failed; using validated schema-derived metrics without additional sequential selection calls."
            state.kpi_llm_shortlist = []
        else:
            llm_shortlist = self.intelligence.filter_with_llm(approved_candidates, context=context)
            state.kpi_llm_shortlist = [k.name for k in llm_shortlist]
            filter_status = getattr(self.intelligence, "last_filter_status", "unknown")
            filter_error = getattr(self.intelligence, "last_filter_error", None)
        selection_mode = "llm_semantic_portfolio"
        fallback_reason = None
        scoring_mode = "slm"
        scoring_fallback_reason = None

        if llm_shortlist:
            # The semantic shortlist ranks relevance but must not become a hard
            # allowlist: a narrow LLM response previously reduced broad validated
            # KPI catalogs to only a handful of metrics. Score the full validated
            # pool; the portfolio selector uses the shortlist as a preference signal
            # and adds complementary candidates subject to deterministic guards.
            selection_candidates = approved_candidates
            context = {**context, "semantic_shortlist_names": [k.name for k in llm_shortlist]}
            scores = self.intelligence.score_with_slm(selection_candidates, context=context)
            score_status = getattr(self.intelligence, "last_score_status", "success")
            score_error = getattr(self.intelligence, "last_score_error", None)
            if score_status != "success":
                scoring_mode = "deterministic"
                scoring_fallback_reason = f"SLM scoring used fallback (status={score_status}). " + (score_error or "")
            selected_names = self.intelligence.select_portfolio_with_llm(
                selection_candidates, scores, context=context
            )
            portfolio_status = getattr(
                self.intelligence, "last_portfolio_status",
                "success" if selected_names else "empty_or_rejected",
            )
            portfolio_error = getattr(self.intelligence, "last_portfolio_error", None)
            selection_rationale = (
                "LLM semantic triage followed by SLM evidence scoring and redundancy-aware portfolio selection. "
                "Selected definitions remain subject to the normal KPI approval gate."
            )

            if selected_names and portfolio_status != "success":
                fallback_reason = (
                    f"LLM portfolio selection used deterministic scored selection (status={portfolio_status}). "
                    + (f"Detail: {portfolio_error}" if portfolio_error else "")
                )
                selection_mode = "deterministic_scored_shortlist"
                selection_rationale = (
                    "Portfolio selection used deterministic evidence scoring within the LLM semantic shortlist. "
                    "The selected definitions remain candidates pending explicit approval. " + fallback_reason
                )
            elif not selected_names:
                fallback_reason = (
                    f"LLM portfolio selection returned no candidate (status={portfolio_status}). "
                    + (f"Detail: {portfolio_error}" if portfolio_error else "")
                )
                selected_names, scores, selection_rationale = self.intelligence.select_deterministic_portfolio(
                    selection_candidates, reason=fallback_reason
                )
                selection_mode = "deterministic_validated_shortlist"
                scoring_mode = "deterministic"
                scoring_fallback_reason = fallback_reason
        else:
            # This is NOT an LLM-shortlist fallback. It is a deterministic selection
            # from the pool that already passed formula/field/mart validation. This
            # prevents a semantic triage provider/response issue from dead-ending an
            # otherwise valid workflow, without approving or inventing any KPI.
            selection_candidates = approved_candidates
            fallback_reason = (
                f"Semantic triage returned no usable shortlist (status={filter_status}). "
                + (f"Detail: {filter_error}" if filter_error else "")
            )
            logger.warning(
                "KPI semantic shortlist empty; selecting deterministically from validator-approved candidates. "
                "validated_count=%d filter_status=%s filter_error=%s",
                len(approved_candidates), filter_status, filter_error,
            )
            selected_names, scores, selection_rationale = self.intelligence.select_deterministic_portfolio(
                selection_candidates, reason=fallback_reason
            )
            selection_mode = "deterministic_validated_pool"
            scoring_mode = "deterministic"
            scoring_fallback_reason = fallback_reason

        state.kpi_scoring_artifact = __import__("app.artifacts.kpi_intelligence", fromlist=["KPIScoringArtifact"]).KPIScoringArtifact(
            shortlisted_kpis=[k.name for k in selection_candidates],
            scores=scores,
            selected_kpis=selected_names,
            selection_rationale=selection_rationale,
            selection_mode=selection_mode,
            fallback_reason=fallback_reason,
            scoring_mode=scoring_mode,
            scoring_fallback_reason=scoring_fallback_reason,
        )
        state.kpi_selected_portfolio = selected_names

        # Keep the full deterministic-validator-approved pool available for the
        # sole human decision in this workflow: KPI selection. The AI-selected
        # portfolio is a recommendation, not an allowlist. Trimming the catalogue
        # here hid other valid KPI candidates from the approval UI and made it
        # impossible for users to broaden the dashboard.
        candidate_by_name = {k.name: k for k in selection_candidates}
        selected_names = [name for name in selected_names if name in candidate_by_name]
        if not selected_names:
            rejected_summary = "; ".join(
                f"{issue.kpi_name}: {issue.message}" for issue in validation_report.issues[:5]
            ) or "no specific validator issue was recorded"
            raise ValueError(
                "KPI portfolio selection returned no candidate. "
                f"validator_approved={len(approved_candidates)}, "
                f"semantic_shortlist={len(llm_shortlist)}, filter_status={filter_status}, "
                f"selection_mode={selection_mode}, fallback_reason={fallback_reason!r}. "
                f"Validation issues: {rejected_summary}"
            )
        from app.artifacts.kpi_catalog import KPICatalog
        # If an upstream caller has already recorded explicit KPI approval,
        # apply that decision to the AI-recommended portfolio for the legacy
        # synchronous workflow. In the checkpointed LangGraph flow, this value
        # is still pending at discovery time and the interactive approval node
        # will apply the user's complete selection later.
        if state.approvals.kpi == ApprovalStatus.APPROVED:
            recommended_names = {name.strip().lower() for name in selected_names}
            validated_catalog = [
                candidate.model_copy(update={
                    "status": KPIStatus.APPROVED if candidate.name.strip().lower() in recommended_names else KPIStatus.REJECTED
                })
                for candidate in selection_candidates
            ]
        else:
            validated_catalog = [
                candidate.model_copy(update={"status": KPIStatus.CANDIDATE})
                for candidate in selection_candidates
            ]
        state.kpi_catalog = KPICatalog(kpis=validated_catalog)
        selection_payload = {
            "validated_kpis": list(validation_report.approved_kpis),
            "semantic_shortlist": list(state.kpi_llm_shortlist),
            "selected_portfolio": list(state.kpi_selected_portfolio),
            "selection_mode": selection_mode,
            "scoring_mode": scoring_mode,
            "fallback_reason": fallback_reason,
            "approval_status": state.approvals.kpi.value,
        }
        selection_ref = write_artifact("kpi/kpi_selection.json", selection_payload)
        trace_phase(
            "kpi_selection_completed", "success",
            details={
                **selection_payload,
                "inputs": [final_validation_ref] if final_validation_ref else [],
                "outputs": [selection_ref] if selection_ref else [],
            },
        )

        # ======================================================
        # 5. DEBUG RESULT
        # ======================================================

        logger.debug(
            "\n========== KPI AGENT RESULT =========="
        )

        logger.debug("VALIDATED KPI CANDIDATES:")
        for name in validation_report.approved_kpis:
            logger.debug("  +", name)
        logger.debug("\nSELECTED KPI PORTFOLIO:")
        for name in state.kpi_selected_portfolio:
            logger.debug("  ✓", name)

        logger.debug(
            "\nREJECTED KPIS:"
        )

        for name in (
            validation_report.rejected_kpis
        ):
            logger.debug(
                "  -",
                name,
            )

        logger.debug(
            "\nVALIDATION STATUS:",
            validation_report.overall_status.value,
        )

        if validation_report.issues:

            logger.debug(
                "\nVALIDATION ISSUES:"
            )

            for issue in (
                validation_report.issues
            ):

                logger.debug(
                    "  -",
                    issue.kpi_name,
                    ":",
                    issue.message,
                )

        logger.debug(
            "======================================\n"
        )

        # ======================================================
        # 6. WORKFLOW STATE
        # ======================================================

        state.current_stage = (
            WorkflowStage.VALIDATION
        )

        if validation_report.rejected_kpis:
            logger.debug(
                "KPI candidates rejected by deterministic validation (not a workflow failure):",
                validation_report.rejected_kpis,
            )

        logger.debug(
            "\n"
            "=================================================="
        )

        logger.debug(
            "KPI AGENT COMPLETE"
        )

        logger.debug(
            "==================================================\n"
        )

        return state
