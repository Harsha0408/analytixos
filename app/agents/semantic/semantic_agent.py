import logging

logger = logging.getLogger(__name__)
from app.agents.base.base_agent import BaseAgent
from app.services.cortex.cortex_semantic_reasoner import (
    CortexSemanticReasoner,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)
from app.artifacts.kpi_catalog import KPIStatus


class SemanticAgent(BaseAgent):
    """
    Builds the semantic model from validated analytical artifacts.

    The agent performs orchestration only.

    Cortex proposes the semantic model through
    CortexSemanticReasoner.

    The agent:
        - validates required upstream state
        - filters the KPI catalog to approved KPIs
        - invokes the reasoner
        - stores the SemanticModel
        - advances the workflow

    It does not invent semantic entities, metrics,
    dimensions, or relationships itself.
    """

    def __init__(
        self,
        connection,
        semantic_reasoner=None,
    ):
        self.connection = connection

        self.semantic_reasoner = (
            semantic_reasoner
            or CortexSemanticReasoner(connection)
        )

    @property
    def name(self) -> str:
        return "semantic_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        # ======================================================
        # REQUIRED UPSTREAM ARTIFACTS
        # ======================================================

        if state.business_ontology is None:
            raise ValueError(
                "SemanticAgent requires a business ontology"
            )

        if state.entity_blueprint is None:
            raise ValueError(
                "SemanticAgent requires an entity blueprint"
            )

        if state.mart_plan is None:
            raise ValueError(
                "SemanticAgent requires a mart plan"
            )

        if state.kpi_catalog is None:
            raise ValueError(
                "SemanticAgent requires a KPI catalog"
            )

        # ======================================================
        # APPROVED KPI FILTER
        # ======================================================

        # This is the draft-analysis path: use only definitions that passed the
        # deterministic validator. Human selection happens after semantic checks
        # and evaluation, and selects which successful KPI results to pin/publish.
        validation = getattr(state, "kpi_validation_report", None)
        validated_names = {str(name).strip().casefold() for name in (getattr(validation, "approved_kpis", []) or [])}
        if validation is not None:
            approved_kpis = [
                kpi for kpi in state.kpi_catalog.kpis
                if kpi.computable and kpi.name.strip().casefold() in validated_names
                and str(getattr(getattr(kpi, "status", None), "value", getattr(kpi, "status", ""))).casefold() != "rejected"
            ]
        else:
            # Compatibility for legacy synchronous callers that arrive with an
            # explicit approved catalog but no deterministic validation report.
            approved_kpis = [
                kpi for kpi in state.kpi_catalog.kpis
                if kpi.computable and kpi.status == KPIStatus.APPROVED
            ]
        if not approved_kpis:
            raise ValueError("SemanticAgent requires a deterministic-validator-approved draft KPI")

        # Preserve all validated definitions in the catalogue for governed query
        # grounding; the final Overview portfolio is recorded separately after
        # the customer selects successful results.
        state.kpi_catalog.kpis = approved_kpis
        approved_catalog = state.kpi_catalog

        # ======================================================
        # SEMANTIC MODEL INFERENCE
        # ======================================================

        try:

            semantic_model = (
                self.semantic_reasoner.infer_semantic_model(
                    business_ontology=(
                        state.business_ontology
                    ),
                    entity_blueprint=(
                        state.entity_blueprint
                    ),
                    mart_plan=(
                        state.mart_plan
                    ),
                    kpi_catalog=(
                        approved_catalog
                    ),
                )
            )

        except Exception:

            # --------------------------------------------------
            # Temporary diagnostic logging.
            #
            # This deliberately re-raises the original
            # exception so LangGraph still handles failure
            # normally, while exposing the real traceback.
            # --------------------------------------------------

            import traceback

            logger.debug(
                "\n"
                "==================================================\n"
                "SEMANTIC AGENT ERROR\n"
                "=================================================="
            )

            traceback.print_exc()

            logger.debug(
                "==================================================\n"
                "END SEMANTIC AGENT ERROR\n"
                "==================================================\n"
            )

            raise

        # ======================================================
        # STORE RESULT
        # ======================================================

        state.semantic_model = semantic_model

        # ======================================================
        # ADVANCE WORKFLOW
        # ======================================================

        state.current_stage = (
            WorkflowStage.EVALUATION
        )

        return state
