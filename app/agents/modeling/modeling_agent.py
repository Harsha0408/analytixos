import logging

logger = logging.getLogger(__name__)
from app.agents.base.base_agent import BaseAgent
from app.services.cortex.cortex_modeling_reasoner import (
    CortexModelingReasoner,
)
from app.services.analytics.model_planner import AnalyticalModelPlanner
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class ModelingAgent(BaseAgent):
    """Infers an analytical entity model using Snowflake Cortex."""

    def __init__(
        self,
        connection,
        modeling_reasoner=None,
        model_planner=None,
    ):
        self.connection = connection

        self.modeling_reasoner = (
            modeling_reasoner
            or CortexModelingReasoner(connection)
        )
        self.model_planner = model_planner or AnalyticalModelPlanner()

    @property
    def name(self) -> str:
        return "modeling_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        if state.source_profile is None:
            raise ValueError(
                "ModelingAgent requires a source profile"
            )

        if state.business_ontology is None:
            raise ValueError(
                "ModelingAgent requires a business ontology"
            )

        blueprint = (
            self.modeling_reasoner.infer_entity_blueprint(
                source_profile=state.source_profile,
                business_ontology=state.business_ontology,
            )
        )

        state.entity_blueprint = blueprint
        state.analytical_model_plan = self.model_planner.plan(state)
        logger.debug("\n========== ANALYTICAL MODEL DEBUG ==========")
        logger.debug(state.analytical_model_plan.model_dump(mode="json"))
        logger.debug("===========================================\n")
        state.current_stage = WorkflowStage.VALIDATION

        return state
