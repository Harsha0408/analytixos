from app.agents.base.base_agent import BaseAgent
from app.services.cortex.cortex_reasoner import CortexReasoner
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)

class BusinessAgent(BaseAgent):
    """Infers business meaning using Snowflake Cortex."""

    def __init__(
        self,
        connection,
        reasoner: CortexReasoner | None = None,
    ):
        self.connection = connection
        self.reasoner = reasoner or CortexReasoner(connection)

    @property
    def name(self) -> str:
        return "business_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        if state.source_profile is None:
            raise ValueError(
                "BusinessAgent requires a SourceProfile"
            )

        ontology = self.reasoner.infer_business_ontology(
            state.source_profile
        )

        state.business_ontology = ontology
        state.current_stage = WorkflowStage.MODELING

        return state
