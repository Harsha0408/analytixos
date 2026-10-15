from app.agents.base.base_agent import BaseAgent
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)


class BootstrapAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "bootstrap_agent"

    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        state.workflow_status = WorkflowStatus.RUNNING
        state.current_stage = WorkflowStage.INGESTION
        return state
