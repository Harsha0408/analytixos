from app.agents.base.base_agent import BaseAgent
from app.services.cortex.cortex_repair_reasoner import (
    CortexRepairReasoner,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
    WorkflowStatus,
)

class RepairAgent(BaseAgent):
    """
    Repairs a Cortex-generated EntityBlueprint using
    validation feedback and source evidence.
    """

    def __init__(
        self,
        connection,
        repair_reasoner=None,
    ):
        self.connection = connection

        self.repair_reasoner = (
            repair_reasoner
            or CortexRepairReasoner(connection)
        )

    @property
    def name(self) -> str:
        return "repair_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        if state.source_profile is None:
            raise ValueError(
                "RepairAgent requires a source profile"
            )

        if state.business_ontology is None:
            raise ValueError(
                "RepairAgent requires a business ontology"
            )

        if state.entity_blueprint is None:
            raise ValueError(
                "RepairAgent requires an entity blueprint"
            )

        if state.validation_report is None:
            raise ValueError(
                "RepairAgent requires a validation report"
            )

        if (
            state.validation_report.failed_checks == 0
        ):
            raise ValueError(
                "RepairAgent cannot run when validation passed"
            )

        if state.retry_count >= state.max_retries:
            state.errors.append(
                "Maximum repair retries exceeded"
            )
            state.workflow_status = WorkflowStatus.FAILED
            state.current_stage = WorkflowStage.REPAIR

            return state

        previous_blueprint = state.entity_blueprint.model_dump(mode="json")

        repaired_blueprint = (
            self.repair_reasoner.repair_entity_blueprint(
                source_profile=state.source_profile,
                business_ontology=state.business_ontology,
                entity_blueprint=state.entity_blueprint,
                validation_report=state.validation_report,
            )
        )

        repaired_dump = repaired_blueprint.model_dump(mode="json")
        state.retry_count += 1

        if repaired_dump == previous_blueprint:
            state.errors.append(
                "Repair agent produced no change to the invalid analytical "
                "model; stopping the validation/repair loop."
            )
            state.workflow_status = WorkflowStatus.FAILED
            state.current_stage = WorkflowStage.VALIDATION
            return state

        state.entity_blueprint = repaired_blueprint
        state.current_stage = WorkflowStage.VALIDATION

        return state