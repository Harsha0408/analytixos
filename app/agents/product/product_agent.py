from app.agents.base.base_agent import BaseAgent
from app.artifacts.product_definition import (
    ProductDefinition,
    ProductType,
)
from app.artifacts.evaluation_report import (
    EvaluationStatus,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class ProductAgent(BaseAgent):
    """
    Converts validated analytical artifacts into a
    deterministic product definition.

    The ProductAgent does not:
        - infer business meaning
        - generate KPIs
        - modify the semantic model
        - generate SQL
        - call an LLM

    It packages the validated semantic model into a
    consumable analytical product.
    """

    @property
    def name(self) -> str:
        return "product_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        if state.semantic_model is None:
            raise ValueError(
                "ProductAgent requires a semantic model"
            )

        if state.evaluation_report is None:
            raise ValueError(
                "ProductAgent requires an evaluation report"
            )

        if (
            state.evaluation_report.evaluation_status
            != EvaluationStatus.PASSED
        ):
            raise ValueError(
                "ProductAgent requires a passed evaluation report"
            )

        metrics = [
            metric.name
            for metric in state.semantic_model.metrics
        ]

        if not metrics:
            raise ValueError(
                "ProductAgent requires at least one semantic metric"
            )

        product = ProductDefinition(
            name=state.semantic_model.name,
            description=(
                f"Analytical product generated from "
                f"semantic model '{state.semantic_model.name}'."
            ),
            product_type=ProductType.DASHBOARD,
            semantic_model_name=state.semantic_model.name,
            exposed_metrics=metrics,
            status="ready",
        )

        state.product_definition = product
        state.current_stage = WorkflowStage.GOVERNANCE

        return state