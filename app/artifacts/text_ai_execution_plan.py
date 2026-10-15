from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class TextAIOperation(str, Enum):
    SENTIMENT = "sentiment"
    CLASSIFICATION = "classification"
    TRANSLATION = "translation"
    EXTRACTION = "extraction"
    SUMMARIZATION = "summarization"
    GENERATION = "generation"


class TextAIExecutionPlan(BaseModel):
    """
    Deterministic execution contract for a TEXT_AI KPI.

    Cortex may propose the analytical intent, but execution
    receives an explicit plan describing what should happen.

    The planner is responsible for discovering categories or
    extraction structure from the available data.
    """

    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(min_length=1)

    operation: TextAIOperation

    logical_field: str = Field(min_length=1)

    categories: list[str] = Field(
        default_factory=list
    )

    extraction_schema: dict | None = None

    prompt: str | None = None
    source_language: str | None = None
    target_language: str | None = None