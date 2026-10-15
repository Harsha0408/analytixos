from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CortexCapability(str, Enum):
    AI_COMPLETE = "ai_complete"
    AI_CLASSIFY = "ai_classify"
    SENTIMENT = "sentiment"
    TRANSLATION = "translation"
    TEXT_EXTRACTION = "text_extraction"
    SUMMARIZATION = "summarization"
    MODEL_REASONING = "model_reasoning"
    EXECUTIVE_INSIGHTS = "executive_insights"
    CORTEX_ANALYST = "cortex_analyst"


class CortexCapabilityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capability: CortexCapability
    available: bool
    needed: bool
    reason: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class CortexCapabilityAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[CortexCapabilityDecision] = Field(min_length=1)

    def is_needed(self, capability: CortexCapability) -> bool:
        return any(
            item.capability == capability and item.available and item.needed
            for item in self.decisions
        )
