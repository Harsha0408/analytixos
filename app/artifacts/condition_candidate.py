from pydantic import BaseModel, ConfigDict, Field


class ConditionCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1)
    value: str = Field(min_length=1)
    frequency: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
