from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class EvaluationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"


class EvaluationMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    status: EvaluationStatus


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = Field(ge=0.0, le=1.0)
    evaluation_status: EvaluationStatus
    metrics: list[EvaluationMetric] = Field(min_length=1)
