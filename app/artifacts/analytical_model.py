from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class AnalyticalModelType(str, Enum):
    STAR = "star"
    SNOWFLAKE = "snowflake"
    SEPARATE = "separate"


class ModelRole(str, Enum):
    FACT = "fact"
    DIMENSION = "dimension"
    STANDALONE = "standalone"


class ModelTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    logical_name: str = Field(min_length=1)
    source_table: str = Field(min_length=1)
    role: ModelRole
    grain: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class AnalyticalModelPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_type: AnalyticalModelType
    tables: list[ModelTable] = Field(min_length=1)
    rationale: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    relationship_count: int = Field(ge=0)
    bridge_candidates: list[dict] = Field(default_factory=list)
