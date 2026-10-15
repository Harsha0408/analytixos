from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class KPIJoinType(str, Enum):
    INNER = "inner"
    LEFT = "left"


class KPIJoinStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    join_type: KPIJoinType

    left_table: str = Field(min_length=1)
    left_column: str = Field(min_length=1)

    right_table: str = Field(min_length=1)
    right_column: str = Field(min_length=1)


class KPIQuerySource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    database: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    base_table: str = Field(min_length=1)

    joins: list[KPIJoinStep] = Field(
        default_factory=list
    )


class KPIJoinExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(min_length=1)

    source: KPIQuerySource

    fields: list[str] = Field(
        min_length=1
    )
