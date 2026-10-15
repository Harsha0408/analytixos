from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class SnowflakeObjectStrategy(str, Enum):
    TABLE = "table"
    TRANSIENT_TABLE = "transient_table"
    DYNAMIC_TABLE = "dynamic_table"
    VIEW = "view"
    MATERIALIZED_VIEW = "materialized_view"
    DMF = "dmf"
    SNOWPARK = "snowpark"
    STREAM_TASK = "stream_task"


class PhysicalObjectStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_name: str = Field(min_length=1)
    strategy: SnowflakeObjectStrategy
    reason: str = Field(min_length=1)
    target_lag: str | None = None


class PhysicalModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objects: list[PhysicalObjectStrategy] = Field(default_factory=list)
    data_quality_strategy: SnowflakeObjectStrategy = SnowflakeObjectStrategy.TABLE
