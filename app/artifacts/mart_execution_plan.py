from pydantic import BaseModel, ConfigDict, Field


class MartExecutionObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    logical_name: str = Field(min_length=1)

    source_database: str = Field(min_length=1)
    source_schema: str = Field(min_length=1)
    source_table: str = Field(min_length=1)

    target_database: str = Field(min_length=1)
    target_schema: str = Field(min_length=1)
    target_table: str = Field(min_length=1)

    columns: list[str] = Field(min_length=1)
    strategy: str = "table"
    warehouse: str | None = None
    target_lag: str | None = None


class MartExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objects: list[MartExecutionObject] = Field(min_length=1)