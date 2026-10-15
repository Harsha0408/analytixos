from pydantic import BaseModel, ConfigDict, Field


class KPIFieldBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    logical_field: str = Field(min_length=1)

    database: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)

    @property
    def schema(self) -> str:
        return self.schema_name


class KPIExecutionBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(min_length=1)

    fields: list[KPIFieldBinding] = Field(
        min_length=1
    )
