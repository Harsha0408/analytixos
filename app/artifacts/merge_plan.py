from pydantic import BaseModel, ConfigDict, Field


class MergePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_table: str = Field(min_length=1)
    source_table: str = Field(min_length=1)
    business_keys: list[str] = Field(min_length=1)
    columns: list[str] = Field(min_length=1)
    hash_column: str = Field(min_length=1)
