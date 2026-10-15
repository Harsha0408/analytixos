from pydantic import BaseModel, ConfigDict, Field
from app.artifacts.analytics import RelationshipCandidate


class ColumnProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    data_type: str = Field(min_length=1)
    nullable: bool
    null_count: int = Field(ge=0)

    distinct_count: int | None = Field(default=None, ge=0)
    min_value: str | None = None
    max_value: str | None = None
    avg_value: float | None = None
    sample_values: list[str] = Field(default_factory=list)


class TableProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    columns: list[ColumnProfile] = Field(min_length=1)


class SourceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: str = Field(min_length=1)
    tables: list[TableProfile] = Field(min_length=1)
    relationship_candidates: list[RelationshipCandidate] = Field(default_factory=list)
