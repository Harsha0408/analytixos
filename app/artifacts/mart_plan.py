from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class MartObjectType(str, Enum):
    TABLE = "table"
    VIEW = "view"


class MartColumn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    source_column: str = Field(min_length=1)
    data_type: str = Field(min_length=1)
    nullable: bool


class MartObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    physical_name: str | None = None
    object_type: MartObjectType
    source_table: str = Field(min_length=1)
    columns: list[MartColumn] = Field(min_length=1)
    primary_keys: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    model_role: str = "standalone"
    grain: str = "one row per source record"
    physical_strategy: str = "table"
    logical_aliases: list[str] = Field(default_factory=list)


class MartRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_object: str = Field(min_length=1)
    target_object: str = Field(min_length=1)
    relationship_type: str = Field(min_length=1)
    source_key: list[str] = Field(min_length=1)
    target_key: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class MartPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_name: str = Field(min_length=1)
    objects: list[MartObject] = Field(min_length=1)
    relationships: list[MartRelationship]
    relationships: list[MartRelationship] = Field(default_factory=list)
    # Aggregate diagnostics for conceptual relationships that were not grounded
    # strongly enough to become executable physical joins.
    relationship_diagnostics: list[dict] = Field(default_factory=list)
