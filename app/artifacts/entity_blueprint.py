from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class RelationshipType(str, Enum):
    ONE_TO_ONE = "one_to_one"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_ONE = "many_to_one"
    MANY_TO_MANY = "many_to_many"


class EntityDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    source_table: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    primary_keys: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class RelationshipDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_entity: str = Field(min_length=1)
    target_entity: str = Field(min_length=1)
    relationship_type: RelationshipType
    # Explicit relationship key mapping inferred by Cortex.
    # Optional for backward-compatible legacy artifacts/tests.
    source_key: list[str] = Field(default_factory=list)
    target_key: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class EntityBlueprint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[EntityDefinition] = Field(min_length=1)
    relationships: list[RelationshipDefinition]