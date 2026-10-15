from pydantic import BaseModel, ConfigDict, Field


class SemanticDimension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    column: str = Field(min_length=1)


class SemanticEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    table: str = Field(min_length=1)
    dimensions: list[SemanticDimension]


class SemanticMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    expression: str = Field(min_length=1)


class SemanticRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left_entity: str = Field(min_length=1)
    right_entity: str = Field(min_length=1)
    join_expression: str = Field(min_length=1)


class SemanticModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    entities: list[SemanticEntity] = Field(min_length=1)
    metrics: list[SemanticMetric] = Field(min_length=1)
    relationships: list[SemanticRelationship]
