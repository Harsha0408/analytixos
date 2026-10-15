from pydantic import BaseModel, ConfigDict, Field


class DataQualityRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    null_count: int = Field(ge=0)
    null_rate: float = Field(ge=0, le=1)
    data_type: str = Field(min_length=1)
    recommended_strategy: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class RelationshipCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left_table: str = Field(min_length=1)
    left_column: str = Field(min_length=1)
    right_table: str = Field(min_length=1)
    right_column: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    overlap_rate: float = Field(ge=0, le=1)
    cardinality: str = Field(min_length=1)
    validated: bool


class DataQualityProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendations: list[DataQualityRecommendation] = Field(default_factory=list)
    total_null_cells: int = Field(ge=0)
    total_cells: int = Field(ge=0)
    duplicate_rows: int = Field(ge=0)
    # Disjoint counts of missing cells by observed/provided context. These are
    # classifications, not guessed labels; callers without lineage context get
    # source_missing for all observed null cells.
    null_classification_counts: dict[str, int] = Field(default_factory=dict)


class DescriptiveProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    numeric_summary: list[dict] = Field(default_factory=list)
    categorical_summary: list[dict] = Field(default_factory=list)


class DiagnosticProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(min_length=1)
    correlations: list[dict] = Field(default_factory=list)
    drivers: list[dict] = Field(default_factory=list)
