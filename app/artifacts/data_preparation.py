from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field


class CleaningAction(str, Enum):
    NORMALIZE_COLUMN_NAME = "normalize_column_name"
    TRIM_TEXT = "trim_text"
    EMPTY_TO_NULL = "empty_to_null"
    PARSE_DATETIME = "parse_datetime"
    CAST_NUMERIC = "cast_numeric"
    FLAG_INVALID_VALUES = "flag_invalid_values"
    FLAG_DUPLICATES = "flag_duplicates"
    LEAVE_UNCHANGED = "leave_unchanged"
    IMPUTE_NULLS = "impute_nulls"
    REMOVE_EXACT_DUPLICATES = "remove_exact_duplicates"


class ColumnMappingCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left_table: str = Field(min_length=1)
    left_column: str = Field(min_length=1)
    right_table: str = Field(min_length=1)
    right_column: str = Field(min_length=1)
    name_similarity: float = Field(ge=0, le=1)
    value_overlap: float = Field(ge=0, le=1)
    cardinality_support: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    canonical_column: str | None = None
    recommendation: str = Field(min_length=1)


class CleaningRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    action: CleaningAction
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)
    applied: bool = False
    canonical_column: str | None = None
    affected_values: int | None = Field(default=None, ge=0)
    affected_rows: int | None = Field(default=None, ge=0)
    parameters: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class DataPreparationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tables_processed: int = Field(ge=0)
    rows_processed: int = Field(ge=0)
    rows_after_cleaning: int = Field(ge=0)
    recommendations: list[CleaningRecommendation] = Field(default_factory=list)
    column_mappings: list[ColumnMappingCandidate] = Field(default_factory=list)
    canonical_column_map: dict[str, dict[str, str]] = Field(default_factory=dict)
    duplicate_row_counts: dict[str, int] = Field(default_factory=dict)
    quarantine_row_counts: dict[str, int] = Field(default_factory=dict)
    review_required: list[CleaningRecommendation] = Field(default_factory=list)
    applied_strategies: list[dict] = Field(default_factory=list)
    near_duplicate_candidates: dict[str, list[dict]] = Field(default_factory=dict)
    # Aggregate-only evidence from original source frames; contains no raw rows.
    source_audit_summary: dict[str, dict] = Field(default_factory=dict)
    relationship_audit_results: list[dict] = Field(default_factory=list)
    # Aggregate-only before/after evidence; never stores source row contents.
    quality_deltas: dict[str, dict] = Field(default_factory=dict)
    # Per-table outcome ledger for isolated multi-file preparation / quality gates.
    dataset_outcomes: dict[str, dict] = Field(default_factory=dict)
