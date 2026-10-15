from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TextCategoryAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = Field(min_length=1)
    record_count: int = Field(ge=0)
    average_sentiment: float | None = None
    negative_count: int = Field(default=0, ge=0)
    neutral_count: int = Field(default=0, ge=0)
    positive_count: int = Field(default=0, ge=0)


class TextFieldInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_table: str = Field(min_length=1)
    source_column: str = Field(min_length=1)
    physical_table: str = Field(min_length=1)
    status: str = "pending"
    classification_enabled: bool = False
    sentiment_enabled: bool = False
    categories: list[str] = Field(default_factory=list)
    rows_analyzed: int = Field(default=0, ge=0)
    sample_limit: int = Field(default=0, ge=0)
    sampled: bool = False
    average_sentiment: float | None = None
    sentiment_distribution: dict[str, int] = Field(default_factory=dict)
    classification_distribution: list[TextCategoryAggregate] = Field(default_factory=list)
    classification_column: str | None = None
    materialized_table: str | None = None
    materialization_query_id: str | None = None
    query_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class TextIntelligenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "not_run"
    fields_detected: int = Field(default=0, ge=0)
    fields_analyzed: int = Field(default=0, ge=0)
    rows_analyzed: int = Field(default=0, ge=0)
    fields: list[TextFieldInsight] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
