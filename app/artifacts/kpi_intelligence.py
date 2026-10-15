from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class KPIScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kpi_name: str = Field(min_length=1)
    business_relevance: float = Field(ge=0, le=1)
    decision_impact: float = Field(ge=0, le=1)
    actionability: float = Field(ge=0, le=1)
    interpretability: float = Field(ge=0, le=1)
    novelty: float = Field(ge=0, le=1)
    redundancy: float = Field(ge=0, le=1)
    analytical_coverage: float = Field(ge=0, le=1)
    overall_score: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)


class KPIScoringArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shortlisted_kpis: list[str] = Field(default_factory=list)
    scores: list[KPIScore] = Field(default_factory=list)
    selected_kpis: list[str] = Field(default_factory=list)
    selection_rationale: str = Field(min_length=1)
    selection_mode: str = "llm_semantic_portfolio"
    fallback_reason: str | None = None
    scoring_mode: str = "slm"
    scoring_fallback_reason: str | None = None


class UserKPIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_text: str = Field(min_length=1)
    intent: dict | None = None
    resolved_existing_kpi: str | None = None
    generated_kpi_name: str | None = None
    status: str = Field(min_length=1)
    reason: str = Field(min_length=1)
