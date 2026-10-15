from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class InsightCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    supporting_kpis: list[str] = Field(default_factory=list)
    significance: float = Field(ge=0, le=1)
    cluster_key: str = Field(min_length=1)


class InsightPortfolio(BaseModel):
    model_config = ConfigDict(extra="forbid")
    insights: list[InsightCandidate] = Field(default_factory=list)
