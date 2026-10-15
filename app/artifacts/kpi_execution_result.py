from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class KPIExecutionStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class KPIExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(min_length=1)
    status: KPIExecutionStatus
    value: Any = None
    # Empty means compilation failed before executable SQL was produced.
    sql: str = ""
    query_id: str | None = None
    error_message: str | None = None
    failure_stage: str | None = None
    plan_version: int | None = None
    operator_registry_version: str | None = None
    plan_fingerprint: str | None = None
    definition_fingerprint: str | None = None
    binding_fingerprint: str | None = None
    capability: str | None = None
    formula: str | None = None
    metric_type: str | None = None
    unit: str | None = None
    business_definition: str | None = None
    grain: str | None = None
    intent_filters: list[str] = Field(default_factory=list)
    join_relationships: list[dict[str, str]] = Field(default_factory=list)
    semantic_fingerprint: str | None = None
    result_schema: list[str] = Field(default_factory=list)
    duration_ms: float | None = None

    # Provenance ties the result to the current run and approved definition.
    run_id: str | None = None
    approval_status: str | None = None
    result_fingerprint: str | None = None
