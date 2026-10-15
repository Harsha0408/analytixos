from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(str, Enum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentExecutionStatus(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class AgentExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_name: str = Field(min_length=1)

    stage: str = Field(min_length=1)

    status: AgentExecutionStatus

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    completed_at: datetime | None = None

    duration_ms: float | None = Field(default=None, ge=0)

    error: str | None = None


class ApprovalAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_type: str = Field(min_length=1)

    decision: ApprovalDecision

    reason: str | None = None

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class WorkflowRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)

    # Tenant ownership is explicit in the persisted run record, not inferred
    # from a display name or a globally configured pilot user.
    tenant_id: str | None = None

    project_name: str = Field(min_length=1)

    status: RunStatus

    current_stage: str = Field(min_length=1)

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    agent_executions: list[AgentExecution] = Field(
        default_factory=list
    )

    approval_audit: list[ApprovalAudit] = Field(
        default_factory=list
    )
