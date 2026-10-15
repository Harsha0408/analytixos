from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class KPIValidationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"


class KPIValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(min_length=1)
    status: KPIValidationStatus
    message: str = Field(min_length=1)


class KPIValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_status: KPIValidationStatus
    issues: list[KPIValidationIssue]
    approved_kpis: list[str]
    rejected_kpis: list[str]
