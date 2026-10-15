from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ValidationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"


class ValidationSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ValidationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_name: str = Field(min_length=1)
    status: ValidationStatus
    message: str = Field(min_length=1)
    severity: ValidationSeverity


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_status: ValidationStatus
    checks: list[ValidationCheck] = Field(min_length=1)
    failed_checks: int = Field(ge=0)
