from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ChangeType(str, Enum):
    NEW = "new"
    CHANGED = "changed"
    UNCHANGED = "unchanged"


class RecordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    business_key: str = Field(min_length=1)
    previous_hash: str | None = None
    current_hash: str = Field(min_length=1)
    change_type: ChangeType


class ChangeDetectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[RecordChange]
    new_count: int = Field(ge=0)
    changed_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
