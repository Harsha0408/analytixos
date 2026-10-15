from pydantic import BaseModel, ConfigDict, Field


class DataScope(BaseModel):
    """
    Immutable ownership context for a workflow execution.

    Every dataset processed by the platform must belong
    to a tenant and project.
    """

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    dataset_ids: list[str] = Field(min_length=1)