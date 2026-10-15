from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ProductType(str, Enum):
    DASHBOARD = "dashboard"
    API = "api"
    SEMANTIC_APP = "semantic_app"


class ProductDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)

    product_type: ProductType

    semantic_model_name: str = Field(min_length=1)

    exposed_metrics: list[str] = Field(
        min_length=1
    )

    status: str = Field(
        min_length=1
    )