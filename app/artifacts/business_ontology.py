from pydantic import BaseModel, ConfigDict, Field


class BusinessConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class BusinessProcess(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    involved_entities: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class BusinessOntology(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concepts: list[BusinessConcept] = Field(min_length=1)
    processes: list[BusinessProcess] = Field(min_length=1)
