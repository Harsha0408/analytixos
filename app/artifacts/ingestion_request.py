from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FileType(str, Enum):
    CSV = "csv"
    XLSX = "xlsx"


class IngestionMode(str, Enum):
    INITIAL_BATCH = "initial_batch"
    INCREMENTAL_BATCH = "incremental_batch"


class SourceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    file_type: FileType
    size_bytes: int = Field(ge=1)


class IngestionTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_name: str = Field(min_length=1)
    # A business key is optional for initial ingestion. It is required only
    # when the caller explicitly requests incremental MERGE semantics.
    business_key: list[str] = Field(default_factory=list)


class IngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: SourceFile
    target: IngestionTarget
    ingestion_mode: IngestionMode

    # ------------------------------------------------------
    # Dataset ownership boundary.
    #
    # Every ingestion request must explicitly identify
    # which dataset the uploaded file belongs to.
    # ------------------------------------------------------

    dataset_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_key_for_incremental_merge(self):
        if self.ingestion_mode == IngestionMode.INCREMENTAL_BATCH and not self.target.business_key:
            raise ValueError(
                "Incremental ingestion requires a reliable business key; "
                "use INITIAL_BATCH for keyless analysis or supply a validated key."
            )
        return self
