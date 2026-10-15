from pathlib import Path
import os

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    domain: str
    ingestion_mode: str


class AIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentiment: bool
    classification: bool
    executive_insights: bool
    cortex_analyst: bool


class WorkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    human_approval: bool
    max_retries: int = Field(ge=0)


class SnowflakeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account: str = Field(min_length=1)
    user: str = Field(min_length=1)
    password: str | None = None
    role: str = Field(min_length=1)
    warehouse: str = Field(min_length=1)
    database: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    private_key_path: str | None = None
    pat: str | None = None


    @model_validator(mode="after")
    def validate_authentication(self):
        if not any((
            self.password,
            self.pat,
            self.private_key_path,
        )):
            raise ValueError(
                "Configure password, PAT, or private_key_path."
            )
        return self



class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig
    ai: AIConfig
    workflow: WorkflowConfig
    snowflake: SnowflakeConfig


def load_config() -> AppConfig:
    config_path = BASE_DIR / "app" / "config" / "project_config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        yaml_config = yaml.safe_load(file) or {}

    snowflake_config = {
        "account": os.getenv("SNOWFLAKE_ACCOUNT"),
        "user": os.getenv("SNOWFLAKE_USER"),
        "password": os.getenv("SNOWFLAKE_PASSWORD"),
        "role": os.getenv("SNOWFLAKE_ROLE"),
        "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE"),
        "database": os.getenv("SNOWFLAKE_DATABASE"),
        "schema_name": os.getenv("SNOWFLAKE_SCHEMA"),
        "private_key_path": os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH"),
        "pat": os.getenv("SNOWFLAKE_PAT"),
    }

    return AppConfig(
        **yaml_config,
        snowflake=snowflake_config,
    )

