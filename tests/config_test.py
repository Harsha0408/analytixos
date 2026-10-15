import os

import pytest
from pydantic import ValidationError

from app.config.settings import (
    AIConfig,
    ProjectConfig,
    WorkflowConfig,
)


def test_valid_project_config():
    config = ProjectConfig(
        name="test_project",
        domain="ecommerce",
        ingestion_mode="batch",
    )

    assert config.domain == "ecommerce"
    assert config.ingestion_mode == "batch"


def test_empty_project_name_rejected():
    with pytest.raises(ValidationError):
        ProjectConfig(
            name="",
            domain="ecommerce",
            ingestion_mode="batch",
        )


def test_negative_retry_count_rejected():
    with pytest.raises(ValidationError):
        WorkflowConfig(
            human_approval=True,
            max_retries=-1,
        )


def test_unknown_project_field_rejected():
    with pytest.raises(ValidationError):
        ProjectConfig(
            name="test",
            domain="ecommerce",
            ingestion_mode="batch",
            unexpected_field="bad",
        )
