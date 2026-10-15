import pytest
from pydantic import ValidationError

from app.artifacts.data_scope import DataScope


def test_valid_data_scope():
    scope = DataScope(
        tenant_id="tenant_001",
        project_id="project_001",
        dataset_ids=[
            "dataset_customers",
            "dataset_orders",
            "dataset_reviews",
        ],
    )

    assert scope.tenant_id == "tenant_001"
    assert scope.project_id == "project_001"

    assert scope.dataset_ids == [
        "dataset_customers",
        "dataset_orders",
        "dataset_reviews",
    ]


def test_multiple_datasets_supported():
    scope = DataScope(
        tenant_id="tenant_001",
        project_id="project_001",
        dataset_ids=[
            "dataset_001",
            "dataset_002",
            "dataset_003",
            "dataset_004",
        ],
    )

    assert len(scope.dataset_ids) == 4


def test_empty_tenant_rejected():
    with pytest.raises(ValidationError):
        DataScope(
            tenant_id="",
            project_id="project_001",
            dataset_ids=["dataset_001"],
        )


def test_empty_project_rejected():
    with pytest.raises(ValidationError):
        DataScope(
            tenant_id="tenant_001",
            project_id="",
            dataset_ids=["dataset_001"],
        )


def test_empty_dataset_list_rejected():
    with pytest.raises(ValidationError):
        DataScope(
            tenant_id="tenant_001",
            project_id="project_001",
            dataset_ids=[],
        )


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        DataScope(
            tenant_id="tenant_001",
            project_id="project_001",
            dataset_ids=["dataset_001"],
            user_id="should_not_be_allowed",
        )