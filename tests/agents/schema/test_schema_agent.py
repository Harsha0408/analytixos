from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from app.agents.schema.schema_agent import SchemaAgent
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


def test_schema_agent_name():
    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=Mock(),
    )

    assert agent.name == "schema_agent"


def test_schema_agent_creates_source_profile():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", "C002"],
            "NAME": ["Harsh", "Amit"],
            "CITY": ["Delhi", "Mumbai"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    assert result.source_profile is not None
    assert result.source_profile.source_type == "csv"
    assert len(result.source_profile.tables) == 1


def test_schema_agent_profiles_row_count():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", "C002", "C003"],
            "NAME": ["Harsh", "Amit", "Rahul"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    table = result.source_profile.tables[0]

    assert table.row_count == 3


def test_schema_agent_profiles_columns():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", "C002"],
            "NAME": ["Harsh", "Amit"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    columns = result.source_profile.tables[0].columns

    assert len(columns) == 2
    assert columns[0].name == "CUSTOMER_ID"
    assert columns[1].name == "NAME"


def test_schema_agent_counts_nulls():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", None, "C003"],
            "NAME": ["Harsh", "Amit", None],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    columns = result.source_profile.tables[0].columns

    customer_id = columns[0]
    name = columns[1]

    assert customer_id.null_count == 1
    assert customer_id.nullable is True

    assert name.null_count == 1
    assert name.nullable is True


def test_schema_agent_detects_no_nulls():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", "C002"],
            "NAME": ["Harsh", "Amit"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    for column in result.source_profile.tables[0].columns:
        assert column.null_count == 0
        assert column.nullable is False


def test_schema_agent_uses_filename_as_table_name():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    table = result.source_profile.tables[0]

    assert table.name == "customers"


def test_schema_agent_moves_workflow_to_business():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    agent = SchemaAgent(
        file_path=Path("/tmp/customers.csv"),
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    result = agent.run(state)

    assert result.current_stage == WorkflowStage.BUSINESS


def test_schema_agent_reads_file():
    ingestion_service = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    file_path = Path("/tmp/customers.csv")

    agent = SchemaAgent(
        file_path=file_path,
        ingestion_service=ingestion_service,
    )

    state = PlatformFactoryState(
        project_name="test_project"
    )

    agent.run(state)

    ingestion_service.read_file.assert_called_once_with(
        file_path
    )
