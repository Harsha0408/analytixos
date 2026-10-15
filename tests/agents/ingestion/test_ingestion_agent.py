from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from app.agents.ingestion.ingestion_agent import IngestionAgent

from app.artifacts.data_scope import DataScope

from app.artifacts.ingestion_request import (
    FileType,
    IngestionMode as RequestIngestionMode,
    IngestionRequest,
    IngestionTarget,
    SourceFile,
)

from app.state.platform_state import (
    IngestionMode,
    PlatformFactoryState,
    WorkflowStage,
)


# ==========================================================
# VALID REQUEST
# ==========================================================

def valid_request():
    return IngestionRequest(
        dataset_id="dataset_customers",
        file=SourceFile(
            filename="customers.csv",
            file_type=FileType.CSV,
            size_bytes=100,
        ),
        target=IngestionTarget(
            table_name="CUSTOMERS",
            business_key=["CUSTOMER_ID"],
        ),
        ingestion_mode=RequestIngestionMode.INITIAL_BATCH,
    )


# ==========================================================
# VALID WORKFLOW STATE
# ==========================================================

def valid_state():
    return PlatformFactoryState(
        project_name="test_project",
        data_scope=DataScope(
            tenant_id="tenant_test",
            project_id="project_test",
            dataset_ids=["dataset_customers"],
        ),
    )


# ==========================================================
# VALID DEPENDENCIES
# ==========================================================

def valid_dependencies():
    ingestion_service = Mock()
    batch_loader = Mock()
    bronze_writer = Mock()
    batch_registry = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001", "C002"],
            "NAME": ["Harsh", "Amit"],
        }
    )

    ingestion_service.read_file.return_value = dataframe

    batch_loader.prepare_dataframe.return_value = dataframe

    batch_registry.next_batch_id.return_value = (
        "batch_001"
    )

    bronze_writer.build_table_name.return_value = (
        "CUSTOMERS_BATCH_001"
    )

    bronze_writer.write.return_value = {
        "success": True,
        "table_name": "CUSTOMERS_BATCH_001",
        "rows_written": 2,
    }

    return (
        ingestion_service,
        batch_loader,
        bronze_writer,
        batch_registry,
    )


# ==========================================================
# AGENT NAME
# ==========================================================

def test_ingestion_agent_name():

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
    )

    assert agent.name == "ingestion_agent"


# ==========================================================
# INITIAL BATCH INGESTION
# ==========================================================

def test_initial_batch_ingestion_updates_state():

    (
        ingestion_service,
        batch_loader,
        bronze_writer,
        batch_registry,
    ) = valid_dependencies()

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    result = agent.run(state)

    assert (
        result.ingestion_mode
        == IngestionMode.INITIAL_BATCH
    )

    assert (
        result.batch.batch_id
        == "batch_001"
    )

    assert (
        result.batch.records_received
        == 2
    )

    assert (
        result.batch.records_inserted
        == 2
    )

    assert (
        result.batch.records_updated
        == 0
    )

    assert (
        result.current_stage
        == WorkflowStage.SCHEMA
    )


# ==========================================================
# FILE READING
# ==========================================================

def test_ingestion_agent_reads_file():

    (
        ingestion_service,
        batch_loader,
        bronze_writer,
        batch_registry,
    ) = valid_dependencies()

    file_path = Path(
        "/tmp/customers.csv"
    )

    agent = IngestionAgent(
        request=valid_request(),
        file_path=file_path,
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    agent.run(state)

    ingestion_service.read_file.assert_called_once_with(
        file_path
    )


# ==========================================================
# BATCH ID REQUEST
# ==========================================================

def test_ingestion_agent_requests_batch_id():

    (
        ingestion_service,
        batch_loader,
        bronze_writer,
        batch_registry,
    ) = valid_dependencies()

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    agent.run(state)

    batch_registry.next_batch_id.assert_called_once_with(
        project_id="project_test",
        dataset_id="dataset_customers",
        target_table="CUSTOMERS",
        source_filename="customers.csv",
        ingestion_mode="initial_batch",
    )


# ==========================================================
# BATCH REGISTRATION
# ==========================================================

def test_ingestion_agent_registers_successful_batch():

    (
        ingestion_service,
        batch_loader,
        bronze_writer,
        batch_registry,
    ) = valid_dependencies()

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    agent.run(state)

    batch_registry.register.assert_called_once_with(
        project_id="project_test",
        dataset_id="dataset_customers",
        target_table="CUSTOMERS",
        batch_id="batch_001",
        source_filename="customers.csv",
        ingestion_mode="initial_batch",
        records_received=2,
    )


# ==========================================================
# BRONZE WRITE
# ==========================================================

def test_ingestion_agent_writes_prepared_dataframe():

    ingestion_service = Mock()
    batch_loader = Mock()
    bronze_writer = Mock()
    batch_registry = Mock()

    raw_dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    prepared_dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    ingestion_service.read_file.return_value = (
        raw_dataframe
    )

    batch_loader.prepare_dataframe.return_value = (
        prepared_dataframe
    )

    batch_registry.next_batch_id.return_value = (
        "batch_001"
    )

    bronze_writer.build_table_name.return_value = (
        "CUSTOMERS_BATCH_001"
    )

    bronze_writer.write.return_value = {
        "success": True,
        "table_name": "CUSTOMERS_BATCH_001",
        "rows_written": 1,
    }

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    agent.run(state)

    bronze_writer.write.assert_called_once_with(
        connection=agent.connection,
        dataframe=prepared_dataframe,
        table_name="CUSTOMERS_BATCH_001",
        batch_id="batch_001",
    )


# ==========================================================
# FAILED BRONZE WRITE
# ==========================================================

def test_failed_bronze_write_raises():

    ingestion_service = Mock()
    batch_loader = Mock()
    bronze_writer = Mock()
    batch_registry = Mock()

    dataframe = pd.DataFrame(
        {
            "CUSTOMER_ID": ["C001"],
        }
    )

    ingestion_service.read_file.return_value = (
        dataframe
    )

    batch_loader.prepare_dataframe.return_value = (
        dataframe
    )

    batch_registry.next_batch_id.return_value = (
        "batch_001"
    )

    bronze_writer.build_table_name.return_value = (
        "CUSTOMERS_BATCH_001"
    )

    bronze_writer.write.return_value = {
        "success": False,
        "table_name": "CUSTOMERS_BATCH_001",
        "rows_written": 0,
    }

    agent = IngestionAgent(
        request=valid_request(),
        file_path=Path(
            "/tmp/customers.csv"
        ),
        connection=Mock(),
        ingestion_service=ingestion_service,
        batch_loader=batch_loader,
        bronze_writer=bronze_writer,
        batch_registry=batch_registry,
    )

    state = valid_state()

    with pytest.raises(
        RuntimeError,
        match="Bronze ingestion failed",
    ):
        agent.run(state)

    batch_registry.register.assert_not_called()

def test_multi_file_ingestion_isolates_one_bad_file_and_keeps_successful_dataset():
    from app.artifacts.data_scope import DataScope
    from app.artifacts.ingestion_request import IngestionRequest, IngestionTarget, SourceFile, FileType

    first = valid_request().model_copy(update={
        "dataset_id": "dataset_bad", "file": SourceFile(filename="bad.csv", file_type=FileType.CSV, size_bytes=100),
        "target": IngestionTarget(table_name="BAD_TABLE", business_key=["ID"]),
    })
    second = valid_request().model_copy(update={
        "dataset_id": "dataset_good", "file": SourceFile(filename="good.csv", file_type=FileType.CSV, size_bytes=100),
        "target": IngestionTarget(table_name="GOOD_TABLE", business_key=["CUSTOMER_ID"]),
    })
    ingestion_service, batch_loader, bronze_writer, batch_registry = valid_dependencies()
    ingestion_service.read_file.side_effect = [ValueError("malformed CSV"), pd.DataFrame({"CUSTOMER_ID": ["C001", "C002"], "NAME": ["A", "B"]})]
    batch_loader.prepare_dataframe.side_effect = lambda frame: frame
    batch_registry.find_existing.return_value = None
    batch_registry.latest_batch.return_value = None
    batch_registry.next_batch_id.return_value = "batch_good"
    batch_registry.register.return_value = None
    bronze_writer.build_table_name.return_value = "GOOD_TABLE_BATCH"
    bronze_writer.write.return_value = {"success": True, "rows_written": 2}

    agent = IngestionAgent(
        request=[first, second], file_path=[Path("/tmp/bad.csv"), Path("/tmp/good.csv")],
        connection=Mock(), ingestion_service=ingestion_service, batch_loader=batch_loader,
        bronze_writer=bronze_writer, batch_registry=batch_registry,
    )
    state = valid_state().model_copy(update={"data_scope": DataScope(
        tenant_id="tenant_test", project_id="project_test", dataset_ids=["dataset_bad", "dataset_good"]
    )})
    result = agent.run(state)

    assert len(result.batches) == 1
    assert result.bronze_table_map == {"good_table": "GOOD_TABLE_BATCH"}
    assert result.dataset_outcomes["bad_table"]["status"] == "failed"
    assert result.dataset_outcomes["good_table"]["status"] == "success"
    assert result.stage_results[-1]["status"] == "partial"
