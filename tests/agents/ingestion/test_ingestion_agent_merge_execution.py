from pathlib import Path

import pandas as pd

from app.agents.ingestion.ingestion_agent import IngestionAgent
from app.artifacts.execution_result import (
    ExecutionResult,
    ExecutionStatus,
)
from app.artifacts.ingestion_request import IngestionRequest
from app.state.platform_state import (
    DataScope,
    PlatformFactoryState,
)

class FakeIngestionService:
    def read_file(self, file_path):
        return pd.DataFrame(
            {
                "customer_id": ["C001", "C002"],
                "name": ["Harsh", "Amit"],
            }
        )


class FakeBatchLoader:
    def prepare_dataframe(self, dataframe):
        return dataframe.copy()


class FakeBronzeWriter:
    def build_table_name(self, project_id, target_table, batch_id):
        return f"{project_id}_{target_table}_{batch_id}"

    def write(self, connection, dataframe, table_name, batch_id):
        return {
            "success": True,
            "rows_written": len(dataframe),
        }


class FakeBatchRegistry:
    def next_batch_id(
        self,
        project_id,
        dataset_id,
        target_table,
        source_filename,
        ingestion_mode,
    ):
        return "BATCH_001"

    def register(self, **kwargs):
        pass


class FakeMergePlanBuilder:
    def build(
        self,
        target_table,
        source_table,
        business_keys,
        columns,
    ):
        return {
            "target_table": target_table,
            "source_table": source_table,
            "business_keys": business_keys,
            "columns": columns,
        }


class FakeMergeExecutor:
    def __init__(self):
        self.called = False
        self.plan = None

    def execute_merge(self, merge_plan):
        self.called = True
        self.plan = merge_plan

        return ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            statement_type="MERGE",
            query_id="fake-query-id",
            rows_inserted=2,
            rows_updated=0,
        )


def test_incremental_ingestion_executes_merge():
    request = IngestionRequest(
        dataset_id="dataset_001",
        file={
            "filename": "customers.csv",
            "file_type": "csv",
            "size_bytes": 100,
        },
        target={
            "table_name": "CUSTOMERS",
            "business_key": ["customer_id"],
        },
        ingestion_mode="incremental_batch",
    )

    state = PlatformFactoryState(
        project_name="test_project",
    )

    state.data_scope = DataScope(
        tenant_id="tenant_001",
        project_id="project_001",
        dataset_ids={"dataset_001"},
    )

    executor = FakeMergeExecutor()

    agent = IngestionAgent(
        request=request,
        file_path=Path("customers.csv"),
        connection=object(),
        ingestion_service=FakeIngestionService(),
        batch_loader=FakeBatchLoader(),
        bronze_writer=FakeBronzeWriter(),
        batch_registry=FakeBatchRegistry(),
        merge_plan_builder=FakeMergePlanBuilder(),
        merge_executor=executor,
    )

    agent.run(state)

    assert executor.called is True
    assert executor.plan["target_table"] == "CUSTOMERS"
    assert executor.plan["source_table"] == "project_001_CUSTOMERS_BATCH_001"


class NoMergeForSnapshotBuilder:
    def build(self, **kwargs):
        raise AssertionError("Initial snapshot ingestion must not require a merge plan")


def test_initial_batch_without_business_key_ingests_without_merge_plan():
    request = IngestionRequest(
        dataset_id="dataset_monthly_prices",
        file={"filename": "monthly_prices.csv", "file_type": "csv", "size_bytes": 100},
        target={"table_name": "MONTHLY_PRICES"},
        ingestion_mode="initial_batch",
    )
    state = PlatformFactoryState(project_name="test_project")
    state.data_scope = DataScope(
        tenant_id="tenant_001",
        project_id="project_001",
        dataset_ids={"dataset_monthly_prices"},
    )
    executor = FakeMergeExecutor()
    agent = IngestionAgent(
        request=request,
        file_path=Path("monthly_prices.csv"),
        connection=object(),
        ingestion_service=FakeIngestionService(),
        batch_loader=FakeBatchLoader(),
        bronze_writer=FakeBronzeWriter(),
        batch_registry=FakeBatchRegistry(),
        merge_plan_builder=NoMergeForSnapshotBuilder(),
        merge_executor=executor,
    )

    result = agent.run(state)

    assert result.dataset_outcomes["monthly_prices"]["status"] == "success"
    assert result.bronze_table_map["monthly_prices"]
    assert executor.called is False


class DuplicateKeyIngestionService(FakeIngestionService):
    def read_file(self, file_path):
        return pd.DataFrame(
            {
                "customer_id": ["C001", "C001"],
                "name": ["First", "Duplicate"],
            }
        )


class RecordingBronzeWriter(FakeBronzeWriter):
    def __init__(self):
        self.write_called = False

    def write(self, connection, dataframe, table_name, batch_id):
        self.write_called = True
        return super().write(connection, dataframe, table_name, batch_id)


def test_incremental_duplicate_key_fails_before_bronze_write():
    request = IngestionRequest(
        dataset_id="dataset_001",
        file={
            "filename": "customers.csv",
            "file_type": "csv",
            "size_bytes": 100,
        },
        target={"table_name": "CUSTOMERS", "business_key": ["customer_id"]},
        ingestion_mode="incremental_batch",
    )
    state = PlatformFactoryState(project_name="test_project")
    state.data_scope = DataScope(
        tenant_id="tenant_001",
        project_id="project_001",
        dataset_ids={"dataset_001"},
    )
    writer = RecordingBronzeWriter()
    agent = IngestionAgent(
        request=request,
        file_path=Path("customers.csv"),
        connection=object(),
        ingestion_service=DuplicateKeyIngestionService(),
        batch_loader=FakeBatchLoader(),
        bronze_writer=writer,
        batch_registry=FakeBatchRegistry(),
        merge_plan_builder=FakeMergePlanBuilder(),
        merge_executor=FakeMergeExecutor(),
    )

    import pytest
    with pytest.raises(RuntimeError, match="No datasets were successfully ingested"):
        agent.run(state)

    assert writer.write_called is False
    assert "not unique" in state.dataset_outcomes["customers"]["error"]
