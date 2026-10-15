import logging
import os

logger = logging.getLogger(__name__)
from pathlib import Path
import hashlib
import inspect

from app.agents.base.base_agent import BaseAgent
from app.artifacts.execution_result import ExecutionStatus
from app.artifacts.ingestion_request import IngestionRequest
from app.services.bronze_batch_loader import BronzeBatchLoader
from app.services.bronze_ingestion import BronzeIngestionService
from app.services.ingestion_batch_registry import IngestionBatchRegistry
from app.services.merge_plan_builder import MergePlanBuilder
from app.services.snowflake_bronze_writer import SnowflakeBronzeWriter
from app.services.snowflake_executor import SnowflakeExecutor
from app.services.ingestion_recovery import IngestionRecoveryService
from app.state.platform_state import (
    BatchMetadata,
    IngestionMode,
    IncrementalStrategy,
    PlatformFactoryState,
    WorkflowStage,
)


class IngestionAgent(BaseAgent):
    """
    Orchestrates file ingestion into Snowflake BRONZE.

    Ownership boundary:

        DataScope
            ↓
        dataset authorization
            ↓
        IngestionBatchRegistry
            ↓
        scoped batch
            ↓
        Snowflake BRONZE
            ↓
        incremental MERGE
    """

    def __init__(
        self,
        request: IngestionRequest,
        file_path: Path,
        connection,
        ingestion_service: BronzeIngestionService | None = None,
        batch_loader: BronzeBatchLoader | None = None,
        bronze_writer: SnowflakeBronzeWriter | None = None,
        batch_registry: IngestionBatchRegistry | None = None,
        merge_plan_builder: MergePlanBuilder | None = None,
        merge_executor: SnowflakeExecutor | None = None,
    ):
        self.requests = list(request) if isinstance(request, (list, tuple)) else [request]
        self.file_paths = list(file_path) if isinstance(file_path, (list, tuple)) else [file_path]
        if len(self.requests) != len(self.file_paths):
            raise ValueError("Ingestion requests and files must have the same length")
        self.request = self.requests[0]
        self.file_path = self.file_paths[0]
        self.connection = connection

        self.ingestion_service = (
            ingestion_service
            or BronzeIngestionService()
        )

        self.batch_loader = (
            batch_loader
            or BronzeBatchLoader()
        )

        self.bronze_writer = (
            bronze_writer
            or SnowflakeBronzeWriter()
        )

        if batch_registry is not None:
            self.batch_registry = batch_registry
        else:
            # Keep lightweight agent construction usable in unit tests and local
            # introspection without silently inventing a registry database. Actual
            # ingestion fails per dataset with a clear configuration error.
            registry_database = os.getenv("INGESTION_REGISTRY_DATABASE") or os.getenv("SNOWFLAKE_DATABASE")
            self.batch_registry = IngestionBatchRegistry(connection, database=registry_database) if registry_database else None

        self.merge_plan_builder = (
            merge_plan_builder
            or MergePlanBuilder()
        )

        self.merge_executor = (
            merge_executor
            or SnowflakeExecutor(connection)
        )
        self.recovery = IngestionRecoveryService()

    @staticmethod
    def _file_hash(file_path: Path) -> str:
        path = Path(file_path)
        if not path.exists():
            return hashlib.sha256(str(path).encode("utf-8")).hexdigest()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @property
    def name(self) -> str:
        return "ingestion_agent"

    @staticmethod
    def _validate_business_key_values(dataframe, business_keys: list[str], *, context: str) -> None:
        """Validate actual batch values before using a key for MERGE semantics."""
        if not business_keys:
            raise ValueError(f"{context} requires a validated business key.")
        missing = [key for key in business_keys if key not in dataframe.columns]
        if missing:
            raise ValueError(f"{context} key columns are missing from the source: {missing}")
        key_frame = dataframe[business_keys]
        if key_frame.isna().any().any():
            raise ValueError(f"{context} business key contains null values: {business_keys}")
        duplicate_mask = key_frame.duplicated(keep=False)
        if bool(duplicate_mask.any()):
            duplicate_count = int(duplicate_mask.sum())
            raise ValueError(
                f"{context} business key is not unique in this batch: "
                f"{duplicate_count} rows participate in duplicate keys for {business_keys}"
            )

    @staticmethod
    def _infer_source_timestamp(dataframe):
        candidates = []
        import pandas as pd
        for column in dataframe.columns:
            series = dataframe[column]
            if pd.api.types.is_datetime64_any_dtype(series):
                parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
            else:
                text = series.dropna().astype(str).str.strip()
                if len(text) < 3:
                    continue
                parsed = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
            ratio = float(parsed.notna().mean()) if len(parsed) else 0.0
            distinct = int(parsed.dropna().nunique())
            if ratio >= 0.90 and distinct >= 2:
                candidates.append((ratio, distinct, str(column), parsed))
        if not candidates:
            return None, None
        _, _, column, parsed = max(candidates, key=lambda x: (x[0], x[1]))
        return column, parsed

    def backfill_batch(self, state: PlatformFactoryState, batch_id: str, *, reason: str = "data correction") -> dict:
        """Replay a registered Bronze batch through the existing governed MERGE path."""
        scope = state.require_data_scope()
        if self.batch_registry is None:
            raise RuntimeError("Ingestion registry database is not configured")
        getter = getattr(self.batch_registry, "get_batch", None)
        if not callable(getter):
            raise RuntimeError("Ingestion batch registry does not support batch lookup")
        batch = getter(project_id=scope.project_id, batch_id=batch_id)
        if not batch:
            raise ValueError(f"Registered batch {batch_id!r} was not found")
        matching_request = next(
            (r for r in self.requests
             if r.dataset_id == batch.get("dataset_id") and r.target.table_name == batch.get("target_table")),
            self.request,
        )
        source_dataframe = None
        source_filename = batch.get("source_filename")
        for path in self.file_paths:
            if Path(path).name == Path(str(source_filename or "")).name:
                source_dataframe = self.ingestion_service.read_file(path)
                break
        if source_dataframe is None or source_dataframe.empty:
            raise ValueError(f"Source file for registered batch {batch_id!r} is not available or has no rows")
        self._validate_business_key_values(
            source_dataframe, matching_request.target.business_key, context="Backfill"
        )
        source_columns = list(source_dataframe.columns)
        plan = self.merge_plan_builder.build(
            target_table=matching_request.target.table_name,
            source_table=batch["bronze_table"],
            business_keys=matching_request.target.business_key,
            columns=source_columns + ["ROW_HASH"],
        )
        recovery_plan = self.recovery.plan_backfill(batch_id=batch_id, source_table=batch["bronze_table"], reason=reason)
        return self.recovery.execute_backfill(
            recovery_plan,
            lambda _: self.merge_executor.execute_merge(plan),
        )


    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:
        """Ingest a batch with dataset-level failure isolation.

        Authorization errors remain fatal. File parsing, Bronze writes, MERGE, or
        registry failures are recorded per dataset so other authorized files can
        finish. A partial batch is accepted only when at least one dataset succeeds.
        """
        scope = state.require_data_scope()
        state.batches = []
        state.bronze_table_map = {}
        state.dataset_outcomes = {}
        successful_modes = []

        for request, file_path in zip(self.requests, self.file_paths):
            # Authorization is a workflow-level contract, not an isolated file error.
            if request.dataset_id not in scope.dataset_ids:
                raise ValueError(
                    "Ingestion request dataset_id is not authorized by the workflow DataScope"
                )

            outcome_key = str(request.target.table_name).strip().lower() or str(request.dataset_id)
            try:
                if self.batch_registry is None:
                    raise RuntimeError("Ingestion registry database is not configured (set INGESTION_REGISTRY_DATABASE or SNOWFLAKE_DATABASE)")
                dataframe = self.ingestion_service.read_file(file_path)
                if dataframe is None:
                    raise ValueError("The source reader returned no dataframe.")
                source_time_column, source_timestamps = self._infer_source_timestamp(dataframe)
                dataframe = self.batch_loader.prepare_dataframe(dataframe)
                if request.ingestion_mode == IngestionMode.INCREMENTAL_BATCH:
                    # Reject a bad merge key before writing any batch artifacts.
                    self._validate_business_key_values(
                        dataframe, request.target.business_key, context="Incremental ingestion"
                    )
                file_hash = self._file_hash(file_path)
                find_existing = getattr(self.batch_registry, "find_existing", None)
                existing = find_existing(
                    project_id=scope.project_id, dataset_id=request.dataset_id,
                    target_table=request.target.table_name, file_hash=file_hash,
                ) if callable(find_existing) else None

                if existing and str(existing.get("status", "")).upper() == "COMPLETED":
                    bronze_table = existing.get("bronze_table")
                    if not bronze_table:
                        raise RuntimeError("Completed ingestion registry entry has no Bronze table reference.")
                    previous = existing.get("previous_batch_id")
                    previous = previous if isinstance(previous, str) and previous != existing.get("batch_id") else None
                    batch = BatchMetadata(
                        batch_id=existing["batch_id"], previous_batch_id=previous,
                        records_received=int(existing.get("records_received") or len(dataframe)),
                        source_max_timestamp=existing.get("source_max_timestamp"),
                    )
                    state.batches.append(batch)
                    state.bronze_table_map[outcome_key] = bronze_table
                    successful_modes.append(request.ingestion_mode)
                    state.dataset_outcomes[outcome_key] = {
                        "status": "success", "phase": "ingestion", "reused_existing_batch": True,
                        "dataset_id": request.dataset_id, "source_filename": Path(file_path).name,
                        "row_count": len(dataframe), "batch_id": batch.batch_id, "bronze_table": bronze_table,
                    }
                    continue

                latest_batch_detail = getattr(self.batch_registry, "latest_batch", None)
                previous_detail = latest_batch_detail(scope.project_id, request.dataset_id, request.target.table_name) if callable(latest_batch_detail) else None
                previous_batch_id = previous_detail.get("batch_id") if isinstance(previous_detail, dict) else None
                previous_source_timestamp = previous_detail.get("source_max_timestamp") if isinstance(previous_detail, dict) else None
                if not isinstance(previous_batch_id, str):
                    previous_batch_id = None
                batch_id = self.batch_registry.next_batch_id(
                    project_id=scope.project_id, dataset_id=request.dataset_id, target_table=request.target.table_name,
                    source_filename=request.file.filename, ingestion_mode=request.ingestion_mode.value,
                )
                try:
                    table_name = self.bronze_writer.build_table_name(
                        project_id=scope.project_id, target_table=request.target.table_name, batch_id=batch_id,
                    )
                except TypeError as exc:
                    if "unexpected keyword argument 'project_id'" not in str(exc):
                        raise
                    table_name = self.bronze_writer.build_table_name(
                        target_table=request.target.table_name, batch_id=batch_id,
                    )
                logger.debug(
                    "bronze_ingestion_prepared",
                    extra={"dataset_id": request.dataset_id, "source_filename": request.file.filename,
                           "bronze_table": table_name, "row_count": len(dataframe)},
                )
                result = self.bronze_writer.write(
                    connection=self.connection, dataframe=dataframe, table_name=table_name, batch_id=batch_id,
                )
                if not result.get("success"):
                    raise RuntimeError(f"Bronze ingestion failed for {table_name}")

                # INITIAL_BATCH is an append-only source snapshot. It does not
                # need a key or a MERGE plan; build one only when incremental
                # reconciliation is explicitly requested. The request model also
                # enforces a non-empty key for INCREMENTAL_BATCH.
                merge_plan = None
                if request.ingestion_mode == IngestionMode.INCREMENTAL_BATCH:
                    merge_plan = self.merge_plan_builder.build(
                        target_table=request.target.table_name, source_table=table_name,
                        business_keys=request.target.business_key, columns=list(dataframe.columns) + ["ROW_HASH"],
                    )
                late_rows = 0
                source_max_timestamp = None
                if source_timestamps is not None and source_timestamps.notna().any():
                    source_max_timestamp = source_timestamps.max().to_pydatetime()
                    if previous_source_timestamp is not None:
                        try:
                            late_rows = int((source_timestamps < previous_source_timestamp).sum())
                        except (TypeError, ValueError):
                            late_rows = 0

                records_inserted = int(result.get("rows_written", 0) or 0)
                records_updated = 0
                incremental_strategy = None
                if request.ingestion_mode == IngestionMode.INCREMENTAL_BATCH:
                    merge_result = self.merge_executor.execute_merge(merge_plan)
                    if merge_result.status != ExecutionStatus.SUCCESS:
                        raise RuntimeError(
                            f"Incremental MERGE failed for {request.target.table_name}: {merge_result.error_message}"
                        )
                    records_inserted = int(merge_result.rows_inserted or 0)
                    records_updated = int(merge_result.rows_updated or 0)
                    incremental_strategy = IncrementalStrategy.MERGE

                register_kwargs = {
                    "project_id": scope.project_id, "dataset_id": request.dataset_id,
                    "target_table": request.target.table_name, "batch_id": batch_id,
                    "source_filename": request.file.filename, "ingestion_mode": request.ingestion_mode.value,
                    "records_received": len(dataframe), "file_hash": file_hash,
                    "bronze_table": table_name, "source_max_timestamp": source_max_timestamp,
                }
                try:
                    parameters = inspect.signature(self.batch_registry.register).parameters
                    supports_extended = "file_hash" in parameters and "bronze_table" in parameters
                except (TypeError, ValueError):
                    supports_extended = False
                if supports_extended:
                    self.batch_registry.register(**register_kwargs)
                else:
                    legacy = {k: v for k, v in register_kwargs.items() if k not in {"file_hash", "bronze_table", "source_max_timestamp"}}
                    self.batch_registry.register(**legacy)

                batch = BatchMetadata(
                    batch_id=batch_id, previous_batch_id=previous_batch_id, records_received=len(dataframe),
                    records_inserted=records_inserted, records_updated=records_updated,
                    source_max_timestamp=source_max_timestamp, late_arriving_rows=late_rows,
                    incremental_strategy=incremental_strategy,
                )
                state.batches.append(batch)
                state.bronze_table_map[outcome_key] = table_name
                successful_modes.append(request.ingestion_mode)
                state.dataset_outcomes[outcome_key] = {
                    "status": "success", "phase": "ingestion", "reused_existing_batch": False,
                    "dataset_id": request.dataset_id, "source_filename": Path(file_path).name,
                    "row_count": len(dataframe), "batch_id": batch_id, "bronze_table": table_name,
                    "source_timestamp_column": source_time_column,
                }
            except Exception as exc:
                state.dataset_outcomes[outcome_key] = {
                    "status": "failed", "phase": "ingestion", "dataset_id": request.dataset_id,
                    "source_filename": Path(file_path).name, "error_type": type(exc).__name__, "error": str(exc),
                }
                logger.exception("dataset_ingestion_failed", extra={"dataset_id": request.dataset_id, "target_table": request.target.table_name})

        successes = len(state.batches)
        failures = [
            f"{key}: {outcome.get('error', 'unknown ingestion failure')}"
            for key, outcome in state.dataset_outcomes.items() if outcome.get("status") == "failed"
        ]
        state.stage_results.append({
            "stage": WorkflowStage.INGESTION.value,
            "status": "passed" if not failures else ("partial" if successes else "failed"),
            "datasets_received": len(self.requests), "datasets_succeeded": successes,
            "datasets_failed": len(failures), "dataset_outcomes": dict(state.dataset_outcomes),
        })
        if successes == 0:
            detail = "; ".join(failures) or "No datasets were ingested."
            # Preserve the operational signal expected by callers while identifying
            # per-dataset causes instead of losing the file-level context.
            raise RuntimeError(f"No datasets were successfully ingested. {detail}")

        state.batch = state.batches[-1]
        state.ingestion_mode = successful_modes[-1]
        state.current_stage = WorkflowStage.SCHEMA
        return state
