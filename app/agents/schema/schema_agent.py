import logging

logger = logging.getLogger(__name__)
from pathlib import Path

import pandas as pd

from app.agents.base.base_agent import BaseAgent
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.analytics.analytics_service import AnalyticsService
from app.services.analytics.data_quality import DataQualityService
from app.services.analytics.relationship_detector import RelationshipDetector
from app.services.bronze_ingestion import BronzeIngestionService
from app.state.platform_state import PlatformFactoryState, WorkflowStage


class SchemaAgent(BaseAgent):
    """Profiles one or more uploaded files without assuming a business domain."""

    def __init__(self, file_path, ingestion_service=None, connection=None, database: str | None = None, gateway=None):
        self.file_paths = [file_path] if isinstance(file_path, (str, Path)) else list(file_path)
        self.ingestion_service = ingestion_service or BronzeIngestionService()
        self.connection = connection
        self.database = database
        self.gateway = gateway
        self.relationship_detector = RelationshipDetector()
        self.data_quality = DataQualityService()
        self.analytics = AnalyticsService()

    @property
    def name(self) -> str:
        return "schema_agent"

    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        tables = []
        frames = {}
        source_types = set()
        bronze_map = getattr(state, "bronze_table_map", {}) or {}
        if bronze_map and self.connection is not None and self.database:
            # Production path: Bronze is the source of truth after ingestion.
            # Never silently fall back to the uploaded file if the Bronze read fails.
            bronze_schema = __import__("os").getenv("INGESTION_BRONZE_SCHEMA", "BRONZE")
            for logical_name, physical_name in bronze_map.items():
                if not physical_name:
                    raise RuntimeError(f"Bronze table mapping for {logical_name!r} is empty")
                quote = lambda value: '"' + str(value).replace('"', '""') + '"'
                sql = f'SELECT * FROM {quote(self.database)}.{quote(bronze_schema)}.{quote(physical_name)}'
                from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
                gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
                result = gateway.execute(
                    sql, database=self.database, schema=bronze_schema,
                    allowed_tables={f"{self.database}.{bronze_schema}.{physical_name}", str(physical_name)},
                    allowed_statement_types={"SELECT"},
                )
                rows, columns = result.rows, result.columns
                dataframe = pd.DataFrame(rows, columns=columns)
                internal = [c for c in dataframe.columns if str(c).upper() in {"_BATCH_ID", "_INGESTED_AT", "ROW_HASH"}]
                dataframe = dataframe.drop(columns=internal, errors="ignore")
                table_name = self._safe_table_name(logical_name)
                frames[table_name] = dataframe
                tables.append(self._profile_table(dataframe, table_name))
                source_types.add("snowflake_bronze")
        else:
            # Compatibility path for isolated unit tests and pre-ingestion profiling only.
            for file_path in self.file_paths:
                dataframe = self.ingestion_service.read_file(Path(file_path))
                table_name = Path(file_path).stem
                table_name = self._safe_table_name(table_name)
                frames[table_name] = dataframe
                tables.append(self._profile_table(dataframe, table_name))
                source_types.add(Path(file_path).suffix.lower().lstrip("."))

        relationships = self.relationship_detector.detect(frames)
        state.source_profile = SourceProfile(
            source_type="multi_file" if len(source_types) > 1 or len(self.file_paths) > 1 else next(iter(source_types), "unknown"),
            tables=tables,
            relationship_candidates=relationships,
        )
        # Keep the analytical summaries small and serializable; raw rows never enter workflow state.
        state.data_quality_profile = self._combined_quality(tables, frames)
        state.null_handling_plan = [
            {
                "table": r.table,
                "column": r.column,
                "strategy": r.recommended_strategy,
                "rationale": r.rationale,
            }
            for r in state.data_quality_profile.recommendations
        ]
        state.normalization_plan = [
            {
                "table": table.name,
                "action": "type_and_identifier_normalization",
                "status": "profiled",
                "note": "Existing ingestion preparation remains authoritative; no destructive transformation is applied at profiling time.",
            }
            for table in tables
        ]
        state.descriptive_profiles = [self.analytics.descriptive(name, frame) for name, frame in frames.items()]
        state.diagnostic_profiles = [self.analytics.diagnostic(name, frame) for name, frame in frames.items()]
        logger.debug("\n========== RELATIONSHIP DISCOVERY DEBUG ==========")
        logger.debug(f"Tables inspected: {list(frames)}")
        for candidate in relationships:
            logger.debug(candidate.model_dump(mode="json"))
        if not relationships:
            logger.debug("No validated relationship candidates found; tables remain independent.")
        logger.debug("==================================================\n")
        logger.debug("\n========== DATA QUALITY DEBUG ==========")
        logger.debug(f"Total NULL cells: {state.data_quality_profile.total_null_cells}")
        for rec in state.data_quality_profile.recommendations:
            logger.debug(f"{rec.table}.{rec.column}: {rec.recommended_strategy} ({rec.null_rate:.1%})")
        logger.debug("========================================\n")
        state.current_stage = WorkflowStage.BUSINESS
        return state

    @staticmethod
    def _safe_table_name(value: str) -> str:
        normalized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in value).strip("_")
        return (normalized or "UPLOADED_DATA").lower()

    @staticmethod
    def _profile_table(dataframe: pd.DataFrame, table_name: str) -> TableProfile:
        columns = []
        for column in dataframe.columns:
            series = dataframe[column]
            non_null = series.dropna()
            is_numeric = pd.api.types.is_numeric_dtype(series)
            is_datetime = pd.api.types.is_datetime64_any_dtype(series)
            columns.append(ColumnProfile(
                name=str(column),
                data_type=str(series.dtype),
                nullable=bool(series.isna().any()),
                null_count=int(series.isna().sum()),
                distinct_count=int(series.nunique(dropna=True)),
                min_value=str(non_null.min()) if not non_null.empty and (is_numeric or is_datetime) else None,
                max_value=str(non_null.max()) if not non_null.empty and (is_numeric or is_datetime) else None,
                avg_value=float(series.mean()) if is_numeric and series.notna().any() else None,
                sample_values=[str(v) for v in non_null.head(5).tolist()],
            ))
        return TableProfile(name=table_name, row_count=len(dataframe), columns=columns)

    def _combined_quality(self, tables, frames):
        profiles = [self.data_quality.profile(name, frame) for name, frame in frames.items()]
        from app.artifacts.analytics import DataQualityProfile
        return DataQualityProfile(
            recommendations=[r for p in profiles for r in p.recommendations],
            total_null_cells=sum(p.total_null_cells for p in profiles),
            total_cells=sum(p.total_cells for p in profiles),
            duplicate_rows=sum(p.duplicate_rows for p in profiles),
        )
