from enum import Enum
import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisualizationType(str, Enum):
    KPI = "kpi"
    BAR = "bar"
    GROUPED_BAR = "grouped_bar"
    LINE = "line"
    AREA = "area"
    SCATTER = "scatter"
    HISTOGRAM = "histogram"
    PIE = "pie"
    TABLE = "table"


class VisualizationPlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    visualization_type: VisualizationType
    database: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    table: str = Field(min_length=1)
    x_column: str | None = None
    y_column: str | None = None
    # Multi-series comparisons may aggregate several semantically compatible
    # measures against the same dimension. Single-measure charts keep y_column.
    y_columns: list[str] = Field(default_factory=list)
    series_aggregations: list[str] = Field(default_factory=list)
    aggregation: str = "none"
    grain: str | None = None
    reason: str = Field(min_length=1)
    priority: int = Field(default=1, ge=1, le=10)
    kpi_name: str | None = None
    chart_id: str = ""

    @model_validator(mode="after")
    def assign_stable_chart_id(self):
        if not self.chart_id:
            identity = {
                "title": self.title.strip().lower(),
                "type": self.visualization_type.value,
                "database": self.database.strip().lower(),
                "schema": self.schema_name.strip().lower(),
                "table": self.table.strip().lower(),
                "x": (self.x_column or "").strip().lower(),
                "y": (self.y_column or "").strip().lower(),
                "ys": [str(x).strip().lower() for x in (self.y_columns or [])],
                "series_aggregations": [str(x).strip().lower() for x in (self.series_aggregations or [])],
                "aggregation": (self.aggregation or "none").strip().lower(),
                "grain": (self.grain or "").strip().lower(),
                "kpi": (self.kpi_name or "").strip().lower(),
            }
            serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
            self.chart_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
        return self


class VisualizationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[VisualizationPlanItem] = Field(default_factory=list)
    # Planner diagnostics explain why a plan is empty/small without exposing
    # internals in the normal customer UI. Each entry is data/schema-driven.
    diagnostics: list[dict] = Field(default_factory=list)


class VisualizationExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    visualization_type: VisualizationType
    status: str = Field(min_length=1)
    rows: list[dict] = Field(default_factory=list)
    sql: str | None = None
    query_id: str | None = None
    error: str | None = None
    quality_status: str = "not_checked"
    quality_reason: str | None = None
    chart_id: str | None = None
    source_table: str | None = None
    source_fields: list[str] = Field(default_factory=list)
    aggregation: str | None = None
    x_column: str | None = None
    y_column: str | None = None
    y_columns: list[str] = Field(default_factory=list)
    series_aggregations: list[str] = Field(default_factory=list)
    semantic_contract_status: str = "not_checked"
    semantic_contract_reason: str | None = None
    row_count: int = 0
    result_schema: list[str] = Field(default_factory=list)
    duration_ms: float | None = None
    failure_phase: str | None = None
    # End-to-end visualization provenance; hashes contain no source row contents.
    run_id: str | None = None
    plan_fingerprint: str | None = None
    result_fingerprint: str | None = None
