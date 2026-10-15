from enum import Enum
import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field


class KPIExecutionOperation(str, Enum):
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"

    CONDITIONAL_COUNT = "conditional_count"
    CONDITIONAL_SUM = "conditional_sum"
    CONDITIONAL_RATIO = "conditional_ratio"
    RATIO = "ratio"

    TEXT_AI = "text_ai"
    DERIVED = "derived"

    GROUPED_AGGREGATION = "grouped_aggregation"
    WINDOW = "window"
    NESTED_AGGREGATION = "nested_aggregation"


class KPIWindowFunction(str, Enum):
    ROW_NUMBER = "row_number"
    RANK = "rank"
    DENSE_RANK = "dense_rank"
    LEAD = "lead"
    LAG = "lag"

    SUM = "sum"
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    AVG = "avg"
    MIN = "min"
    MAX = "max"


class KPIExecutionStep(BaseModel):
    """
    One deterministic analytical operation.

    A step describes WHAT needs to be calculated.

    It does not contain arbitrary SQL.
    """

    model_config = ConfigDict(extra="forbid")

    operation: KPIExecutionOperation

    fields: list[str] = Field(
        min_length=1
    )

    expression: str | None = None

    # For GROUPED_AGGREGATION, this identifies the aggregate
    # applied to the measure field.
    aggregation: KPIExecutionOperation | None = None

    condition: str | None = None

    # ----------------------------------------------------------
    # GROUPING
    # ----------------------------------------------------------

    group_by: list[str] = Field(
        default_factory=list
    )

    having: str | None = None

    # ----------------------------------------------------------
    # WINDOW FUNCTIONS
    # ----------------------------------------------------------

    window_function: KPIWindowFunction | None = None

    partition_by: list[str] = Field(
        default_factory=list
    )

    order_by: list[str] = Field(
        default_factory=list
    )

    # LEAD/LAG offset is structured metadata rather than SQL text. Keeping it
    # bounded and typed prevents a model response from injecting an expression
    # into the generated window function.
    window_offset: int = Field(default=1, ge=1, le=10000)

    # Aligned with order_by; each value is ASC or DESC. Unspecified entries
    # default to ASC, rather than relying on an LLM to construct SQL fragments.
    order_directions: list[str] = Field(default_factory=list)

    # ----------------------------------------------------------
    # NESTED / DERIVED OPERATIONS
    # ----------------------------------------------------------

    source_step: int | None = None


class KPIExecutionPlan(BaseModel):
    """
    Deterministic execution contract for a KPI.

    The plan can represent:

        simple aggregations
        conditional metrics
        ratios
        grouped aggregations
        HAVING filters
        window functions
        nested aggregations
        derived expressions
        Cortex text AI expressions

    The executor is responsible for converting this
    structured plan into SQL.

    Arbitrary SQL is intentionally not represented here.
    """

    model_config = ConfigDict(extra="forbid")

    kpi_name: str = Field(
        min_length=1
    )

    capability: KPIExecutionOperation

    steps: list[KPIExecutionStep] = Field(
        min_length=1
    )

    formula: str = Field(
        min_length=1
    )

    # Metadata copied from the exact validated KPI definition. This enables
    # tracing without asking downstream stages to reinterpret the request.
    plan_version: int = Field(default=1, ge=1)
    operator_registry_version: str = "1.1.0"
    definition_fingerprint: str = ""
    metric_type: str = "unknown"
    unit: str | None = None
    measure_concept: str | None = None
    grain: str | None = None
    join_relationships: list[dict[str, str]] = Field(default_factory=list)
    semantic_fingerprint: str | None = None
    requested_aggregation: str | None = None
    intent_filters: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)

    computable: bool

    @property
    def fingerprint(self) -> str:
        """Stable fingerprint for the current plan contents."""
        payload = self.model_dump(mode="json")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()