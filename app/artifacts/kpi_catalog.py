from enum import Enum
import hashlib
import json
import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.artifacts.kpi_capability import KPICapability

class KPIStatus(str, Enum):
    CANDIDATE = "candidate"
    APPROVED = "approved"
    REJECTED = "rejected"


class KPIDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)

    description: str = Field(
        min_length=1
    )

    formula: str = Field(
        min_length=1
    )

    required_fields: list[str] = Field(
        min_length=1
    )

    entity: str | None = None
    related_entities: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    analytical_type: str = "descriptive"
    # Declared semantic type prevents a currency/amount KPI from silently
    # executing a count operation. Unknown preserves compatibility for prior catalogs.
    metric_type: str = "unknown"
    unit: str | None = None
    # Structured intent is retained with the definition so validation can catch
    # a semantically wrong but syntactically valid formula before execution.
    measure_concept: str | None = None
    # Declared source grain helps prevent duplicate-sensitive aggregations and
    # makes the unit of one KPI result explicit (e.g. order, order line, customer).
    grain: str | None = None
    # Explicit, evidenced join relationships used by a KPI. Each entry should
    # describe left_entity/left_key/right_entity/right_key and optional cardinality.
    # These are metadata only; they are never interpolated into SQL.
    join_relationships: list[dict[str, str]] = Field(default_factory=list)
    requested_aggregation: str | None = None
    # Natural-language filters retained for audit/lineage. Executable predicates
    # must still be represented in the validated formula/step condition; these
    # strings are never interpolated into SQL.
    intent_filters: list[str] = Field(default_factory=list)
    diagnostic_dimensions: list[str] = Field(default_factory=list)

    # Optional explicit grouping dimension supplied by Cortex.
    # Keeping this separate from the formula makes grouped KPIs
    # deterministic and domain-agnostic.
    group_by: list[str] = Field(default_factory=list)

    # Explicit metadata for supported window-function KPIs. Keeping these
    # separate from formula text allows deterministic grounding and validation.
    window_function: str | None = None
    partition_by: list[str] = Field(default_factory=list)
    order_by: list[str] = Field(default_factory=list)
    order_directions: list[str] = Field(default_factory=list)
    window_offset: int = Field(default=1, ge=1, le=10000)
    source_language: str | None = None
    target_language: str | None = None
    # Explicit operation metadata keeps text-AI execution typed and auditable;
    # prompt/schema values are treated as parameters, never executable SQL.
    text_ai_operation: str | None = None
    text_prompt: str | None = None
    extraction_schema: dict[str, object] | None = None

    capability: KPICapability

    status: KPIStatus

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    computable: bool

    @property
    def semantic_identity(self) -> dict[str, object]:
        """Canonical business identity excluding the display name and confidence."""
        formula = re.sub(r"\s+", " ", str(self.formula or "").strip().casefold())
        return {
            "capability": str(getattr(self.capability, "value", self.capability)).casefold(),
            "formula": formula,
            "required_fields": sorted(re.sub(r"\s+", "", str(v)).casefold() for v in self.required_fields),
            "metric_type": str(self.metric_type or "unknown").strip().casefold(),
            "unit": str(self.unit or "").strip().casefold(),
            "measure_concept": str(self.measure_concept or self.description or "").strip().casefold(),
            "grain": str(self.grain or "").strip().casefold(),
            "aggregation": str(self.requested_aggregation or "").strip().casefold(),
            "dimensions": sorted(str(v).strip().casefold() for v in self.dimensions),
            "group_by": sorted(str(v).strip().casefold() for v in self.group_by),
            "filters": sorted(str(v).strip().casefold() for v in self.intent_filters),
            "joins": sorted(
                json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
                for item in self.join_relationships
            ),
        }

    @property
    def semantic_fingerprint(self) -> str:
        payload = json.dumps(self.semantic_identity, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @model_validator(mode="after")
    def validate_text_ai_contract(self):
        supported = {"sentiment", "classification", "translation", "extraction", "summarization", "generation"}
        operation = (self.text_ai_operation or "").strip().lower() or None
        if self.capability == KPICapability.TEXT_AI and operation:
            if operation not in supported:
                raise ValueError(f"Unsupported text_ai_operation: {operation}")
            if operation == "translation" and not (self.target_language or "").strip():
                raise ValueError("Text-AI translation requires target_language")
            if operation == "extraction" and not isinstance(self.extraction_schema, dict):
                raise ValueError("Text-AI extraction requires an extraction_schema object")
        return self

class KPICatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kpis: list[KPIDefinition] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_kpi_names(self):
        names = [kpi.name.strip().lower() for kpi in self.kpis]

        if len(names) != len(set(names)):
            raise ValueError("KPI names must be unique")

        return self
