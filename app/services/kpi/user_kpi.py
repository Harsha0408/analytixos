from __future__ import annotations

import os
import json
import re

from app.artifacts.kpi_intelligence import UserKPIRequest
from app.services.cortex.cortex_ai_client import CortexAIClient
from app.services.cortex.untrusted_text import wrap_untrusted_text
from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
from app.artifacts.kpi_capability import KPICapability


class UserKPIService:
    """Governed natural-language KPI request service."""

    def __init__(self, connection, model: str | None = None, gateway=None):
        self.connection = connection
        self.gateway = gateway
        self.client = CortexAIClient(connection, model or os.getenv("USER_KPI_MODEL", "claude-sonnet-4-6"), gateway=gateway)

    def find_existing(self, request_text: str, catalog: KPICatalog | None) -> KPIDefinition | None:
        if catalog is None:
            return None
        # Do not reuse a KPI merely because its description or a short name
        # substring matches the request. For example, a requested amount must
        # not resolve to a count KPI. Match only a unique, complete KPI-name
        # phrase; otherwise generate and validate a request-specific definition.
        def normalize(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

        query = normalize(request_text)
        candidates = []
        for kpi in catalog.kpis:
            name = normalize(kpi.name)
            if name and (query == name or re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", query)):
                candidates.append(kpi)
        if not candidates:
            return None
        longest = max(len(normalize(item.name)) for item in candidates)
        winners = [item for item in candidates if len(normalize(item.name)) == longest]
        return winners[0] if len(winners) == 1 else None

    def parse_intent(self, request_text: str) -> dict:
        """Parse a user KPI request into a structured, domain-agnostic intent."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "business_question": {"type": "string"},
                "measure_concept": {"type": "string"},
                "aggregation": {"type": "string"},
                "dimensions": {"type": "array", "items": {"type": "string"}},
                "filters": {"type": "array", "items": {"type": "string"}},
                "time_grain": {"type": ["string", "null"]},
            },
            "required": ["business_question", "measure_concept", "aggregation", "dimensions", "filters", "time_grain"],
        }
        safe_request = wrap_untrusted_text(request_text.strip(), label="user_kpi_request")
        prompt = f"""Extract the analytical intent from this user KPI request. Do not invent fields or business facts.
USER REQUEST:
{safe_request}
Return only structured intent."""
        raw = self.client.complete(prompt, schema, max_tokens=1000)
        payload = raw.get("value") if isinstance(raw, dict) and "value" in raw else raw
        if not isinstance(payload, dict):
            raise ValueError("KPI intent parser returned invalid JSON")
        return payload

    @staticmethod
    def _resolve_capability(raw_capability: object, formula: str) -> KPICapability:
        """Resolve Cortex's capability label to a supported execution operation.

        Capability is an execution primitive (for example ``count`` or ``sum``),
        not a business KPI name (for example ``Dispute Filing``). If Cortex returns
        a malformed label despite the constrained response schema, infer only from
        an explicit supported aggregation in the generated formula. Never guess a
        business operation when the formula does not provide sufficient evidence.
        """
        raw = re.sub(r"[\s-]+", "_", str(raw_capability or "").strip().lower())
        for capability in KPICapability:
            if raw == capability.value:
                return capability

        expr = str(formula or "").strip().upper()
        compact = re.sub(r"\s+", "", expr)

        # A dimension placeholder + aggregate ratio is a grouped distribution,
        # not a request-specific business capability.
        if re.search(r"<[^>]+>", expr) and "/" in expr and re.search(r"COUNT(?:_DISTINCT)?\s*\(", expr):
            return KPICapability.GROUPED_AGGREGATION
        if re.search(r"\b(?:SUM_IF|CONDITIONAL_SUM)\s*\(", expr):
            if "/" in expr:
                return KPICapability.RATIO
            return KPICapability.CONDITIONAL_SUM
        if re.search(r"COUNT_IF\s*\(|COUNTIF\s*\(", expr):
            return KPICapability.CONDITIONAL_RATIO if "/" in expr else KPICapability.CONDITIONAL_COUNT
        if re.search(r"\bOVER\s*\(", expr):
            return KPICapability.WINDOW
        if re.search(r"\b(?:SUM|AVG|COUNT|COUNT_DISTINCT|MIN|MAX)\s*\(\s*(?:SUM|AVG|COUNT|COUNT_DISTINCT|MIN|MAX)\s*\(", expr):
            return KPICapability.NESTED_AGGREGATION
        if re.search(r"COUNT\s*\(\s*DISTINCT\b", expr):
            return KPICapability.COUNT_DISTINCT
        if re.search(r"\bAVG\s*\(", expr):
            return KPICapability.AVG
        if re.search(r"\bSUM\s*\(", expr):
            return KPICapability.SUM
        if re.search(r"\bMIN\s*\(", expr):
            return KPICapability.MIN
        if re.search(r"\bMAX\s*\(", expr):
            return KPICapability.MAX
        if "/" in expr and re.search(r"\b(?:COUNT|SUM|AVG)\s*\(", expr):
            return KPICapability.RATIO
        if re.search(r"\bCOUNT\s*\(", expr):
            return KPICapability.COUNT
        if any(token in expr for token in ("TEXT_AI", "AI_CLASSIFY", "AI_SENTIMENT", "SENTIMENT", "AI_EXTRACT", "AI_TRANSLATE", "AI_SUMMARIZE")):
            return KPICapability.TEXT_AI
        if any(operator in compact for operator in ("+", "-", "*")) and re.search(r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", expr):
            return KPICapability.DERIVED

        supported = ", ".join(capability.value for capability in KPICapability)
        raise ValueError(
            f"Cortex returned unsupported KPI capability {raw_capability!r}, and the formula "
            f"does not identify a supported operation. Expected one of: {supported}."
        )

    def generate(
        self, request_text: str, *, business_ontology, entity_blueprint, mart_plan,
        intent: dict | None = None, validation_feedback: list[str] | None = None,
        previous_definition: KPIDefinition | None = None,
    ) -> KPIDefinition:
        safe_request = wrap_untrusted_text(request_text.strip(), label="user_kpi_request")
        allowed_fields = []
        for obj in (getattr(mart_plan, "objects", []) or []):
            for column in (getattr(obj, "columns", []) or []):
                allowed_fields.append(f"{obj.name}.{column.name}")
        repair_context = ""
        if validation_feedback:
            repair_context = f"""
PREVIOUS DRAFT THAT FAILED VALIDATION:
{json.dumps(previous_definition.model_dump(mode='json') if previous_definition is not None else {}, default=str)}
DETERMINISTIC VALIDATION FEEDBACK:
{json.dumps(validation_feedback, default=str)}
Repair the definition using only the allowed fields and preserve the user's intent. Do not repeat the validation violations.
"""
        prompt = f"""
You are a governed KPI definition generator.
Create exactly one KPI definition for the user's request using ONLY the supplied
business ontology, entity blueprint and physical mart plan. Do not invent fields,
entities, relationships, domain rules or data that are not present.
The capability field is an execution operation, NOT a KPI name or business category.
It must be exactly one supported enum value in the response schema. Never put a business label in capability.
Use only these EXACT logical field references from the MART PLAN; do not use physical table names,
CSV names, bare column names, SQL aliases, or fields not present here. Every column reference in formula,
required_fields, dimensions, diagnostic_dimensions and group_by must use LogicalObject.COLUMN format.
The required_fields list must include every field referenced by the formula in formula order when order matters.
Return metric_type as one of count, currency, percentage, duration, numeric, text, category, or unknown, based on the requested business measure. Return unit only when the unit is known from the source/ontology; never invent a currency. The formula's operator must agree with the capability and metric_type (e.g. amount totals use SUM, averages use AVG, record counts use COUNT).
Use a supported deterministic formula expression; do not use arbitrary SQL statements or SELECT clauses.
For window KPIs, return window_function, partition_by, order_by and order_directions as structured metadata. Use field references without sort keywords in order_by; order_directions must contain only asc or desc. For nested aggregations, provide group_by and make the inner and outer aggregation explicit in formula. For translation, provide source_language (empty string means auto-detect) and an explicit target_language.

ALLOWED LOGICAL FIELDS:
{json.dumps(allowed_fields)}

USER REQUEST:
{safe_request}

PARSED INTENT:
{json.dumps(intent or {}, default=str)}

BUSINESS ONTOLOGY:
{json.dumps(business_ontology.model_dump(mode='json'), default=str)}

ENTITY BLUEPRINT:
{json.dumps(entity_blueprint.model_dump(mode='json'), default=str)}

MART PLAN:
{json.dumps(mart_plan.model_dump(mode='json'), default=str)}

{repair_context}
"""
        schema = {
            "type":"object","additionalProperties":False,
            "properties":{
                "name":{"type":"string"},"description":{"type":"string"},"formula":{"type":"string"},
                "required_fields":{"type":"array","items":{"type":"string"}},"entity":{"type":"string"},
                "related_entities":{"type":"array","items":{"type":"string"}},"dimensions":{"type":"array","items":{"type":"string"}},
                "analytical_type":{"type":"string"},"metric_type":{"type":"string","enum":["count","currency","percentage","duration","numeric","text","category"]},"unit":{"type":["string","null"]},"diagnostic_dimensions":{"type":"array","items":{"type":"string"}},
                "group_by":{"type":"array","items":{"type":"string"}},
                "window_function":{"type":["string","null"],"enum":["row_number","rank","dense_rank","sum","count","count_distinct","avg","min","max",None]},
                "partition_by":{"type":"array","items":{"type":"string"}},
                "order_by":{"type":"array","items":{"type":"string"}},
                "order_directions":{"type":"array","items":{"type":"string","enum":["asc","desc"]}},
                "source_language":{"type":["string","null"]},
                "target_language":{"type":["string","null"]},
                "capability":{"type":"string","enum":[capability.value for capability in KPICapability]},
                "confidence":{"type":"number"}
            },"required":["name","description","formula","required_fields","entity","related_entities","dimensions","analytical_type","metric_type","unit","diagnostic_dimensions","group_by","window_function","partition_by","order_by","order_directions","source_language","target_language","capability","confidence"]
        }
        raw = self.client.complete(prompt, schema, max_tokens=1800)
        payload = raw.get("value") if isinstance(raw, dict) and "value" in raw else raw
        if not isinstance(payload, dict):
            raise ValueError("User KPI generation returned invalid JSON")
        return KPIDefinition(
            name=payload["name"], description=payload["description"], formula=payload["formula"],
            required_fields=payload["required_fields"], entity=payload.get("entity"), related_entities=payload.get("related_entities", []),
            dimensions=payload.get("dimensions", []), analytical_type=payload.get("analytical_type", "descriptive"),
            metric_type=payload.get("metric_type", "unknown"), unit=payload.get("unit"),
            measure_concept=str((intent or {}).get("measure_concept") or "").strip() or None,
            requested_aggregation=str((intent or {}).get("aggregation") or "").strip() or None,
            intent_filters=[str(value).strip() for value in ((intent or {}).get("filters") or []) if str(value).strip()],
            diagnostic_dimensions=payload.get("diagnostic_dimensions", []), group_by=payload.get("group_by", []),
            window_function=payload.get("window_function"), partition_by=payload.get("partition_by", []),
            order_by=payload.get("order_by", []), order_directions=payload.get("order_directions", []),
            source_language=payload.get("source_language"), target_language=payload.get("target_language"),
            capability=self._resolve_capability(payload.get("capability"), payload["formula"]), status=KPIStatus.CANDIDATE,
            confidence=float(payload.get("confidence", 0.7)), computable=True,
        )

    @staticmethod
    def request_artifact(request_text: str, *, existing: str | None, generated: str | None, status: str, reason: str, intent: dict | None = None) -> UserKPIRequest:
        return UserKPIRequest(request_text=request_text, intent=intent, resolved_existing_kpi=existing, generated_kpi_name=generated, status=status, reason=reason)
