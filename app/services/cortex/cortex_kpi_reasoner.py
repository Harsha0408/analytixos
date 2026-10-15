from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from typing import Any

from app.artifacts.kpi_catalog import KPICatalog, KPIDefinition, KPIStatus
from app.artifacts.kpi_capability import KPICapability
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

logger = logging.getLogger(__name__)


class CortexKPIReasoner:
    """
    Cortex-powered KPI discovery.

    Cortex is responsible for:
        - discovering KPI meaning from evidence
        - proposing KPI candidates
        - enriching candidates into KPI definitions

    Deterministic downstream services are responsible for:
        - validation
        - compilation
        - physical binding
        - join planning
        - execution

    The reasoner does not:
        - generate executable SQL
        - invent business facts
        - invent fields
        - invent relationships

    Diagnostic mode:

        export KPI_CORTEX_DIAGNOSTICS=1
    """

    DEFAULT_MODEL = "claude-sonnet-4-6"

    # Explicit target wins. Otherwise each project computes a candidate budget from
    # the physical modeling surface, bounded by deployment-level floor/ceiling.
    MAX_CANDIDATES = int(os.getenv("KPI_CANDIDATE_TARGET", "0"))
    MIN_CANDIDATE_BUDGET = int(os.getenv("KPI_CANDIDATE_MIN", "30"))
    MAX_CANDIDATE_BUDGET = int(os.getenv("KPI_CANDIDATE_MAX", "250"))

    # ----------------------------------------------------------
    # Capabilities currently enabled for automatic discovery.
    #
    # These map directly to the stable deterministic compiler
    # path.
    # ----------------------------------------------------------

    DISCOVERY_CAPABILITIES = (
        "count",
        "count_distinct",
        "sum",
        "avg",
        "min",
        "max",
        "ratio",
        "conditional_count",
        "conditional_sum",
        "conditional_ratio",
        "grouped_aggregation",
        "window",
        "nested_aggregation",
    )

    # Broader platform capability vocabulary.
    ALL_SUPPORTED_CAPABILITIES = {
        "count",
        "count_distinct",
        "sum",
        "avg",
        "min",
        "max",
        "conditional_count",
        "conditional_sum",
        "conditional_ratio",
        "ratio",
        "text_ai",
        "derived",
        "grouped_aggregation",
        "window",
        "nested_aggregation",
    }

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
        gateway=None,
    ):
        self.connection = connection
        self.model = model
        self.gateway = gateway or (SnowflakeExecutionGateway(connection) if connection is not None else None)
        self.candidate_budget = self.MAX_CANDIDATES or self.MIN_CANDIDATE_BUDGET
        self.last_discovered_candidates: list[dict[str, Any]] = []
        self.last_discovery_diagnostics: dict[str, Any] = {
            "mode": "not_started", "fallback_used": False, "attempts": 0,
        }

    # ==========================================================
    # PUBLIC API
    # ==========================================================

    def _resolve_candidate_budget(self, mart_plan) -> int:
        if self.MAX_CANDIDATES > 0:
            return max(1, min(self.MAX_CANDIDATES, self.MAX_CANDIDATE_BUDGET))
        objects = list(getattr(mart_plan, "objects", []) or [])
        column_count = sum(len(getattr(obj, "columns", []) or []) for obj in objects)
        # A wider physical model creates a larger search space. This is a heuristic
        # budget, not a selected-KPI count; all candidates are still validated.
        inferred = max(self.MIN_CANDIDATE_BUDGET, 2 * column_count + 5 * len(objects))
        return max(1, min(inferred, self.MAX_CANDIDATE_BUDGET))

    def infer_kpi_catalog(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
        capability_assessment=None,
        evidence_payload: dict[str, Any] | None = None,
    ) -> KPICatalog:
        """
        End-to-end KPI discovery:

            analytical evidence
                    ↓
            Cortex candidate discovery
                    ↓
            deterministic normalization
                    ↓
            Cortex enrichment
                    ↓
            KPI catalog
        """

        self.candidate_budget = self._resolve_candidate_budget(mart_plan)
        # Reset per-invocation evidence: failed attempts must never leak candidate
        # artifacts from an earlier run through a reused reasoner instance.
        self.last_discovered_candidates = []
        # Callers such as KPIAgent may provide the exact immutable evidence object
        # that was persisted and fingerprinted for this run. Reuse that object so
        # the traced evidence -> discovery handoff is byte-for-byte attributable.
        evidence = evidence_payload if isinstance(evidence_payload, dict) else self._build_compact_evidence(
            business_ontology=business_ontology,
            entity_blueprint=entity_blueprint,
            mart_plan=mart_plan,
        )
        evidence_bytes = json.dumps(evidence, default=str, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.last_discovery_diagnostics = {
            "mode": "evidence_built",
            "fallback_used": False,
            "attempts": 0,
            "evidence_fingerprint": hashlib.sha256(evidence_bytes).hexdigest(),
            "evidence_summary": {
                "business_concepts": len(evidence.get("business_concepts", []) or []),
                "business_processes": len(evidence.get("business_processes", []) or []),
                "entities": len(evidence.get("entities", []) or []),
                "relationships": len(evidence.get("relationships", []) or []),
                "mart_objects": len(evidence.get("mart_objects", []) or []),
                "mart_columns": sum(len(obj.get("columns", []) or []) for obj in (evidence.get("mart_objects", []) or []) if isinstance(obj, dict)),
                "candidate_budget": self.candidate_budget,
            },
            "attempt_events": [],
            "execution_attempts": [],
        }

        candidate_prompt = (
            self._build_candidate_prompt(
                evidence=evidence,
                capability_assessment=capability_assessment,
            )
        )

        # ------------------------------------------------------
        # Diagnostics
        # ------------------------------------------------------

        if os.getenv(
            "KPI_CORTEX_DIAGNOSTICS",
            "0",
        ) == "1":

            self._run_kpi_cortex_diagnostics(
                prompt=candidate_prompt
            )

            raise RuntimeError(
                "KPI Cortex diagnostics completed. "
                "Disable KPI_CORTEX_DIAGNOSTICS before "
                "normal execution."
            )

        # ------------------------------------------------------
        # Stage 1
        # ------------------------------------------------------

        candidates = self._discover_candidates(
            evidence=evidence,
            capability_assessment=capability_assessment,
        )
        self.last_discovered_candidates = [dict(item) for item in candidates]
        deterministic_fallback = bool(self.last_discovery_diagnostics.get("fallback_used"))

        # When Cortex capability assessment explicitly authorizes text AI,
        # run a focused discovery pass so ordinary aggregation candidates do
        # not crowd the text analytics opportunities out of the candidate cap.
        if "text_ai" in self._allowed_capabilities(capability_assessment) and not deterministic_fallback:
            try:
                text_candidates = self._discover_text_ai_candidates(evidence)
            except Exception as exc:
                # Text AI is an optional analytical capability. Its response
                # contract must not discard valid scalar candidates already
                # discovered; the independent TextIntelligence stage records
                # whether row-level classification was successfully materialized.
                text_candidates = []
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "text_ai_candidate_discovery", "status": "failed",
                    "error_type": type(exc).__name__, "error": str(exc)[:500],
                })
                logger.warning("kpi_text_ai_candidate_discovery_failed error_type=%s", type(exc).__name__)
            existing_names = {c["name"].strip().lower() for c in candidates}
            for candidate in text_candidates:
                if candidate["name"].strip().lower() not in existing_names:
                    candidates.append(candidate)
                    existing_names.add(candidate["name"].strip().lower())

            # A classification already materialized by TextIntelligence is now
            # an ordinary governed categorical field. Filter duplicate classification
            # candidates from BOTH discovery paths; do not re-run AI_CLASSIFY on the
            # same source merely because the general scalar pass proposed it.
            candidates, filtered_classifications = self._filter_materialized_classification_duplicates(
                candidates, evidence
            )
            if filtered_classifications:
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "candidate_discovery",
                    "status": "filtered_redundant_classification",
                    "count": len(filtered_classifications),
                    "candidate_names": filtered_classifications[:40],
                    "reason": "The source field already has a materialized classification feature in analytical evidence.",
                })

            # Apply a generic capability-diversification pass. No capability receives
            # a hard-coded quota; candidates are interleaved by observed capability
            # so the broad candidate budget is used without crowding out any class.
            candidates = self._diversify_candidates(candidates, self.candidate_budget)
        elif deterministic_fallback:
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                "phase": "text_ai_candidate_discovery", "status": "skipped",
                "reason": "Optional text-AI KPI discovery is skipped after a structured-output contract failure to avoid serial retries; the standalone TextIntelligence stage has already recorded its own outcome.",
            })

        # This is the final post-combination candidate set that KPIAgent must persist.
        self.last_discovered_candidates = [dict(item) for item in candidates]

        logger.debug(
            "\n========== KPI CANDIDATES =========="
        )

        if not candidates:
            logger.debug(
                "No KPI candidates returned by Cortex."
            )

        for index, candidate in enumerate(
            candidates,
            start=1,
        ):
            logger.debug(
                f"{index}. "
                f"{candidate['name']} | "
                f"capability={candidate['capability']} | "
                f"primary_field={candidate['primary_field']} | "
                f"group_by={candidate['group_by']}"
            )

        logger.debug(
            "====================================\n"
        )

        # ------------------------------------------------------
        # Stage 2
        # ------------------------------------------------------

        enriched_kpis = []
        enrichment_failures = []

        for candidate in candidates:
            try:
                if deterministic_fallback and candidate.get("capability") == "text_ai":
                    self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                        "phase": "candidate_enrichment", "candidate": candidate.get("name"),
                        "status": "skipped", "reason": "Optional text-AI KPI enrichment skipped after schema fallback; its materialized text-intelligence report remains available."
                    })
                    continue
                if deterministic_fallback and candidate.get("capability") != "text_ai":
                    # Do not turn a provider response-contract failure into N more
                    # sequential scalar-enrichment calls. Construct only simple,
                    # schema-grounded aggregates. The separately retried TEXT_AI
                    # pass remains eligible for its own typed enrichment.
                    enriched = self._deterministic_kpi_definition(candidate)
                else:
                    enriched = self._enrich_candidate(
                        candidate=candidate,
                        evidence=evidence,
                    )

                if enriched is not None:
                    enriched_kpis.append(enriched)
            except Exception as exc:
                failure = {
                    "candidate_name": candidate.get("name"),
                    "capability": candidate.get("capability"),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                }
                enrichment_failures.append(failure)
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "candidate_enrichment", "candidate": candidate.get("name"),
                    "status": "failed", "error_type": type(exc).__name__, "error": str(exc)[:500],
                })
                logger.warning(
                    "KPI definition skipped: name=%s capability=%s error_type=%s error=%s",
                    candidate.get("name"), candidate.get("capability"), type(exc).__name__, str(exc),
                )

        self.last_discovery_diagnostics["enrichment_failures"] = enrichment_failures
        # ------------------------------------------------------
        # Fail explicitly rather than creating an empty catalog.
        # ------------------------------------------------------

        if candidates and not enriched_kpis:
            self.last_discovery_diagnostics["enrichment_failures"] = list(
                self.last_discovery_diagnostics.get("enrichment_failures", [])
            )
            raise ValueError(
                "Cortex KPI discovery produced candidates, "
                "but none could be converted into valid "
                "KPI definitions."
            )

        if not candidates:
            raise ValueError(
                "Cortex KPI discovery returned no candidates."
            )

        self.last_discovery_diagnostics["enriched_candidate_count"] = len(enriched_kpis)

        return KPICatalog.model_validate(
            {
                "kpis": enriched_kpis,
            }
        )

    # ==========================================================
    # EVIDENCE
    # ==========================================================

    @staticmethod
    def _build_compact_evidence(
        business_ontology,
        entity_blueprint,
        mart_plan,
        text_intelligence_report=None,
    ) -> dict[str, Any]:

        ontology = (
            business_ontology.model_dump(
                mode="json"
            )
        )

        entity = (
            entity_blueprint.model_dump(
                mode="json"
            )
        )

        mart = (
            mart_plan.model_dump(
                mode="json"
            )
        )

        mart_objects = mart.get("objects", []) or []

        def norm_identifier(value) -> str:
            text = str(value or "").strip().strip('"').strip("'")
            text = text.replace("\\", "/").rsplit("/", 1)[-1]
            text = re.sub(r"\.(csv|tsv|xlsx|xls|parquet|json)$", "", text, flags=re.IGNORECASE)
            if "." in text:
                text = text.rsplit(".", 1)[-1]
            return re.sub(r"[^A-Za-z0-9]", "", text).casefold()

        # Surface successfully materialized AI classifications as data features
        # in the same evidence payload as the mart plan. The KPI discovery model
        # can then treat the new label column exactly like any other category
        # column (group-by, conditional counts/rates, joins where modeled), rather
        # than proposing to classify the same source field repeatedly.
        text_ai_features = []
        report_fields = list(getattr(text_intelligence_report, "fields", []) or []) if text_intelligence_report is not None else []
        for field in report_fields:
            status = str(getattr(field, "status", "") or "").casefold()
            classification_column = str(getattr(field, "classification_column", "") or "").strip()
            materialized_table = str(getattr(field, "materialized_table", "") or "").strip()
            if status not in {"success", "partial", "completed"} or not classification_column or not materialized_table:
                continue
            matched_objects = []
            for obj in mart_objects:
                if not isinstance(obj, dict):
                    continue
                object_physical = obj.get("physical_name")
                same_physical = norm_identifier(object_physical) == norm_identifier(materialized_table)
                same_source = norm_identifier(obj.get("source_table")) == norm_identifier(getattr(field, "source_table", None))
                same_logical = norm_identifier(obj.get("name")) == norm_identifier(getattr(field, "source_table", None))
                if same_physical or same_source or same_logical:
                    matched_objects.append(obj)
            if len(matched_objects) != 1:
                # An ambiguous mapping is not enough evidence to name a logical
                # field. Leave the feature out of KPI evidence rather than guess.
                continue
            obj = matched_objects[0]
            logical_object = str(obj.get("name") or "").strip()
            if not logical_object:
                continue
            text_ai_features.append({
                "logical_object": logical_object,
                "logical_source_field": f"{logical_object}.{str(getattr(field, 'source_column', '')).strip()}",
                "logical_classification_field": f"{logical_object}.{classification_column}",
                "source_table": getattr(field, "source_table", None),
                "source_column": getattr(field, "source_column", None),
                "classification_column": classification_column,
                "materialized_table": materialized_table,
                "categories": list(getattr(field, "categories", []) or []),
                "rows_analyzed": int(getattr(field, "rows_analyzed", 0) or 0),
                "classification_enabled": bool(getattr(field, "classification_enabled", False)),
                "sentiment_enabled": bool(getattr(field, "sentiment_enabled", False)),
                "materialization_query_id": getattr(field, "materialization_query_id", None),
            })

        return {
            "business_concepts": ontology.get("concepts", []),
            "business_processes": ontology.get("processes", []),
            "entities": entity.get("entities", []),
            "relationships": entity.get("relationships", []),
            "mart_objects": mart_objects,
            "text_ai_features": text_ai_features,
        }

    # ==========================================================
    # STAGE 1 — CANDIDATE DISCOVERY
    # ==========================================================

    def _discover_candidates(
        self,
        *,
        evidence: dict[str, Any],
        capability_assessment=None,
    ) -> list[dict[str, Any]]:
        prompt = self._build_candidate_prompt(
            evidence=evidence, capability_assessment=capability_assessment,
        )
        allowed_capabilities = self._allowed_capabilities(capability_assessment)
        response_format = self._candidate_schema(allowed_capabilities)
        previous_diagnostics = dict(self.last_discovery_diagnostics or {})
        previous_diagnostics.update({
            "mode": "cortex_structured_output", "fallback_used": False,
            "attempts": 1, "failure_reason": None,
        })
        previous_diagnostics.setdefault("attempt_events", [])
        previous_diagnostics.setdefault("execution_attempts", [])
        previous_diagnostics["attempt_events"].append({
            "phase": "candidate_discovery", "attempt": 1, "strategy": "structured_output",
            "status": "started",
        })
        self.last_discovery_diagnostics = previous_diagnostics

        # First request uses Snowflake's strict structured-output response format.
        try:
            raw_result = self._execute_cortex(
                prompt=prompt, response_format=response_format, max_tokens=2048,
                request_name="candidate_discovery",
            )
            parsed = self._parse_response(raw_result)
        except Exception as first_error:
            if not self._is_response_contract_error(first_error):
                raise

            fast_fallback = os.getenv("KPI_DISCOVERY_FAST_SCHEMA_FALLBACK", "1").strip().casefold() not in {"0", "false", "no", "off"}
            if fast_fallback:
                fallback = self._build_deterministic_candidate_fallback(evidence, allowed_capabilities)
                if fallback:
                    self.last_discovery_diagnostics.update({
                        "mode": "deterministic_schema_fallback", "fallback_used": True,
                        "attempts": 1, "candidate_count": len(fallback),
                        "failure_reason": f"structured_output_contract: {first_error}",
                        "fallback_strategy": "fast_schema_fallback_after_contract_error",
                    })
                    self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                        "phase": "candidate_discovery", "attempt": 1, "strategy": "structured_output",
                        "status": "contract_error", "error_type": type(first_error).__name__, "error": str(first_error)[:500],
                    })
                    self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                        "phase": "candidate_discovery", "attempt": 2, "strategy": "deterministic_schema_fallback",
                        "status": "completed", "candidate_count": len(fallback),
                    })
                    self.last_discovered_candidates = [dict(item) for item in fallback]
                    logger.warning("kpi_candidate_fast_schema_fallback", extra={"candidate_count": len(fallback), "error_type": type(first_error).__name__})
                    return fallback
                self.last_discovery_diagnostics["fast_fallback_unavailable"] = True

            # Retry once without the provider-level JSON schema when fast fallback
            # is disabled or no usable schema-derived candidate exists. The prompt still
            # requests the same versioned envelope, but parsing/validation is done
            # locally. This handles providers that reject a good model answer while
            # applying response_format. It is not another identical schema retry.
            self.last_discovery_diagnostics.update({
                "mode": "cortex_unconstrained_retry", "attempts": 2,
                "failure_reason": str(first_error),
            })
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                "phase": "candidate_discovery", "attempt": 1, "strategy": "structured_output",
                "status": "contract_error", "error_type": type(first_error).__name__, "error": str(first_error)[:500],
            })
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                "phase": "candidate_discovery", "attempt": 2, "strategy": "unconstrained_json_prompt",
                "status": "started",
            })
            logger.warning("kpi_candidate_contract_retry", extra={"strategy": "json_prompt_without_response_format"})
            retry_prompt = (
                prompt
                + "\n\nCONTRACT RECOVERY: Return exactly one JSON object with root key `candidates` "
                + "whose value is an array. Every item has name, description, capability, primary_field, group_by. "
                + "Do not include markdown or any text outside JSON. Use an empty array if evidence supports no candidates."
            )
            try:
                retry_result = self._execute_cortex(
                    prompt=retry_prompt, response_format=None, max_tokens=2048,
                    request_name="candidate_discovery_unconstrained_retry",
                )
                parsed = self._parse_response(retry_result)
                if not self._candidate_payload_has_envelope(parsed):
                    raise ValueError("Cortex retry did not contain a root candidates array.")
            except Exception as retry_error:
                if not self._is_response_contract_error(retry_error):
                    # Authorization, connection and execution faults are operational
                    # failures; a local schema fallback must not conceal them.
                    raise
                logger.warning(
                    "kpi_candidate_schema_fallback",
                    extra={"first_error_type": type(first_error).__name__, "retry_error_type": type(retry_error).__name__},
                )
                fallback = self._build_deterministic_candidate_fallback(evidence, allowed_capabilities)
                if not fallback:
                    raise ValueError(
                        "Cortex KPI discovery response contract failed and no schema-grounded fallback KPI "
                        "could be constructed from the available mart metadata. "
                        f"First attempt: {first_error}; retry: {retry_error}"
                    ) from retry_error
                self.last_discovery_diagnostics.update({
                    "mode": "deterministic_schema_fallback", "fallback_used": True,
                    "attempts": 2, "candidate_count": len(fallback),
                    "failure_reason": f"structured_output_contract: {first_error}; unconstrained_retry: {retry_error}",
                })
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "candidate_discovery", "attempt": 2, "strategy": "unconstrained_json_prompt",
                    "status": "contract_error", "error_type": type(retry_error).__name__, "error": str(retry_error)[:500],
                })
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "candidate_discovery", "attempt": 3, "strategy": "deterministic_schema_fallback",
                    "status": "completed", "candidate_count": len(fallback),
                })
                self.last_discovered_candidates = [dict(item) for item in fallback]
                return fallback

        candidates = parsed.get("candidates")
        if candidates is None:
            # Backward-compatible response contract used by older Cortex prompts/tests.
            legacy_kpis = parsed.get("kpis", [])
            if isinstance(legacy_kpis, list):
                candidates = [
                    {
                        "name": item.get("name"),
                        "description": item.get("description"),
                        "capability": item.get("capability"),
                        "primary_field": (item.get("required_fields") or [None])[0],
                        "group_by": item.get("group_by", []),
                    }
                    for item in legacy_kpis if isinstance(item, dict)
                ]
            else:
                candidates = []

        if not isinstance(candidates, list):
            raise ValueError("Cortex KPI response did not contain a candidates array.")

        normalized_candidates = []
        for candidate in candidates:
            if len(normalized_candidates) >= self.candidate_budget:
                break
            if not isinstance(candidate, dict):
                continue
            normalized = self._normalize_candidate(
                candidate, allowed_capabilities=allowed_capabilities,
            )
            if normalized is not None:
                normalized_candidates.append(normalized)

        if not normalized_candidates:
            # A correctly-shaped but empty/invalid discovery response should not
            # force a workflow restart when basic schema-supported metrics exist.
            fallback = self._build_deterministic_candidate_fallback(evidence, allowed_capabilities)
            if fallback:
                self.last_discovery_diagnostics.update({
                    "mode": "deterministic_schema_fallback", "fallback_used": True,
                    "attempts": int(self.last_discovery_diagnostics.get("attempts", 1)),
                    "candidate_count": len(fallback),
                    "failure_reason": "Cortex returned no usable KPI candidate after local normalization.",
                })
                self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                    "phase": "candidate_discovery", "strategy": "deterministic_schema_fallback",
                    "status": "completed", "candidate_count": len(fallback),
                })
                self.last_discovered_candidates = [dict(item) for item in fallback]
                return fallback

        if not self.last_discovery_diagnostics.get("fallback_used"):
            self.last_discovery_diagnostics.update({
                "mode": "cortex", "candidate_count": len(normalized_candidates),
            })
        self.last_discovered_candidates = [dict(item) for item in normalized_candidates]
        return normalized_candidates

    @staticmethod
    def _candidate_payload_has_envelope(parsed: dict[str, Any]) -> bool:
        return isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list)

    @staticmethod
    def _is_response_contract_error(error: Exception) -> bool:
        message = str(error).casefold()
        error_type = type(error).__name__.casefold()
        operational_markers = (
            "insufficient privileges", "sql access control", "not authorized",
            "authentication", "permission denied", "does not exist or not authorized",
            "warehouse is suspended", "network error", "connection refused",
            "syntax error", "sql compilation error", "invalid identifier",
            "unsupported feature", "statement reached its statement timeout",
        )
        if any(marker in message for marker in operational_markers):
            return False
        contract_markers = (
            "json mode output validation error", "did not contain a candidates array", "invalid json",
            "empty response", "no response", "invalid response", "unable to extract structured",
            "structured_output has an invalid shape", "did not contain a root",
            "did not contain a candidates array",
            "expecting value", "unterminated string", "extra data", "could not parse",
            "response schema", "jsondecodeerror", "invalid shape",
        )
        return error_type == "jsondecodeerror" or any(marker in message for marker in contract_markers)

    @staticmethod
    def _is_candidates_envelope_error(error: Exception) -> bool:
        """Return True only for the specific missing-candidates JSON-mode error."""
        message = str(error).lower()
        return (
            "json mode output validation error" in message
            and "candidates" in message
            and ("required" in message or "missing" in message)
        )

    @staticmethod
    def _is_numeric_column_type(dtype: str) -> bool:
        value = str(dtype or "").strip().upper()
        return value.startswith((
            "INT", "UINT", "NUMBER", "NUMERIC", "DECIMAL", "FLOAT",
            "DOUBLE", "REAL", "BIGINT", "SMALLINT", "TINYINT",
        )) or value in {"INTEGER", "LONG", "SHORT"}

    @staticmethod
    def _looks_like_identifier_column(name: str) -> bool:
        """Conservatively avoid treating numeric identifier codes as measures."""
        tokens = [token for token in re.split(r"[^A-Za-z0-9]+", str(name or "").casefold()) if token]
        if not tokens:
            return False
        exact_identifier_tokens = {"id", "key", "uuid", "guid", "code", "zipcode", "postcode", "postal", "phone", "sku", "ssn"}
        if any(token in exact_identifier_tokens for token in tokens):
            return True
        return any(token.endswith(("_id", "id")) for token in tokens) or tokens[-1] in {"number", "reference", "ref"} and len(tokens) > 1

    @staticmethod
    def _sum_eligible_by_schema_name(name: str) -> bool:
        """Conservative generic role hint for additive numeric measures.

        This intentionally does not know business entities or dataset names.
        Deployments can extend the generic measurement vocabulary through
        KPI_ADDITIVE_MEASURE_TOKENS. Unknown numeric fields still receive mean,
        min and max candidates, but do not automatically get a misleading total.
        """
        additive_defaults = {
            "amount", "cost", "revenue", "sales", "quantity", "qty", "unit", "units",
            "volume", "value", "balance", "fee", "fees", "charge", "tax", "profit",
            "loss", "expense", "income", "price", "count", "weight", "distance", "bytes",
            "requests", "visits", "impressions", "subtotal", "total", "consumption",
        }
        non_additive_defaults = {
            "percent", "percentage", "pct", "ratio", "rate", "margin", "share", "index",
            "rank", "age", "score", "probability", "confidence", "latitude", "longitude",
        }
        import os
        additive = {token.strip().casefold() for token in os.getenv(
            "KPI_ADDITIVE_MEASURE_TOKENS", ",".join(sorted(additive_defaults))
        ).split(",") if token.strip()}
        non_additive = non_additive_defaults
        tokens = [token for token in re.split(r"[^A-Za-z0-9]+", str(name or "").casefold()) if token]
        if not tokens or any(token in non_additive for token in tokens):
            return False
        # A numerator/denominator-style field is not additive without an explicit
        # custom measure declaration; summing ratios is generally not meaningful.
        normalized = "_".join(tokens)
        if "_per_" in f"_{normalized}_" or "pct" in tokens or "percentage" in tokens:
            return False
        return bool(set(tokens) & additive)

    def _build_deterministic_candidate_fallback(
        self, evidence: dict[str, Any], allowed_capabilities: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        """Create simple KPI candidates from verified mart schema metadata only.

        This is a recovery path for a model-output contract failure, not a second AI
        reasoner. It invents no domain concepts, values, joins or conditional logic.
        """
        allowed = set(allowed_capabilities)
        objects = evidence.get("mart_objects", []) or []
        per_object: list[list[dict[str, Any]]] = []
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            obj_name = str(obj.get("name", "")).strip()
            raw_columns = obj.get("columns", []) or []
            if not obj_name or not isinstance(raw_columns, list) or not raw_columns:
                continue
            # Production evidence carries full MartColumn dictionaries. Accept the
            # older name-only shape too, but infer only counts when types are unknown.
            columns = [
                ({"name": column, "data_type": "", "nullable": True} if isinstance(column, str) else column)
                for column in raw_columns
            ]
            column_by_name = {
                str(column.get("name", "")).casefold(): column
                for column in columns if isinstance(column, dict) and column.get("name")
            }
            candidates_for_object: list[dict[str, Any]] = []
            used_fields: set[tuple[str, str]] = set()
            for key in obj.get("primary_keys", []) or []:
                column = column_by_name.get(str(key).casefold())
                if column and "count_distinct" in allowed:
                    field = f"{obj_name}.{column['name']}"
                    candidates_for_object.append({
                        "name": f"Distinct count of {column['name']} in {obj_name}",
                        "description": f"Count distinct values of the declared key field {field}.",
                        "capability": "count_distinct", "primary_field": field, "required_fields": [field], "group_by": [],
                    })
                    used_fields.add((obj_name.casefold(), str(column["name"]).casefold()))
            declared_keys = {str(key).casefold() for key in (obj.get("primary_keys", []) or [])}
            numeric_columns = [
                column for column in columns
                if isinstance(column, dict)
                and column.get("name")
                and self._is_numeric_column_type(column.get("data_type", ""))
                and str(column.get("name", "")).casefold() not in declared_keys
                and not self._looks_like_identifier_column(str(column.get("name", "")))
            ]
            for column in numeric_columns:
                field = f"{obj_name}.{column['name']}"
                aggregations = [("avg", "Average"), ("min", "Minimum"), ("max", "Maximum")]
                if self._sum_eligible_by_schema_name(str(column.get("name", ""))):
                    aggregations.insert(1, ("sum", "Total"))
                for capability, label in aggregations:
                    if capability not in allowed:
                        continue
                    candidates_for_object.append({
                        "name": f"{label} {column['name']} in {obj_name}",
                        "description": f"{label} of the observed numeric field {field}.",
                        "capability": capability, "primary_field": field, "required_fields": [field], "group_by": [],
                    })
            if not candidates_for_object and "count" in allowed:
                # COUNT on a declared field is grounded and does not assume a business key.
                column = next((c for c in columns if isinstance(c, dict) and c.get("name")), None)
                if column:
                    field = f"{obj_name}.{column['name']}"
                    candidates_for_object.append({
                        "name": f"Count of non-null {column['name']} in {obj_name}",
                        "description": f"Count non-null observed values in {field}.",
                        "capability": "count", "primary_field": field, "required_fields": [field], "group_by": [],
                    })
            per_object.append(candidates_for_object)

        # Round-robin across physical mart objects and aggregate types so a single
        # wide table does not consume the whole recovery portfolio.
        limit = max(1, int(os.getenv("KPI_DETERMINISTIC_FALLBACK_MAX_CANDIDATES", "16")))
        output: list[dict[str, Any]] = []
        index = 0
        while len(output) < min(limit, self.candidate_budget):
            progressed = False
            for object_candidates in per_object:
                if index < len(object_candidates):
                    candidate = object_candidates[index]
                    if candidate["name"].casefold() not in {item["name"].casefold() for item in output}:
                        output.append(candidate)
                        progressed = True
                    if len(output) >= min(limit, self.candidate_budget):
                        break
            if not progressed:
                break
            index += 1
        return output

    @staticmethod
    def _deterministic_kpi_definition(candidate: dict[str, Any]) -> KPIDefinition:
        capability = str(candidate.get("capability", "")).casefold()
        field = str(candidate.get("primary_field", "")).strip()
        if "." not in field:
            raise ValueError("Fallback KPI field must be an exact logical object.column reference")
        object_name, column_name = field.rsplit(".", 1)
        formula_functions = {
            "count": "COUNT", "count_distinct": "COUNT(DISTINCT",
            "sum": "SUM", "avg": "AVG", "min": "MIN", "max": "MAX",
        }
        if capability not in formula_functions:
            raise ValueError(f"Unsupported deterministic fallback capability: {capability}")
        formula = (f"COUNT(DISTINCT {field})" if capability == "count_distinct"
                   else f"{formula_functions[capability]}({field})")
        return KPIDefinition(
            name=str(candidate["name"]).strip(),
            description=str(candidate["description"]).strip(),
            formula=formula, required_fields=[field], entity=object_name,
            analytical_type="descriptive",
            metric_type="count" if capability in {"count", "count_distinct"} else "numeric",
            requested_aggregation=capability,
            capability=KPICapability(capability), status=KPIStatus.CANDIDATE,
            confidence=0.55, computable=True,
        )

    @staticmethod
    def _normalized_logical_field(value: Any) -> str:
        """Normalize a logical field reference without assuming domain naming."""
        text = str(value or "").strip()
        text = re.sub(r'["`\[\]]', "", text)
        text = re.sub(r"\s*\.\s*", ".", text)
        return text.casefold()

    @classmethod
    def _filter_materialized_classification_duplicates(
        cls, candidates: list[dict[str, Any]], evidence: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Drop only repeat classification of sources with a materialized label.

        Sentiment/translation/extraction/summarization/generation candidates on
        the original text remain eligible. All matching is driven by run evidence,
        not dataset names, domain terms, or a fixed business taxonomy.
        """
        materialized_sources = {
            cls._normalized_logical_field(item.get("logical_source_field"))
            for item in (evidence.get("text_ai_features", []) or [])
            if isinstance(item, dict)
            and item.get("classification_enabled")
            and item.get("logical_source_field")
            and item.get("logical_classification_field")
        }
        if not materialized_sources:
            return list(candidates), []
        kept: list[dict[str, Any]] = []
        filtered: list[str] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            capability = str(candidate.get("capability") or "").casefold()
            operation = str(candidate.get("text_ai_operation") or "").casefold()
            primary_field = cls._normalized_logical_field(candidate.get("primary_field"))
            if capability == "text_ai" and operation == "classification" and primary_field in materialized_sources:
                filtered.append(str(candidate.get("name") or "(unnamed classification candidate)"))
                continue
            kept.append(candidate)
        return kept, filtered

    def _discover_text_ai_candidates(self, evidence: dict[str, Any]) -> list[dict[str, Any]]:
        prompt = f"""
You are the text analytics discovery component of an autonomous Snowflake analytics platform.
The data may belong to ANY domain. Use only the supplied evidence.
Identify distinct, evidence-supported text analytics candidates when meaningful text fields exist.
Return all justified candidates within the platform candidate budget. Do not force a minimum and do not repeat equivalent operations for the same field without a distinct analytical purpose.
Use capability exactly `text_ai` and set `text_ai_operation` to one of: sentiment, classification, translation, extraction, summarization, generation.
The primary_field must be an exact logical object.column from the evidence.
Choose operations from evidence and actual analytical utility:
- sentiment: only for subjective opinions, satisfaction, tone or polarity.
- classification: when reusable semantic categories can be derived from samples. Do not invent categories; runtime discovers them from real samples.
- translation: only when multilingual evidence or a configured analysis target makes translation useful; include explicit target_language and source_language when known.
- extraction: only when structured attributes can be extracted; include extraction_schema as a JSON object and a concise text_prompt.
- summarization: only where long/free-form text benefits from a concise summary; include a concise text_prompt.
- generation: only for a clearly supported text transformation/derived response, and include a constrained text_prompt. Do not generate arbitrary, ungrounded business claims.
If translation lacks a target_language, or extraction lacks an extraction_schema, do not return that candidate.
If `text_ai_features` already provides a materialized classification for a source field, do not emit another classification candidate for that same source field; the persisted label should be analyzed as an ordinary curated column. Sentiment or another distinct supported operation can still be proposed on the original text where useful.
Use formulas only as typed capability markers grounded to the field, e.g. SENTIMENT(object.field), AI_CLASSIFY(object.field), AI_TRANSLATE(object.field), AI_EXTRACT(object.field), AI_SUMMARIZE(object.field), or AI_COMPLETE(object.field). Runtime compiles from typed metadata; do not write raw SQL.
Return ONLY JSON.

EVIDENCE:
{json.dumps(evidence, separators=(",", ":"))}
"""
        try:
            raw = self._execute_cortex(
                prompt=prompt,
                response_format=self._candidate_schema(("text_ai",)),
                max_tokens=1024,
                request_name="text_ai_candidate_discovery",
            )
            parsed = self._parse_response(raw)
            if not self._candidate_payload_has_envelope(parsed):
                raise ValueError("Cortex TEXT_AI discovery did not contain a root candidates array.")
        except Exception as first_error:
            if not self._is_response_contract_error(first_error):
                raise
            delay = max(0.0, min(2.0, float(os.getenv("KPI_CORTEX_CONTRACT_RETRY_BASE_SECONDS", "0.25"))))
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                "phase": "text_ai_candidate_discovery", "attempt": 2,
                "strategy": "unconstrained_json_prompt", "status": "started",
                "previous_error_type": type(first_error).__name__,
                "previous_error": str(first_error)[:400], "backoff_seconds": delay,
            })
            if delay:
                time.sleep(delay)
            retry_prompt = prompt + "\n\nCONTRACT RECOVERY: Return exactly one valid JSON object with root key `candidates`, an array of text_ai candidates. Do not include markdown or text outside JSON."
            raw = self._execute_cortex(
                prompt=retry_prompt, response_format=None, max_tokens=1024,
                request_name="text_ai_candidate_discovery_unconstrained_retry",
            )
            parsed = self._parse_response(raw)
            if not self._candidate_payload_has_envelope(parsed):
                raise ValueError("Cortex TEXT_AI discovery retry did not contain a root candidates array.")
        candidates = parsed.get("candidates", [])
        if not isinstance(candidates, list):
            return []
        existing_classification_sources = {
            self._normalized_logical_field(item.get("logical_source_field"))
            for item in (evidence.get("text_ai_features", []) or [])
            if isinstance(item, dict) and item.get("classification_enabled") and item.get("logical_source_field")
        }
        result = []
        redundant_classifications = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            normalized = self._normalize_candidate(candidate, allowed_capabilities=("text_ai",))
            if normalized is None:
                continue
            if normalized.get("text_ai_operation") == "classification" and self._normalized_logical_field(normalized.get("primary_field")) in existing_classification_sources:
                redundant_classifications.append(normalized.get("name"))
                continue
            result.append(normalized)
        if redundant_classifications:
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append({
                "phase": "text_ai_candidate_discovery", "status": "filtered_redundant_classification",
                "count": len(redundant_classifications), "candidate_names": redundant_classifications[:40],
                "reason": "An AI_CLASSIFY result is already materialized as a governed category column for the same source field.",
            })
        return result

    @staticmethod
    def _diversify_candidates(candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        """Interleave candidate capabilities without encoding domain quotas."""
        if limit <= 0 or len(candidates) <= limit:
            return candidates
        buckets: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for candidate in candidates:
            key = str(candidate.get("capability", "unknown")).lower()
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append(candidate)
        output = []
        index = 0
        while len(output) < limit:
            progressed = False
            for key in order:
                bucket = buckets[key]
                if index < len(bucket):
                    output.append(bucket[index])
                    progressed = True
                    if len(output) >= limit:
                        break
            if not progressed:
                break
            index += 1
        return output

    def _allowed_capabilities(self, capability_assessment=None) -> tuple[str, ...]:
        allowed = list(self.DISCOVERY_CAPABILITIES)
        if capability_assessment is not None:
            try:
                text_ai_needed = any(
                    d.needed and d.available and d.capability.value in {
                        "ai_complete", "ai_classify", "sentiment", "translation",
                        "text_extraction", "summarization"
                    }
                    for d in capability_assessment.decisions
                )
            except Exception:
                text_ai_needed = False
            if text_ai_needed:
                allowed.append("text_ai")
        return tuple(allowed)

    def _build_candidate_prompt(
        self,
        *,
        evidence: dict[str, Any],
        capability_assessment=None,
    ) -> str:
        allowed = list(self._allowed_capabilities(capability_assessment))
        capability_lines = "\n".join(f"- {value}" for value in allowed)
        disallowed = [v for v in self.ALL_SUPPORTED_CAPABILITIES if v not in allowed]
        disallowed_lines = "\n".join(f"- {value}" for value in sorted(disallowed)) or "- none"

        return f"""
You are the KPI discovery engine of an autonomous Snowflake analytics platform.
The uploaded data may belong to ANY business domain. Use ONLY the supplied evidence.
Explore the analytical space broadly and return distinct, evidence-supported KPI candidates.
Cover the different entities, meaningful numeric measures, useful categorical/time dimensions,
and distinct supported analytical capabilities present in the supplied model. Include both
useful overall metrics and non-redundant breakdowns when the evidence supports them. Do not stop
after a handful of candidates if materially different questions can be answered. Do not create
variants that differ only in wording or repeat the same formula, grain, and fields. Do not
prematurely optimize for a small final set; later stages will triage and select the portfolio.

Return no more than {self.candidate_budget} candidates.
Only use capabilities authorized below.

AUTHORIZED CAPABILITIES:
{capability_lines}

NOT AUTHORIZED:
{disallowed_lines}

FIELD REFERENCE CONTRACT
Use EXACT logical mart object.column references from the MART PLAN.
Never use physical table names or guessed fields.

ANALYTICAL COMPLEXITY CONTRACT
- Prefer the simplest correct analytical expression supported by the observed schema.
- Ordinary metrics (counts, distinct counts, sums, averages, conditional counts, and ratios) should remain ordinary aggregates.
- Do NOT introduce window functions, multi-CTE SQL, or joins merely to make a KPI look sophisticated.
- CTEs, joins, and window functions are appropriate only when the analytical question genuinely requires multi-step logic, row-level comparisons, cohorting, temporal sequencing, or cross-table evidence.
- Use Cortex AI text functions when profiled narrative fields make classification, sentiment, extraction, translation, summarization, or generation useful; do not force text AI on categorical labels or numeric fields.
- `text_ai_features` lists AI classifications already materialized as curated columns. Use each `logical_classification_field` as an ordinary categorical dimension for grouped aggregates, conditional counts/rates and supported joins. Do NOT propose re-classifying its `logical_source_field` just to generate the same category column again. A distinct operation such as sentiment on the original text may still be useful.

        FIELD REFERENCE CONTRACT
Use `required_fields` for every field needed by the calculation when more than one field is necessary.
Every referenced field must be an exact logical object.column found in the evidence. Never guess fields.

GROUPING CONTRACT
- Simple overall count/count_distinct/sum/avg/min/max KPIs should use group_by=[].
- Use grouped_aggregation when a dimensioned distribution is analytically meaningful.
- For grouped_aggregation, group_by MUST contain an exact logical object.column from the MART PLAN and the primary_field should be a compatible measure/count field.
- Do not create multiple grouped variants of the same analytical question.
- Use ratio/conditional_ratio only when two supplied fields and a meaningful numerator/denominator relationship are supported by the evidence.
- Use conditional_count only when the condition can be grounded in supplied evidence; do not invent category values.
- Use conditional_sum when a numeric measure can be summed under a grounded condition.
- Use `window` only for a question requiring ordered row comparisons, ranking, or a running/partitioned aggregate. Provide `window_function`, exact `order_by`, optional `partition_by`, aligned `order_directions`, and `window_offset` for LEAD/LAG.
- Supported ranking/sequencing functions are ROW_NUMBER, RANK, DENSE_RANK, LEAD and LAG. Supported window aggregates are SUM, COUNT, COUNT_DISTINCT, AVG, MIN and MAX.
- Use `nested_aggregation` only when the question requires a real aggregate-over-aggregate calculation by exactly one supported grouping dimension; the deterministic compiler represents this as a typed CTE plan.
- Use fields from more than one logical object only when the declared relationship graph in the evidence provides a valid path. The join planner will reject ambiguous or unconnected relationships and will not let a model write arbitrary SQL.

PRIMARY FIELD CONTRACT
primary_field MUST be an actual logical object.column from the MART PLAN.

OUTPUT CONTRACT — REQUIRED JSON ENVELOPE
Return one JSON object only. Its root MUST contain exactly one key named "candidates".
The value of "candidates" MUST be an array, even when it contains zero candidates.
Every array item MUST contain name, description, capability, primary_field, and group_by.
When capability is `text_ai`, include `text_ai_operation` and applicable fields among source_language, target_language, text_prompt, and extraction_schema. Translation requires an explicit target_language; extraction requires an extraction_schema object. If those contracts cannot be satisfied from evidence/configuration, omit that candidate.
When the metric requires multiple fields, also provide required_fields as an array of exact logical object.column references.
For capability "window", also provide window_function and order_by, plus partition_by/order_directions/window_offset where applicable.
Do not return those fields directly at the root. Do not return a root-level "kpis" key.
Do not return formulas or SQL at discovery time. Window metadata and typed aggregate metadata are not SQL.

Structural example only (do NOT copy the candidate; discover values from the evidence):
{{
  "candidates": [
    {{
      "name": "evidence-supported KPI name",
      "description": "description grounded in the supplied evidence",
      "capability": "count",
      "primary_field": "LogicalObject.column_name",
      "group_by": []
    }}
  ]
}}

If no valid candidates are supported by the evidence, return {{"candidates": []}}.
The response schema validates the envelope; downstream code independently validates fields and computability.

ANALYTICAL EVIDENCE:
{json.dumps(evidence, separators=(',', ':'))}
"""

    @staticmethod
    def _candidate_schema(allowed_capabilities=None) -> dict:
        allowed = list(allowed_capabilities or (
            "count", "count_distinct", "sum", "avg", "min", "max"
        ))
        return {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
            "candidates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {"type": "string"},
                                "description": {"type": "string"},
                                "capability": {"type": "string", "enum": allowed},
                                "primary_field": {"type": "string"},
                                "required_fields": {"type": "array", "items": {"type": "string"}},
                                "group_by": {"type": "array", "items": {"type": "string"}},
                                "window_function": {"type": "string", "enum": ["row_number", "rank", "dense_rank", "lead", "lag", "sum", "count", "count_distinct", "avg", "min", "max"]},
                                "partition_by": {"type": "array", "items": {"type": "string"}},
                                "order_by": {"type": "array", "items": {"type": "string"}},
                                "order_directions": {"type": "array", "items": {"type": "string", "enum": ["asc", "desc"]}},
                                "window_offset": {"type": "integer", "minimum": 1, "maximum": 10000},
                                "text_ai_operation": {"type": "string", "enum": ["sentiment", "classification", "translation", "extraction", "summarization", "generation"]},
                                "source_language": {"type": "string"},
                                "target_language": {"type": "string"},
                                "text_prompt": {"type": "string"},
                                "extraction_schema": {"type": "object", "additionalProperties": True},
                            },
                            "required": ["name", "description", "capability", "primary_field", "group_by"] + (["text_ai_operation"] if allowed == ["text_ai"] else []),
                        },
                    },
                },
                "required": ["candidates"],
            },
        }

    # ==========================================================
    # CANDIDATE NORMALIZATION
    # ==========================================================

    def _normalize_candidate(
        self,
        candidate: dict[str, Any],
        *,
        allowed_capabilities: tuple[str, ...],
    ) -> dict[str, Any] | None:

        name = candidate.get(
            "name"
        )

        description = candidate.get(
            "description"
        )

        capability = candidate.get(
            "capability"
        )

        primary_field = candidate.get(
            "primary_field",
            "",
        )

        group_by = candidate.get(
            "group_by",
            [],
        )

        if not isinstance(
            name,
            str,
        ) or not name.strip():
            return None

        if not isinstance(
            description,
            str,
        ) or not description.strip():
            return None

        if capability not in allowed_capabilities:
            return None

        if not isinstance(
            primary_field,
            str,
        ):
            primary_field = ""

        if not primary_field.strip():
            return None

        if not isinstance(
            group_by,
            list,
        ):
            group_by = []

        # Simple aggregation candidates are overall KPIs; grouped and nested
        # aggregations explicitly carry their grouping dimensions.
        if capability not in {"grouped_aggregation", "nested_aggregation"}:
            group_by = []

        required_fields = candidate.get("required_fields", [])
        if not isinstance(required_fields, list):
            required_fields = []
        required_fields = list(dict.fromkeys(
            [str(value).strip() for value in required_fields if isinstance(value, str) and value.strip()]
            + [primary_field.strip()]
        ))
        def string_fields(key):
            value = candidate.get(key, [])
            if not isinstance(value, list):
                return []
            return list(dict.fromkeys(str(item).strip() for item in value if isinstance(item, str) and item.strip()))

        window_function = str(candidate.get("window_function") or "").strip().lower() or None
        window_offset = candidate.get("window_offset", 1)
        try:
            window_offset = max(1, min(10000, int(window_offset)))
        except (TypeError, ValueError):
            window_offset = 1

        if capability == "window":
            if window_function not in {"row_number", "rank", "dense_rank", "lead", "lag", "sum", "count", "count_distinct", "avg", "min", "max"}:
                return None
            if window_function in {"row_number", "rank", "dense_rank", "lead", "lag"} and not string_fields("order_by"):
                return None

        partition_by = string_fields("partition_by")
        order_by = string_fields("order_by")
        text_ai_operation = str(candidate.get("text_ai_operation") or "").strip().lower() or None
        source_language = str(candidate.get("source_language") or "").strip() or None
        target_language = str(candidate.get("target_language") or "").strip() or None
        text_prompt = str(candidate.get("text_prompt") or "").strip() or None
        extraction_schema = candidate.get("extraction_schema")
        supported_text_operations = {"sentiment", "classification", "translation", "extraction", "summarization", "generation"}
        if capability == "text_ai":
            if text_ai_operation is not None and text_ai_operation not in supported_text_operations:
                return None
            if not text_ai_operation:
                # Legacy marker-only candidates are retained only when they are
                # grounded and the execution resolver can identify their operation.
                formula_hint = str(candidate.get("formula") or candidate.get("name") or "").upper()
                if "SENTIMENT" in formula_hint:
                    text_ai_operation = "sentiment"
                elif "CLASSIF" in formula_hint:
                    text_ai_operation = "classification"
                elif "TRANSLAT" in formula_hint:
                    text_ai_operation = "translation"
                elif "EXTRACT" in formula_hint:
                    text_ai_operation = "extraction"
                elif "SUMMAR" in formula_hint:
                    text_ai_operation = "summarization"
                elif "GENERAT" in formula_hint or "AI_COMPLETE" in formula_hint:
                    text_ai_operation = "generation"
            if not text_ai_operation:
                return None
            if text_ai_operation == "translation" and not target_language:
                return None
            if text_ai_operation == "extraction" and not isinstance(extraction_schema, dict):
                return None
            if text_ai_operation in {"summarization", "generation", "extraction"} and not text_prompt:
                text_prompt = None  # executor supplies a safe generic default
        # Every typed operation dependency must survive the candidate -> enriched
        # definition -> state handoff, even when the measure itself is a single field.
        dependency_fields = list(required_fields)
        if capability in {"grouped_aggregation", "nested_aggregation"}:
            dependency_fields.extend(group_by)
        if capability == "window":
            dependency_fields.extend(partition_by)
            dependency_fields.extend(order_by)
        required_fields = list(dict.fromkeys(dependency_fields))
        return {
            "name": name.strip(),
            "description": description.strip(),
            "capability": capability,
            "primary_field": primary_field.strip(),
            "required_fields": required_fields,
            "group_by": group_by,
            "window_function": window_function,
            "partition_by": partition_by,
            "order_by": order_by,
            "order_directions": string_fields("order_directions"),
            "window_offset": window_offset,
            "text_ai_operation": text_ai_operation,
            "source_language": source_language,
            "target_language": target_language,
            "text_prompt": text_prompt,
            "extraction_schema": extraction_schema if isinstance(extraction_schema, dict) else None,
        }

    # ==========================================================
    # STAGE 2 — ENRICHMENT
    # ==========================================================

    def _enrich_candidate(
        self,
        *,
        candidate: dict[str, Any],
        evidence: dict[str, Any],
    ) -> dict[str, Any] | None:

        prompt = self._build_enrichment_prompt(
            candidate=candidate,
            evidence=evidence,
        )

        response_format = (
            self._enrichment_schema()
        )

        request_name = f"kpi_enrichment:{candidate['name']}"
        try:
            raw_result = self._execute_cortex(
                prompt=prompt,
                response_format=response_format,
                max_tokens=4096,
                request_name=request_name,
            )
            parsed = self._parse_response(raw_result)
            if not isinstance(parsed.get("kpi"), dict) and not (
                isinstance(parsed.get("kpis"), list) and parsed.get("kpis")
                and isinstance(parsed.get("kpis")[0], dict)
            ):
                raise ValueError("Cortex KPI enrichment did not contain a root kpi object.")
        except Exception as first_error:
            if not self._is_response_contract_error(first_error):
                raise
            delay = max(0.0, min(2.0, float(os.getenv("KPI_CORTEX_CONTRACT_RETRY_BASE_SECONDS", "0.25"))))
            retry_event = {
                "phase": "candidate_enrichment", "candidate": candidate.get("name"),
                "attempt": 2, "strategy": "unconstrained_json_prompt", "status": "started",
                "previous_error_type": type(first_error).__name__, "previous_error": str(first_error)[:400],
                "backoff_seconds": delay,
            }
            self.last_discovery_diagnostics.setdefault("attempt_events", []).append(retry_event)
            logger.warning("kpi_enrichment_contract_retry candidate=%s delay_seconds=%.3f", candidate.get("name"), delay)
            if delay:
                time.sleep(delay)
            retry_prompt = prompt + "\n\nCONTRACT RECOVERY: Return exactly one valid JSON object with root key `kpi`; its value must be a single KPI object satisfying the same required properties. Do not include markdown or text outside JSON."
            raw_retry = self._execute_cortex(
                prompt=retry_prompt, response_format=None, max_tokens=4096,
                request_name=f"{request_name}:unconstrained_retry",
            )
            parsed = self._parse_response(raw_retry)
            if not isinstance(parsed.get("kpi"), dict) and not (
                isinstance(parsed.get("kpis"), list) and parsed.get("kpis")
                and isinstance(parsed.get("kpis")[0], dict)
            ):
                raise ValueError(f"Cortex KPI enrichment retry for {candidate.get('name')} did not contain a root kpi object.")
            retry_event.update({"status": "success"})

        kpi = parsed.get("kpi")
        if kpi is None:
            legacy_kpis = parsed.get("kpis", [])
            if isinstance(legacy_kpis, list) and legacy_kpis and isinstance(legacy_kpis[0], dict):
                kpi = legacy_kpis[0]

        if not isinstance(kpi, dict):
            return None

        # Preserve typed candidate metadata when the model omits optional fields
        # on enrichment. Window ordering and multi-field dependencies are part of
        # the original candidate contract, not something enrichment may erase.
        enriched_payload = dict(kpi)
        model_fields = enriched_payload.get("required_fields", [])
        if not isinstance(model_fields, list):
            model_fields = []
        required_fields = list(candidate.get("required_fields") or [candidate["primary_field"]])
        required_fields.extend(str(value).strip() for value in model_fields if isinstance(value, str) and value.strip())
        capability_name = str(candidate.get("capability", "")).lower()
        if capability_name in {"grouped_aggregation", "nested_aggregation"}:
            required_fields.extend(candidate.get("group_by", []) or [])
        if capability_name == "window":
            required_fields.extend(candidate.get("partition_by", []) or [])
            required_fields.extend(candidate.get("order_by", []) or [])
        enriched_payload["required_fields"] = list(dict.fromkeys(required_fields))
        candidate_group_by = list(candidate.get("group_by", []) or [])
        supplied_group_by = enriched_payload.get("group_by", candidate_group_by)
        if capability_name in {"grouped_aggregation", "nested_aggregation"} and list(supplied_group_by or []) != candidate_group_by:
            raise ValueError(f"KPI enrichment changed group_by metadata for {candidate['name']}")
        enriched_payload["group_by"] = candidate_group_by
        typed_contract_fields = (
            "window_function", "partition_by", "order_by", "order_directions", "window_offset",
            "text_ai_operation", "source_language", "target_language", "text_prompt", "extraction_schema",
        )
        for key in typed_contract_fields:
            if key in candidate and candidate.get(key) is not None:
                enriched_payload[key] = candidate[key]
            else:
                enriched_payload.setdefault(key, candidate.get(key))
        normalized = self._normalize_enriched_kpi(enriched_payload)

        # ------------------------------------------------------
        # Enrichment cannot change Stage 1 capability.
        # ------------------------------------------------------

        if (
            normalized["capability"]
            != candidate["capability"]
        ):
            raise ValueError(
                "KPI enrichment changed capability: "
                f"{candidate['name']} "
                f"({candidate['capability']} -> "
                f"{normalized['capability']})"
            )

        # ------------------------------------------------------
        # Only capabilities whose plans require a grouping dimension may
        # retain group_by. A model cannot turn a basic aggregate into a
        # grouped query during enrichment.
        # ------------------------------------------------------

        grouping_capabilities = {"grouped_aggregation", "nested_aggregation"}
        if normalized["group_by"] and candidate["capability"] not in grouping_capabilities:
            raise ValueError(
                "KPI enrichment introduced grouping for "
                f"simple KPI: {candidate['name']}"
            )

        if candidate["capability"] == "window":
            for field_name in ("window_function", "partition_by", "order_by", "order_directions", "window_offset"):
                if normalized.get(field_name) != candidate.get(field_name):
                    # Enrichment may normalize omission/default values but must
                    # not silently change the requested window semantics.
                    if field_name == "window_offset" and int(normalized.get(field_name, 1) or 1) == int(candidate.get(field_name, 1) or 1):
                        continue
                    if field_name in {"partition_by", "order_by", "order_directions"} and not normalized.get(field_name) and not candidate.get(field_name):
                        continue
                    raise ValueError(f"KPI enrichment changed window metadata {field_name} for {candidate['name']}")

        if candidate.get("capability") == "text_ai":
            expected_operation = candidate.get("text_ai_operation")
            if not expected_operation or normalized.get("text_ai_operation") != expected_operation:
                raise ValueError(f"TEXT_AI candidate {candidate['name']} has no stable typed operation")
            if expected_operation == "translation" and not normalized.get("target_language"):
                raise ValueError(f"TEXT_AI translation {candidate['name']} requires target_language")
            if expected_operation == "extraction" and not isinstance(normalized.get("extraction_schema"), dict):
                raise ValueError(f"TEXT_AI extraction {candidate['name']} requires extraction_schema")

        # ------------------------------------------------------
        # Name must remain stable.
        # ------------------------------------------------------

        if (
            normalized["name"].strip().lower()
            != candidate["name"].strip().lower()
        ):
            raise ValueError(
                "KPI enrichment changed KPI name: "
                f"{candidate['name']} -> "
                f"{normalized['name']}"
            )

        return normalized

    def _build_enrichment_prompt(
        self,
        *,
        candidate: dict[str, Any],
        evidence: dict[str, Any],
    ) -> str:
        return f"""
You are the deterministic KPI-definition component of an autonomous Snowflake analytics platform.
Create exactly ONE precise KPI definition from the supplied candidate. Use ONLY the supplied evidence.
Preserve the candidate name and capability. Never invent fields, relationships, category values or SQL.

CANDIDATE:
{json.dumps(candidate, separators=(',', ':'))}

ANALYTICAL COMPLEXITY CONTRACT
- Prefer the simplest correct formula grounded in the evidence.
- Basic count, distinct count, sum, average, min/max, conditional count, and supported ratio KPIs must remain simple aggregates.
- Do not introduce CTEs, joins, or window functions for a basic metric; use them only when the analytical question requires multi-step logic or multi-table/temporal comparison.
- The `required_fields` list is the full logical field dependency list. For cross-entity metrics, every field must be grounded in the evidence and connected by a declared relationship. Do not invent or infer a join key.

CAPABILITY CONTRACT
- count → COUNT(object.column)
- count_distinct → COUNT(DISTINCT object.column)
- sum → SUM(object.column)
- avg → AVG(object.column)
- min/max → MIN/MAX(object.column)
- ratio → numerator aggregate divided by denominator aggregate, using exactly the supplied fields
- conditional_count → COUNT_IF(condition), with condition grounded in evidence
- conditional_sum → SUM_IF(measure, condition), with measure and predicate grounded in evidence
- conditional_ratio → conditional numerator divided by aggregate denominator; both fields must be supplied
- grouped_aggregation → one exact group_by dimension plus one exact measure/count field; required_fields MUST contain both the dimension and measure; formula describes the aggregation
- window → use explicit `window_function`, `partition_by`, `order_by`, `order_directions`, and `window_offset`; formula is descriptive/grounded, while the compiler builds SQL from typed metadata. LEAD/LAG require an order field and a bounded integer offset.
- nested_aggregation → one exact group_by dimension and one exact measure in required_fields; formula declares a supported inner aggregate and outer aggregate. The compiler builds the CTE, not arbitrary SQL.
- text_ai → use the candidate's declared text_ai_operation and the matching typed Cortex operation. Supported operations are sentiment, classification, translation, extraction, summarization, and generation. Never encode a pseudo-function such as SNOWFLAKE.CORTEX.CLASSIFY_TEXT.
- sentiment → formula marker SENTIMENT(object.text_field)
- classification → formula marker AI_CLASSIFY(object.text_field); runtime discovers category values from real sample rows.
- translation → formula marker AI_TRANSLATE(object.text_field); preserve source_language and a non-empty target_language.
- extraction → formula marker AI_EXTRACT(object.text_field); preserve extraction_schema as an object and text_prompt as a constrained extraction instruction.
- summarization → formula marker AI_SUMMARIZE(object.text_field); preserve a concise, grounded text_prompt.
- generation → formula marker AI_COMPLETE(object.text_field); preserve a constrained text_prompt and do not make unsupported business claims.

GROUPING
Simple aggregations must have group_by=[]. grouped_aggregation and nested_aggregation MUST preserve the candidate group_by exactly (after canonical field validation). Window metadata must remain semantically identical to the candidate.

OUTPUT
Return: name, description, formula, required_fields, group_by, capability, status, confidence, computable.
For `window`, also return window_function, partition_by, order_by, order_directions, window_offset.
For `text_ai`, also return text_ai_operation, source_language, target_language, text_prompt, and extraction_schema when applicable, unchanged from the candidate unless missing metadata is safely completed from supplied evidence.
For a cross-object definition, required_fields must include every field used by the metric from each related object.
Preserve entity, related_entities, dimensions, analytical_type, metric_type, unit, measure_concept, requested_aggregation and intent_filters when they are supported by evidence.
status must be candidate. computable=true only when the supplied evidence supports the definition.

EVIDENCE:
{json.dumps(evidence, separators=(',', ':'))}
"""

    @staticmethod
    def _enrichment_schema() -> dict:

        return {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "kpi": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "name": {
                                "type": "string",
                            },
                            "description": {
                                "type": "string",
                            },
                            "formula": {
                                "type": "string",
                            },
                            "required_fields": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                },
                            },
                            "group_by": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                },
                            },
                            "window_function": {"type": "string", "enum": ["row_number", "rank", "dense_rank", "lead", "lag", "sum", "count", "count_distinct", "avg", "min", "max"]},
                            "partition_by": {"type": "array", "items": {"type": "string"}},
                            "order_by": {"type": "array", "items": {"type": "string"}},
                            "order_directions": {"type": "array", "items": {"type": "string", "enum": ["asc", "desc"]}},
                            "window_offset": {"type": "integer", "minimum": 1, "maximum": 10000},
                            "text_ai_operation": {"type": "string", "enum": ["sentiment", "classification", "translation", "extraction", "summarization", "generation"]},
                            "source_language": {"type": "string"},
                            "target_language": {"type": "string"},
                            "text_prompt": {"type": "string"},
                            "extraction_schema": {"type": "object", "additionalProperties": True},
                            "entity": {"type": "string"},
                            "related_entities": {"type": "array", "items": {"type": "string"}},
                            "dimensions": {"type": "array", "items": {"type": "string"}},
                            "analytical_type": {"type": "string"},
                            "metric_type": {"type": "string"},
                            "unit": {"type": "string"},
                            "measure_concept": {"type": "string"},
                            "requested_aggregation": {"type": "string"},
                            "intent_filters": {"type": "array", "items": {"type": "string"}},
                            "capability": {
                                "type": "string",
                                "enum": [
                                    "count", "count_distinct", "sum", "avg", "min", "max",
                                    "ratio", "conditional_count", "conditional_sum", "conditional_ratio", "grouped_aggregation", "window", "nested_aggregation", "text_ai",
                                ],
                            },
                            "status": {
                                "type": "string",
                                "enum": [
                                    "candidate",
                                    "approved",
                                    "rejected",
                                ],
                            },
                            "confidence": {
                                "type": "number",
                            },
                            "computable": {
                                "type": "boolean",
                            },
                        },
                        "required": [
                            "name",
                            "description",
                            "formula",
                            "required_fields",
                            "group_by",
                            "capability",
                            "status",
                            "confidence",
                            "computable",
                        ],
                    },
                },
                "required": [
                    "kpi",
                ],
            },
        }

    # ==========================================================
    # ENRICHED KPI NORMALIZATION
    # ==========================================================

    @classmethod
    def _normalize_enriched_kpi(
        cls,
        kpi: dict[str, Any],
    ) -> dict[str, Any]:

        required_fields = kpi.get(
            "required_fields",
            [],
        )

        group_by = kpi.get(
            "group_by",
            [],
        )

        if not isinstance(
            required_fields,
            list,
        ):
            required_fields = []

        if not isinstance(
            group_by,
            list,
        ):
            group_by = []

        required_fields = [
            value.strip()
            for value in required_fields
            if isinstance(
                value,
                str,
            )
            and value.strip()
        ]

        group_by = [
            value.strip()
            for value in group_by
            if isinstance(
                value,
                str,
            )
            and value.strip()
        ]

        capability = kpi.get(
            "capability"
        )

        # ------------------------------------------------------
        # FIX:
        #
        # This method is a classmethod, so cls is valid here.
        # There is no reference to an undefined self.
        # ------------------------------------------------------

        partition_by = [str(value).strip() for value in kpi.get("partition_by", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("partition_by", []), list) else []
        order_by = [str(value).strip() for value in kpi.get("order_by", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("order_by", []), list) else []
        order_directions = [str(value).strip().lower() for value in kpi.get("order_directions", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("order_directions", []), list) else []
        if capability in {"count", "count_distinct", "sum", "avg", "min", "max"}:
            group_by = []
        elif capability in {"grouped_aggregation", "nested_aggregation"}:
            # Group dimensions are execution dependencies, not presentation-only metadata.
            required_fields = list(dict.fromkeys(required_fields + group_by))
        if capability == "window":
            required_fields = list(dict.fromkeys(required_fields + partition_by + order_by))

        confidence = kpi.get(
            "confidence",
            0.0,
        )

        try:
            confidence = float(
                confidence
            )
        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        confidence = max(
            0.0,
            min(
                1.0,
                confidence,
            ),
        )

        return {
            "name": str(
                kpi.get(
                    "name",
                    "",
                )
            ).strip(),

            "description": str(
                kpi.get(
                    "description",
                    "",
                )
            ).strip(),

            "formula": str(
                kpi.get(
                    "formula",
                    "",
                )
            ).strip(),

            "required_fields": (
                required_fields
            ),

            "group_by": (
                group_by
            ),

            "window_function": str(kpi.get("window_function") or "").strip().lower() or None,
            "partition_by": partition_by,
            "order_by": order_by,
            "order_directions": order_directions,
            "window_offset": max(1, min(10000, int(kpi.get("window_offset", 1) or 1))) if str(kpi.get("window_offset", 1) or 1).isdigit() else 1,
            "entity": str(kpi.get("entity") or "").strip() or None,
            "related_entities": [str(value).strip() for value in kpi.get("related_entities", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("related_entities", []), list) else [],
            "dimensions": [str(value).strip() for value in kpi.get("dimensions", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("dimensions", []), list) else [],
            "analytical_type": str(kpi.get("analytical_type") or "descriptive").strip(),
            "metric_type": str(kpi.get("metric_type") or "unknown").strip(),
            "unit": str(kpi.get("unit") or "").strip() or None,
            "measure_concept": str(kpi.get("measure_concept") or "").strip() or None,
            "requested_aggregation": str(kpi.get("requested_aggregation") or "").strip() or None,
            "intent_filters": [str(value).strip() for value in kpi.get("intent_filters", []) if isinstance(value, str) and value.strip()] if isinstance(kpi.get("intent_filters", []), list) else [],
            "text_ai_operation": str(kpi.get("text_ai_operation") or "").strip().lower() or None,
            "source_language": str(kpi.get("source_language") or "").strip() or None,
            "target_language": str(kpi.get("target_language") or "").strip() or None,
            "text_prompt": str(kpi.get("text_prompt") or "").strip() or None,
            "extraction_schema": kpi.get("extraction_schema") if isinstance(kpi.get("extraction_schema"), dict) else None,

            "capability": (
                capability
            ),

            "status": kpi.get(
                "status",
                "candidate",
            ),

            "confidence": confidence,

            "computable": bool(
                kpi.get(
                    "computable",
                    False,
                )
            ),
        }

    # ==========================================================
    # CORTEX EXECUTION
    # ==========================================================

    def _execute_cortex(
        self,
        *,
        prompt: str,
        response_format: dict | None,
        max_tokens: int,
        request_name: str,
    ):
        if self.connection is None or self.gateway is None:
            raise ValueError("Cortex KPI reasoner requires a Snowflake connection.")
        model_parameters = json.dumps({"temperature": 0, "max_tokens": max_tokens})
        if response_format is None:
            # Model-constrained JSON mode can reject the response before local code
            # can inspect it. The recovery attempt omits only the provider schema;
            # the same JSON contract is required and validated locally.
            sql = """
                SELECT AI_COMPLETE(
                    model => %s, prompt => %s,
                    model_parameters => PARSE_JSON(%s),
                    show_details => TRUE, return_error_details => TRUE
                )
            """
            params = (self.model, prompt, model_parameters)
        else:
            sql = """
                SELECT AI_COMPLETE(
                    model => %s, prompt => %s,
                    model_parameters => PARSE_JSON(%s),
                    response_format => PARSE_JSON(%s),
                    show_details => TRUE, return_error_details => TRUE
                )
            """
            params = (self.model, prompt, model_parameters, json.dumps(response_format))
        max_attempts = max(1, min(5, int(os.getenv("KPI_CORTEX_EXECUTION_MAX_ATTEMPTS", "3"))))
        base_delay = max(0.0, min(10.0, float(os.getenv("KPI_CORTEX_RETRY_BASE_SECONDS", "0.75"))))
        max_delay = max(base_delay, min(30.0, float(os.getenv("KPI_CORTEX_RETRY_MAX_SECONDS", "8"))))
        operational_fatal = (
            "insufficient privileges", "not authorized", "authentication", "permission denied",
            "sql access control", "does not exist or not authorized", "invalid identifier",
            "syntax error", "sql compilation error", "unsupported feature", "invalid argument",
        )
        transient_markers = (
            "timeout", "timed out", "temporarily unavailable", "service unavailable",
            "internal server error", "too many requests", "rate limit", "throttl",
            "connection reset", "connection aborted", "connection refused", "network error",
            "socket", "http 429", "http 500", "http 502", "http 503", "http 504",
            " 429", " 500", " 502", " 503", " 504", "overloaded", "temporarily busy",
        )
        execution_attempts = self.last_discovery_diagnostics.setdefault("execution_attempts", [])
        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            try:
                result = self.gateway.execute(
                    sql, params=params, allowed_statement_types={"SELECT"},
                )
                if not result.rows:
                    raise ValueError("Cortex AI_COMPLETE returned no row")
                execution_attempts.append({
                    "request_name": request_name, "attempt": attempt, "status": "success",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                })
                logger.info("cortex_kpi_request_complete request=%s attempt=%d/%d", request_name, attempt, max_attempts)
                return result.rows[0][0]
            except Exception as exc:
                message = str(exc).casefold()
                error_type = type(exc).__name__
                retryable = not any(marker in message for marker in operational_fatal) and (
                    any(marker in message for marker in transient_markers)
                    or "timeout" in error_type.casefold()
                    or "connection" in error_type.casefold()
                    or "temporar" in error_type.casefold()
                )
                item = {
                    "request_name": request_name, "attempt": attempt,
                    "status": "retryable_failure" if retryable and attempt < max_attempts else "failed",
                    "error_type": error_type, "error": str(exc)[:500],
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                }
                execution_attempts.append(item)
                if not retryable or attempt >= max_attempts:
                    logger.error("cortex_kpi_request_failed request=%s attempt=%d/%d retryable=%s error_type=%s", request_name, attempt, max_attempts, retryable, error_type)
                    raise RuntimeError(f"Cortex KPI request failed at {request_name} after {attempt} attempt(s): {exc}") from exc
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay += random.uniform(0.0, delay * 0.25) if delay else 0.0
                item["backoff_seconds"] = round(delay, 3)
                logger.warning("cortex_kpi_request_retry request=%s attempt=%d/%d backoff_seconds=%.3f error_type=%s", request_name, attempt, max_attempts, delay, error_type)
                time.sleep(delay)
        raise RuntimeError(f"Cortex KPI request failed at {request_name} after {max_attempts} attempt(s)")

    # ==========================================================
    # RESPONSE PARSER
    # ==========================================================

    @staticmethod
    def _parse_response(
        raw_result,
    ) -> dict[str, Any]:

        if raw_result is None:
            raise ValueError(
                "Cortex AI_COMPLETE returned no response."
            )

        if isinstance(
            raw_result,
            bytes,
        ):
            raw_result = raw_result.decode(
                "utf-8"
            )

        if isinstance(
            raw_result,
            str,
        ):

            normalized = (
                raw_result.strip()
            )

            if not normalized:
                raise ValueError(
                    "Cortex AI_COMPLETE returned "
                    "an empty response."
                )

            try:

                raw_result = json.loads(
                    normalized
                )

            except json.JSONDecodeError as exc:

                raise ValueError(
                    "Cortex AI_COMPLETE returned "
                    "invalid JSON."
                ) from exc

        if not isinstance(
            raw_result,
            dict,
        ):
            raise ValueError(
                "Cortex AI_COMPLETE returned "
                "an invalid response."
            )

        # ------------------------------------------------------
        # Snowflake error envelope
        # ------------------------------------------------------

        error = raw_result.get(
            "error"
        )

        if error is not None:
            raise ValueError(
                "Cortex KPI AI_COMPLETE failed: "
                + str(error)
            )

        # ------------------------------------------------------
        # Snowflake "value" envelope
        # ------------------------------------------------------

        if "value" in raw_result:

            value = raw_result.get(
                "value"
            )

            if value is None:
                raise ValueError(
                    "Cortex AI_COMPLETE returned "
                    "a null value."
                )

            raw_result = value
            # Snowflake response envelopes can carry the model JSON as a string
            # inside `value`; parse that nested envelope before checking candidates.
            if isinstance(raw_result, bytes):
                raw_result = raw_result.decode("utf-8")
            if isinstance(raw_result, str):
                try:
                    raw_result = json.loads(raw_result.strip())
                except json.JSONDecodeError as exc:
                    raise ValueError("Cortex AI_COMPLETE value contains invalid JSON.") from exc

        if not isinstance(raw_result, dict):
            raise ValueError("Cortex AI_COMPLETE value is not an object.")

        # ------------------------------------------------------
        # Structured output
        # ------------------------------------------------------

        structured = raw_result.get("structured_output")

        if isinstance(structured, bytes):
            structured = structured.decode("utf-8")
        if isinstance(structured, str):
            try:
                structured = json.loads(structured.strip())
            except json.JSONDecodeError as exc:
                raise ValueError("Cortex structured_output contains invalid JSON.") from exc

        if structured is not None:

            if isinstance(
                structured,
                list,
            ):

                if not structured:
                    raise ValueError(
                        "Cortex returned empty "
                        "structured_output."
                    )

                structured = structured[0]

            if not isinstance(
                structured,
                dict,
            ):
                raise ValueError(
                    "Cortex structured_output has "
                    "an invalid shape."
                )

            if "raw_message" in structured:

                result = structured[
                    "raw_message"
                ]

                if isinstance(
                    result,
                    str,
                ):

                    try:
                        result = json.loads(
                            result
                        )

                    except json.JSONDecodeError as exc:

                        raise ValueError(
                            "Cortex raw_message contains "
                            "invalid JSON."
                        ) from exc

                if isinstance(
                    result,
                    dict,
                ):
                    return result

            return structured

        # ------------------------------------------------------
        # Direct structured forms
        # ------------------------------------------------------

        if "candidates" in raw_result:
            return raw_result

        if "kpi" in raw_result:
            return raw_result

        if "kpis" in raw_result:
            return raw_result

        # ------------------------------------------------------
        # choices/messages fallback
        # ------------------------------------------------------

        choices = raw_result.get(
            "choices"
        )

        if choices:

            message = choices[
                0
            ].get(
                "messages"
            )

            if isinstance(
                message,
                str,
            ):

                try:
                    return json.loads(
                        message
                    )

                except json.JSONDecodeError as exc:

                    raise ValueError(
                        "Cortex choices.messages "
                        "contains invalid JSON."
                    ) from exc

            if isinstance(
                message,
                dict,
            ):
                return message

        raise ValueError(
            "Unable to extract structured KPI "
            "response from Cortex."
        )

    # ==========================================================
    # DIAGNOSTICS
    # ==========================================================

    def _run_kpi_cortex_diagnostics(
        self,
        *,
        prompt: str,
    ) -> None:

        logger.debug("\n")
        logger.debug("=" * 90)
        logger.debug("KPI CORTEX DIAGNOSTICS")
        logger.debug("=" * 90)

        logger.debug(
            "\nMODEL:",
            repr(self.model),
        )

        logger.debug(
            "\nPROMPT LENGTH:"
        )

        logger.debug(
            "characters =",
            len(prompt),
        )

        logger.debug(
            "approx_tokens =",
            len(prompt) // 4,
        )

        self._diagnostic_test_1_plain(
            prompt
        )

        self._diagnostic_test_2_minimal_json()

        self._diagnostic_test_3_candidate_schema()

        self._diagnostic_test_4_without_show_details()

        logger.debug("\n")
        logger.debug("=" * 90)
        logger.debug("END KPI CORTEX DIAGNOSTICS")
        logger.debug("=" * 90)

    def _diagnostic_test_1_plain(
        self,
        prompt: str,
    ) -> None:
        diagnostic_prompt = (
            "Analyze this KPI request and respond with one short sentence. Do not return JSON.\n\n"
            + prompt
        )
        sql = """
            SELECT AI_COMPLETE(
                model => %s,
                prompt => %s,
                model_parameters => PARSE_JSON(%s),
                show_details => TRUE,
                return_error_details => TRUE
            )
        """
        try:
            result = self.gateway.execute(
                sql,
                params=(self.model, diagnostic_prompt, json.dumps({"temperature": 0, "max_tokens": 512})),
                allowed_statement_types={"SELECT"},
            )
            logger.info("kpi_cortex_diagnostic", extra={"test": 1, "query_id": result.query_id, "rows": len(result.rows)})
        except Exception as exc:
            logger.warning("kpi_cortex_diagnostic_failed", extra={"test": 1, "error": str(exc)})

    def _diagnostic_test_2_minimal_json(self) -> None:
        schema = {
            "type": "json",
            "schema": {"type": "object", "additionalProperties": False, "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        }
        sql = """
            SELECT AI_COMPLETE(
                model => %s, prompt => %s, model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s), show_details => TRUE, return_error_details => TRUE
            )
        """
        try:
            result = self.gateway.execute(
                sql,
                params=(self.model, "Return true because the request was received.", json.dumps({"temperature": 0, "max_tokens": 128}), json.dumps(schema)),
                allowed_statement_types={"SELECT"},
            )
            logger.info("kpi_cortex_diagnostic", extra={"test": 2, "query_id": result.query_id, "rows": len(result.rows)})
        except Exception as exc:
            logger.warning("kpi_cortex_diagnostic_failed", extra={"test": 2, "error": str(exc)})

    def _diagnostic_test_3_candidate_schema(self) -> None:
        schema = self._candidate_schema()
        prompt = """Return one candidate inside the candidates array.

name = Record Count

description = Number of source records

capability = count

primary_field = ExampleTable.EXAMPLE_KEY

group_by = []
"""
        sql = """
            SELECT AI_COMPLETE(
                model => %s, prompt => %s, model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s), show_details => TRUE, return_error_details => TRUE
            )
        """
        try:
            result = self.gateway.execute(
                sql,
                params=(self.model, prompt, json.dumps({"temperature": 0, "max_tokens": 512}), json.dumps(schema)),
                allowed_statement_types={"SELECT"},
            )
            logger.info("kpi_cortex_diagnostic", extra={"test": 3, "query_id": result.query_id, "rows": len(result.rows)})
        except Exception as exc:
            logger.warning("kpi_cortex_diagnostic_failed", extra={"test": 3, "error": str(exc)})

    def _diagnostic_test_4_without_show_details(self) -> None:
        schema = self._candidate_schema()
        prompt = """Return one candidate inside the candidates array.

name = Record Count

description = Number of source records

capability = count

primary_field = ExampleTable.EXAMPLE_KEY

group_by = []
"""
        sql = """
            SELECT AI_COMPLETE(
                model => %s, prompt => %s, model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s), return_error_details => TRUE
            )
        """
        try:
            result = self.gateway.execute(
                sql,
                params=(self.model, prompt, json.dumps({"temperature": 0, "max_tokens": 512}), json.dumps(schema)),
                allowed_statement_types={"SELECT"},
            )
            logger.info("kpi_cortex_diagnostic", extra={"test": 4, "query_id": result.query_id, "rows": len(result.rows)})
        except Exception as exc:
            logger.warning("kpi_cortex_diagnostic_failed", extra={"test": 4, "error": str(exc)})

