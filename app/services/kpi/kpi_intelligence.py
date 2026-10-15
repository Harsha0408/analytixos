from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher

from app.artifacts.kpi_intelligence import KPIScore, KPIScoringArtifact
from app.services.cortex.cortex_ai_client import CortexAIClient

logger = logging.getLogger(__name__)


class KPIIntelligenceService:
    """LLM-first KPI filtering followed by SLM scoring and adaptive portfolio selection."""

    LLM_MODEL = os.getenv("KPI_SELECTION_LLM_MODEL", "claude-sonnet-4-6")
    SLM_MODEL = os.getenv("KPI_SELECTION_SLM_MODEL", "llama3.1-8b")
    MIN_SCORE = float(os.getenv("KPI_SELECTION_MIN_SCORE", "0.55"))
    MAX_FINAL_KPIS = int(os.getenv("KPI_SELECTION_MAX_FINAL", "8"))
    MIN_FINAL_KPIS = int(os.getenv("KPI_SELECTION_MIN_FINAL", "1"))
    MAX_REDUNDANCY = float(os.getenv("KPI_SELECTION_MAX_REDUNDANCY", "0.65"))
    SEMANTIC_DEDUP_THRESHOLD = float(os.getenv("KPI_SELECTION_DEDUP_SIMILARITY", "0.88"))

    def __init__(self, connection, llm_client=None, slm_client=None, gateway=None):
        self.connection = connection
        self.gateway = gateway
        self.llm = llm_client or CortexAIClient(connection, self.LLM_MODEL, gateway=gateway)
        self.slm = slm_client or CortexAIClient(connection, self.SLM_MODEL, gateway=gateway)

    @staticmethod
    def _canonical(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")

    def filter_with_llm(self, candidates: list, *, context: dict) -> list:
        """Semantically triage candidates and retain an observable failure status.

        An empty return value is deliberately not overloaded: callers can inspect
        ``last_filter_status`` to distinguish a model decision from a provider or
        response-contract failure and choose a deterministic path over candidates
        that already passed KPIValidator.
        """
        self.last_filter_status = "not_run"
        self.last_filter_error = None
        if not candidates:
            self.last_filter_status = "empty_input"
            return []
        prompt = f"""
You are the semantic KPI triage stage of a domain-agnostic analytics platform.
You receive technically valid KPI candidates. Remove candidates that are
redundant, trivial, operator-only, weakly interpretable, or not useful in the
observed business/data context. Preserve candidates that answer meaningfully
different analytical questions. Do not invent or rename KPIs.
Return only names that exist in CANDIDATES. Do not optimize to a fixed count.

CONTEXT:
{json.dumps(context, default=str)}

CANDIDATES:
{json.dumps([self._candidate_view(c) for c in candidates], default=str)}
"""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "keep": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
            },
            "required": ["keep", "rationale"],
        }
        try:
            raw = self.llm.complete(prompt, schema, max_tokens=3000)
        except Exception as exc:
            self.last_filter_status = "error"
            self.last_filter_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "KPI semantic triage failed; candidate_count=%d error_type=%s error=%s",
                len(candidates), type(exc).__name__, exc,
            )
            return []

        if not isinstance(raw, dict) or not isinstance(raw.get("keep"), list):
            self.last_filter_status = "invalid_response"
            self.last_filter_error = "Response did not contain a 'keep' string array."
            logger.warning(
                "KPI semantic triage returned an invalid response contract; candidate_count=%d",
                len(candidates),
            )
            return []

        keep = raw["keep"]
        if not keep:
            self.last_filter_status = "model_empty"
            logger.info(
                "KPI semantic triage returned an empty shortlist; candidate_count=%d rationale=%s",
                len(candidates), str(raw.get("rationale", ""))[:300],
            )
            return []

        valid = {self._canonical(c.name): c for c in candidates}
        ordered = []
        unknown_names = []
        for name in keep:
            c = valid.get(self._canonical(name))
            if c and c not in ordered:
                ordered.append(c)
            elif not c:
                unknown_names.append(str(name))

        if not ordered:
            self.last_filter_status = "no_valid_names"
            self.last_filter_error = f"Model returned no known candidate names; unknown_count={len(unknown_names)}."
            logger.warning(
                "KPI semantic triage returned no names matching the validated candidate pool; candidate_count=%d unknown_count=%d",
                len(candidates), len(unknown_names),
            )
            return []

        self.last_filter_status = "success"
        if unknown_names:
            logger.warning(
                "KPI semantic triage included unknown names; ignored_count=%d accepted_count=%d",
                len(unknown_names), len(ordered),
            )
        return ordered

    def score_with_slm(self, candidates: list, *, context: dict) -> list[KPIScore]:
        self.last_score_status = "not_run"
        self.last_score_error = None
        if not candidates:
            self.last_score_status = "empty_input"
            return []
        prompt = f"""
Score each KPI candidate for a domain-agnostic analytics product. Use only the
provided context. Return every candidate exactly once. Scores are 0..1.
Evaluate business relevance, decision impact, actionability, interpretability,
novelty, redundancy (1 = highly redundant), and analytical coverage.
Do not invent facts and do not rename candidates.

CONTEXT:
{json.dumps(context, default=str)}

CANDIDATES:
{json.dumps([self._candidate_view(c) for c in candidates], default=str)}
"""
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "scores": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "kpi_name": {"type": "string"},
                        "business_relevance": {"type": "number"},
                        "decision_impact": {"type": "number"},
                        "actionability": {"type": "number"},
                        "interpretability": {"type": "number"},
                        "novelty": {"type": "number"},
                        "redundancy": {"type": "number"},
                        "analytical_coverage": {"type": "number"},
                        "overall_score": {"type": "number"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["kpi_name", "business_relevance", "decision_impact", "actionability", "interpretability", "novelty", "redundancy", "analytical_coverage", "overall_score", "rationale"],
                }},
            },
            "required": ["scores"],
        }
        try:
            raw = self.slm.complete(prompt, schema, max_tokens=4000)
            if not isinstance(raw, dict) or not isinstance(raw.get("scores"), list):
                raise ValueError("Response did not contain a 'scores' array.")
            scores = raw["scores"]
            indexed = {self._canonical(c.name): c.name for c in candidates}
            output = []
            for item in scores:
                if not isinstance(item, dict):
                    continue
                key = self._canonical(item.get("kpi_name", ""))
                if key not in indexed:
                    continue
                values = {k: max(0.0, min(1.0, float(item.get(k, 0.0)))) for k in (
                    "business_relevance", "decision_impact", "actionability", "interpretability", "novelty", "redundancy", "analytical_coverage", "overall_score")}
                output.append(KPIScore(kpi_name=indexed[key], rationale=str(item.get("rationale", "")) or "SLM scored from supplied evidence.", **values))
            if len(output) != len(candidates):
                raise ValueError(
                    f"Expected one valid score per candidate ({len(candidates)}), got {len(output)}."
                )
            # Some small SLMs assign the same rounded overall score (e.g. 0.83)
            # to every candidate even when evidence dimensions differ. Treat this
            # as an uninformative response and use the auditable deterministic
            # evidence proxy instead of letting a flat score vector drive ranking.
            rounded_overall = {round(float(item.overall_score), 2) for item in output}
            if len(output) >= 3 and len(rounded_overall) == 1:
                raise ValueError(
                    "SLM returned the same overall score for every candidate; uniform scores are not discriminative."
                )
            self.last_score_status = "success"
            return output
        except Exception as exc:
            self.last_score_status = "deterministic_fallback"
            self.last_score_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "KPI SLM scoring failed; using deterministic evidence scores. candidate_count=%d error_type=%s error=%s",
                len(candidates), type(exc).__name__, exc,
            )
            return self._deterministic_scores(candidates)

    def select_portfolio_with_llm(self, candidates: list, scores: list[KPIScore], *, context: dict) -> list[str]:
        """Ask the LLM to select among a validated shortlist, with visible diagnostics."""
        self.last_portfolio_status = "not_run"
        self.last_portfolio_error = None
        if not candidates:
            self.last_portfolio_status = "empty_input"
            return []
        score_map = {self._canonical(s.kpi_name): s.model_dump(mode="json") for s in scores}
        prompt = f"""
You are the final KPI portfolio-selection stage of a domain-agnostic analytics platform.
Choose a broad but non-redundant portfolio from the validator-approved candidates below.
Use the scores as evidence and optimize for complementary information: business relevance,
decision impact, actionability, interpretability, novelty, low redundancy, and analytical coverage.
The semantic shortlist in CONTEXT is a preference signal, NOT an allowlist. Do not exclude a
validated candidate solely because it was omitted from that shortlist. Retain distinct metrics
and useful breakdowns when they answer different analytical questions. Do not invent, rename, or rewrite KPI names. Recommend up to {self.MAX_FINAL_KPIS} KPIs for the default dashboard, prioritizing complementary decision value and diversity. The full validator-approved catalog remains available to the user outside the default selection. Avoid near-duplicates and operator-only variants unless they answer a distinct analytical question.

CONTEXT:
{json.dumps(context, default=str)}

SCORES:
{json.dumps(score_map, default=str)}

CANDIDATES:
{json.dumps([self._candidate_view(c) for c in candidates], default=str)}
"""
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "selected_kpis": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
            },
            "required": ["selected_kpis", "rationale"],
        }
        try:
            raw = self.llm.complete(prompt, schema, max_tokens=2500)
        except Exception as exc:
            self.last_portfolio_status = "error"
            self.last_portfolio_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "KPI portfolio LLM call failed; candidate_count=%d error_type=%s error=%s",
                len(candidates), type(exc).__name__, exc,
            )
            deterministic = self.select_portfolio(candidates, scores)
            if deterministic:
                self.last_portfolio_status = "deterministic_score_fallback"
            else:
                self.last_portfolio_status = "empty_after_guards"
            return deterministic

        if not isinstance(raw, dict) or not isinstance(raw.get("selected_kpis"), list):
            self.last_portfolio_status = "invalid_response"
            self.last_portfolio_error = "Response did not contain a 'selected_kpis' string array."
            logger.warning(
                "KPI portfolio LLM returned an invalid response contract; candidate_count=%d",
                len(candidates),
            )
            deterministic = self.select_portfolio(candidates, scores)
            if deterministic:
                self.last_portfolio_status = "deterministic_score_fallback"
            else:
                self.last_portfolio_status = "empty_after_guards"
            return deterministic

        valid = {self._canonical(c.name): c for c in candidates}
        selected = []
        unknown_names = []
        for name in raw["selected_kpis"]:
            candidate = valid.get(self._canonical(name))
            if candidate is not None and candidate not in selected:
                selected.append(candidate)
            elif candidate is None:
                unknown_names.append(str(name))
        # Treat the model's selection as a priority order, not an allowlist. LLMs can
        # under-select a broad, validated KPI pool; supplement with other well-scored,
        # non-redundant candidates. This is schema/domain agnostic and never bypasses
        # KPIValidator, the score floor, redundancy guard, or optional deployment cap.
        score_by_name = {self._canonical(score.kpi_name): score for score in scores}
        selected_keys = {self._canonical(candidate.name) for candidate in selected}
        remaining = [candidate for candidate in candidates if self._canonical(candidate.name) not in selected_keys]
        remaining.sort(
            key=lambda candidate: score_by_name.get(self._canonical(candidate.name)).overall_score
            if score_by_name.get(self._canonical(candidate.name)) else 0.0,
            reverse=True,
        )
        prioritized = selected + remaining
        selected = self._guard_selected_portfolio(prioritized, scores)
        min_needed = min(self.MIN_FINAL_KPIS, len(candidates))
        if len(selected) >= min_needed:
            self.last_portfolio_status = "success"
            self.last_portfolio_error = (
                f"model_selected={len(raw['selected_kpis'])}; "
                f"portfolio_after_evidence_and_dedup_guards={len(selected)}; "
                f"validated_candidates={len(candidates)}"
            )
            return [c.name for c in selected]

        self.last_portfolio_status = "empty_or_rejected"
        detail = (
            f"model_selected={len(raw['selected_kpis'])}; valid_after_guards={len(selected)}; "
            f"unknown_names={len(unknown_names)}; min_needed={min_needed}"
        )
        self.last_portfolio_error = detail
        logger.warning(
            "KPI portfolio selection yielded no acceptable candidate after guards; candidate_count=%d %s",
            len(candidates), detail,
        )
        deterministic = self.select_portfolio(candidates, scores)
        if deterministic:
            self.last_portfolio_status = "deterministic_score_fallback"
        else:
            self.last_portfolio_status = "empty_after_guards"
        return deterministic

    def _candidate_similarity(self, left, right) -> float:
        # Deterministic post-LLM deduplication is intentionally conservative:
        # only compare semantic similarity aggressively when the candidates
        # operate on the same fields/dimensions/capability. Different measures
        # (for example distinct amount columns) must not collapse merely because
        # their descriptions share common words.
        if str(getattr(left, "capability", "")).lower() != str(getattr(right, "capability", "")).lower():
            return 0.0
        if {str(x).lower() for x in getattr(left, "required_fields", [])} != {str(x).lower() for x in getattr(right, "required_fields", [])}:
            return 0.0
        if {str(x).lower() for x in getattr(left, "dimensions", [])} != {str(x).lower() for x in getattr(right, "dimensions", [])}:
            return 0.0
        left_text = " ".join([
            str(left.name), str(left.description), str(left.formula),
        ]).lower()
        right_text = " ".join([
            str(right.name), str(right.description), str(right.formula),
        ]).lower()
        left_tokens = set(re.findall(r"[a-z0-9]+", left_text))
        right_tokens = set(re.findall(r"[a-z0-9]+", right_text))
        jaccard = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))
        sequence = SequenceMatcher(None, left_text, right_text).ratio()
        return max(jaccard, sequence)

    @classmethod
    def _field_signature(cls, values) -> tuple[str, ...]:
        return tuple(sorted({re.sub(r"\s+", "", str(value or "")).strip('"').casefold() for value in (values or []) if str(value or "").strip()}))

    @classmethod
    def _measure_signature(cls, candidate) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Describe measure inputs and dimensions without relying on KPI names/domain terms."""
        fields = cls._field_signature(getattr(candidate, "required_fields", []) or [])
        dimensions = cls._field_signature(
            list(getattr(candidate, "dimensions", []) or [])
            + list(getattr(candidate, "group_by", []) or [])
        )
        return fields, dimensions

    @staticmethod
    def _capability_family(candidate) -> str:
        capability = str(getattr(getattr(candidate, "capability", None), "value", getattr(candidate, "capability", "")) or "").casefold()
        formula = str(getattr(candidate, "formula", "") or "").upper()
        analytical_type = str(getattr(candidate, "analytical_type", "") or "").casefold()
        if capability == "text_ai" or any(token in formula for token in ("AI_CLASSIFY", "SENTIMENT", "AI_TRANSLATE", "EXTRACT_ANSWER", "SUMMARIZE")):
            return "text_ai"
        if capability == "window" or re.search(r"\b(?:LEAD|LAG|DENSE_RANK|ROW_NUMBER|RANK)\s*\(", formula) or " OVER " in f" {formula} ":
            return "window"
        if capability.startswith("conditional_"):
            return "conditional"
        if capability in {"ratio", "conditional_ratio", "derived", "nested_aggregation"}:
            return "derived"
        if capability == "grouped_aggregation" or analytical_type in {"diagnostic", "comparative", "trend", "distribution"}:
            return "segmented_analytics"
        if capability in {"count", "count_distinct", "sum", "avg", "min", "max"}:
            return "scalar_aggregation"
        return capability or analytical_type or "other"

    @classmethod
    def _entity_signature(cls, candidate) -> str:
        entity = str(getattr(candidate, "entity", None) or "").strip()
        if not entity:
            fields = list(getattr(candidate, "required_fields", []) or [])
            qualified = next((str(field) for field in fields if "." in str(field)), "")
            entity = qualified.rsplit(".", 1)[0] if qualified else ""
        return re.sub(r"\s+", " ", entity).casefold()

    @classmethod
    def _operator_only_variant(cls, candidate, selected: list) -> bool:
        """Avoid filling the compact dashboard with SUM/AVG/MIN/MAX of the same field.

        This is only a portfolio presentation rule. All validated variants remain in
        the full KPI catalogue and can still be selected by the user.
        """
        scalar_ops = {"count", "count_distinct", "sum", "avg", "min", "max"}
        capability = str(getattr(getattr(candidate, "capability", None), "value", getattr(candidate, "capability", "")) or "").casefold()
        if capability not in scalar_ops:
            return False
        signature = cls._measure_signature(candidate)
        return any(
            str(getattr(getattr(existing, "capability", None), "value", getattr(existing, "capability", "")) or "").casefold() in scalar_ops
            and cls._measure_signature(existing) == signature
            for existing in selected
        )

    def _diversity_adjusted_score(self, candidate, selected: list, score: KPIScore, all_scores: list[KPIScore]) -> float:
        """Use generic novelty signals to break weak or tied SLM score vectors."""
        if not selected:
            return float(score.overall_score)
        selected_entities = {self._entity_signature(item) for item in selected} - {""}
        selected_families = {self._capability_family(item) for item in selected}
        selected_measures = {self._measure_signature(item)[0] for item in selected}
        selected_dimensions = {self._measure_signature(item)[1] for item in selected}
        selected_types = {str(getattr(item, "analytical_type", "") or "").casefold() for item in selected}
        entity = self._entity_signature(candidate)
        fields, dimensions = self._measure_signature(candidate)
        analytical_type = str(getattr(candidate, "analytical_type", "") or "").casefold()
        bonus = 0.0
        if entity and entity not in selected_entities:
            bonus += 0.045
        if self._capability_family(candidate) not in selected_families:
            bonus += 0.075
        if fields and fields not in selected_measures:
            bonus += 0.055
        if dimensions and dimensions not in selected_dimensions:
            bonus += 0.035
        if analytical_type and analytical_type not in selected_types:
            bonus += 0.025
        return float(score.overall_score) + bonus

    def _guard_selected_portfolio(self, selected: list, scores: list[KPIScore]) -> list:
        """Deterministically enforce AI output integrity without encoding domain KPIs."""
        score_by_name = {self._canonical(s.kpi_name): s for s in scores}
        guarded = []
        for candidate in selected:
            score = score_by_name.get(self._canonical(candidate.name))
            if score is None:
                continue
            if score.overall_score < self.MIN_SCORE:
                continue
            if score.redundancy > self.MAX_REDUNDANCY:
                continue
            signature = self._semantic_signature(candidate)
            if any(self._semantic_signature(existing) == signature for existing in guarded):
                continue
            if self._operator_only_variant(candidate, guarded):
                continue
            if any(
                self._candidate_similarity(candidate, existing) >= self.SEMANTIC_DEDUP_THRESHOLD
                for existing in guarded
            ):
                continue
            guarded.append(candidate)
            if self.MAX_FINAL_KPIS > 0 and len(guarded) >= self.MAX_FINAL_KPIS:
                break
        return guarded

    def _adaptive_fallback_floor(self, scores: list[KPIScore]) -> float:
        """Derive a score floor from the observed score distribution, not a fixed portfolio size."""
        values = sorted((float(s.overall_score) for s in scores), reverse=True)
        if len(values) <= 1:
            return self.MIN_SCORE
        gaps = [(values[i] - values[i + 1], values[i + 1]) for i in range(len(values) - 1)]
        gap, lower = max(gaps, key=lambda item: item[0])
        distribution_floor = lower + (gap / 2.0)
        return max(self.MIN_SCORE, min(1.0, distribution_floor))

    def select_portfolio(self, candidates: list, scores: list[KPIScore]) -> list[str]:
        """Select a diverse, non-redundant dashboard from validator-approved candidates.

        The full catalogue is never modified. Diversity is inferred from each
        candidate's fields, dimensions, entity, analytical type and capability;
        no industry or KPI-name rules are encoded here.
        """
        score_by_name = {self._canonical(s.kpi_name): s for s in scores}
        adaptive_floor = self._adaptive_fallback_floor(scores)
        pool = [
            candidate for candidate in candidates
            if (score_by_name.get(self._canonical(candidate.name)) is not None
                and score_by_name[self._canonical(candidate.name)].overall_score >= adaptive_floor
                and score_by_name[self._canonical(candidate.name)].redundancy <= self.MAX_REDUNDANCY)
        ]
        selected = []
        seen_signatures = set()
        while pool and (self.MAX_FINAL_KPIS <= 0 or len(selected) < self.MAX_FINAL_KPIS):
            eligible = []
            for candidate in pool:
                signature = self._semantic_signature(candidate)
                if signature in seen_signatures:
                    continue
                if self._operator_only_variant(candidate, selected):
                    continue
                if any(self._candidate_similarity(candidate, existing) >= self.SEMANTIC_DEDUP_THRESHOLD for existing in selected):
                    continue
                score = score_by_name.get(self._canonical(candidate.name))
                if score is None:
                    continue
                eligible.append((self._diversity_adjusted_score(candidate, selected, score, scores), candidate))
            if not eligible:
                break
            eligible.sort(key=lambda item: (item[0], self._canonical(item[1].name)), reverse=True)
            chosen = eligible[0][1]
            selected.append(chosen)
            seen_signatures.add(self._semantic_signature(chosen))
            pool = [candidate for candidate in pool if candidate is not chosen]
        return [candidate.name for candidate in selected]

    def select_deterministic_portfolio(
        self,
        candidates: list,
        *,
        reason: str,
    ) -> tuple[list[str], list[KPIScore], str]:
        """Select from a pre-validated candidate pool without depending on an LLM.

        This is a portfolio/triage fallback, not a validation fallback: callers
        must pass only candidates approved by ``KPIValidator``. The result remains
        ``CANDIDATE`` status for the workflow's normal approval gate; this method
        never auto-approves a KPI or invents its formula/fields.
        """
        if not candidates:
            return [], [], f"No validator-approved KPI candidates were available. {reason}"

        scores = self._deterministic_scores(candidates)
        selected = self.select_portfolio(candidates, scores)
        rationale = (
            "Deterministic evidence-based selection was used over KPIValidator-approved candidates; "
            "the result remains pending the normal KPI approval gate. "
            f"Trigger: {reason}"
        )

        # MIN_SCORE is a soft portfolio-quality threshold, not a data-safety rule.
        # When it rejects every otherwise valid candidate, retain the highest-ranked
        # structurally validated, non-redundant candidate for explicit review. The
        # formula/fields still passed KPIValidator and status is not changed to APPROVED.
        if not selected:
            score_by_name = {self._canonical(score.kpi_name): score for score in scores}
            ranked = sorted(
                candidates,
                key=lambda candidate: (
                    score_by_name.get(self._canonical(candidate.name)).overall_score
                    if score_by_name.get(self._canonical(candidate.name)) else -1.0
                ),
                reverse=True,
            )
            for candidate in ranked:
                score = score_by_name.get(self._canonical(candidate.name))
                if score is None or score.overall_score <= 0 or score.redundancy > self.MAX_REDUNDANCY:
                    continue
                if not str(getattr(candidate, "formula", "")).strip():
                    continue
                if not [field for field in (getattr(candidate, "required_fields", []) or []) if str(field).strip()]:
                    continue
                selected = [candidate.name]
                rationale += (
                    " All candidates fell below the preferred score floor, so the top evidenced candidate "
                    "was retained for human approval rather than being auto-approved."
                )
                break

        logger.warning(
            "KPI deterministic portfolio selection: input_count=%d selected_count=%d reason=%s selected=%s",
            len(candidates), len(selected), reason, selected,
        )
        return selected, scores, rationale

    def build_artifact(self, candidates: list, *, context: dict) -> KPIScoringArtifact:
        llm_filtered = self.filter_with_llm(candidates, context=context)
        scores = self.score_with_slm(llm_filtered, context=context)
        chosen = self.select_portfolio_with_llm(llm_filtered, scores, context=context)
        return KPIScoringArtifact(
            shortlisted_kpis=[c.name for c in llm_filtered],
            scores=scores,
            selected_kpis=chosen,
            selection_rationale="LLM semantic triage followed by SLM evidence scoring and adaptive, redundancy-aware portfolio selection.",
        )

    @staticmethod
    def _candidate_view(candidate) -> dict:
        return {
            "name": candidate.name,
            "description": candidate.description,
            "formula": candidate.formula,
            "required_fields": candidate.required_fields,
            "dimensions": candidate.dimensions,
            "analytical_type": candidate.analytical_type,
            "capability": candidate.capability.value if hasattr(candidate.capability, "value") else str(candidate.capability),
        }

    @staticmethod
    def _semantic_signature(candidate) -> str:
        formula = re.sub(r"\s+", "", (candidate.formula or "").lower())
        fields = ",".join(sorted(f.lower() for f in candidate.required_fields))
        dims = ",".join(sorted(d.lower() for d in candidate.dimensions))
        return f"{candidate.capability}|{formula}|{fields}|{dims}"

    def _deterministic_scores(self, candidates: list) -> list[KPIScore]:
        """Score candidate quality using generic evidence when the SLM is unavailable.

        These values are transparent screening proxies, not claims about business
        value. Candidate confidence, structural completeness, dimension evidence,
        and formula complexity are used; KPI/domain names are never special-cased.
        Redundancy is handled by pairwise signature/similarity checks in the
        selector rather than fabricated as a model score.
        """
        result = []
        for candidate in candidates:
            name = str(getattr(candidate, "name", "") or "")
            description = str(getattr(candidate, "description", "") or "")
            formula = str(getattr(candidate, "formula", "") or "")
            required_fields = [
                str(value).strip()
                for value in (getattr(candidate, "required_fields", []) or [])
                if str(value).strip()
            ]
            dimensions = [
                str(value).strip()
                for value in (
                    list(getattr(candidate, "dimensions", []) or [])
                    + list(getattr(candidate, "group_by", []) or [])
                )
                if str(value).strip()
            ]
            try:
                confidence = max(0.0, min(1.0, float(getattr(candidate, "confidence", 0.5))))
            except (TypeError, ValueError):
                confidence = 0.5

            words = set(re.findall(r"[a-z0-9]+", f"{name} {description}".lower()))
            description_signal = min(1.0, len(words) / 10.0)
            dimension_signal = min(1.0, len(set(x.lower() for x in dimensions)) / 3.0)
            completeness = sum((bool(name), bool(description), bool(formula), bool(required_fields))) / 4.0
            complexity_count = len(re.findall(
                r"\b(?:RANK|DENSE_RANK|ROW_NUMBER|OVER|PARTITION|ORDER BY|WITHIN GROUP)\b",
                formula.upper(),
            ))
            complexity_penalty = min(0.20, 0.03 * complexity_count)
            interpretability = max(0.0, min(1.0, 0.95 - complexity_penalty * 2.0))
            overall = max(0.0, min(1.0,
                0.55 * confidence
                + 0.25 * completeness
                + 0.10 * description_signal
                + 0.10 * dimension_signal
                - complexity_penalty
            ))
            result.append(KPIScore(
                kpi_name=name,
                business_relevance=confidence,
                decision_impact=max(0.0, min(1.0, 0.75 * confidence + 0.25 * dimension_signal)),
                actionability=max(0.0, min(1.0, 0.65 * confidence + 0.35 * dimension_signal)),
                interpretability=interpretability,
                novelty=0.5,  # neutral: deterministic fallback cannot assert novelty
                redundancy=0.0,  # pairwise deduplication below owns this decision
                analytical_coverage=dimension_signal if dimensions else min(1.0, len(required_fields) / 3.0),
                overall_score=overall,
                rationale=(
                    "Deterministic screening proxy from candidate confidence, structural completeness, "
                    "observed dimensions/required fields, and formula complexity. Novelty is neutral; "
                    "pairwise redundancy guards apply separately. Candidate remains pending approval."
                ),
            ))
        return result

