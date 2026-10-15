from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher

from app.artifacts.insight import InsightCandidate, InsightPortfolio
from app.services.cortex.cortex_ai_client import CortexAIClient
from app.services.cortex.untrusted_text import wrap_untrusted_text


class InsightQualityService:
    """Generate and deduplicate evidence-grounded business findings without domain rules."""

    def __init__(self, connection=None, gateway=None):
        self.connection = connection
        self.gateway = gateway
        self.client = CortexAIClient(
            connection,
            os.getenv("INSIGHT_REASONING_MODEL", "claude-sonnet-4-6"),
            gateway=gateway,
        ) if connection is not None else None
        self.similarity_threshold = float(os.getenv("INSIGHT_DEDUP_SIMILARITY", "0.84"))

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t}

    @classmethod
    def _normalized_fact(cls, text: str) -> str:
        # Keep numeric tokens: "revenue fell 12%" is not equivalent to
        # "revenue fell 2%". Remove only common grammatical noise.
        tokens = cls._tokens(text)
        stop = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "for", "and", "in", "on", "with", "reported", "shows", "showed"}
        return " ".join(sorted(tokens - stop))

    @classmethod
    def _similarity(cls, left: str, right: str) -> float:
        l, r = cls._tokens(left), cls._tokens(right)
        jaccard = len(l & r) / max(1, len(l | r))
        sequence = SequenceMatcher(None, cls._normalized_fact(left), cls._normalized_fact(right)).ratio()
        return max(jaccard, sequence)

    @classmethod
    def _duplicate(cls, candidate, existing) -> bool:
        # Similar wording is insufficient if it refers to different KPI
        # evidence. Require either shared evidence or very high text similarity.
        shared_evidence = bool({x.lower() for x in candidate.supporting_kpis} & {x.lower() for x in existing.supporting_kpis})
        similarity = cls._similarity(candidate.cluster_key, existing.cluster_key)
        return (shared_evidence and similarity >= cls._configured_threshold()) or similarity >= 0.96

    @staticmethod
    def _configured_threshold() -> float:
        try:
            return max(0.5, min(0.99, float(os.getenv("INSIGHT_DEDUP_SIMILARITY", "0.84"))))
        except ValueError:
            return 0.84

    @classmethod
    def _deterministic_candidates(cls, state) -> list[InsightCandidate]:
        score_lookup = {}
        if getattr(state, "kpi_scoring_artifact", None) is not None:
            score_lookup = {s.kpi_name.lower(): s for s in state.kpi_scoring_artifact.scores}
        catalog_lookup = {
            k.name.lower(): k
            for k in (getattr(getattr(state, "kpi_catalog", None), "kpis", []) or [])
        }
        out = []
        for result in state.kpi_execution_results:
            if result.status.value != "success":
                continue
            score = score_lookup.get(result.kpi_name.lower())
            significance = score.overall_score if score else float(getattr(catalog_lookup.get(result.kpi_name.lower()), "confidence", 0.0) or 0.0)
            statement = f"{result.kpi_name} reported {result.value}."
            out.append(InsightCandidate(
                title=result.kpi_name,
                statement=statement,
                supporting_kpis=[result.kpi_name],
                significance=max(0.0, min(1.0, significance)),
                cluster_key=statement,
            ))
        return out

    def _llm_candidates(self, state) -> list[InsightCandidate]:
        if self.client is None or not state.kpi_execution_results:
            return []
        successful = [
            r for r in state.kpi_execution_results if r.status.value == "success"
        ]
        if not successful:
            return []
        payload = [
            {"kpi": r.kpi_name, "value": r.value}
            for r in successful
        ]
        ontology = state.business_ontology.model_dump(mode="json") if state.business_ontology else {}
        prompt = f"""
You are an analytical insight synthesizer. Use only the supplied KPI results and business ontology.
Find distinct, decision-useful findings that are directly supported by the numbers.
Do not restate every KPI. Combine related KPI evidence when they support one finding.
Do not invent causes, recommendations, categories, trends or facts not in the evidence.
Do not force a fixed number of findings. Return only substantively distinct findings.

BUSINESS ONTOLOGY:
{json.dumps(ontology, default=str)}

KPI RESULTS:
{wrap_untrusted_text(json.dumps(payload, default=str), label="kpi_results")}
"""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "insights": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "statement": {"type": "string"},
                        "supporting_kpis": {"type": "array", "items": {"type": "string"}},
                        "significance": {"type": "number"},
                    },
                    "required": ["title", "statement", "supporting_kpis", "significance"],
                }},
            },
            "required": ["insights"],
        }
        try:
            raw = self.client.complete(prompt, schema, max_tokens=3000)
            data = raw.get("value") if isinstance(raw, dict) and "value" in raw else raw
            if not isinstance(data, dict):
                return []
            valid_names = {r.kpi_name.lower() for r in successful}
            candidates = []
            for item in data.get("insights", []):
                if not isinstance(item, dict) or not item.get("statement"):
                    continue
                supporting = [str(x) for x in item.get("supporting_kpis", []) if str(x).lower() in valid_names]
                if not supporting:
                    continue
                try:
                    significance = max(0.0, min(1.0, float(item.get("significance", 0.0))))
                except (TypeError, ValueError):
                    significance = 0.0
                candidates.append(InsightCandidate(
                    title=str(item.get("title") or "Analytical finding").strip(),
                    statement=str(item["statement"]).strip(),
                    supporting_kpis=supporting,
                    significance=significance,
                    cluster_key=str(item["statement"]).strip(),
                ))
            return candidates
        except Exception:
            return []

    def build(self, state) -> InsightPortfolio:
        candidates = self._llm_candidates(state) or self._deterministic_candidates(state)
        deduped: list[InsightCandidate] = []
        for candidate in sorted(candidates, key=lambda x: x.significance, reverse=True):
            duplicate = False
            for existing in deduped:
                if self._duplicate(candidate, existing):
                    for kpi in candidate.supporting_kpis:
                        if kpi not in existing.supporting_kpis:
                            existing.supporting_kpis.append(kpi)
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(candidate)
        return InsightPortfolio(insights=deduped)
