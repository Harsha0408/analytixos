from __future__ import annotations

from app.services.analytics.text_field_profiler import TextFieldProfiler

from app.artifacts.cortex_capability import (
    CortexCapability,
    CortexCapabilityAssessment,
    CortexCapabilityDecision,
)


class CortexCapabilityAssessor:
    """Evidence-driven Cortex capability selection.

    Configuration establishes what is available. Observed data and
    analytical evidence establish what is useful. This class never
    executes Cortex; it only authorizes downstream capabilities.
    """

    @staticmethod
    def _looks_textual(column) -> tuple[bool, str]:
        evidence = TextFieldProfiler.inspect(column)
        return evidence.is_text, evidence.reason

    @classmethod
    def assess(cls, state) -> CortexCapabilityAssessment:
        config = getattr(state, "ai_config", None) or {}

        def flag(name: str, default: bool = True) -> bool:
            if isinstance(config, dict):
                return bool(config.get(name, default))
            return bool(getattr(config, name, default))

        available_flags = {
            "sentiment": flag("sentiment"),
            "classification": flag("classification"),
            "translation": flag("translation"),
            "executive_insights": flag("executive_insights"),
            "cortex_analyst": flag("cortex_analyst"),
        }

        text_columns: list[str] = []
        narrative_columns: list[str] = []
        classification_columns: list[str] = []
        sentiment_columns: list[str] = []
        text_evidence: list[str] = []

        if state.source_profile is not None:
            for table in state.source_profile.tables:
                for column in table.columns:
                    evidence = TextFieldProfiler.inspect(column)
                    if not evidence.is_text:
                        continue
                    qualified = f"{table.name}.{column.name}"
                    text_columns.append(qualified)
                    text_evidence.append(f"{qualified}: {evidence.reason}")
                    if evidence.is_narrative:
                        narrative_columns.append(qualified)
                        classification_columns.append(qualified)
                        sentiment_columns.append(qualified)

        # Natural-language shape—not the column name or a hardcoded domain
        # vocabulary—drives both classification and sentiment use cases.
        # Short text dimensions remain available to regular categorical KPIs.
        classification_needed = bool(classification_columns)
        sentiment_needed = bool(sentiment_columns)

        def reason_for(kind: str, columns: list[str]) -> str:
            if columns:
                return f"Observed narrative fields support {kind}: {', '.join(list(dict.fromkeys(columns))[:5])}"
            return f"No narrative text fields were detected from sampled value structure for {kind}."

        decisions = [
            CortexCapabilityDecision(
                capability=CortexCapability.AI_COMPLETE,
                available=True,
                needed=available_flags["executive_insights"] or bool(text_columns),
                reason=("Executive narrative/text reasoning is enabled and/or text evidence exists." if available_flags["executive_insights"] or text_columns else "No enabled generative text use case was observed."),
                confidence=0.92,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.AI_CLASSIFY,
                available=available_flags["classification"],
                needed=available_flags["classification"] and classification_needed,
                reason=reason_for("classification", classification_columns),
                confidence=0.93 if classification_needed else 0.88,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.SENTIMENT,
                available=available_flags["sentiment"],
                needed=available_flags["sentiment"] and sentiment_needed,
                reason=reason_for("sentiment analysis", sentiment_columns),
                confidence=0.9 if sentiment_needed else 0.82,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.TRANSLATION,
                available=available_flags["translation"],
                # Translation is user-intent driven; do not translate every
                # narrative field automatically just because the function is available.
                needed=False,
                reason="AI_TRANSLATE is available for explicit translation requests when a target language is provided.",
                confidence=0.85,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.TEXT_EXTRACTION,
                available=bool(text_columns),
                needed=False,
                reason="Available for unstructured text when a concrete extraction objective is established.",
                confidence=0.75,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.SUMMARIZATION,
                available=bool(text_columns),
                needed=False,
                reason="Available for long-form text when summarization is analytically useful.",
                confidence=0.75,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.MODEL_REASONING,
                available=True,
                needed=state.source_profile is not None,
                reason="Model/entity reasoning is part of autonomous analytical modeling.",
                confidence=0.98,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.EXECUTIVE_INSIGHTS,
                available=available_flags["executive_insights"],
                needed=available_flags["executive_insights"],
                reason="Configured executive insight generation is available after analytics execute.",
                confidence=0.9,
            ),
            CortexCapabilityDecision(
                capability=CortexCapability.CORTEX_ANALYST,
                available=available_flags["cortex_analyst"],
                needed=False,
                reason="Reserved for conversational semantic analytics where explicitly required.",
                confidence=0.75,
            ),
        ]
        return CortexCapabilityAssessment(decisions=decisions)
