from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class TextFieldEvidence:
    """Observed evidence that a profiled column contains narrative text."""

    is_text: bool
    is_narrative: bool
    sample_count: int
    average_characters: float
    average_words: float
    multiword_ratio: float
    reason: str


class TextFieldProfiler:
    """Detect free-form text from observed values, not column/table names.

    Short categorical values (status, channel, type, etc.) are still text, but
    are not narrative targets. The thresholds are intentionally data-driven and
    generic; callers may tune them for a deployment without adding domain rules.
    """

    TEXT_TYPE_TOKENS = ("CHAR", "TEXT", "STRING", "VARCHAR", "OBJECT", "STR")

    @classmethod
    def inspect(cls, column) -> TextFieldEvidence:
        dtype = str(getattr(column, "data_type", "") or "").upper()
        values = [
            str(value).strip()
            for value in (getattr(column, "sample_values", None) or [])
            if value is not None and str(value).strip()
        ]
        is_text_dtype = any(token in dtype for token in cls.TEXT_TYPE_TOKENS)
        nonnumeric_ratio = (
            sum(1 for value in values if not cls._is_numeric(value)) / len(values)
            if values else 0.0
        )
        is_text = is_text_dtype or (bool(values) and nonnumeric_ratio >= 0.8)

        if not values:
            return TextFieldEvidence(
                is_text=is_text,
                is_narrative=False,
                sample_count=0,
                average_characters=0.0,
                average_words=0.0,
                multiword_ratio=0.0,
                reason="No non-empty sample values available",
            )

        char_lengths = [len(value) for value in values]
        word_lengths = [len(value.split()) for value in values]
        average_characters = sum(char_lengths) / len(char_lengths)
        average_words = sum(word_lengths) / len(word_lengths)
        multiword_ratio = sum(1 for count in word_lengths if count >= 4) / len(word_lengths)

        # Require both meaningful length and sentence-like word structure. A
        # single long identifier does not pass just because it has many chars.
        is_narrative = bool(
            is_text
            and average_characters >= 24
            and average_words >= 4.0
            and multiword_ratio >= 0.6
        )
        if is_narrative:
            reason = (
                "Observed samples look like natural-language prose "
                f"(mean_chars={average_characters:.1f}, mean_words={average_words:.1f}, "
                f"multiword_ratio={multiword_ratio:.2f})"
            )
        elif is_text:
            reason = (
                "Text-like values do not meet the generic narrative threshold "
                f"(mean_chars={average_characters:.1f}, mean_words={average_words:.1f}, "
                f"multiword_ratio={multiword_ratio:.2f})"
            )
        else:
            reason = "Samples are not predominantly text values"

        return TextFieldEvidence(
            is_text=is_text,
            is_narrative=is_narrative,
            sample_count=len(values),
            average_characters=round(average_characters, 3),
            average_words=round(average_words, 3),
            multiword_ratio=round(multiword_ratio, 4),
            reason=reason,
        )

    @staticmethod
    def _is_numeric(value: str) -> bool:
        try:
            float(value.replace(",", "").strip())
            return True
        except (TypeError, ValueError):
            return False
