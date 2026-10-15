"""Presentation-only response normalization for conversational UI."""
from __future__ import annotations

import json
import re
from typing import Any


def normalize_markdown_response(value: Any) -> str:
    """Normalize common JSON/escaped-newline model output without altering data."""
    if value is None:
        return ""
    content = str(value).strip()
    # Models sometimes return a JSON-encoded string with quotes around Markdown.
    if len(content) >= 2 and content[0] == content[-1] == '"':
        try:
            decoded = json.loads(content)
            if isinstance(decoded, str):
                content = decoded.strip()
        except (ValueError, TypeError):
            content = content[1:-1]
    content = content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    content = content.replace("\\t", "  ")
    # Strip a single wrapping fence when the model accidentally fenced the full answer.
    fenced = re.fullmatch(r"```(?:markdown|md|text)?\s*\n(.*?)\n```", content, flags=re.I | re.S)
    if fenced:
        content = fenced.group(1).strip()
    return content


def natural_chart_title(question: Any) -> str:
    """Turn a chart request into a concise title without assuming a business domain."""
    text = str(question or "").strip()
    text = re.sub(r"^\s*(?:please\s+)?(?:i\s+need|need|show\s+me|show|create|make|build|plot|chart|display|give\s+me|tell\s+me|can\s+you\s+show|what\s+is)\s+", "", text, flags=re.I)
    text = text.strip(" .?!:;\t\n")
    # Common request form: "product and its average unit price" ->
    # "Average Unit Price by Product". This is linguistic formatting, not a
    # fixed metric or domain-specific rule.
    match = re.fullmatch(r"(.+?)\s+(?:and its|with its)\s+(.+)", text, flags=re.I)
    if match:
        dimension = match.group(1).strip(" .?!")
        measure = match.group(2).strip(" .?!")
        text = f"{measure} by {dimension}"
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "Analysis"
    return text[:1].upper() + text[1:]
