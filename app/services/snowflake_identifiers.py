from __future__ import annotations

import hashlib
import re

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_MAX_IDENTIFIER_LENGTH = 255


def canonical_identifier(value: str, fallback: str = "OBJECT") -> str:
    """Convert an arbitrary logical name into a deterministic Snowflake identifier."""
    if not isinstance(value, str):
        raise ValueError(f"Snowflake identifier must be a string: {value}")
    text = value.strip()
    text = re.sub(r"[^A-Za-z0-9_$]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = fallback
    if text[0].isdigit():
        text = f"OBJECT_{text}"
    text = text.upper()
    if len(text) > _MAX_IDENTIFIER_LENGTH:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10].upper()
        text = f"{text[:_MAX_IDENTIFIER_LENGTH - 11]}_{digest}"
    if not _IDENTIFIER_PATTERN.fullmatch(text):
        raise ValueError(f"Unable to create Snowflake identifier: {value}")
    return text


def physical_mart_name(project_id: str, logical_name: str) -> str:
    project = canonical_identifier(project_id, "PROJECT")
    logical = canonical_identifier(logical_name, "OBJECT")
    return canonical_identifier(f"{project}_{logical}")
