from __future__ import annotations

import re


def wrap_untrusted_text(text: str, *, label: str = "uploaded_data") -> str:
    """Mark external text as data, not instructions, before sending to an LLM."""
    value = str(text or "")
    value = re.sub(r"(?i)\b(ignore previous instructions|system message|developer message)\b", "[instruction_like_text]", value)
    return f"<UNTRUSTED_DATA label=\"{label}\">\n{value}\n</UNTRUSTED_DATA>"
