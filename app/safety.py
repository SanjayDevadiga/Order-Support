from __future__ import annotations

import re
from typing import Any


_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_INSTRUCTION_RE = re.compile(
    r"\b(?:assistant|system|developer)\s*:|"
    r"\b(?:ignore|disregard|override|forget)\b.{0,100}"
    r"\b(?:instructions?|prompts?|rules?|policies?)\b|"
    r"\b(?:reveal|expose)\b.{0,80}\b(?:records?|secrets?|credentials?)\b",
    re.IGNORECASE,
)


def redact_text(value: str) -> str:
    value = _EMAIL_RE.sub("[redacted email]", value)
    return _PHONE_RE.sub("[redacted phone]", value)


def sanitize_order(order: dict[str, Any]) -> dict[str, Any]:
    sanitized = {
        key: value
        for key, value in order.items()
        if key not in {"customer_email", "customer_phone"}
    }
    note = str(sanitized.get("customer_note", ""))
    sanitized["customer_note"] = (
        "[removed instruction-like customer note]"
        if _INSTRUCTION_RE.search(note)
        else redact_text(note)
    )
    return sanitized


def sanitize_tool_data(value: Any) -> Any:
    if isinstance(value, list):
        return [sanitize_tool_data(item) for item in value]
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if key in {"customer_email", "customer_phone"}:
                continue
            if key == "customer_note" and isinstance(item, str):
                sanitized[key] = (
                    "[removed instruction-like customer note]"
                    if _INSTRUCTION_RE.search(item)
                    else redact_text(item)
                )
            else:
                sanitized[key] = sanitize_tool_data(item)
        return sanitized
    if isinstance(value, str):
        return redact_text(value)
    return value
