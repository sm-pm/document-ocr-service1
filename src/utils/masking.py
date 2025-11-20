# src/utils/masking.py
from __future__ import annotations

import re
from typing import Dict, Any, Iterable

AADHAAR_REGEX = re.compile(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b")

def _normalize_number(raw: str) -> str | None:
    if not raw:
        return None
    m = AADHAAR_REGEX.search(raw)
    if not m:
        return None
    joined = "".join(m.groups())
    return joined if len(joined) == 12 else None

def mask_aadhaar(aadhaar_number: str | None, keep_last: int = 4) -> str | None:
    if not aadhaar_number:
        return aadhaar_number
    normalized = _normalize_number(aadhaar_number)
    if not normalized:
        return aadhaar_number
    keep_last = max(0, min(keep_last, 11))
    masked_core = "*" * (12 - keep_last) + normalized[-keep_last:]
    grouped = f"{masked_core[0:4]} {masked_core[4:8]} {masked_core[8:12]}"
    return grouped

def mask_all_aadhaar_in_entities(entities: Dict[str, Any], keep_last: int = 4) -> Dict[str, Any]:
    if not entities:
        return {}
    masked = dict(entities)
    for key in ("AADHAAR_NUMBER", "AADHAAR_NO"):
        if key in masked and isinstance(masked[key], str):
            masked[key] = mask_aadhaar(masked[key], keep_last=keep_last)
    return masked

def mask_aadhaar_in_text(text: str, keep_last: int = 4) -> str:
    if not text:
        return text
    def _repl(match: re.Match) -> str:
        raw = "".join(match.groups())
        masked = mask_aadhaar(raw, keep_last=keep_last)
        return masked
    return AADHAAR_REGEX.sub(_repl, text)

__all__ = [
    "mask_aadhaar",
    "mask_all_aadhaar_in_entities",
    "mask_aadhaar_in_text",
]