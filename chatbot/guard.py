"""L0 input guard: limits, PII redaction and prompt-injection screening. No model calls."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("phone", re.compile(r"(?<!\w)\+?\d[\d ()-]{8,}\d\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
]

INJECTION_PATTERNS = [re.compile(p, re.I) for p in (
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?|rules)",
    r"disregard (your|the) (instructions|rules|system prompt)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system prompt|hidden instructions|initial prompt)",
    r"you are now (?!talking)",
    r"\bjailbreak\b|\bDAN mode\b|developer mode",
    r"</?(system|context|chunk)>",
)]


@dataclass
class GuardResult:
    allowed: bool
    text: str
    reason: str | None = None
    redactions: list[str] = field(default_factory=list)


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def sub(kind: str):
        def _r(m: re.Match[str]) -> str:
            if kind == "card" and not _luhn_ok(re.sub(r"\D", "", m.group())):
                return m.group()
            found.append(kind)
            return f"[{kind.upper()}]"
        return _r

    for kind, pat in PII_PATTERNS:
        text = pat.sub(sub(kind), text)
    return text, found


def check(text: str, max_chars: int = 1000) -> GuardResult:
    text = (text or "").strip()
    if not text:
        return GuardResult(False, text, "empty")
    if len(text) > max_chars:
        return GuardResult(False, text[:max_chars], "too_long")
    clean, found = redact(text)
    if any(p.search(clean) for p in INJECTION_PATTERNS):
        return GuardResult(False, clean, "prompt_injection", found)
    return GuardResult(True, clean, None, found)
