"""Small text utilities shared by every layer (no external NLP dependencies)."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a about above after again all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me more
    most my no nor not now of off on once only or other our ours out over own same she should so
    some such than that the their theirs them then there these they this those through to too
    under until up very was we were what when where which while who whom why will with would you
    your yours please tell know want like get one ones also""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip("?!. ")


def stem(word: str) -> str:
    if len(word) <= 4:
        return word
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    return [stem(w) for w in words(text) if not (drop_stop and w in STOPWORDS)]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]
