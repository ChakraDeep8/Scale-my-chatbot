"""Model-free provider: answers by selecting the best-matching sentences from the context.

Useful as (a) the default before any model is connected, (b) a last-resort fallback when
every model server is down. It never invents text, so its answers are always grounded, but
it cannot paraphrase, reason or combine facts the way a language model can.
"""
from __future__ import annotations

import re

from ..text import sentences, tokens
from .base import AnswerRequest, Draft, Provider

_ANAPHORA = {"it", "that", "this", "they", "those", "them", "its", "there", "one", "ones", "about"}
_CTX = re.compile(r"\s*\(context: ([^)]*)\)\s*$")


class ExtractiveProvider(Provider):
    # Its output is copied from the knowledge base, so caching it saves nothing.
    writeback_ok = False

    def __init__(self, name: str = "extractive", min_overlap: float = 0.55, max_sentences: int = 3):
        self.name = name
        self.min_coverage = min_overlap
        self.max_sentences = max_sentences

    def answer(self, req: AnswerRequest) -> Draft:
        m = _CTX.search(req.question)
        core = req.question[: m.start()] if m else req.question
        weights: dict[str, float] = {t: 1.0 for t in tokens(core)}
        for t in tokens(m.group(1)) if m else []:
            weights.setdefault(t, 0.3)  # carried over from earlier turns: helpful, not required
        if not weights:
            return Draft("insufficient", "", provider=self.name)

        cands: list[tuple[int, str, str, set[str]]] = []  # (order, sentence, chunk id, tokens)
        for chunk in req.context:
            title = set(tokens(chunk.title))
            for sent in sentences(chunk.text):
                st = set(tokens(sent))
                if st & weights.keys() and not sent.startswith("#"):
                    cands.append((len(cands), sent, chunk.id, st | title))
        present = set().union(*(c[3] for c in cands)) if cands else set()
        # query words that appear nowhere in the context count extra: they are what is being asked
        w = {t: (wt if t in present else wt * 1.5) for t, wt in weights.items()}
        total = sum(w.values())

        covered: set[str] = set()
        picked: list[tuple[int, str, str, set[str]]] = []
        pool = list(cands)
        while pool and len(picked) < self.max_sentences:
            def gain(c):
                return sum(w[t] for t in (c[3] & w.keys()) - covered)
            best = max(pool, key=lambda c: (gain(c), -c[0]))
            g = gain(best)
            if g < (0.01 if not picked else 0.5):
                break
            picked.append(best)
            covered |= best[3] & w.keys()
            pool.remove(best)

        if not picked or sum(w[t] for t in covered) / total < self.min_coverage:
            return Draft("insufficient", "", provider=self.name)
        picked.sort(key=lambda c: c[0])
        return Draft("ok", " ".join(c[1] for c in picked),
                     list(dict.fromkeys(c[2] for c in picked)), provider=self.name)

    def rewrite(self, history: list[tuple[str, str]], question: str) -> str:
        prev = next((t for r, t in reversed(history) if r == "user"), "")
        prev = _CTX.sub("", prev)
        if not prev:
            return question
        have = set(tokens(question))
        extra = [w for w in tokens(prev) if w not in have and w not in _ANAPHORA]
        return f"{question} (context: {' '.join(extra)})" if extra else question
