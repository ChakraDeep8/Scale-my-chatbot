"""The request cascade: guard -> rewrite -> scope gate -> cache -> small model -> large model -> human."""
from __future__ import annotations

import re
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import guard
from .cache import SemanticCache
from .config import TenantConfig
from .embeddings import Embedder
from .knowledge import Hit, KnowledgeBase
from .providers.base import AnswerRequest, ContextChunk, Draft
from .providers.registry import ProviderPool
from .text import normalize, tokens, words

GREETINGS = {"hi", "hello", "hey", "hiya", "good morning", "good afternoon", "good evening", "yo"}
THANKS = re.compile(r"^(thanks|thank you|thx|ty|cheers|great|ok|okay|cool|perfect)\b[\w\s!.]*$", re.I)
FOLLOWUP = re.compile(r"\b(it|that|this|they|those|them|its|what about|how about|and the|also|same)\b", re.I)


@dataclass
class Citation:
    id: str
    title: str
    source: str


@dataclass
class ChatResult:
    message_id: str
    text: str
    resolved_by: str  # guard | smalltalk | scope | cache | small | large | handoff
    citations: list[Citation] = field(default_factory=list)
    latency_ms: float = 0.0
    trace: list[str] = field(default_factory=list)
    standalone_question: str = ""
    cache_entry_id: str | None = None


@dataclass
class Conversation:
    id: str
    tenant_id: str
    history: deque = field(default_factory=lambda: deque(maxlen=12))  # (role, text)
    updated_at: float = field(default_factory=time.time)


class Analytics:
    def __init__(self, keep: int = 500):
        self.resolved = Counter()
        self.latency: dict[str, deque] = {}
        self.gaps = Counter()
        self.messages: deque = deque(maxlen=keep)
        self.feedback = Counter()

    def record(self, question: str, res: ChatResult) -> None:
        self.resolved[res.resolved_by] += 1
        self.latency.setdefault(res.resolved_by, deque(maxlen=1000)).append(res.latency_ms)
        if res.resolved_by == "handoff":
            self.gaps[normalize(question)] += 1
        self.messages.append({"message_id": res.message_id, "question": question,
                              "answer": res.text, "resolved_by": res.resolved_by,
                              "latency_ms": round(res.latency_ms, 1),
                              "cache_entry_id": res.cache_entry_id, "ts": time.time()})

    def find(self, message_id: str) -> dict | None:
        return next((m for m in self.messages if m["message_id"] == message_id), None)

    def summary(self) -> dict:
        total = sum(self.resolved.values())

        def pct(vals, p):
            s = sorted(vals)
            return round(s[min(len(s) - 1, int(p * len(s)))], 1) if s else None

        return {
            "total_messages": total,
            "resolved_by": dict(self.resolved),
            "share": {k: round(v / total, 3) for k, v in self.resolved.items()} if total else {},
            "latency_ms": {k: {"p50": pct(v, .5), "p95": pct(v, .95)} for k, v in self.latency.items()},
            "feedback": dict(self.feedback),
            "knowledge_gaps": self.gaps.most_common(20),
        }


class TenantRuntime:
    """Everything one company's bot needs, isolated from every other tenant."""

    def __init__(self, cfg: TenantConfig, embedder: Embedder, pool: ProviderPool,
                 data_dir: Path, root: Path):
        self.cfg = cfg
        self.embedder = embedder
        self.pool = pool
        self.root = root
        self.kb = KnowledgeBase(cfg.tenant_id, embedder, data_dir)
        th = cfg.thresholds
        self.cache = SemanticCache(cfg.tenant_id, embedder, data_dir, th.cache_direct, th.cache_near)
        self.analytics = Analytics()
        self._non_cacheable = [re.compile(p, re.I) for p in cfg.non_cacheable_patterns]
        self._complex = [re.compile(p, re.I) for p in cfg.complex_patterns]
        self._allowed = {t for topic in cfg.allowed_topics for t in tokens(topic)}
        self._blocked = [re.compile(rf"\b{re.escape(t)}\b", re.I) for t in cfg.blocked_topics]

    # ---------- knowledge ----------
    def reindex(self) -> dict:
        kdir = Path(self.cfg.knowledge_dir)
        if not kdir.is_absolute():
            kdir = self.root / kdir
        changed = self.kb.sync_directory(kdir)
        evicted = self.cache.invalidate_documents(changed) if changed else []
        for faq in self.cfg.faqs:  # curated FAQs from config are (re)seeded every time
            self.cache.add(faq["question"], faq["answer"], faq.get("sources", []),
                           origin="curated", entry_id=faq.get("id"))
        return {"changed_documents": changed, "evicted_cache_entries": evicted,
                "chunks": len(self.kb.chunks), "cache_entries": len(self.cache.entries)}

    # ---------- helpers ----------
    def cacheable(self, q: str) -> bool:
        return not any(p.search(q) for p in self._non_cacheable)

    def is_complex(self, q: str) -> bool:
        return any(p.search(q) for p in self._complex) or len(words(q)) > 40

    def scope(self, q: str, top_sim: float) -> str:
        th = self.cfg.thresholds
        if any(p.search(q) for p in self._blocked):
            return "out"
        if top_sim >= th.scope_in or (self._allowed & set(tokens(q))):
            return "in"
        if top_sim < th.scope_out:
            return "out"
        return "uncertain"

    def citations(self, ids: list[str]) -> list[Citation]:
        out: list[Citation] = []
        for cid in ids:
            if cid.startswith("faq:"):
                entry = self.cache.entries.get(cid[4:])
                ids_ = entry.source_chunk_ids if entry else []
            else:
                ids_ = [cid]
            for i in ids_:
                c = self.kb.chunks.get(i)
                if c and all(x.id != c.id for x in out):
                    out.append(Citation(c.id, c.title, c.source))
        return out

    def supported(self, draft: Draft, context: list[ContextChunk]) -> bool:
        """Grounding check: citations must exist and the answer's words must come from them."""
        ctx = {c.id: c for c in context}
        cited = [ctx[c] for c in draft.citations if c in ctx]
        if not cited:
            return False
        src = set(tokens(" ".join(f"{c.title} {c.text}" for c in cited)))
        ans = tokens(draft.text)
        if not ans:
            return False
        return sum(t in src for t in ans) / len(ans) >= self.cfg.thresholds.min_support


def _ctx(hits: list[Hit]) -> list[ContextChunk]:
    return [ContextChunk(h.chunk.id, h.chunk.title, h.chunk.text) for h in hits]


def handle(rt: TenantRuntime, conv: Conversation, message: str) -> ChatResult:
    t0 = time.perf_counter()
    cfg = rt.cfg
    mid = uuid.uuid4().hex[:16]
    trace: list[str] = []

    def done(text: str, by: str, cites: list[Citation] | None = None, q: str = "",
             entry: str | None = None, question_for_log: str | None = None) -> ChatResult:
        res = ChatResult(mid, text, by, cites or [], (time.perf_counter() - t0) * 1000, trace, q, entry)
        rt.analytics.record(question_for_log if question_for_log is not None else message, res)
        conv.history.append(("user", question_for_log if question_for_log is not None else message))
        conv.history.append(("assistant", text))
        conv.updated_at = time.time()
        return res

    # L0 guard
    g = guard.check(message, cfg.max_message_chars)
    if g.redactions:
        trace.append(f"guard: redacted {g.redactions}")
    if not g.allowed:
        trace.append(f"guard: blocked ({g.reason})")
        return done(cfg.message("blocked"), "guard", question_for_log=g.text)
    text = g.text

    # small talk fast path
    norm = normalize(text)
    if norm in GREETINGS:
        return done(cfg.greeting, "smalltalk", question_for_log=text)
    if THANKS.match(norm) and len(words(norm)) <= 5:
        return done(cfg.message("smalltalk_thanks"), "smalltalk", question_for_log=text)

    # follow-up rewrite (only when there is history and the message looks dependent on it)
    history = list(conv.history)
    standalone = text
    if history and (FOLLOWUP.search(text) or len(tokens(text)) <= 3):
        standalone = rt.pool.rewrite(cfg.tiers.get("small", []), history, text)
        trace.append(f"rewrite: {standalone!r}")

    # one embedding serves scope gate, cache and retrieval
    q_vec = rt.embedder.embed([standalone])[0]
    hits = rt.kb.search(standalone, q_vec, k=8)
    top_sim = max((h.vector_score for h in hits), default=0.0)

    # L1 scope gate
    scope = rt.scope(standalone, top_sim)
    trace.append(f"scope: {scope} (kb_sim={top_sim:.2f})")
    if scope == "out":
        return done(cfg.message("out_of_scope"), "scope", q=standalone, question_for_log=text)

    # L2 semantic cache
    cacheable = rt.cacheable(standalone)
    near = None
    if cacheable:
        look = rt.cache.lookup(standalone, q_vec)
        trace.append(f"cache: {look.band} ({look.score:.2f})")
        if look.band == "direct":
            e = look.entry
            return done(e.answer, "cache", rt.citations([f"faq:{e.id}"]), standalone, e.id, text)
        if look.band == "near":
            near = look.entry
    else:
        trace.append("cache: skipped (not cacheable)")

    faq_chunk = ([ContextChunk(f"faq:{near.id}", "FAQ", f"Q: {near.question}\nA: {near.answer}")]
                 if near else [])
    req = AnswerRequest(question=standalone, context=faq_chunk + _ctx(hits[:5]),
                        company=cfg.company_name, persona=cfg.persona,
                        history=history if standalone == text else [])

    # L3 small model
    if (hits or near) and not rt.is_complex(standalone):
        res = rt.pool.answer(cfg.tiers.get("small", []), req)
        if res.available:
            d = res.draft
            ok = (d.status == "ok" and rt.supported(d, req.context)
                  and (top_sim >= cfg.thresholds.min_retrieval or near is not None))
            trace.append(f"small[{d.provider}]: {d.status}, grounded={ok}")
            if ok:
                return done(d.text, "small", rt.citations(d.citations), standalone, None, text)
        else:
            trace.append(f"small: unavailable {res.errors}")
    elif not (hits or near):
        trace.append("small: skipped (no context)")
    else:
        trace.append("small: skipped (complex question)")

    # L4 large model
    if hits or near:
        req.context = faq_chunk + _ctx(hits[:8])
        res = rt.pool.answer(cfg.tiers.get("large", []), req)
        if res.available:
            d = res.draft
            ok = d.status == "ok" and rt.supported(d, req.context)
            trace.append(f"large[{d.provider}]: {d.status}, grounded={ok}")
            if ok:
                cites = rt.citations(d.citations)
                wb = cfg.writeback or {}
                prov = rt.pool.providers.get(d.provider)
                if (cacheable and wb.get("enabled", True) and cites
                        and getattr(prov, "writeback_ok", True)):
                    entry = rt.cache.add(standalone, d.text, [c.id for c in cites], origin="writeback",
                                         approved=not wb.get("require_approval", False),
                                         ttl_days=wb.get("ttl_days", 30))
                    trace.append(f"cache: write-back {entry.id} approved={entry.approved}")
                return done(d.text, "large", cites, standalone, None, text)
        else:
            trace.append(f"large: unavailable {res.errors}")

    # Uncertain scope and nothing grounded -> it was most likely off-topic after all.
    if scope == "uncertain":
        return done(cfg.message("out_of_scope"), "scope", q=standalone, question_for_log=text)

    # L5 human handoff
    return done(cfg.message("handoff"), "handoff", q=standalone, question_for_log=text)
