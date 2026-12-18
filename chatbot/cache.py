"""L2 semantic cache: exact-match map + vector search with three bands (direct / near / miss).

Entries remember which knowledge chunks they were built from so that a document change
evicts every answer that depended on it.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .embeddings import Embedder
from .text import normalize
from .vectorstore import VectorIndex


@dataclass
class CacheEntry:
    id: str
    question: str
    answer: str
    source_chunk_ids: list[str] = field(default_factory=list)
    origin: str = "curated"  # curated | mined | writeback
    approved: bool = True
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    hits: int = 0
    upvotes: int = 0
    downvotes: int = 0

    def live(self, now: float) -> bool:
        return self.approved and (self.expires_at is None or self.expires_at > now)


@dataclass
class CacheLookup:
    band: str  # direct | near | miss
    entry: CacheEntry | None = None
    score: float = 0.0


class SemanticCache:
    def __init__(self, tenant_id: str, embedder: Embedder, data_dir: Path,
                 direct: float = 0.92, near: float = 0.80, evict_downvotes: int = 3):
        self.tenant_id = tenant_id
        self.embedder = embedder
        self.path = data_dir / tenant_id / "cache.json"
        self.direct, self.near = direct, near
        self.evict_downvotes = evict_downvotes
        self.entries: dict[str, CacheEntry] = {}
        self.exact: dict[str, str] = {}
        self.index = VectorIndex(embedder.dim)
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        if self.path.exists():
            for raw in json.loads(self.path.read_text()):
                self._insert(CacheEntry(**raw), save=False)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(e) for e in self.entries.values()], indent=1))

    # ---------- write ----------
    def _insert(self, entry: CacheEntry, save: bool = True) -> CacheEntry:
        self.entries[entry.id] = entry
        self.exact[normalize(entry.question)] = entry.id
        self.index.upsert([entry.id], self.embedder.embed([entry.question]))
        if save:
            self.save()
        return entry

    def add(self, question: str, answer: str, source_chunk_ids: list[str] | None = None,
            origin: str = "curated", approved: bool = True, ttl_days: float | None = None,
            entry_id: str | None = None) -> CacheEntry:
        existing = self.exact.get(normalize(question))
        if existing and entry_id is None:
            entry_id = existing
        entry = CacheEntry(
            id=entry_id or uuid.uuid4().hex[:12], question=question, answer=answer,
            source_chunk_ids=list(source_chunk_ids or []), origin=origin, approved=approved,
            expires_at=time.time() + ttl_days * 86400 if ttl_days else None,
        )
        return self._insert(entry)

    def remove(self, entry_id: str, save: bool = True) -> bool:
        entry = self.entries.pop(entry_id, None)
        if not entry:
            return False
        key = normalize(entry.question)
        if self.exact.get(key) == entry_id:
            del self.exact[key]
        self.index.delete([entry_id])
        if save:
            self.save()
        return True

    def approve(self, entry_id: str) -> bool:
        if entry_id not in self.entries:
            return False
        self.entries[entry_id].approved = True
        self.save()
        return True

    def invalidate_documents(self, doc_ids: list[str]) -> list[str]:
        """Evict every non-curated entry built on chunks of the given documents."""
        docs = set(doc_ids)
        stale = [e.id for e in self.entries.values()
                 if e.origin != "curated" and any(c.split("#")[0] in docs for c in e.source_chunk_ids)]
        for eid in stale:
            self.remove(eid, save=False)
        if stale:
            self.save()
        return stale

    def vote(self, entry_id: str, up: bool) -> None:
        e = self.entries.get(entry_id)
        if not e:
            return
        if up:
            e.upvotes += 1
        else:
            e.downvotes += 1
            if e.origin != "curated" and e.downvotes >= self.evict_downvotes and e.downvotes > e.upvotes:
                self.remove(e.id, save=False)
        self.save()

    # ---------- read ----------
    def lookup(self, question: str, q_vec: np.ndarray) -> CacheLookup:
        now = time.time()
        eid = self.exact.get(normalize(question))
        if eid and self.entries[eid].live(now):
            return self._hit("direct", self.entries[eid], 1.0)
        for eid, score in self.index.search(q_vec, k=5):
            entry = self.entries[eid]
            if not entry.live(now):
                continue
            if score >= self.direct:
                return self._hit("direct", entry, score)
            if score >= self.near:
                return CacheLookup("near", entry, score)
            break
        return CacheLookup("miss")

    def _hit(self, band: str, entry: CacheEntry, score: float) -> CacheLookup:
        entry.hits += 1
        return CacheLookup(band, entry, score)
