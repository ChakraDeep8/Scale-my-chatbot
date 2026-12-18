"""Per-tenant knowledge base: ingestion (chunk -> embed -> index) and hybrid retrieval."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .embeddings import Embedder
from .text import tokens, words
from .vectorstore import VectorIndex

SUPPORTED = {".md", ".txt", ".markdown"}


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    source: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    vector_score: float
    score: float  # fused ranking score


def chunk_document(doc_id: str, text: str, source: str, max_words: int = 140,
                   overlap_words: int = 25) -> list[Chunk]:
    """Heading-aware chunking: split on markdown headings, then pack paragraphs."""
    sections: list[tuple[str, str]] = []
    title, buf = Path(doc_id).stem.replace("-", " ").title(), []
    for line in text.splitlines():
        m = re.match(r"^\s*#{1,6}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    for sec_title, body in sections:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        cur: list[str] = []
        for para in paras:
            if cur and len(" ".join(cur).split()) + len(para.split()) > max_words:
                chunks.append(_mk(doc_id, len(chunks), sec_title, source, cur))
                tail = " ".join(cur).split()[-overlap_words:]
                cur = [" ".join(tail)] if overlap_words else []
            cur.append(para)
        if cur:
            chunks.append(_mk(doc_id, len(chunks), sec_title, source, cur))
    return chunks


def _mk(doc_id: str, n: int, title: str, source: str, parts: list[str]) -> Chunk:
    return Chunk(id=f"{doc_id}#{n}", doc_id=doc_id, title=title, source=source,
                 text="\n\n".join(parts))


class BM25:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: dict[str, Counter[str]] = {}
        self.df: Counter[str] = Counter()
        self.avgdl = 0.0

    def rebuild(self, chunks: dict[str, Chunk]) -> None:
        self.docs = {cid: Counter(tokens(f"{c.title} {c.text}")) for cid, c in chunks.items()}
        self.df = Counter(t for tf in self.docs.values() for t in tf)
        self.avgdl = (sum(sum(tf.values()) for tf in self.docs.values()) / len(self.docs)
                      if self.docs else 0.0)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = set(tokens(query))
        n = len(self.docs)
        scores: dict[str, float] = {}
        for cid, tf in self.docs.items():
            dl = sum(tf.values())
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                f = tf[t]
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if s > 0:
                scores[cid] = s
        return sorted(scores.items(), key=lambda kv: -kv[1])[:k]


class KnowledgeBase:
    def __init__(self, tenant_id: str, embedder: Embedder, data_dir: Path):
        self.tenant_id = tenant_id
        self.embedder = embedder
        self.dir = data_dir / tenant_id
        self.chunks: dict[str, Chunk] = {}
        self.doc_hashes: dict[str, str] = {}
        self.index = VectorIndex(embedder.dim)
        self.bm25 = BM25()
        self._load()

    # ---------- persistence ----------
    def _meta_path(self) -> Path:
        return self.dir / "kb.json"

    def _load(self) -> None:
        meta = self._meta_path()
        if not meta.exists():
            return
        data = json.loads(meta.read_text())
        if data.get("embedder") != self.embedder.name:
            return  # embedder changed: force a full re-index
        self.chunks = {c["id"]: Chunk(**c) for c in data["chunks"]}
        self.doc_hashes = data["doc_hashes"]
        self.index = VectorIndex.load(self.dir / "kb_vectors", self.embedder.dim)
        if len(self.index) != len(self.chunks):
            self.chunks, self.doc_hashes, self.index = {}, {}, VectorIndex(self.embedder.dim)
        self.bm25.rebuild(self.chunks)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._meta_path().write_text(json.dumps({
            "embedder": self.embedder.name,
            "doc_hashes": self.doc_hashes,
            "chunks": [asdict(c) for c in self.chunks.values()],
        }))
        self.index.save(self.dir / "kb_vectors")

    # ---------- ingestion ----------
    def upsert_document(self, doc_id: str, text: str, source: str) -> bool:
        """Returns True when the document is new or changed."""
        digest = hashlib.sha256(text.encode()).hexdigest()
        if self.doc_hashes.get(doc_id) == digest:
            return False
        self.remove_document(doc_id)
        new = chunk_document(doc_id, text, source)
        if new:
            vecs = self.embedder.embed([f"{c.title}\n{c.text}" for c in new])
            self.index.upsert([c.id for c in new], vecs)
            self.chunks.update({c.id: c for c in new})
        self.doc_hashes[doc_id] = digest
        return True

    def remove_document(self, doc_id: str) -> None:
        old = [cid for cid, c in self.chunks.items() if c.doc_id == doc_id]
        self.index.delete(old)
        for cid in old:
            del self.chunks[cid]
        self.doc_hashes.pop(doc_id, None)

    def sync_directory(self, root: Path) -> list[str]:
        """Ingest every supported file under root; returns ids of changed/removed docs."""
        changed: list[str] = []
        seen: set[str] = set()
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED:
                    doc_id = path.relative_to(root).as_posix()
                    seen.add(doc_id)
                    if self.upsert_document(doc_id, path.read_text(encoding="utf-8"), doc_id):
                        changed.append(doc_id)
        for doc_id in list(self.doc_hashes):
            if doc_id not in seen:
                self.remove_document(doc_id)
                changed.append(doc_id)
        if changed:
            self.bm25.rebuild(self.chunks)
            self.save()
        return changed

    # ---------- retrieval ----------
    def search(self, query: str, q_vec: np.ndarray, k: int = 8, rrf_k: int = 60) -> list[Hit]:
        """Hybrid search: vector + BM25 fused with reciprocal rank fusion."""
        vec_hits = self.index.search(q_vec, k=max(k * 2, 10))
        kw_hits = self.bm25.search(query, k=max(k * 2, 10))
        vscore = dict(vec_hits)
        fused: dict[str, float] = {}
        for rank, (cid, _) in enumerate(vec_hits):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
        for rank, (cid, _) in enumerate(kw_hits):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
        # lightweight rerank: boost chunks whose title shares words with the query
        qwords = set(words(query))
        for cid in fused:
            if qwords & set(words(self.chunks[cid].title)):
                fused[cid] *= 1.15
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        out = []
        for cid, score in ranked:
            v = vscore.get(cid)
            if v is None:
                v = float(self.index.vecs[self.index._pos[cid]] @ q_vec)
            out.append(Hit(self.chunks[cid], v, score))
        return out

    def max_similarity(self, q_vec: np.ndarray) -> float:
        top = self.index.search(q_vec, k=1)
        return top[0][1] if top else 0.0
