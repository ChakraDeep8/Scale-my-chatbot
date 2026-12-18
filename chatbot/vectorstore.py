"""In-process vector index (exact cosine search with numpy).

One index per tenant namespace. The interface (upsert / delete / search / save / load) is
what a Qdrant, Milvus, pgvector or managed-service adapter would implement when a tenant
outgrows a single process.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.ids: list[str] = []
        self.vecs = np.zeros((0, dim), dtype=np.float32)
        self._pos: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.ids)

    def upsert(self, ids: list[str], vecs: np.ndarray) -> None:
        if not ids:
            return
        self.delete([i for i in ids if i in self._pos])
        self.ids.extend(ids)
        self.vecs = np.vstack([self.vecs, vecs.astype(np.float32)])
        self._reindex()

    def delete(self, ids: list[str]) -> None:
        drop = {self._pos[i] for i in ids if i in self._pos}
        if not drop:
            return
        keep = [p for p in range(len(self.ids)) if p not in drop]
        self.ids = [self.ids[p] for p in keep]
        self.vecs = self.vecs[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        self._reindex()

    def _reindex(self) -> None:
        self._pos = {i: p for p, i in enumerate(self.ids)}

    def search(self, q: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = self.vecs @ q.astype(np.float32)
        k = min(k, len(self.ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[p], float(scores[p])) for p in top]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path.with_suffix(".npy"), self.vecs)
        path.with_suffix(".ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, path: Path, dim: int) -> "VectorIndex":
        idx = cls(dim)
        vec_path, ids_path = path.with_suffix(".npy"), path.with_suffix(".ids.json")
        if vec_path.exists() and ids_path.exists():
            vecs = np.load(vec_path)
            if vecs.ndim == 2 and vecs.shape[1] == dim:
                idx.ids = json.loads(ids_path.read_text())
                idx.vecs = vecs.astype(np.float32)
                idx._reindex()
        return idx
