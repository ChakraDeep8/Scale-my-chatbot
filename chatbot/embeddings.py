"""Embedding backends.

* ``hashing``: dependency-free, deterministic, runs anywhere. Good enough for an MVP and
  tests; it captures word overlap, not deep meaning.
* ``openai_compatible``: any server exposing ``POST /embeddings`` (Ollama, llama.cpp
  ``llama-server --embedding``, vLLM, LM Studio, TEI, hosted APIs). Use a real embedding
  model (bge, e5, nomic-embed, gte...) in production and re-tune the thresholds.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from typing import Protocol

import httpx
import numpy as np

from .text import tokens


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Signed feature hashing of stemmed words, word bigrams and character 4-grams."""

    def __init__(self, dim: int = 1024):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    @lru_cache(maxsize=50_000)
    def _embed_one(self, text: str) -> tuple[float, ...]:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokens(text)
        feats: list[tuple[str, float]] = [(f"w:{t}", 1.0) for t in toks]
        feats += [(f"b:{a}_{b}", 0.6) for a, b in zip(toks, toks[1:])]
        for t in toks:
            padded = f"#{t}#"
            feats += [(f"c:{padded[i:i + 4]}", 0.25) for i in range(max(1, len(padded) - 3))]
        for feat, weight in feats:
            idx, sign = self._bucket(feat)
            vec[idx] += sign * weight
        return tuple(vec.tolist())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2(np.array([self._embed_one(t) for t in texts], dtype=np.float32))


class OpenAICompatEmbedder:
    def __init__(self, base_url: str, model: str, dim: int, api_key_env: str | None = None,
                 timeout: float = 30.0, batch_size: int = 64):
        self.name = f"openai-compat:{model}"
        self.dim = dim
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        headers = {}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            r = self.client.post(f"{self.base_url}/embeddings",
                                 json={"model": self.model, "input": batch}, headers=headers)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2(np.array(out, dtype=np.float32))


def build_embedder(cfg: dict) -> Embedder:
    kind = cfg.get("type", "hashing")
    if kind == "hashing":
        return HashingEmbedder(dim=int(cfg.get("dim", 1024)))
    if kind == "openai_compatible":
        return OpenAICompatEmbedder(base_url=cfg["base_url"], model=cfg["model"],
                                    dim=int(cfg["dim"]), api_key_env=cfg.get("api_key_env"),
                                    timeout=float(cfg.get("timeout", 30)))
    if kind == "gguf":
        from .providers.gguf import GGUFEmbedder
        return GGUFEmbedder(model_path=cfg["model_path"], dim=cfg.get("dim"),
                            n_ctx=int(cfg.get("n_ctx", 2048)),
                            n_gpu_layers=int(cfg.get("n_gpu_layers", -1)))
    raise ValueError(f"unknown embedder type: {kind}")
