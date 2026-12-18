"""Run GGUF model files in-process with llama.cpp (``llama-cpp-python``).

No separate model server: point ``model_path`` at a ``.gguf`` file (for example one in
D:\\backup\\models) and the model is loaded the first time it is needed. Use this on a single
PC or server; for several app replicas sharing one GPU, run ``llama-server`` instead and use the
``openai_compatible`` provider.

Install the optional dependency on the machine that runs the models:
    pip install -r requirements-gguf.txt
GPU builds need the CUDA/Metal/Vulkan variant of llama-cpp-python; see its documentation.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .base import ChatModelProvider, ProviderError

_MISSING = ("llama-cpp-python is not installed. Install it on the machine that runs the models: "
            "pip install -r requirements-gguf.txt")


def _load_llama(path: Path, **kwargs):
    try:
        from llama_cpp import Llama
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ProviderError(_MISSING) from exc
    if not path.is_file():
        raise ProviderError(f"GGUF file not found: {path}")
    if path.suffix.lower() != ".gguf":
        raise ProviderError(f"not a .gguf file: {path}")
    try:
        return Llama(model_path=str(path), verbose=False, **kwargs)
    except Exception as exc:  # llama.cpp raises ValueError/RuntimeError on bad files or OOM
        raise ProviderError(f"could not load {path.name}: {exc}") from exc


class GGUFProvider(ChatModelProvider):
    """Chat model from a local GGUF file. The chat template stored in the file is used
    unless ``chat_format`` is given."""

    def __init__(self, name: str, model_path: str, n_ctx: int = 8192, n_gpu_layers: int = -1,
                 n_threads: int | None = None, chat_format: str | None = None,
                 max_tokens: int = 400, temperature: float = 0.1, preload: bool = False):
        super().__init__(name, max_tokens, temperature)
        self.path = Path(model_path)
        self.kwargs = {"n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers}
        if n_threads:
            self.kwargs["n_threads"] = n_threads
        if chat_format:
            self.kwargs["chat_format"] = chat_format
        self._llm = None
        self._lock = threading.Lock()  # one llama.cpp context is not safe for concurrent calls
        if preload:
            self._model()

    def _model(self):
        if self._llm is None:
            self._llm = _load_llama(self.path, **self.kwargs)
        return self._llm

    def generate(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        with self._lock:
            llm = self._model()
            try:
                out = llm.create_chat_completion(messages=messages, max_tokens=max_tokens,
                                                 temperature=temperature)
            except Exception as exc:
                raise ProviderError(f"{self.name}: generation failed: {exc}") from exc
        return out["choices"][0]["message"]["content"] or ""


class GGUFEmbedder:
    """Embedding model from a local GGUF file (bge, e5, nomic-embed, gte...)."""

    def __init__(self, model_path: str, dim: int | None = None, n_ctx: int = 2048,
                 n_gpu_layers: int = -1):
        self.path = Path(model_path)
        self.name = f"gguf:{self.path.name}"
        self.kwargs = {"n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers, "embedding": True}
        self._llm = None
        self._lock = threading.Lock()
        self.dim = dim or self._model().n_embd()

    def _model(self):
        if self._llm is None:
            self._llm = _load_llama(self.path, **self.kwargs)
        return self._llm

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            vecs = self._model().embed(texts)
        m = np.array(vecs, dtype=np.float32)
        if m.ndim == 3:  # some models return per-token vectors: mean-pool them
            m = m.mean(axis=1)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (m / norms).astype(np.float32)
