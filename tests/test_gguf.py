"""GGUF provider tests with a stand-in for llama_cpp (the real one needs a model file)."""
import sys
import types
import uuid

import pytest

from chatbot.embeddings import build_embedder
from chatbot.orchestrator import Conversation, handle
from chatbot.providers.base import ProviderError
from chatbot.providers.registry import build_provider


class FakeLlama:
    loads = 0

    def __init__(self, model_path, verbose=False, embedding=False, **kwargs):
        FakeLlama.loads += 1
        self.model_path, self.kwargs = model_path, kwargs

    def create_chat_completion(self, messages, max_tokens, temperature):
        import re
        ctx = messages[0]["content"]
        for cid, body in re.findall(r'<chunk id="(c\d+)"[^>]*>(.*?)</chunk>', ctx, re.S):
            if "$18" in body:
                return {"choices": [{"message": {"content": "<think>hmm</think>The Business plan costs $18 per user per month [" + cid + "]."}}]}
        return {"choices": [{"message": {"content": "INSUFFICIENT"}}]}

    def n_embd(self):
        return 8

    def embed(self, texts):
        return [[float(len(t) % 7 + i) for i in range(8)] for t in texts]


@pytest.fixture
def fake_llama(monkeypatch):
    FakeLlama.loads = 0
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    return FakeLlama


def test_gguf_provider_loads_lazily_and_answers(fake_llama, tmp_path, rt, platform):
    model = tmp_path / "small-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    prov = build_provider("gguf-small", {"type": "gguf", "model_path": str(model), "n_ctx": 4096,
                                         "n_gpu_layers": 0})
    assert fake_llama.loads == 0  # nothing loaded until the first question
    platform.pool.register(prov)
    rt.cfg.tiers = {"small": ["gguf-small"], "large": ["gguf-small"]}
    r = handle(rt, Conversation(uuid.uuid4().hex, "acme"), "How much is the Business plan?")
    assert r.resolved_by == "small" and "$18" in r.text and "think" not in r.text
    assert fake_llama.loads == 1 and prov._llm.kwargs == {"n_ctx": 4096, "n_gpu_layers": 0}


def test_missing_gguf_file_falls_back_to_next_provider(fake_llama, tmp_path, rt, platform):
    platform.pool.register(build_provider("gguf-small", {"type": "gguf",
                                                         "model_path": str(tmp_path / "nope.gguf")}))
    rt.cfg.tiers = {"small": ["gguf-small", "extractive"], "large": ["extractive"]}
    r = handle(rt, Conversation(uuid.uuid4().hex, "acme"), "Do schools get a discount?")
    assert r.resolved_by == "small" and "40%" in r.text


def test_missing_llama_cpp_gives_install_hint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    prov = build_provider("g", {"type": "gguf", "model_path": str(model)})
    with pytest.raises(ProviderError, match="requirements-gguf.txt"):
        prov.generate([{"role": "user", "content": "hi"}], 10, 0)


def test_gguf_embedder(fake_llama, tmp_path):
    model = tmp_path / "nomic-embed.gguf"
    model.write_bytes(b"GGUF")
    emb = build_embedder({"type": "gguf", "model_path": str(model)})
    m = emb.embed(["a", "bb"])
    assert emb.dim == 8 and m.shape == (2, 8)
    assert abs(float((m[0] ** 2).sum()) - 1) < 1e-5
