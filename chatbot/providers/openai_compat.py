"""Provider for any server that speaks the OpenAI-style ``/chat/completions`` API.

That covers the common ways to run your own models on a PC or server:
  * Ollama            base_url http://localhost:11434/v1
  * llama.cpp         llama-server -m model.gguf --port 8080   -> http://localhost:8080/v1
  * LM Studio         http://localhost:1234/v1
  * vLLM / TGI / SGLang (GPU servers)   http://host:8000/v1
and hosted APIs with a compatible endpoint. API keys are read from an environment variable
named in config; they are never stored in config files.
"""
from __future__ import annotations

import os

import httpx

from .base import ChatModelProvider, ProviderError


class OpenAICompatProvider(ChatModelProvider):
    def __init__(self, name: str, base_url: str, model: str, api_key_env: str | None = None,
                 timeout: float = 30.0, max_tokens: int = 400, temperature: float = 0.1,
                 extra_body: dict | None = None, transport: httpx.BaseTransport | None = None):
        super().__init__(name, max_tokens, temperature)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.extra_body = extra_body or {}
        self.client = httpx.Client(timeout=timeout, transport=transport)

    def generate(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        headers = {}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": False, **self.extra_body}
        try:
            r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise ProviderError(f"{self.name}: {exc}") from exc
