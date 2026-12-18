"""Builds providers from config and runs model tiers with fallbacks and circuit breakers."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .base import AnswerRequest, Draft, Provider, ProviderError
from .extractive import ExtractiveProvider
from .openai_compat import OpenAICompatProvider

log = logging.getLogger(__name__)


def build_provider(name: str, cfg: dict) -> Provider:
    kind = cfg.get("type")
    if kind == "extractive":
        return ExtractiveProvider(name=name, min_overlap=float(cfg.get("min_overlap", 0.55)))
    if kind == "openai_compatible":
        return OpenAICompatProvider(
            name=name, base_url=cfg["base_url"], model=cfg["model"],
            api_key_env=cfg.get("api_key_env"), timeout=float(cfg.get("timeout", 30)),
            max_tokens=int(cfg.get("max_tokens", 400)),
            temperature=float(cfg.get("temperature", 0.1)), extra_body=cfg.get("extra_body"),
        )
    if kind == "gguf":
        from .gguf import GGUFProvider
        return GGUFProvider(
            name=name, model_path=cfg["model_path"], n_ctx=int(cfg.get("n_ctx", 8192)),
            n_gpu_layers=int(cfg.get("n_gpu_layers", -1)), n_threads=cfg.get("n_threads"),
            chat_format=cfg.get("chat_format"), max_tokens=int(cfg.get("max_tokens", 400)),
            temperature=float(cfg.get("temperature", 0.1)), preload=bool(cfg.get("preload", False)),
        )
    raise ValueError(f"provider {name!r}: unknown type {kind!r}")


@dataclass
class Breaker:
    failures: int = 0
    open_until: float = 0.0
    threshold: int = 3
    cooldown: float = 30.0

    def available(self) -> bool:
        return time.monotonic() >= self.open_until

    def record(self, ok: bool) -> None:
        if ok:
            self.failures = 0
            return
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.monotonic() + self.cooldown
            self.failures = 0


@dataclass
class TierResult:
    draft: Draft | None
    errors: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.draft is not None


class ProviderPool:
    """Holds every configured provider (shared by all tenants) plus a breaker per provider."""

    def __init__(self, providers: dict[str, Provider]):
        self.providers = providers
        self.breakers = {n: Breaker() for n in providers}

    @classmethod
    def from_config(cls, cfg: dict) -> "ProviderPool":
        return cls({n: build_provider(n, c) for n, c in (cfg or {}).items()})

    def register(self, provider: Provider) -> None:
        self.providers[provider.name] = provider
        self.breakers[provider.name] = Breaker()

    def _run(self, names: list[str], fn):
        errors: list[str] = []
        for name in names:
            prov = self.providers.get(name)
            if prov is None:
                errors.append(f"{name}: not configured")
                continue
            breaker = self.breakers[name]
            if not breaker.available():
                errors.append(f"{name}: circuit open")
                continue
            try:
                out = fn(prov)
                breaker.record(True)
                return out, errors
            except (ProviderError, OSError) as exc:
                log.warning("provider %s failed: %s", name, exc)
                breaker.record(False)
                errors.append(str(exc))
        return None, errors

    def answer(self, names: list[str], req: AnswerRequest) -> TierResult:
        draft, errors = self._run(names, lambda p: p.answer(req))
        return TierResult(draft, errors)

    def rewrite(self, names: list[str], history, question: str) -> str:
        out, _ = self._run(names, lambda p: p.rewrite(history, question))
        return out or question
