"""Configuration loading: config/models.yaml (shared) + config/tenants/*.yaml (per company).

``${VAR}`` and ``${VAR:-default}`` in YAML values are expanded from the environment, so
URLs and key *names* live in config while secret *values* stay in the environment.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_ENV = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _expand(value):
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_yaml(path: Path) -> dict:
    return _expand(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


@dataclass
class Thresholds:
    scope_in: float = 0.30        # KB similarity above which a question is clearly in scope
    scope_out: float = 0.12       # below this (and no allowed topic) it is out of scope
    cache_direct: float = 0.92    # cache similarity for a direct hit
    cache_near: float = 0.80      # cache similarity for a near hit (hint for the small model)
    min_retrieval: float = 0.20   # small-model answers need retrieval at least this strong
    min_support: float = 0.5      # share of answer words that must appear in cited chunks


@dataclass
class TenantConfig:
    tenant_id: str
    company_name: str
    bot_key: str
    knowledge_dir: str
    industry: str = "general"
    persona: str = "Be friendly, accurate and concise."
    greeting: str = "Hi! How can I help you today?"
    suggestions: list[str] = field(default_factory=list)
    allowed_domains: list[str] = field(default_factory=list)
    allowed_topics: list[str] = field(default_factory=list)
    blocked_topics: list[str] = field(default_factory=list)
    non_cacheable_patterns: list[str] = field(default_factory=list)
    complex_patterns: list[str] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)
    tiers: dict[str, list[str]] = field(default_factory=dict)
    writeback: dict = field(default_factory=lambda: {"enabled": True, "require_approval": False,
                                                     "ttl_days": 30})
    messages: dict = field(default_factory=dict)
    handoff: dict = field(default_factory=dict)
    faqs: list[dict] = field(default_factory=list)
    rate_limit_per_minute: int = 30
    max_message_chars: int = 1000

    def message(self, key: str) -> str:
        defaults = {
            "out_of_scope": f"Sorry, I can only help with questions about {self.company_name}. "
                            "Is there something about our products or services I can help with?",
            "blocked": "Sorry, I can't help with that request.",
            "handoff": "I couldn't find that in our documentation. I've passed your question to "
                       "our support team so a person can follow up.",
            "smalltalk_thanks": "You're welcome! Anything else I can help with?",
        }
        return self.messages.get(key) or defaults.get(key, "")


def load_tenant(path: Path, default_thresholds: dict, default_tiers: dict) -> TenantConfig:
    raw = load_yaml(path)
    th = {**default_thresholds, **(raw.pop("thresholds", None) or {})}
    tiers = {**default_tiers, **(raw.pop("tiers", None) or {})}
    known = set(TenantConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    return TenantConfig(thresholds=Thresholds(**th), tiers=tiers, **raw)


@dataclass
class AppConfig:
    root: Path
    embedder: dict
    providers: dict
    tiers: dict
    thresholds: dict
    tenants: list[TenantConfig]
    data_dir: Path


def load_app_config(root: Path | None = None) -> AppConfig:
    root = Path(root or os.environ.get("CHATBOT_ROOT", Path(__file__).resolve().parent.parent))
    models = load_yaml(root / "config" / "models.yaml")
    embedder = models.get("embedder", {"type": "hashing"})
    thresholds = {**(embedder.get("thresholds") or {})}
    tiers = models.get("tiers", {"small": ["extractive"], "large": ["extractive"]})
    tenants = [load_tenant(p, thresholds, tiers)
               for p in sorted((root / "config" / "tenants").glob("*.yaml"))]
    data_dir = Path(os.environ.get("CHATBOT_DATA_DIR", root / "data"))
    return AppConfig(root, embedder, models.get("providers", {}), tiers, thresholds, tenants,
                     data_dir)
