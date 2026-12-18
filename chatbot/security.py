"""Session tokens (HMAC-signed), origin checks and per-tenant rate limiting."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from urllib.parse import urlparse


class TokenSigner:
    def __init__(self, secret: str | None = None, ttl_seconds: int = 4 * 3600):
        self.secret = (secret or secrets.token_hex(32)).encode()
        self.ttl = ttl_seconds

    def issue(self, tenant_id: str, conversation_id: str) -> str:
        body = json.dumps({"t": tenant_id, "c": conversation_id,
                           "exp": int(time.time()) + self.ttl}, separators=(",", ":")).encode()
        sig = hmac.new(self.secret, body, hashlib.sha256).digest()
        enc = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")  # noqa: E731
        return f"{enc(body)}.{enc(sig)}"

    def verify(self, token: str) -> dict | None:
        try:
            body_b64, sig_b64 = token.split(".")
            pad = lambda s: s + "=" * (-len(s) % 4)  # noqa: E731
            body = base64.urlsafe_b64decode(pad(body_b64))
            sig = base64.urlsafe_b64decode(pad(sig_b64))
        except (ValueError, TypeError):
            return None
        if not hmac.compare_digest(sig, hmac.new(self.secret, body, hashlib.sha256).digest()):
            return None
        data = json.loads(body)
        return data if data.get("exp", 0) >= time.time() else None


def origin_allowed(origin: str | None, allowed_domains: list[str]) -> bool:
    """Empty allowlist = allow all (development). Missing Origin = server-to-server call."""
    if not allowed_domains or not origin:
        return True
    host = (urlparse(origin).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in (d.lower() for d in allowed_domains))


class RateLimiter:
    """Token bucket per key. In-memory; swap for Redis when running several replicas."""

    def __init__(self):
        self.buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, per_minute: int) -> bool:
        now = time.monotonic()
        tokens, last = self.buckets.get(key, (float(per_minute), now))
        tokens = min(per_minute, tokens + (now - last) * per_minute / 60)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        return True


def admin_token() -> str | None:
    return os.environ.get("ADMIN_TOKEN") or None
