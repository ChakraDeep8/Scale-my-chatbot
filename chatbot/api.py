"""HTTP API: public widget endpoints + admin endpoints. Run with ``uvicorn chatbot.api:app``."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import AppConfig, load_app_config
from .embeddings import build_embedder
from .orchestrator import Conversation, TenantRuntime, handle
from .providers.registry import ProviderPool
from .security import RateLimiter, TokenSigner, admin_token, origin_allowed

log = logging.getLogger("chatbot")
STATIC = Path(__file__).parent / "static"


class Platform:
    """Holds all tenants, shared model pool and conversation state for one process."""

    def __init__(self, cfg: AppConfig, pool: ProviderPool | None = None,
                 session_secret: str | None = None):
        self.cfg = cfg
        self.embedder = build_embedder(cfg.embedder)
        self.pool = pool or ProviderPool.from_config(cfg.providers)
        self.tenants: dict[str, TenantRuntime] = {}
        self.by_key: dict[str, str] = {}
        for tc in cfg.tenants:
            rt = TenantRuntime(tc, self.embedder, self.pool, cfg.data_dir, cfg.root)
            rt.reindex()
            self.tenants[tc.tenant_id] = rt
            self.by_key[tc.bot_key] = tc.tenant_id
        secret = session_secret or os.environ.get("SESSION_SECRET")
        if not secret:
            log.warning("SESSION_SECRET not set: using a random one (sessions reset on restart)")
        self.signer = TokenSigner(secret)
        self.limiter = RateLimiter()
        self.conversations: dict[str, Conversation] = {}

    def conversation(self, tenant_id: str, cid: str) -> Conversation:
        conv = self.conversations.get(cid)
        if conv is None or conv.tenant_id != tenant_id:
            conv = Conversation(cid, tenant_id)
            self.conversations[cid] = conv
        if len(self.conversations) > 50_000:  # drop idle conversations (Redis in production)
            cutoff = time.time() - 3600
            for k in [k for k, c in self.conversations.items() if c.updated_at < cutoff]:
                del self.conversations[k]
        return conv


class SessionIn(BaseModel):
    bot_key: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class FeedbackIn(BaseModel):
    message_id: str
    rating: str = Field(pattern="^(up|down)$")
    comment: str | None = None


class HandoffIn(BaseModel):
    contact: str | None = None


class FaqIn(BaseModel):
    question: str
    answer: str
    sources: list[str] = []


def create_app(platform: Platform | None = None) -> FastAPI:
    app = FastAPI(title="Company-scoped chatbot", version="0.1.0")
    app.state.platform = platform
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Authorization", "Content-Type", "X-Admin-Token"])

    def plat() -> Platform:
        if app.state.platform is None:
            app.state.platform = Platform(load_app_config())
        return app.state.platform

    def session(request: Request, authorization: str = Header(default="")) -> tuple[TenantRuntime, Conversation]:
        p = plat()
        data = p.signer.verify(authorization.removeprefix("Bearer ").strip())
        if not data or data["t"] not in p.tenants:
            raise HTTPException(401, "invalid or expired session")
        rt = p.tenants[data["t"]]  # tenant comes from the signed token, never the request body
        if not origin_allowed(request.headers.get("origin"), rt.cfg.allowed_domains):
            raise HTTPException(403, "origin not allowed")
        ip = request.client.host if request.client else "?"
        if not p.limiter.allow(f"{rt.cfg.tenant_id}:{ip}", rt.cfg.rate_limit_per_minute):
            raise HTTPException(429, "too many messages, please slow down")
        return rt, p.conversation(rt.cfg.tenant_id, data["c"])

    def admin(tenant_id: str, x_admin_token: str = Header(default="")) -> TenantRuntime:
        expected = admin_token()
        if not expected or not hmac.compare_digest(x_admin_token, expected):
            raise HTTPException(401, "admin token required (set ADMIN_TOKEN)")
        rt = plat().tenants.get(tenant_id)
        if not rt:
            raise HTTPException(404, "unknown tenant")
        return rt

    def result_json(res) -> dict:
        return {"message_id": res.message_id, "answer": res.text, "resolved_by": res.resolved_by,
                "citations": [asdict(c) for c in res.citations],
                "latency_ms": round(res.latency_ms, 1)}

    # ---------------- public ----------------
    @app.get("/health")
    def health():
        p = plat()
        return {"status": "ok", "tenants": len(p.tenants), "embedder": p.embedder.name,
                "providers": {n: b.available() for n, b in p.pool.breakers.items()}}

    @app.post("/v1/sessions")
    def create_session(body: SessionIn, request: Request):
        p = plat()
        tid = p.by_key.get(body.bot_key)
        if not tid:
            raise HTTPException(404, "unknown bot key")
        rt = p.tenants[tid]
        if not origin_allowed(request.headers.get("origin"), rt.cfg.allowed_domains):
            raise HTTPException(403, "origin not allowed")
        return {"session_token": p.signer.issue(tid, uuid.uuid4().hex),
                "company": rt.cfg.company_name, "greeting": rt.cfg.greeting,
                "suggestions": rt.cfg.suggestions}

    @app.post("/v1/chat")
    def chat(body: ChatIn, s=Depends(session)):
        rt, conv = s
        return result_json(handle(rt, conv, body.message))

    @app.post("/v1/chat/stream")
    async def chat_stream(body: ChatIn, s=Depends(session)):
        rt, conv = s
        res = await asyncio.to_thread(handle, rt, conv, body.message)

        async def events():
            yield f"event: meta\ndata: {json.dumps({'resolved_by': res.resolved_by, 'message_id': res.message_id})}\n\n"
            words = res.text.split(" ")
            for i in range(0, len(words), 4):
                yield f"event: token\ndata: {json.dumps({'text': ' '.join(words[i:i + 4]) + ' '})}\n\n"
                await asyncio.sleep(0)
            yield f"event: done\ndata: {json.dumps(result_json(res))}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/feedback")
    def feedback(body: FeedbackIn, s=Depends(session)):
        rt, _ = s
        msg = rt.analytics.find(body.message_id)
        if not msg:
            raise HTTPException(404, "unknown message")
        rt.analytics.feedback[body.rating] += 1
        if msg.get("cache_entry_id"):
            rt.cache.vote(msg["cache_entry_id"], up=body.rating == "up")
        return {"ok": True}

    @app.post("/v1/handoff")
    def handoff(body: HandoffIn, s=Depends(session)):
        rt, conv = s
        # Integration point: create a ticket in the tenant's helpdesk with the transcript.
        log.info("handoff requested tenant=%s conversation=%s turns=%d", rt.cfg.tenant_id,
                 conv.id, len(conv.history))
        return {"ok": True, "message": rt.cfg.message("handoff")}

    # ---------------- admin ----------------
    @app.post("/v1/admin/{tenant_id}/reindex")
    def reindex(rt: TenantRuntime = Depends(admin)):
        return rt.reindex()

    @app.get("/v1/admin/{tenant_id}/analytics")
    def analytics(rt: TenantRuntime = Depends(admin)):
        return rt.analytics.summary()

    @app.get("/v1/admin/{tenant_id}/faqs")
    def list_faqs(rt: TenantRuntime = Depends(admin)):
        return [asdict(e) for e in rt.cache.entries.values()]

    @app.post("/v1/admin/{tenant_id}/faqs")
    def add_faq(body: FaqIn, rt: TenantRuntime = Depends(admin)):
        return asdict(rt.cache.add(body.question, body.answer, body.sources, origin="curated"))

    @app.post("/v1/admin/{tenant_id}/faqs/{entry_id}/approve")
    def approve_faq(entry_id: str, rt: TenantRuntime = Depends(admin)):
        if not rt.cache.approve(entry_id):
            raise HTTPException(404, "unknown entry")
        return {"ok": True}

    @app.delete("/v1/admin/{tenant_id}/faqs/{entry_id}")
    def delete_faq(entry_id: str, rt: TenantRuntime = Depends(admin)):
        if not rt.cache.remove(entry_id):
            raise HTTPException(404, "unknown entry")
        return {"ok": True}

    @app.post("/v1/admin/{tenant_id}/test")
    def test_question(body: ChatIn, rt: TenantRuntime = Depends(admin)):
        """Sandbox: answer a question with a full trace of which layer answered and why."""
        res = handle(rt, Conversation(uuid.uuid4().hex, rt.cfg.tenant_id), body.message)
        return {**result_json(res), "trace": res.trace, "standalone_question": res.standalone_question}

    # ---------------- widget ----------------
    @app.get("/widget.js")
    def widget():
        return FileResponse(STATIC / "widget.js", media_type="application/javascript")

    @app.get("/demo", response_class=HTMLResponse)
    def demo():
        return (STATIC / "demo.html").read_text(encoding="utf-8")

    return app


app = create_app()
