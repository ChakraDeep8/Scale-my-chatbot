from fastapi.testclient import TestClient

from chatbot.api import create_app


def client(platform):
    return TestClient(create_app(platform))


def session(c, **headers):
    r = c.post("/v1/sessions", json={"bot_key": "pk_demo_acme"}, headers=headers)
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["session_token"]}


def test_chat_flow_and_feedback(platform):
    c = client(platform)
    h = session(c)
    r = c.post("/v1/chat", json={"message": "Can I get a refund?"}, headers=h).json()
    assert r["resolved_by"] == "cache" and r["citations"]
    assert c.post("/v1/feedback", json={"message_id": r["message_id"], "rating": "up"}, headers=h).json()["ok"]


def test_stream_endpoint(platform):
    c = client(platform)
    body = c.post("/v1/chat/stream", json={"message": "Do schools get a discount?"}, headers=session(c)).text
    assert "event: meta" in body and "event: done" in body and "40%" in body


def test_auth_origin_and_rate_limit(platform):
    c = client(platform)
    assert c.post("/v1/chat", json={"message": "hi"}, headers={"Authorization": "Bearer bogus"}).status_code == 401
    assert c.post("/v1/sessions", json={"bot_key": "nope"}).status_code == 404
    platform.tenants["acme"].cfg.allowed_domains = ["acme.example"]
    assert c.post("/v1/sessions", json={"bot_key": "pk_demo_acme"},
                  headers={"Origin": "https://evil.example"}).status_code == 403
    h = session(c, Origin="https://www.acme.example")
    platform.tenants["acme"].cfg.rate_limit_per_minute = 2
    codes = [c.post("/v1/chat", json={"message": "hi"}, headers={**h, "Origin": "https://acme.example"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]


def test_admin_requires_token(platform, monkeypatch):
    c = client(platform)
    assert c.get("/v1/admin/acme/analytics").status_code == 401
    monkeypatch.setenv("ADMIN_TOKEN", "admintest")
    h = {"X-Admin-Token": "admintest"}
    assert c.get("/v1/admin/acme/analytics", headers=h).status_code == 200
    t = c.post("/v1/admin/acme/test", json={"message": "Is my data encrypted?"}, headers=h).json()
    assert t["trace"] and t["resolved_by"] == "small"
    faq = c.post("/v1/admin/acme/faqs", json={"question": "Do you have a mobile app?",
                                               "answer": "Not yet, a mobile app is planned."}, headers=h).json()
    assert c.delete(f"/v1/admin/acme/faqs/{faq['id']}", headers=h).json()["ok"]
