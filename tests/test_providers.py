import json

import httpx

from chatbot.providers.base import AnswerRequest, ContextChunk
from chatbot.providers.openai_compat import OpenAICompatProvider


def _req():
    return AnswerRequest("How much is Pro?", [ContextChunk("pricing.md#2", "Pro plan", "Pro costs $9 per user per month.")],
                         "Acme Cloud", "Be concise.")


def test_openai_compatible_request_and_parsing(monkeypatch):
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        content = "<think>scratch</think>Pro costs $9 per user per month [c1]."
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setenv("TEST_KEY", "sk-test")
    p = OpenAICompatProvider("local", "http://localhost:8080/v1", "my-model", api_key_env="TEST_KEY",
                             transport=httpx.MockTransport(handler))
    d = p.answer(_req())
    assert seen["url"] == "http://localhost:8080/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test" and seen["body"]["model"] == "my-model"
    assert "CONTEXT" in seen["body"]["messages"][0]["content"]
    assert d.status == "ok" and d.citations == ["pricing.md#2"]
    assert d.text == "Pro costs $9 per user per month." and "think" not in d.text


def test_insufficient_protocol():
    p = OpenAICompatProvider("local", "http://x/v1", "m", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "INSUFFICIENT"}}]})))
    assert p.answer(_req()).status == "insufficient"
