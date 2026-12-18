# Company-scoped website chatbot

A multi-tenant chatbot that companies embed on their website with one `<script>` tag. Each bot answers **only** from that company's own knowledge. Questions go through a cascade where every layer is cheaper than the one after it:

```
L0 guard ─► rewrite follow-ups ─► L1 scope gate ─► L2 semantic cache ─► L3 small model ─► L4 large model ─► L5 human handoff
(PII, injection)                  (off-topic → refuse)  (FAQ / past answers)  (RAG, must cite)   (harder questions;   (ticket + knowledge-
                                                                                                   answer cached)      gap report)
```

The full architecture is in [`docs/system-design.md`](docs/system-design.md). This repository is the working first version of it.

## What works today

| Layer | Implementation |
|---|---|
| L0 Input guard | length limit, PII redaction (email, phone, card numbers with a Luhn check, IBAN), prompt-injection patterns |
| Follow-up rewrite | the small model rewrites "what about the Business one?" into a standalone question (a heuristic is used when no model is connected) |
| L1 Scope gate | similarity to the company's knowledge + allowed/blocked topics, with an *uncertain* band that only answers if the answer is grounded |
| L2 Semantic cache | exact match + vector search with **direct / near / miss** bands; curated FAQs, approval-gated write-back of large-model answers, eviction on 👎, **automatic invalidation when a source document changes** |
| L3 / L4 Model tiers | hybrid retrieval (vector + BM25, fused with reciprocal rank fusion); each tier is an ordered fallback list of providers with circuit breakers; every answer must cite chunks and pass a grounding check, otherwise it escalates |
| L5 Handoff | handoff message + knowledge-gap report in analytics (the helpdesk integration point is marked in `api.py`) |
| Multi-tenant | one YAML file per company; the tenant comes from a signed session token, never from the request; origin allowlist; per-tenant rate limits |
| Widget | `widget.js` (Shadow DOM, streaming, citations, 👍/👎 feedback) and a demo page at `/demo` |
| Admin API | re-index, analytics (share per layer, p50/p95 latency, knowledge gaps), FAQ create/approve/delete, a sandbox `/test` that shows the full trace |
| Model scanner | `python -m chatbot.tools.scan_models <folder>` lists local models and suggests their role |

**No model is required to run it.** Until you connect your own models, both tiers use the built-in `extractive` provider. It answers by quoting the best-matching sentences from your documents, so it never makes things up, but it cannot paraphrase or reason.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                 # then set SESSION_SECRET and ADMIN_TOKEN
set -a; . ./.env; set +a                             # (or export them however you prefer)
uvicorn chatbot.api:app --port 8000
```
Open http://localhost:8000/demo and click the button in the corner. Run the tests with `pytest -q`.

Try the admin sandbox:
```bash
curl -s -X POST localhost:8000/v1/admin/acme/test -H "X-Admin-Token: $ADMIN_TOKEN" \
     -H 'Content-Type: application/json' -d '{"message":"Do schools get a discount?"}'
```

## Plug in your own models (e.g. from `D:\backup\models`)

1. **See what you have** (read-only; it never changes your files):
   ```powershell
   python -m chatbot.tools.scan_models "D:\backup\models"
   ```
   It prints each model's size, quantization, parameter count, context length, the memory it needs, and a suggested role (embedder / small tier / large tier), plus a ready-to-edit config snippet.
2. **Serve the models** with anything that speaks the OpenAI-style API:
   - **llama.cpp**: `llama-server -m "D:\backup\models\<small>.gguf" --port 8080 -c 8192`
   - **Ollama**: `ollama serve`. To import a GGUF, write a Modelfile with `FROM <path>.gguf` and run `ollama create`.
   - **LM Studio**: start its local server (port 1234).
   - **vLLM**: `vllm serve <hf-folder>` (needs an NVIDIA GPU).
3. **Point the bot at them** in `config/models.yaml`. Uncomment `local-small` and `local-large`, set `base_url` and `model`, then set the tiers:
   ```yaml
   tiers:
     small: [local-small, extractive]               # extractive = last-resort fallback
     large: [local-large, local-small, extractive]
   ```
   A tenant can override its tiers in its own YAML file (for example, the enterprise tenants on bigger models).
4. **Optional, recommended:** switch the embedder to a real embedding model (`type: openai_compatible`, e.g. nomic-embed / bge / e5 served with `--embedding`). Then re-tune the thresholds. The defaults in `models.yaml` are calibrated for the hashing embedder.

Any model that follows the protocol works: answer only from the context, cite chunks as `[c1]`, and reply `INSUFFICIENT` when the answer isn't there. The prompt in `chatbot/providers/base.py` asks for exactly this. Reasoning models' `<think>` blocks are stripped. To support a provider with a different API, subclass `ChatModelProvider` and implement `generate()`.

## Add a company (tenant)

1. Put its documents (Markdown/text) in `knowledge/<tenant>/`.
2. Copy `config/tenants/acme.yaml` to `config/tenants/<tenant>.yaml` and set the bot key, allowed domains, persona, topics, FAQs and thresholds.
3. Restart, or call `POST /v1/admin/<tenant>/reindex` after changing documents. Only changed files are re-embedded, and cached answers built on them are evicted.
4. Embed: `<script src="https://YOUR-HOST/widget.js" data-bot-key="pk_..." defer></script>`

## Configuration and secrets

- `SESSION_SECRET` (signs widget sessions) and `ADMIN_TOKEN` (admin API) come from the environment. API keys for hosted models are referenced by **name** (`api_key_env`) in `models.yaml`. `.env` is git-ignored.
- `${VAR:-default}` in YAML expands from the environment.
- Runtime data (vector indexes, cache) lives in `data/` (git-ignored) or in `CHATBOT_DATA_DIR`.

## Layout

```
chatbot/
  api.py            FastAPI app: widget + admin endpoints
  orchestrator.py   the cascade, tenant runtime, analytics
  guard.py          L0
  knowledge.py      chunking, ingestion, hybrid retrieval
  cache.py          L2 semantic cache
  embeddings.py     hashing + OpenAI-compatible embedders
  vectorstore.py    in-process vector index (swap point for Qdrant/pgvector/Milvus)
  providers/        model interface, extractive, OpenAI-compatible, tier pool + breakers
  security.py       session tokens, origin check, rate limiter
  tools/scan_models.py
  static/           widget.js, demo.html
config/             models.yaml, tenants/*.yaml
knowledge/acme/     sample (fictional) company documents
tests/              pytest suite
```

## Known limits of this first version (next steps)

- **Paraphrases:** the default hashing embedder matches words, not meaning. "Can I get my money back?" does not match "refund" until a real embedding model is configured.
- **Single process:** sessions, rate limits, analytics and the vector index are in memory or on local disk. For several replicas, move them to Redis, a vector DB and Postgres (the interfaces are kept small for this).
- **Streaming:** the API streams the finished answer as SSE events; token-by-token streaming from the model is not wired yet.
- **Handoff and ingestion:** the helpdesk ticket creation, site crawler, PDF/DOCX parsing and connectors are not built yet. Ingestion reads `.md` and `.txt` files.
- **Reranking:** a light title-match boost; a cross-encoder reranker would improve the ordering of retrieved chunks.
