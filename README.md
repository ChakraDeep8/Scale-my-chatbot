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
| GGUF models | `type: gguf` loads `.gguf` files in-process with llama.cpp (chat models and embedding models), lazily or at startup, falling back to the next provider on failure |
| Model scanner | `python -m chatbot.tools.scan_models <folder>` reads GGUF metadata and suggests each model's role and config |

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

## Plug in your own models (GGUF files, e.g. from `D:\backup\models`)

GGUF files can be loaded **directly by the app**. No separate model server is needed.

1. **See what you have.** This is read-only; it never changes your files:
   ```powershell
   python -m chatbot.tools.scan_models "D:\backup\models"
   ```
   It prints each model's size, quantization, parameter count, context length and the memory it needs. It suggests a role for each (embedder / small tier / large tier) and prints `config/models.yaml` entries ready to paste.
2. **Install the GGUF runtime** on the PC that holds the models:
   `pip install -r requirements-gguf.txt` (installs `llama-cpp-python`). For an NVIDIA GPU, install its CUDA build instead. Otherwise the models run on the CPU, which is much slower.
3. **Point the bot at the files** in `config/models.yaml`:
   ```yaml
   providers:
     gguf-small:
       type: gguf
       model_path: "D:/backup/models/<small-instruct-model>.gguf"
       n_ctx: 8192          # context window; larger uses more memory
       n_gpu_layers: -1     # -1 = all layers on GPU, 0 = CPU only, or a number to split
       preload: true        # load at startup instead of on the first question
     gguf-large:
       type: gguf
       model_path: "D:/backup/models/<large-instruct-model>.gguf"
   tiers:
     small: [gguf-small, extractive]               # extractive = last-resort fallback
     large: [gguf-large, gguf-small, extractive]
   ```
   The chat template stored inside the GGUF file is used automatically. If a model has none, set `chat_format` (e.g. `chatml`, `llama-3`). If a file is missing or fails to load, the tier falls back to the next provider in its list.
   You can set `MODELS_DIR` in `.env` and write `${MODELS_DIR}/file.gguf`.
4. **Optional, recommended:** use a GGUF embedding model (nomic-embed, bge, e5, gte) with `embedder: {type: gguf, model_path: ...}`. Then re-tune the thresholds: the defaults are calibrated for the built-in hashing embedder.

**Memory rule of thumb:** a Q4_K_M model needs about 0.6 GB per billion parameters plus about 1 GB for context. For example, 7-8B needs about 6 GB and 14B about 10 GB. When small and large are both preloaded, both have to fit at the same time.

**Other ways to serve models:** anything that speaks the OpenAI-style API also works with `type: openai_compatible`. That includes llama.cpp `llama-server`, Ollama, LM Studio and vLLM. Use one of these when several app instances share one GPU server.

Any model that follows the protocol works: answer only from the context, cite chunks as `[c1]`, and reply `INSUFFICIENT` when the answer isn't there. The prompt in `chatbot/providers/base.py` asks for exactly this. Reasoning models' `<think>` blocks are stripped. To support another runtime, subclass `ChatModelProvider` and implement `generate()`.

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
