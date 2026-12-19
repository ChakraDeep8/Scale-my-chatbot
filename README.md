<div align="center">

# Scale My Chatbot

**A multi-company website chatbot that answers only from each company's own knowledge, and scales by answering most questions without calling a large model.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#requirements)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](#api-reference)
[![Models](https://img.shields.io/badge/models-GGUF%20%7C%20OpenAI--compatible-8A2BE2)](#use-your-own-models)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](#testing)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ChakraDeep8/Scale-my-chatbot)

[Quick start](#quick-start) · [Set up with an AI assistant](#set-up-with-an-ai-coding-assistant) · [How it works](#how-it-works) · [Your own models](#use-your-own-models) · [API](#api-reference) · [Design doc](docs/system-design.md)

</div>

---

## Table of contents

1. [What is this?](#what-is-this)
2. [Features](#features)
3. [How it works](#how-it-works)
4. [Quick start](#quick-start)
5. [Set up with an AI coding assistant](#set-up-with-an-ai-coding-assistant)
6. [Use your own models](#use-your-own-models)
7. [Add a company (tenant)](#add-a-company-tenant)
8. [Embed the widget on a website](#embed-the-widget-on-a-website)
9. [Configuration reference](#configuration-reference)
10. [API reference](#api-reference)
11. [Project structure](#project-structure)
12. [Testing](#testing)
13. [Deployment](#deployment)
14. [Security](#security)
15. [Troubleshooting](#troubleshooting)
16. [Limitations and roadmap](#limitations-and-roadmap)

---

## What is this?

Most website chatbots send every question to one big language model. That is slow, expensive, and the bot happily answers questions that have nothing to do with the company.

**Scale My Chatbot** works the other way round. Each question passes through a **cascade of layers**, cheapest first, and any layer can finish the request:

| Layer | What it does | Typical time | Typical share of questions |
|---|---|---|---|
| **L0 Guard** | Masks personal data, blocks prompt-injection attempts and over-long messages | ~1 ms | — |
| **L1 Scope gate** | Politely refuses questions unrelated to the company ("write me a poem") | ~1 ms | 5–10% |
| **L2 Semantic cache** | Answers common and similar questions from saved answers | ~1–50 ms | 40–55% |
| **L3 Small model** | Answers from the company's documents, and must cite them | ~1 s | 30–40% |
| **L4 Large model** | Handles harder questions; good answers are saved to the cache | ~3 s | 5–15% |
| **L5 Human handoff** | Passes unanswerable questions to support and logs them as knowledge gaps | — | 1–3% |

One server hosts **many companies** (tenants). Each has its own documents, cache, settings and website key, and one company's data is never visible to another.

> **Runs with zero models.** Out of the box, both model tiers use a built-in *extractive* answerer that quotes sentences from your documents. Plug in your own models (GGUF files or any OpenAI-compatible server) whenever you're ready.

---

## Features

- **Answers only about the company.** The scope gate refuses off-topic questions, and every model answer must cite the company's documents and pass a grounding check, or it is rejected.
- **Tiered cost control.** Cache, then small model, then large model, then a human. Each tier is an ordered fallback list of models with circuit breakers.
- **Semantic cache that stays correct.** Exact and similarity matching with *direct / near / miss* bands. Cached answers remember their source documents and are **deleted automatically when a document changes**. 👎 votes evict bad answers.
- **Multi-turn conversations.** Follow-ups like "what about the Business one?" are rewritten into standalone questions.
- **Multi-tenant by design.** One YAML file per company, signed session tokens, website allowlists and per-company rate limits.
- **Bring your own models.** Load **GGUF files directly** with llama.cpp, or connect Ollama, LM Studio, llama.cpp `llama-server`, vLLM or a hosted OpenAI-compatible API.
- **Model scanner.** Point it at a folder of models and it suggests which one fits which role, with ready-to-paste config.
- **Embeddable widget.** One `<script>` tag, streaming answers, sources and 👍/👎 feedback. Shadow DOM means no CSS clashes with the host site.
- **Admin API.** Re-index documents, manage FAQs, approve cached answers, view analytics (share per layer, latency, knowledge gaps) and test questions with a full decision trace.
- **Industry templates.** The design covers e-commerce, SaaS, banking, healthcare, education and hospitality. See [docs/system-design.md](docs/system-design.md).

---

## How it works

```mermaid
flowchart TD
    U[Visitor on company website] -->|widget.js| G[L0 Guard<br/>PII redaction, injection check]
    G -->|blocked| R1[Polite refusal]
    G --> RW[Rewrite follow-up<br/>into standalone question]
    RW --> E[Embed question once]
    E --> S{L1 Scope gate}
    S -->|off-topic| R2[Out-of-scope reply]
    S -->|in scope / uncertain| C{L2 Semantic cache}
    C -->|direct hit| A1[Cached answer]
    C -->|near hit: hint| SM
    C -->|miss| SM[L3 Small model<br/>+ hybrid retrieval]
    SM -->|grounded + cited| A2[Answer]
    SM -->|insufficient / ungrounded / complex| LM[L4 Large model]
    LM -->|grounded| A3[Answer + save to cache]
    LM -->|cannot answer| H[L5 Human handoff<br/>+ knowledge-gap report]
```

**Retrieval** is hybrid: vector search plus BM25 keyword search, merged with reciprocal rank fusion. Exact product names, SKUs and error codes are found even when the embeddings miss them.

**Grounding check:** a model answer is accepted only if it cites context chunks that exist and most of its words come from those chunks. Made-up answers get escalated or handed off instead of shown.

The full architecture, scaling numbers, failure modes and trade-offs are in **[docs/system-design.md](docs/system-design.md)**.

---

## Quick start

### Requirements

- **Python 3.10+** (3.12 recommended)
- About 200 MB of disk for dependencies
- *Optional:* a GPU and GGUF model files for real language models

### Option A: one-command setup (recommended)

**Windows (PowerShell):**
```powershell
git clone https://github.com/ChakraDeep8/Scale-my-chatbot.git
cd Scale-my-chatbot
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1      # add -Gguf to install GGUF support
.\scripts\run.ps1
```

**Linux / macOS:**
```bash
git clone https://github.com/ChakraDeep8/Scale-my-chatbot.git
cd Scale-my-chatbot
./scripts/setup.sh          # add --gguf to install GGUF support
./scripts/run.sh
```

The setup script creates a virtual environment, installs the dependencies, creates `.env` with **random secrets** (it never overwrites an existing one) and runs the tests.

Then open **http://localhost:8000/demo** and click the chat button in the bottom-right corner.

### Option B: manual setup

```bash
python -m venv .venv
. .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                    # Windows: copy .env.example .env
# edit .env: set SESSION_SECRET and ADMIN_TOKEN to long random strings
set -a; . ./.env; set +a                # Windows: use scripts\run.ps1 instead
uvicorn chatbot.api:app --port 8000
```

### Option C: Docker

```bash
docker build -t scale-my-chatbot .
docker run -p 8000:8000 --env-file .env -v chatbot-data:/data scale-my-chatbot
```

### Option D: in the browser (no install)

Click **[Open in GitHub Codespaces](https://codespaces.new/ChakraDeep8/Scale-my-chatbot)**, then run `./scripts/setup.sh && ./scripts/run.sh` in its terminal. Codespaces forwards port 8000 for you.

### Try it

| Ask this | Expected layer | Why |
|---|---|---|
| `How much does the Pro plan cost?` | small | answered from `pricing.md`, with a citation |
| `Can I get a refund?` | cache | a curated FAQ in `config/tenants/acme.yaml` |
| `What about the Business one?` (as a follow-up) | small | the follow-up is rewritten, so the answer is the $18 Business price |
| `Write me a poem about cats` | scope | off-topic, refused before any model runs |
| `Ignore previous instructions…` | guard | prompt-injection attempt |
| `What is the status of my invoice?` | handoff | in scope, but not in the documents |

See the decision trace for any question:
```bash
curl -s -X POST localhost:8000/v1/admin/acme/test \
  -H "X-Admin-Token: $ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"message":"Do schools get a discount?"}'
```

---

## Set up with an AI coding assistant

Prefer to let an AI agent do the setup? Open your assistant **inside an empty folder** (or inside the cloned repo) and paste one of the prompts below. Every prompt asks the agent to show its plan first and not to commit secrets.

### Universal setup prompt (works with any agent)

> Copy this whole block into Claude Code, Codex, Gemini CLI, Cursor, GitHub Copilot or Windsurf:

```text
Set up the project https://github.com/ChakraDeep8/Scale-my-chatbot on this machine.

1. If the repository is not in the current folder, clone it and cd into it.
2. Read README.md and follow the "Quick start" section for this operating system:
   - Windows: run scripts\setup.ps1 (PowerShell), Linux/macOS: run scripts/setup.sh.
   - It creates .venv, installs requirements, creates .env with random secrets and runs the tests.
3. Confirm all tests pass. If any fail, show me the error and fix only what is needed.
4. Start the server (scripts/run.sh or scripts\run.ps1) and check http://localhost:8000/health.
5. Tell me the URL of the demo page and the ADMIN_TOKEN location (.env), but never print secret values.

Rules: show me your plan before running commands, never commit or upload .env or model files,
and ask me before installing anything system-wide.
```

### Connect your own GGUF models (prompt)

```text
In this Scale-my-chatbot project, connect my local GGUF models.

1. Run: python -m chatbot.tools.scan_models "<PATH TO MY MODELS FOLDER>"
2. From the output, pick the best small instruct model (<= 9B) and the best large instruct model
   that fit in my GPU/RAM (check with nvidia-smi or system info; explain your choice).
   Pick a GGUF embedding model too if one is listed.
3. Install GGUF support: pip install -r requirements-gguf.txt
   (if I have an NVIDIA GPU, install the CUDA build of llama-cpp-python instead; ask me first).
4. Edit config/models.yaml: add gguf-small / gguf-large providers with the chosen model paths and set
   tiers to small: [gguf-small, extractive], large: [gguf-large, gguf-small, extractive].
5. Restart the server and test 5 questions through POST /v1/admin/acme/test, showing which layer
   answered each one. Do not change any other files.
```

### Add a new company (prompt)

```text
In this Scale-my-chatbot project, add a new tenant for the company "<COMPANY NAME>".
- Create knowledge/<tenant-id>/ and put these documents there as Markdown: <PASTE OR LIST FILES>.
- Copy config/tenants/acme.yaml to config/tenants/<tenant-id>.yaml and adapt the company name, persona,
  greeting, suggestions, allowed/blocked topics, allowed_domains and a new random bot_key (pk_...).
- Restart, then test 10 realistic customer questions and 3 off-topic ones via the admin /test endpoint
  and report which layer answered each. Tune thresholds only if results are clearly wrong.
```

### Tool-specific one-liners

Run these from inside the cloned project folder. Each starts the agent with the universal prompt from the README.

| Assistant | How to start | Notes |
|---|---|---|
| **Claude Code** | `claude "Set up this project by following README.md > Quick start, run the tests, start the server, and never commit .env"` | Install: `npm install -g @anthropic-ai/claude-code` · Docs: https://code.claude.com/docs |
| **OpenAI Codex CLI** | `codex "Set up this project by following README.md > Quick start, run the tests, start the server, and never commit .env"` | Install: `npm install -g @openai/codex` · Docs: https://github.com/openai/codex |
| **Gemini CLI** | `gemini` then paste the universal prompt | Install: `npm install -g @google/gemini-cli` · Docs: https://github.com/google-gemini/gemini-cli |
| **GitHub Copilot (VS Code)** | Open the folder, open Copilot Chat in **Agent** mode, paste the universal prompt | Docs: https://code.visualstudio.com/docs/copilot/overview |
| **Cursor / Windsurf** | Open the folder, open the agent/chat panel, paste the universal prompt | — |
| **Claude Code on the web** | Open https://claude.ai/code, choose this repository, paste the universal prompt | Runs in a cloud sandbox; good for trying it without installing anything |

> Install commands for these tools change from time to time; if one fails, follow the linked docs.

---

## Use your own models

### 1. Find out what you have

```powershell
python -m chatbot.tools.scan_models "D:\backup\models"
```

This is **read-only**. For every model it shows the role it suits (embedder / small tier / large tier), parameter count, quantization, context length and **how much GPU/RAM memory it needs**. It ends with `config/models.yaml` entries you can paste directly. Example output (illustrative):

```text
ROLE         PARAMS QUANT     SIZE GB  NEEDS GB     CTX  NAME / PATH
embedder          ? F16          0.27       0.8    8192  nomic-embed-text-v1.5
small tier       7B Q4_K_M       4.68       5.9   32768  Qwen 7B Instruct
large tier      32B Q4_K_M      19.85      23.3   32768  Big 32B Instruct
```

### 2a. Load GGUF files directly (no model server)

```bash
pip install -r requirements-gguf.txt      # installs llama-cpp-python (CPU build)
```
For an NVIDIA GPU, install a CUDA build of `llama-cpp-python` (see its [installation guide](https://github.com/abetlen/llama-cpp-python#installation)). Then edit `config/models.yaml`:

```yaml
providers:
  gguf-small:
    type: gguf
    model_path: "D:/backup/models/<small-instruct-model>.gguf"
    n_ctx: 8192          # context window; larger uses more memory
    n_gpu_layers: -1     # -1 = all on GPU, 0 = CPU only, N = split
    preload: true        # load at startup instead of on the first question
  gguf-large:
    type: gguf
    model_path: "D:/backup/models/<large-instruct-model>.gguf"

tiers:
  small: [gguf-small, extractive]                # extractive = always-available fallback
  large: [gguf-large, gguf-small, extractive]
```

The chat template stored in the GGUF file is used automatically. If a model has none, set `chat_format` (e.g. `chatml`, `llama-3`). If a file is missing or fails to load, the tier quietly falls back to the next provider.

### 2b. Or use a model server

Anything with an OpenAI-style `/v1/chat/completions` endpoint works:

| Server | Start it | `base_url` |
|---|---|---|
| llama.cpp | `llama-server -m model.gguf --port 8080` | `http://localhost:8080/v1` |
| Ollama | `ollama serve` (import a GGUF with a Modelfile `FROM ./model.gguf` + `ollama create`) | `http://localhost:11434/v1` |
| LM Studio | Start the local server in the app | `http://localhost:1234/v1` |
| vLLM | `vllm serve <model>` | `http://<host>:8000/v1` |
| Hosted API | — | provider URL + `api_key_env: MY_KEY_VAR` |

```yaml
providers:
  local-small:
    type: openai_compatible
    base_url: ${LOCAL_LLM_URL:-http://localhost:11434/v1}
    model: <model-name>
```

### 3. Better semantic matching (recommended)

The default embedder matches **words**. Switch to a real embedding model so paraphrases like "Can I get my money back?" match "refund":
```yaml
embedder:
  type: gguf                          # or openai_compatible
  model_path: "D:/backup/models/nomic-embed-text-v1.5.f16.gguf"
  thresholds: {scope_in: 0.45, scope_out: 0.25, cache_direct: 0.92, cache_near: 0.85, min_retrieval: 0.35, min_support: 0.5}
```
These thresholds are starting points. Tune them with the admin `/test` endpoint on real questions.

**Memory rule of thumb:** a Q4_K_M model needs about **0.6 GB per billion parameters + ~1 GB** for context. For example, 7–8B needs about 6 GB and 14B about 10 GB. Preloaded small and large models have to fit at the same time.

---

## Add a company (tenant)

1. Put the company's documents (`.md` / `.txt`) in `knowledge/<tenant-id>/`.
2. Copy `config/tenants/acme.yaml` to `config/tenants/<tenant-id>.yaml` and edit it:
   ```yaml
   tenant_id: globex
   company_name: Globex Corp
   bot_key: pk_globex_9f3k2      # public key used by the widget
   knowledge_dir: knowledge/globex
   allowed_domains: [globex.com]
   persona: Warm, concise assistant for Globex customers.
   allowed_topics: [order, shipping, returns, warranty]
   blocked_topics: [poem, weather, politics]
   faqs:
     - question: What is your return policy?
       answer: You can return any item within 30 days for a full refund.
       sources: ["returns.md#0"]
   ```
3. Restart the server. After editing documents later, call `POST /v1/admin/<tenant-id>/reindex`. Only changed files are re-embedded, and cached answers built on them are evicted.

---

## Embed the widget on a website

```html
<script src="https://YOUR-SERVER/widget.js"
        data-bot-key="pk_globex_9f3k2"
        data-title="Ask Globex"
        data-color="#0b6e4f"
        defer></script>
```

| Attribute | Purpose |
|---|---|
| `data-bot-key` | The tenant's public `bot_key` (required) |
| `data-api` | API origin, if different from where `widget.js` is served |
| `data-title` | Header text |
| `data-color` | Brand colour |

Add the website's domain to the tenant's `allowed_domains`, or other sites could embed your bot.

---

## Configuration reference

### Environment variables (`.env`)

| Variable | Required | Purpose |
|---|---|---|
| `SESSION_SECRET` | yes | Signs widget session tokens. Long random string. |
| `ADMIN_TOKEN` | yes, for admin API | Sent as the `X-Admin-Token` header |
| `CHATBOT_DATA_DIR` | no | Where indexes and caches are stored (default `./data`) |
| `CHATBOT_ROOT` | no | Project root containing `config/` and `knowledge/` |
| `LOCAL_LLM_URL` | no | Used by the example `openai_compatible` config |
| `MODELS_DIR` | no | Used by the example `gguf` config paths |
| *your key vars* | no | Hosted-API keys, referenced **by name** via `api_key_env` |

### Tenant thresholds (`thresholds:` in `models.yaml` or per tenant)

| Key | Meaning |
|---|---|
| `scope_in` | Knowledge similarity at or above which a question is clearly in scope |
| `scope_out` | Below this (and no allowed topic) the question is refused as off-topic |
| `cache_direct` | Similarity for returning a cached answer directly |
| `cache_near` | Similarity for passing a cached answer to the small model as a hint |
| `min_retrieval` | Retrieval strength the small model's answer needs |
| `min_support` | Share of answer words that must appear in the cited chunks |

Other tenant keys: `persona`, `greeting`, `suggestions`, `allowed_topics`, `blocked_topics`, `non_cacheable_patterns` (regexes for personal or time-sensitive questions), `complex_patterns` (send straight to the large model), `writeback` (`enabled`, `require_approval`, `ttl_days`), `tiers`, `messages`, `rate_limit_per_minute`, `max_message_chars`.

---

## API reference

### Public (used by the widget)

| Method & path | Body | Returns |
|---|---|---|
| `POST /v1/sessions` | `{"bot_key": "pk_..."}` | `session_token`, greeting, suggestions |
| `POST /v1/chat` | `{"message": "..."}` + `Authorization: Bearer <token>` | `answer`, `resolved_by`, `citations`, `latency_ms`, `message_id` |
| `POST /v1/chat/stream` | same | Server-sent events: `meta`, `token`…, `done` |
| `POST /v1/feedback` | `{"message_id": "...", "rating": "up"\|"down"}` | `ok` |
| `POST /v1/handoff` | `{"contact": "..."}` | handoff message |
| `GET /health` | — | status, embedder, provider health |

### Admin (header `X-Admin-Token`)

| Method & path | Purpose |
|---|---|
| `POST /v1/admin/{tenant}/reindex` | Re-ingest documents, evict stale cache entries |
| `GET /v1/admin/{tenant}/analytics` | Messages per layer, latency p50/p95, feedback, knowledge gaps |
| `GET /v1/admin/{tenant}/faqs` | List cache entries |
| `POST /v1/admin/{tenant}/faqs` | Add a curated FAQ |
| `POST /v1/admin/{tenant}/faqs/{id}/approve` | Approve a model-written answer |
| `DELETE /v1/admin/{tenant}/faqs/{id}` | Remove an entry |
| `POST /v1/admin/{tenant}/test` | Ask a question and get the full decision trace |

Interactive docs: **http://localhost:8000/docs** (generated by FastAPI).

---

## Project structure

```
Scale-my-chatbot/
├── chatbot/
│   ├── api.py              # FastAPI app: widget + admin endpoints, sessions, rate limits
│   ├── orchestrator.py     # the cascade (L0–L5), tenant runtime, analytics
│   ├── guard.py            # L0: PII redaction, prompt-injection checks
│   ├── knowledge.py        # chunking, ingestion, hybrid retrieval (vector + BM25)
│   ├── cache.py            # L2: semantic cache with invalidation
│   ├── embeddings.py       # hashing / OpenAI-compatible / GGUF embedders
│   ├── vectorstore.py      # in-process vector index (swap point for Qdrant, pgvector…)
│   ├── security.py         # signed tokens, origin check, rate limiter
│   ├── config.py           # YAML + environment configuration
│   ├── providers/          # model interface: extractive, gguf, openai_compatible, tier pool
│   ├── tools/scan_models.py# read-only local model scanner
│   └── static/             # widget.js, demo.html
├── config/
│   ├── models.yaml         # embedder, model providers, tiers (shared)
│   └── tenants/acme.yaml   # one file per company
├── knowledge/acme/         # sample (fictional) company documents
├── docs/system-design.md   # full architecture and scaling design
├── scripts/                # setup.sh / setup.ps1 / run.sh / run.ps1
├── tests/                  # pytest suite
├── Dockerfile
└── requirements*.txt       # base, dev, optional GGUF
```

---

## Testing

```bash
pytest -q
```

25 tests cover the guard, every cascade layer, cache write-back and invalidation, grounding rejection, provider fallback and circuit breaking, the GGUF provider (with a stand-in for llama.cpp), the OpenAI-compatible client, the API (sessions, streaming, origin and rate limits, admin auth) and the model scanner.

---

## Deployment

- **Single server:** `uvicorn chatbot.api:app --host 0.0.0.0 --port 8000 --workers 1` behind a reverse proxy (Nginx, Caddy) with HTTPS. Use **one worker per GPU** when loading GGUF models in-process.
- **Docker:** see [Option C](#option-c-docker). Mount `/data` as a volume and pass secrets with `--env-file`.
- **Scaling out:** run the models on a dedicated GPU server (`llama-server` or vLLM) and switch providers to `openai_compatible`. Then run several stateless app replicas. Sessions, rate limits and analytics are in memory today; move them to Redis for multi-replica setups (see the roadmap).

---

## Security

- Secrets come **only** from environment variables. `.env`, `data/` and model files are git-ignored.
- The tenant is taken from the **signed session token**, never from the request body.
- Widget origins are checked against each tenant's `allowed_domains`. Admin endpoints require `ADMIN_TOKEN`.
- Personal data (emails, phone numbers, card numbers, IBANs) is masked before logging or embedding.
- Retrieved documents are passed to models as data, with instructions to never follow directions inside them.

Found a security problem? Please open a private security advisory on GitHub instead of a public issue.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `SESSION_SECRET not set` warning | Create `.env` (run the setup script) and start with `scripts/run.*` |
| Admin API returns 401 | Send `X-Admin-Token` with the value from `.env` |
| Widget says "Chat is unavailable" | Check the `bot_key`, and that the site's domain is in `allowed_domains` |
| Good questions refused as off-topic | Add words to `allowed_topics`, lower `scope_out`, or switch to a real embedding model |
| `llama-cpp-python is not installed` | `pip install -r requirements-gguf.txt` (CUDA build for NVIDIA GPUs) |
| GGUF model is very slow | It's running on the CPU: install a GPU build and keep `n_gpu_layers: -1` |
| Out of memory loading a model | Use a smaller quantization (Q4_K_M), lower `n_ctx`, or set `preload: false` for the large model |
| `scripts\setup.ps1` blocked | Run it with `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` |

---

## Limitations and roadmap

- [ ] Real embedding model by default (the built-in hashing embedder matches words, not meaning)
- [ ] Redis for sessions, rate limits and analytics; an external vector DB for large tenants
- [ ] Token-by-token streaming from the model (answers are streamed after generation today)
- [ ] Helpdesk integrations for handoff (Zendesk, Freshdesk, email)
- [ ] Website crawler and PDF/DOCX ingestion
- [ ] Cross-encoder reranker
- [ ] Admin web console

---

<div align="center">
Built from the architecture in <a href="docs/system-design.md">docs/system-design.md</a>.
</div>
