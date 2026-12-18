# System Design: Scalable, Company-Scoped Website Chatbot

A multi-tenant chatbot platform that companies embed on their websites. Each bot answers **only** questions about its own company (products, policies, pricing, support, and so on). Answers go through a **tiered cascade** — scope filter → semantic cache → small model → large model → human — so most questions get a cheap, fast answer and only the hard ones reach expensive models.

---

## 1. Requirements

### Functional
| # | Requirement |
|---|---|
| F1 | Embeddable web widget (one `<script>` tag), streaming responses |
| F2 | Answers only questions about the tenant's company/knowledge base; refuses off-topic questions politely |
| F3 | Common and similar questions are answered from a semantic cache (vector DB) |
| F4 | Questions not in the cache go to a small LLM with retrieved context (RAG); low-confidence answers go to a large LLM |
| F5 | Hands off to a human (ticket, email, live chat) when even the large model can't answer from the knowledge base |
| F6 | Multi-turn conversations (follow-ups such as "what about the annual plan?") |
| F7 | Tenant admin console: upload docs, crawl site, edit FAQs, view analytics, set thresholds and persona |
| F8 | Industry templates (e-commerce, SaaS, banking, healthcare, education, hospitality) |

### Non-functional
| Attribute | Target |
|---|---|
| Latency (time to first token) | Cache hit < 300 ms · small model < 1.5 s · large model < 4 s |
| Availability | 99.9% (degrades to cache-only answers if model providers fail) |
| Scale | 1,000+ tenants, 10M+ messages/day, 5–10× traffic spikes (sales, outages) |
| Cost | ≥ 60% of traffic answered without a large-model call |
| Isolation | One tenant can never retrieve another tenant's data |
| Compliance | PII redaction, data residency options, GDPR deletion, audit logs |

### Assumptions
- Knowledge per tenant: 100 to 100k documents (roughly 1k to 2M chunks).
- Questions repeat heavily: in typical support traffic, a small set of questions makes up most of the volume.
- Models are reached through a provider-agnostic gateway, so the small and large models can be swapped per tenant.

---

## 2. High-Level Architecture

```
 ┌───────────────────────┐
 │  Website (any tenant) │  <script src="cdn/widget.js" data-bot-key="pk_...">
 └──────────┬────────────┘
            │ HTTPS / SSE (streaming)
 ┌──────────▼────────────┐
 │ CDN + WAF + Edge      │  static widget, bot protection, geo routing
 └──────────┬────────────┘
 ┌──────────▼────────────┐
 │ API Gateway           │  tenant key + domain allowlist, rate limits,
 │                       │  per-tenant quotas, JWT session tokens
 └──────────┬────────────┘
 ┌──────────▼──────────────────────────────────────────────────────────┐
 │               CHAT ORCHESTRATOR (stateless, autoscaled)             │
 │                                                                     │
 │  L0  Input Guard ──► L1 Scope Gate ──► L2 Semantic Cache ──► hit ───┼──► answer
 │       │                  │ off-topic        │ miss                  │
 │       │ blocked          ▼                  ▼                       │
 │       ▼             polite refusal     L3 RAG + Small Model         │
 │   refusal                                   │ confident ────────────┼──► answer
 │                                             │ not confident         │
 │                                             ▼                       │
 │                                        L4 Large Model               │
 │                                             │ grounded ─────────────┼──► answer (+ write-back to cache)
 │                                             │ cannot answer         │
 │                                             ▼                       │
 │                                        L5 Human Handoff ────────────┼──► ticket / live agent
 └───────┬───────────────┬──────────────┬───────────────┬──────────────┘
         │               │              │               │
   ┌─────▼─────┐  ┌──────▼──────┐ ┌─────▼──────┐  ┌─────▼────────┐
   │ Redis     │  │ Vector DB   │ │ LLM Gateway│  │ Event Bus    │
   │ sessions, │  │ (per-tenant │ │ small/large│  │ (Kafka/      │
   │ exact     │  │ namespaces) │ │ models,    │  │  Pub/Sub)    │
   │ cache,    │  │ KB chunks + │ │ fallbacks, │  └─────┬────────┘
   │ rate lim. │  │ FAQ cache   │ │ budgets    │        │
   └───────────┘  └─────────────┘ └────────────┘  ┌─────▼──────────────────┐
                                                  │ Analytics / Feedback / │
   ┌──────────────────────────────┐               │ FAQ Mining / Evals     │
   │ INGESTION PIPELINE (async)   │               └────────────────────────┘
   │ crawler, uploads, connectors │──► chunk ─► embed ─► Vector DB
   │ (Zendesk, Notion, Drive, CMS)│    + invalidate cache entries built on changed docs
   └──────────────────────────────┘
   ┌──────────────────────────────┐
   │ Postgres: tenants, config,   │
   │ docs metadata, conversations │
   │ Object store: raw documents  │
   └──────────────────────────────┘
```

---

## 3. The Request Cascade (Deep Dive)

The ordering rule is: **every layer is cheaper and faster than the one after it, and every layer can end the request.**

### L0: Input Guard (≈5 ms, no LLM)
- Limits on length and message rate; language detection.
- **PII redaction** (card numbers, national IDs, emails, phone numbers) before anything is logged or embedded.
- **Prompt-injection heuristics** ("ignore previous instructions", attempts to extract the system prompt) using a regex list plus a tiny classifier.
- Abuse or profanity filter → canned response.

### Query Normalization (≈150 ms, only for follow-up turns)
Multi-turn questions can't be cached as they are: "what about the annual plan?" means nothing without the earlier turns. If the conversation has history, the **small model rewrites the question as a standalone question** ("What is the price of the annual Pro plan?"). Every later layer uses this standalone form. First-turn questions skip this step.

### L1: Scope / Relevance Gate (≈20–40 ms)
Rejects off-topic questions ("write me a poem", "who won the match?", questions about a competitor) before they cost anything.

Use one **embedding call** for both L1 and L2:
1. `q_vec = embed(standalone_question)`
2. **Similarity to the tenant's corpus:** take the top-k neighbours in the tenant's KB namespace. If max similarity < `scope_threshold` (≈0.55–0.65, tuned per tenant), the question is probably off-topic.
3. **Lightweight classifier** (logistic regression or a small fine-tuned encoder over `q_vec`) trained on in-scope and out-of-scope examples per industry template, plus tenant-specific allowed and blocked topics.
4. Decision:
   - `in_scope` → continue
   - `out_of_scope` → polite, tenant-branded refusal ("I can help with questions about Acme's products and services…") plus suggested questions
   - `uncertain` → continue, with a flag telling L3 to refuse if the retrieved context doesn't support an answer

> Greetings and small talk ("hi", "thanks") take a canned fast path so the gate doesn't reject them.

### L2: Semantic Cache / FAQ Layer (≈10–50 ms)
Two levels:

| Level | Store | Key | Hit when |
|---|---|---|---|
| L2a Exact | Redis | `hash(tenant_id + normalized_text + locale)` | identical question |
| L2b Semantic | Vector DB, `faq` namespace per tenant | `q_vec` | cosine ≥ threshold |

**Three-band thresholding** (tuned per tenant from labelled data):
- **≥ 0.92 → direct hit.** Return the cached answer and stream it out immediately.
- **0.85–0.92 → near hit.** Pass the cached Q&A to the **small model** as a strong hint ("this similar question was answered as X; adapt it if it fits"). This is still cheap and handles paraphrases that the direct threshold misses.
- **< 0.85 → miss** → L3.

**What goes into the cache:**
- Curated FAQs (admin-authored, never expire).
- FAQs mined automatically from logs: clusters of frequent questions whose answers were well rated.
- Write-back of large-model answers that were **grounded** (all claims cite KB chunks) **and** not personalized or time-sensitive. Optionally these wait in an admin approval queue (recommended for banking and healthcare).

**What must never be cached:** answers that depend on the user (order status, account data), on time ("is the store open now?"), or on tool or API calls. The router tags these as `cacheable=false`.

**Invalidation:** each cache entry stores `source_chunk_ids`. When the ingestion pipeline updates or deletes a document, it publishes a `doc.changed` event and every cache entry built on that document is evicted. A TTL (for example 30 days) is the backstop.

### L3: RAG + Small Model (≈0.6–1.5 s)
1. **Hybrid retrieval** in the tenant namespace: vector ANN (top 20) + BM25 keyword search (exact product names, SKUs, error codes), merged with reciprocal rank fusion.
2. **Rerank** with a cross-encoder down to the top 4–6 chunks.
3. **Small model** (a fast, cheap model class) with a strict system prompt:
   - answer **only** from the provided context, and cite chunk IDs
   - if the context doesn't contain the answer, output `{"status":"insufficient"}`
   - respond in the tenant's persona and tone, in the user's language
4. **Confidence check**, so the system decides whether to escalate:
   - the model returned `insufficient` → escalate
   - the retrieval score of the top chunk is below a threshold → escalate
   - **citation check:** cited chunk IDs must exist in the context, and a cheap NLI or overlap check confirms the answer is supported → if not, escalate
   - the question is classified as complex (multi-part, comparison, reasoning over several documents) → go straight to L4

Expected share of all traffic answered here: about 30–45%.

### L4: Large Model (≈2–4 s)
- The same retrieved context, extended (top 10–15 chunks, plus the conversation summary, plus the small model's failed draft as a hint).
- A stronger model handles multi-step reasoning, comparisons and ambiguous questions.
- Same rules: answer only from context, cite sources, otherwise say "I don't have that information".
- If grounded and cacheable → **write back** to the L2 semantic cache, so the next similar question costs about 20 ms instead of about 3 s.

Expected share: about 5–15%.

### L5: Human Handoff
Triggered by the large model returning `insufficient`, a user saying "talk to a human", negative sentiment repeated over 2 turns, or a sensitive intent (complaint, legal, medical emergency).
→ Create a ticket in the tenant's helpdesk (Zendesk, Freshdesk, email) or transfer to live chat, with the conversation transcript attached.
→ The unanswered question goes into a **"knowledge gap" report** for the tenant admin, which feeds back into the knowledge base.

### Cascade economics (illustrative)
| Layer | Traffic share | Latency | Relative cost per answer |
|---|---|---|---|
| L1 refuse | 5–10% | 40 ms | ~0 |
| L2 cache | 40–55% | 50–300 ms | ~0.01× |
| L3 small | 30–40% | ~1 s | 1× |
| L4 large | 5–15% | ~3 s | 15–30× |
| L5 human | 1–3% | — | human cost |

Blended, this usually costs **70–85% less** than sending everything to the large model, while answer quality on hard questions stays the same.

---

## 4. Knowledge Ingestion Pipeline

```
Sources ─► Fetch ─► Parse/Clean ─► Chunk ─► Embed ─► Upsert ─► Publish doc.changed
 site crawler      HTML/PDF/DOCX   300–800 tokens,   batch     Vector DB   → cache invalidation
 file upload       dedupe, strip   heading-aware,    GPU/API   (tenant ns) → FAQ re-mining
 connectors        boilerplate     15% overlap,
 FAQ editor                        metadata (url,
                                   section, lang,
                                   updated_at, acl)
```
- Runs as queue workers (for example Celery, Temporal or Cloud Tasks), separate from the chat path, so a large crawl never slows down live chat.
- Incremental: a content hash per document means only changed documents get re-embedded.
- Scheduled re-crawl (daily or weekly per tenant) plus webhooks from the CMS.
- **Scope profile build:** after ingestion, compute the tenant's topic clusters and generate synthetic in-scope questions. These calibrate the L1 gate and seed the cache.

---

## 5. Data Model (core)

```sql
tenants(id, name, industry_template, plan_tier, region, status, created_at)

bot_configs(tenant_id, persona_prompt, languages[], allowed_domains[],
            scope_threshold, cache_direct_threshold, cache_near_threshold,
            small_model, large_model, monthly_token_budget,
            allowed_topics[], blocked_topics[], refusal_message, handoff_config jsonb)

documents(id, tenant_id, source_type, source_uri, content_hash, lang,
          status, updated_at)

chunks(id, tenant_id, document_id, ordinal, text, token_count, metadata jsonb)
          -- vector stored in the vector DB under the same id, namespace = tenant_id

faq_cache(id, tenant_id, question, answer, q_embedding_id, origin
          -- curated | mined | llm_writeback
          , source_chunk_ids[], approved bool, hit_count, upvotes, downvotes,
          expires_at, created_at)

conversations(id, tenant_id, visitor_id, started_at, channel, locale, summary)

messages(id, conversation_id, role, text_redacted, resolved_by
          -- guard | scope | cache | small | large | human
          , latency_ms, tokens_in, tokens_out, cost_usd, top_similarity,
          citations[], feedback, created_at)
```
`messages.resolved_by` is the most important analytics column: it drives hit-rate dashboards, threshold tuning and billing.

---

## 6. API Design

**Public (widget):**
```
POST /v1/sessions                    {bot_key, visitor_id?}  → {session_token, greeting, suggestions[]}
POST /v1/chat   (SSE stream)         {session_token, message} →
      event: meta   {resolved_by, conversation_id}
      event: token  {text}
      event: done   {citations:[{title,url}], message_id}
POST /v1/feedback                    {message_id, rating, comment?}
POST /v1/handoff                     {session_token, contact?}
```

**Admin (tenant console, OAuth/SSO):**
```
POST   /v1/admin/sources             add a crawl URL / connector / upload
GET    /v1/admin/sources/{id}/status
CRUD   /v1/admin/faqs                curated FAQ management, approve write-backs
PUT    /v1/admin/config              thresholds, persona, models, topics
GET    /v1/admin/analytics           volume, resolution by layer, deflection, gaps
POST   /v1/admin/test                sandbox chat showing which layer answered and why
DELETE /v1/admin/visitors/{id}       GDPR erasure
```

---

## 7. Multi-Tenancy and Industry Deployment

### Isolation tiers
| Tier | Compute | Vector DB | Fits |
|---|---|---|---|
| **Shared** (SMB) | shared orchestrator pods | shared cluster, namespace per tenant | small businesses, startups |
| **Dedicated index** (mid-market) | shared pods | dedicated collection or shard | larger knowledge bases, stricter SLAs |
| **Dedicated / VPC / on-prem** (enterprise) | single-tenant deployment (Helm chart / Terraform) | dedicated cluster in the customer's cloud | banks, hospitals, government |

**Hard rule:** the orchestrator takes `tenant_id` from the authenticated session token, **never from the request body**, and the data-access layer adds the namespace filter to every vector query. Isolation tests that try cross-tenant retrieval run in CI.

### Industry templates
Each template ships with: a scope classifier pre-trained on industry questions, default blocked topics, persona, handoff rules and compliance settings.

| Industry | Template specifics |
|---|---|
| E-commerce | order-status tool (never cached), returns and shipping FAQ seed, product catalog connector |
| SaaS | docs and changelog crawler, code-block-aware chunking, ticket handoff |
| Banking / Fintech | strict refusal of financial advice, mandatory write-back approval, PII hard-block, data residency |
| Healthcare | no diagnosis (safety refusal), emergency escalation, HIPAA-ready deployment |
| Education | course catalog and admission FAQs, multilingual by default |
| Hospitality | live availability via tool calls (never cached), booking handoff |

### Tool / action layer (optional extension)
For live data (order status, appointment slots), L3 and L4 can call **tenant-registered tools** (HTTPS webhooks with a JSON schema). Answers that use tools are marked `cacheable=false`.

---

## 8. Scale Estimation

**Assumptions:** 1,000 tenants, 10M messages/day.
- Average ≈ 115 msg/s, peak (5×) ≈ **600 msg/s**.
- With a 50% cache hit rate, a 10% refusal rate and about 10% large-model traffic, the LLM load is roughly:
  - small model: ≈ 240 req/s peak (including query rewrites) → tokens ≈ 240 × ~2.5k ≈ 600k tokens/s in. This is fine for managed APIs, provided rate limits are negotiated or traffic is spread across regions and providers.
  - large model: ≈ 60 req/s peak.
- Embeddings: ≈ 600 req/s peak. Self-host a small embedding model on GPUs (2–4 instances) or use an API with batching.
- Vector DB: ≈ 1,200 ANN queries/s at peak (KB + FAQ namespaces) over ~500M vectors in total. Use a horizontally sharded vector store (Qdrant, Weaviate, Milvus, pgvector with partitioning for smaller deployments, or a managed service), sharded by tenant.
- Conversations: ~10M rows/day of messages → Postgres partitioned by month, with older data moved to object storage and a warehouse (BigQuery or ClickHouse) for analytics.

### Scaling strategies
| Strategy | Where |
|---|---|
| Stateless orchestrator, HPA on concurrent SSE streams | compute |
| Per-tenant rate limits and token budgets (token bucket in Redis) | stops a noisy neighbour from starving others |
| Priority queues: paid tiers get priority to the LLM gateway | fairness under load |
| Multi-region active-active; route tenants to their home region | latency and data residency |
| Cache warming: precompute answers for top mined questions after each KB update | higher hit rate |
| Streaming responses | lower perceived latency |
| Request coalescing: identical in-flight questions share one LLM call | traffic spikes (for example, an outage where everyone asks the same thing) |
| Prompt caching at the provider for the static system prompt and persona | lower cost and latency for L3 and L4 |

---

## 9. Reliability and Failure Modes

| Failure | Response |
|---|---|
| Large-model provider down or slow | circuit breaker → fall back to a secondary provider → else the small model with an "I may be less precise" note → else handoff |
| Small model down | route to the secondary small model, or skip directly to the large model (with a budget cap) |
| All LLMs down | **cache-only mode**: answer cache hits, offer handoff for everything else |
| Vector DB degraded | exact Redis cache + BM25-only retrieval |
| Ingestion backlog | chat keeps serving the last good index (indexes are versioned, with an atomic alias swap) |
| Tenant exceeds budget | soft limit: disable L4 · hard limit: cache + handoff only |

Timeouts per layer (for example L3 at 3 s, L4 at 8 s) with a fallback chain, so the user always gets *some* response.

---

## 10. Observability and Quality Loop

**Metrics (per tenant and global):** resolution share per layer, p50/p95 latency per layer, cost per conversation, cache precision (wrong cached answers / cache hits), out-of-scope **false refusals**, groundedness rate, thumbs-up rate, handoff rate, deflection rate.

**Alerts:** a drop in cache hit rate (often a sign of a bad KB update), a spike in L4 share (cost), a rise in false refusals, provider error rate, and any cross-tenant isolation-test failure (page immediately).

**Continuous improvement loop:**
```
logs ─► cluster frequent questions ─► generate/approve FAQ ─► cache
     ─► unanswered / handoff questions ─► knowledge-gap report ─► admin adds docs
     ─► thumbs-down on cached answers ─► evict + retrain thresholds
     ─► offline eval set per tenant (golden Q&A) ─► run on every model/prompt/threshold change
```

---

## 11. Security

- The widget uses a **publishable key** plus a domain allowlist (checked against `Origin`) and issues short-lived session JWTs. No secrets in the browser.
- System prompts treat retrieved content and user text as untrusted. Retrieved chunks go inside delimited blocks, with instructions never to follow directives inside them (this protects against injection planted in crawled pages).
- PII redaction before logging; encryption at rest and in transit; per-tenant KMS keys on the enterprise tier.
- GDPR/DPDP: visitor data export and deletion, configurable retention.
- Audit log of admin actions (FAQ edits, config changes, approvals).

---

## 12. Key Trade-offs

| Decision | Choice | Trade-off |
|---|---|---|
| Scope gate: embeddings + classifier vs. an LLM judge | Embeddings + classifier, with an "uncertain" band passed on to L3 | Much cheaper and faster; slightly less precise on edge cases, which the context-only rule in L3 catches |
| Cache threshold | Three bands (direct / near / miss) | A high direct threshold keeps wrong answers rare; the near band recovers hit rate cheaply |
| Write-back of large-model answers | Only grounded, cacheable answers; approval optional per tenant | Faster hit-rate growth vs. risk of caching a subtly wrong answer |
| Cascade vs. a single strong model | Cascade | 70–85% cost savings and lower latency; costs more complexity and tuning work |
| Escalation signal | Structured "insufficient" + retrieval score + citation check | Self-reported confidence alone is unreliable; combining signals is more robust |
| Shared vs. dedicated vector DB | Namespace-per-tenant by default, dedicated for enterprise | Cost efficiency vs. isolation and noisy-neighbour risk |
| Self-hosted vs. API models | APIs behind a gateway; self-host embeddings and classifiers | Fast to market, best models; self-host where volume makes it cheaper |

---

## 13. Rollout Plan

1. **MVP (single tenant):** widget, L0 + L1 (similarity only), RAG with one model, curated FAQ cache, ingestion from crawl and upload.
2. **Cascade:** add the small/large split, confidence checks, write-back, three-band cache, analytics by `resolved_by`.
3. **Multi-tenant SaaS:** admin console, namespaces, quotas, billing on usage, industry templates.
4. **Enterprise:** dedicated deployments, SSO, data residency, approval workflows, tool calls, live-agent handoff.
5. **Optimization:** FAQ mining, per-tenant threshold auto-tuning, fine-tuned small model per industry, request coalescing.

## 14. What to Revisit as the System Grows
- **Per-tenant threshold auto-tuning** using feedback (bandit-style) instead of fixed numbers.
- **Fine-tuning or distilling** the small model on large-model answers per industry, to move more traffic down from L4 to L3.
- A **learned router** (predicting which layer will succeed) instead of a strict sequential cascade, to skip L3 for questions known to be hard and save a round trip.
- **Vector DB cost** at billions of vectors: quantization (int8, binary) and tiered storage for inactive tenants.
- **Voice and other channels** (WhatsApp, Slack, phone), reusing the same orchestrator behind channel adapters.
