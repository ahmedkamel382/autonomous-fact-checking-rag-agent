# System Architecture — Frozen Self-Reflective Core (`v2.5.0`)

This document describes the end-to-end architecture of the frozen **Pipeline `v2.5.0`** (`CONFIG_HASH = e80c1b57dd848ae1`) self-reflective fact-checking RAG agent. For the persistent live web-search overlay (`v2.6`), see [docs/live_web_extension.md](live_web_extension.md). For interactive block-by-block walkthroughs of the code, open [docs/code_guide.html](code_guide.html).

---

## 1. High-Level Component Topology

<p align="center">
  <img src="assets/system-connections.svg" alt="System component connections" width="840"/>
</p>

All inference runs **100% locally** (`$0` external LLM API cost):

| Component | Implementation | Configuration |
|---|---|---|
| **Local LLM** | Ollama (`qwen2.5:7b`, `Q4_K_M`) | Uniform `num_ctx = 4096`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1`, `keep_alive = 30m`, `seed = 42` |
| **Structured Output** | Pydantic v2 JSON schema constraint | `temperature = 0.2` (query rewrite), `0.0` (grading & verdict), bounded `num_predict` |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` (384-d) | L2-normalized cosine space in ChromaDB HNSW; BGE query prefix applied strictly to queries |
| **Sparse Retrieval** | `BM25Okapi` (`rank_bm25`) | `k1 = 1.5`, `b = 0.75` over lowercase alphanumeric tokens |
| **Rank Fusion** | Reciprocal Rank Fusion (RRF) | `k = 60`, fusing Dense top-50 + BM25 top-50 → top-30 |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-base` | `[title \| section]` metadata prepended at rerank time; batch size 32; floor logit `-4.50` |
| **Orchestration** | Explicit LangGraph `StateGraph` | 8 coded nodes (9 with `v2.6` live extension), no pre-built agent wrappers |
| **Persistence / Memory** | `SqliteSaver` checkpointer | Thread-scoped step traces in `checkpoints.sqlite` (lightweight state without candidate bloat) |
| **API & UI** | FastAPI + Streamlit | Frozen mode on `:8000` / `:8501`; Live two-mode app on `:8001` / `:8502` |

---

## 2. Knowledge Base (`kb_v1`) & Chunking Design

The frozen corpus (`kb_v1`, `documents.jsonl` SHA-256 `d7fd5071af9630db11d04614e4c5a3d052ec2b9348addb34d97b96194c76be72`) comprises **3,477 verified documents** indexed into **25,020 chunks**:

| Tier | Source | Documents | Purpose |
|---|---|---:|---|
| **Encyclopedic** | Wikipedia (MediaWiki API) | 2,397 | Broad entity, historical, scientific, and geopolitical reference |
| **Biomedical / Official** | NCBI PubMed E-utilities + WHO/CDC | 398 | Authoritative health and clinical claims (counters CoAID false positives) |
| **News** | Open non-paywalled news & Wikinews | 682 | Dated events and public figures |
| **Total** | **`kb_v1`** | **3,477** | **25,020 `C1` chunks (`320` tokens, `48` overlap)** |

### Mandatory Contamination Controls
1. **Hard Fact-Check Domain Blocklist:** Drops any page from fact-checking publishers (`snopes.com`, `politifact.com`, `factcheck.org`, `fullfact.org`, `altnews.in`, `leadstories.com`, `reuters.com/fact-check`, `apnews.com/hub/ap-fact-check`) so the agent verifies against primary evidence rather than copying fact-check verdicts.
2. **Exact Source-Row Exclusion:** Blocklists exact source article IDs of evaluation claims.
3. **Verbatim Claim Filter:** MinHash LSH (`Jaccard >= 0.80`) rejects documents duplicating claim text verbatim.
4. **Corpus Deduplication:** Canonical URL normalization + MinHash (`Jaccard >= 0.90`) removes duplicate articles.
5. **Chunking Ablation (`C1`–`C4`):** Four chunkers (fixed-token `C1`, recursive sentence `C2`, semantic breakpoint `C3`, and metadata-prefixed `C4`) were benchmarked; `C1` (`320` tokens, `48` overlap) combined with `[title | section]` prefixing at rerank time delivered the strongest retrieval accuracy without diluting dense embeddings.

---

## 3. Hybrid Retrieval & Context Assembly Pipeline

```mermaid
flowchart LR
    Q[Rewritten Claim Query] --> D[Dense Search<br/>bge-small-en-v1.5<br/>Chroma HNSW Top-50]
    Q --> S[Sparse Search<br/>BM25Okapi k1=1.5 b=0.75<br/>Top-50]
    D --> RRF[Reciprocal Rank Fusion<br/>k = 60 -> Top-30]
    S --> RRF
    RRF --> CE[Cross-Encoder Reranker<br/>BAAI/bge-reranker-base<br/>Floor logit >= -4.50]
    CE --> CM[Context Manager<br/>Max 3 chunks/doc · Dedupe<br/>1,800-token hard cap]
    CM --> EV[Delimited Untrusted Evidence<br/>&lt;EVIDENCE id=E1..E6&gt;]
```

* **Why Hybrid Retrieval?** Dense embeddings resolve paraphrases and semantic synonyms, whereas BM25 preserves exact-match recall on dates, percentages, statistics, and named entities—directly addressing Phase 1 failure modes on short numerical and political claims.
* **Retrieval Quality Floor (`-4.50` logit):** Chunks scoring below `-4.50` on `BAAI/bge-reranker-base` are discarded before reaching the LLM, forcing honest abstention (`Not Enough Info`) when the knowledge base lacks relevant coverage.
* **Context Assembly Rules:** Maximum `6` final chunks (`final_evidence_k = 6`), maximum `3` chunks per source document (`max_chunks_per_doc = 3`), score-first ordering (preserving intra-document reading order), `1,800`-token hard budget inside the uniform `4,096`-token context window, and explicit untrusted-data framing (`<EVIDENCE id="E1">...</EVIDENCE>`) with indirect prompt-injection neutralization.

---

## 4. 8-Node LangGraph Self-Reflective StateGraph

*(In `v2.6` Live Mode, a 9th conditional node `web_fallback` sits on the post-grade `give_up` branch; see [docs/live_web_extension.md](live_web_extension.md).)*

<p align="center">
  <img src="assets/agent-9node-flow.svg" alt="LangGraph 9-node execution flow" width="840"/>
</p>

| Node | Responsibility | Key Guarantees |
|---|---|---|
| **1. `input_guard`** | Validates length (`10–500` chars), English language check, prompt-injection stripping, PII regex redaction, and per-session rate limiting (`10 req/min`) | Rejects invalid/non-English requests immediately with HTTP `422` and `0` LLM calls |
| **2. `supervisor`** | Reformulates clickbait/compound claims into clean search queries; injects prior `failed_queries` and `rewrite_reason` on retry loops | Strips opinion framing; increments `rewrite_count` strictly on retries |
| **3. `retrieve`** | Executes Dense + BM25 + RRF + Cross-Encoder reranking | Enforces domain blocklist and `-4.50` reranker floor |
| **4. `context_manager`** | Deduplicates, enforces per-doc cap (`3`) and `1,800`-token budget, sanitizes embedded prompt injections | Keeps checkpoint state compact (stores top doc IDs + assembled evidence only) |
| **5. `grade`** | Evaluates retrieved `<EVIDENCE>` into `EvidenceAssessment` (`supported` / `contradicted` / `insufficient`) | Explicit numerical/date contradiction checks; strict JSON schema |
| **Router (`route_after_grade`)** | Branches deterministically on grade and `rewrite_count` | `supported`/`contradicted` → `verdict`; `insufficient` & `rewrite_count < 2` → retry `supervisor`; `rewrite_count >= 2` → `give_up` (hard cap: 2 rewrites / 3 attempts) |
| **6. `verdict`** | Generates structured `Verdict` (`Real` / `Fake` / `Not Enough Info`), confidence, summary, and exact `chunk_id` citations | Receives focused graded passages; deterministic `Not Enough Info` on `give_up` |
| **7. `output_guard`** | Enforces schema validity, citation existence (drops hallucinated IDs), overclaim downgrade (`Real`/`Fake` with `0` valid citations → `Not Enough Info`), single-source confidence cap (`> 0.95` → `0.85`), directive/medical-advice stripping, and English-only sanitization | Guarantees every non-NEI verdict is backed by verified KB passages |
| **8. `finalize`** | Persists final verdict, latency breakdown, guard flags, and node trace to SQLite checkpoints | Exposes full audit trail via `/trace/{thread_id}` |

---

## 5. Uniform Context Optimization & Latency Profile

Early profiling showed that alternating `num_ctx` between `2048`, `4096`, and `8192` across graph nodes caused Ollama to repeatedly reallocate KV caches and reload weights (`~33 s` per claim). Locking a uniform `OLLAMA_CONTEXT_LENGTH=4096` with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1`, and `keep_alive="30m"` achieved **100% GPU residency** (`4.8 GB` VRAM) and reduced Gold FEVER `p95` end-to-end latency to **`14.74 s`**.
