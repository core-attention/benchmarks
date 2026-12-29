# Hybrid Embedding Recall Benchmark (`v0.1.0` / `v0.1.1` + Local oMLX `Qwen3-Embedding-4B`)

> Date: 2026-12-30  
> Core Attention Version: **`v0.1.0` / `v0.1.1` (embedding hybrid enabled)** (`@core-attention/dsh@0.1.1` + `@core-attention/retriever-hybrid@0.1.1`)  
> Chat Model: **DeepSeek V4.1 Flash (1214)** (`1M` window)  
> Local Embedding Endpoint: Apple Silicon **oMLX** (`/v1/embeddings`, model `Qwen3-Embedding-4B-MLX-4bit-DWQ`, MRL `dimensions: 1024`, `vectorWeight: 0.6`, `rrfK: 60`, `timeoutMs: 15000`)

---

## 1. Controlled Retrieval Quality: Pure BM25 vs Hybrid RRF (`48` docs, `12` target memos + `36` distractors)

Directly evaluated `@core-attention/core` (`BM25Index`) vs `@core-attention/retriever-hybrid` (`HybridRetriever`, `maxInputChars=2048`, `batchSize=8`, `dimensions=1024`, `timeoutMs=15000`) against live local oMLX:

| Track | Retriever | Recall@1 | Recall@3 | MRR | Avg Query Latency | Warnings / Fallbacks |
|---|---|---:|---:|---:|---:|---:|
| **A. Cross-Lingual ZH → EN Semantic** (0 lexical overlap, 12 Chinese queries → English postmortems) | Pure BM25 (`v0.1.1`) | 0 / 12 (0.0%) | 0 / 12 (0.0%) | 0.000 | 0.1 ms | 0 |
| **A. Cross-Lingual ZH → EN Semantic** (0 lexical overlap) | **Hybrid RRF (`v0.1.1` + oMLX `Qwen3-Embedding-4B`)** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | 1,081.7 ms\* *(incl. cold 48-doc batch embed)* | **0** |
| **B. Exact Identifier / Code Lookup** (12 verbatim IDs/thresholds, warm vectors) | Pure BM25 (`v0.1.1`) | 12 / 12 (100.0%) | 12 / 12 (100.0%) | 1.000 | 0.0 ms | 0 |
| **B. Exact Identifier / Code Lookup** (warm vectors) | **Hybrid RRF (`v0.1.1` + oMLX `Qwen3-Embedding-4B`)** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | **45.5 ms** | **0** |

*\*Total elapsed for all 48 document embeddings + 24 queries (Tracks A & B combined) was **14.0s** (`0` timeouts, `0` warnings; `48` vectors cached).*

---

## 2. Local oMLX Input-Length Latency Envelope & `v0.1.1` E2E Discovery

Probing `Qwen3-Embedding-4B-MLX-4bit-DWQ` (`dimensions=1024`) across document sizes on Apple Silicon revealed a sharp sequence-length knee:

| Input Size (chars) | `batch=1` Latency | `batch=4` Latency | Status |
|---:|---:|---:|---|
| `512` | 2,049 ms | 2,005 ms | HTTP 200 (stable) |
| `1,024` | 2,004 ms | 2,004 ms | HTTP 200 (stable) |
| `2,048` | 2,010 ms | 2,003 ms | HTTP 200 (stable) |
| `4,096` | 2,003 ms | 2,004 ms | HTTP 200 (stable) |
| `15,120` (~6.3K JSON tokens) | **>20,000 ms** | **>20,000 ms** | **Timeout** |

### End-to-End DSH Run with `v0.1.1` Defaults (`maxInputChars=16000`, `batchSize=16`)

| Suite | Arm / Mode | Nonce | Score | Wall Time | Peak Prompt | Uncached Input | Total Input | Cache Hit | Observation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `smoke_clean` (318K, 16×44KB) | `B-core-attention` (`v0.1.1` pure BM25) | `aaf7b9a40920` | **12/12 (100%)** | **34.2s** | 66,939 | 61,758 | 909,118 | 93.21% | Baseline |
| `smoke_clean` (318K, 16×44KB) | `B-core-attention` (`v0.1.1` embedding hybrid, default 16KB clip) | `43111f3a42bb` | **12/12 (100%)** | 84.8s | 77,319 | 77,826 | 1,146,626 | 93.21% | 16KB JSON batches timed out on local MLX & cleanly failed open to BM25 |
| `semantic_zh_en` (110K, 24×18KB) | `B-core-attention` (`v0.1.1` pure BM25) | `76953b23095a` | 12/12 (100%) | 206.1s | 132,869 | 458,296 | 10,158,904 | 95.49% | Chinese queries missed (`0` postmortem hits); agent had to translate into 77 English `search_history` retries |
| `semantic_zh_en` (110K, 24×18KB) | `B-core-attention` (`v0.1.1` embedding hybrid, default 16KB clip) | `d0d1468f7421` | 11/12 (91.7%) | 339.6s | 186,364 | 780,291 | 13,786,371 | 94.34% | 16KB JSON shards exceeded local MLX latency cliff, causing repeated 15s timeout + fail-open to BM25 |

---

## 3. Concrete Actionable Findings for `v0.1.2`

1. **Lower default `maxInputChars` (`16000` → `2048` or `4096`) and `batchSize` (`16` → `8`) in `@core-attention/retriever-hybrid`**, and expose both in `recall.embedding` settings + `CORE_ATTENTION_EMBEDDING_*` env vars:
   - Eliminates local Apple Silicon MLX / Ollama sequence-length timeouts completely (`0` timeouts in Track A/B);
   - Delivers **0% → 100% Recall@1 (MRR `1.000`)** on cross-lingual ZH→EN semantic queries while preserving **100% Recall@1 (`45.5 ms` warm)** on exact symbols.
2. **Raise recommended `timeoutMs` for local sleep-capable servers (oMLX) to `15000 ms`**:
   - Cold wake-up from memory sleep takes ~2–5s; `15000 ms` prevents false circuit-breaker trips without risking hangs.
3. **Smart excerpting before embedding huge tool outputs (>4KB)**:
   - Instead of raw `.slice(0, maxInputChars)` over repetitive JSON headers, apply compact extractive key-line selection before embedding so semantic facts in the middle of large outputs remain vector-searchable at `≤ 2048–4096` chars.
