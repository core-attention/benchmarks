# Parameter Cross-Matrix & Local oMLX Hybrid Embedding Benchmark

> Date: 2026-12-30  
> Core Attention Baseline: **`v0.1.0` / `v0.1.1`** + post-`v0.1.1` char-budgeted batching (`DEFAULT_BATCH_SIZE=8`, `DEFAULT_MAX_BATCH_CHARS=24000`, `DEFAULT_MAX_INPUT_CHARS=16000` unclipped)  
> Chat Model: **DeepSeek V4.1 Flash (1214)** (`1M` window)  
> Local Embedding Endpoint: Apple Silicon **oMLX** (`/v1/embeddings`, model `Qwen3-Embedding-4B-MLX-4bit-DWQ`, MRL `dimensions: 1024`, `vectorWeight: 0.6`, `rrfK: 60`)

---

## 1. Controlled Retrieval Quality: Pure BM25 vs Hybrid RRF (`48` docs, `12` target memos + `36` distractors)

Directly evaluated `@core-attention/core` (`BM25Index`) vs `@core-attention/retriever-hybrid` (`HybridRetriever`, `batchSize=8`, `dimensions=1024`, `timeoutMs=15000`) against live local oMLX:

| Track | Retriever | Recall@1 | Recall@3 | MRR | Avg Query Latency | Warnings / Fallbacks |
|---|---|---:|---:|---:|---:|---:|
| **A. Cross-Lingual ZH → EN Semantic** (0 lexical overlap, 12 Chinese queries → English postmortems) | Pure BM25 (`v0.1.1`) | 0 / 12 (0.0%) | 0 / 12 (0.0%) | 0.000 | 0.1 ms | 0 |
| **A. Cross-Lingual ZH → EN Semantic** (0 lexical overlap) | **Hybrid RRF (`v0.1.1` + oMLX `Qwen3-Embedding-4B`)** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | 1,081.7 ms\* *(incl. cold 48-doc batch embed)* | **0** |
| **B. Exact Identifier / Code Lookup** (12 verbatim IDs/thresholds, warm vectors) | Pure BM25 (`v0.1.1`) | 12 / 12 (100.0%) | 12 / 12 (100.0%) | 1.000 | 0.0 ms | 0 |
| **B. Exact Identifier / Code Lookup** (warm vectors) | **Hybrid RRF (`v0.1.1` + oMLX `Qwen3-Embedding-4B`)** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | **45.5 ms** | **0** |

*\*Total elapsed for all 48 short document embeddings + 24 queries (Tracks A & B combined) was **14.0s** (`0` timeouts, `0` warnings; `48` vectors cached).*

---

## 2. Local oMLX Distinct-Token Scaling Physics (`Qwen3-Embedding-4B-MLX-4bit-DWQ`)

Probing live Apple Silicon oMLX with **distinct** JSON telemetry shards (`dimensions: 1024`) reveals the exact hardware throughput envelope (JSON punctuation + hex IDs tokenize densely at **~1.7 chars/token**, not 4 chars/token):

| Input Chars / Doc | Actual Prompt Tokens / Doc | `batch=1` Latency | Throughput | `batch=4` Latency (Total Tokens) | `batch=8` Latency (Total Tokens) |
|---:|---:|---:|---:|---:|---:|
| `512` | `299` | **1.01 s** | `294.7 tok/s` | — | — |
| `1,024` | `600` | **1.85 s** | `323.9 tok/s` | — | — |
| `2,048` | `1,206` | **3.86 s** | `312.3 tok/s` | **13.97 s** (`4,511 tok`) | **29.75 s** (`8,999 tok`) |
| `4,096` | `2,414` | **8.20 s** | `294.3 tok/s` | **33.36 s** (`9,051 tok`) | >65 s *(exceeds 35s probe)* |
| `8,192` | `4,832` | **20.30 s** | `238.1 tok/s` | >80 s | >160 s |
| `15,120` | `8,952` | **46.62 s** | **`192.0 tok/s`** | >185 s | >370 s *(>6 min)* |

### Two Critical Engineering Implications

1. **Why fixed count-only batching (`batchSize=8` or `16`) failed on large tool outputs**:
   - At `~200–320 tok/s`, a single `15KB` JSON shard (`~8,952` tokens) already takes **`46.62 s`** on a local 4B MLX model due to $O(L^2)$ prefill slowdown.
   - Packing `8` or `16` such shards into one HTTP request sends `70K–140K` tokens at once (`6–12 minutes`), blowing past both `15s` and `30s` timeouts and tripping the circuit breaker.
   - **Shipped fix (without clipping `maxInputChars=16000`)**: `@core-attention/retriever-hybrid` now uses **char-budgeted batching** (`DEFAULT_BATCH_SIZE=8`, `DEFAULT_MAX_BATCH_CHARS=24000`). Normal short chat turns still pack up to 8 docs per HTTP batch, while 16KB tool outputs automatically drop to `batch=1`, cutting worst-case per-request latency by **8×** with zero character truncation.
2. **Why blind head-truncation (`maxInputChars=2048`) is NOT a universal fix**:
   - In `semantic_zh_en`, each shard is `~18.5KB` of repetitive JSON telemetry with the single `Postmortem note:` sentence located at **char offset `8,852`** (middle of the output).
   - Blind head-truncation drops offset `8,852`; even generic head/tail `extractiveFold(shard, 384)` retained only `19/52` postmortem lines because repetitive JSON lines filled the token budget first.
   - For local 4B models on large tool streams, the true architectural solution is **outlier/prose-preserving distillation before embedding** combined with **asynchronous background pre-embedding** during tool ingestion (instead of blocking synchronously on the first `search_history` call).

---

## 3. Window Size × Retriever Cross-Matrix (`90K` / `256K` / `512K` × `BM25` / `oMLX Hybrid`)

All runs below used **DeepSeek V4.1 Flash (1214)** (`1M` context window), cache-busting nonces, fresh workspaces, and forensic session-log audits for rule compliance (`suspect_bypass=0` unless explicitly marked invalid).

*Effective Cost Equivalent (`CostEq`) uses standard 0.1× cached-input and 4× output weights: `(uncached_in + 0.1 × cache_read + 4 × output) / 1M`.*

### 3.1 `ultra_clean` (1.8M Raw Stream, 88×44KB Shards — Exceeds 1M Native Limit)

| Arm / Config | Nonce | Clean Audit | Score | Wall Time | Steps | Peak Prompt | Uncached Input | Total Input | Cache Hit | CostEq | Compactions & Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B-core-attention`** (`90K` BM25) | `848f2c27a1d5` | ✅ 0 bypass | **12/12 (100%)** | **184.3s** | **101** | **187,519** | 755,733 | **10,879,765** | 93.05% | 1.82M | 6 local folds (`4 MID + 2 HEAVY`), `search: 32`, `read_history: 1` |
| **`B-core-attention-256k`** (`256K` BM25) | `189a870c178f` | ✅ 0 bypass | **12/12 (100%)** | 200.4s | 120 | 267,070 | **265,703 (−64.8%)** | 17,400,807 | **98.47%** | 2.02M | `0` folds, `search: 26`, `read_history: 2` |
| **`B-core-attention-512k`** (`512K` BM25) | `8f1826992657` | ✅ 0 bypass | **12/12 (100%)** | **184.5s** | 108 | 267,283 | **265,867 (−64.8%)** | 14,436,491 | 98.16% | **1.72M** | `0` folds, `search: 22`, `read_history: 2` |
| **`B-core-attention-256k`** (`256K` + oMLX Hybrid, `b=8, t=30s`, unclipped 16KB) | `3719ae336871` | ✅ 0 bypass | **12/12 (100%)** | 383.0s\* | 105 | 257,975 | **254,533 (−66.3%)** | 13,434,437 | 98.11% | **1.62M** | `0` folds, `search: 18`, `core_mem: 4`; *+183s from 30s oMLX batch timeouts + clean BM25 fail-open* |
| `D-live-compact` (`v1.3.5`) | `62400ae9a061` | ⚠️ `$DSH_HOME` ls | 12/12 (100%) | 273.6s | 142 | 154,021 | 145,730 | 10,112,834 | 98.56% | 1.23M | `0` folds, `live_compact_context: 139` |

*\*Note on `ultra_clean 256K` vs `512K`: because DSH ingress pruning bounded the active surface at `~159K` local accounted tokens (`~267K` provider tokens), both `256K` and `512K` avoided all 6 prefix-resetting folds and cut uncached prompt recomputation by **−64.8%**, while staying **27%–33% faster** than `D-live-compact`.*

### 3.2 `semantic_zh_en` (110K Raw Stream, 24×18KB Shards — Cross-Lingual ZH Questions → EN Postmortems)

| Arm / Config | Nonce | Clean Audit | Score | Wall Time | Steps | Peak Prompt | Uncached Input | Total Input | Cache Hit | CostEq | Compactions & Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B-core-attention`** (`90K` BM25) | `76953b23095a` | ✅ 0 bypass | 12/12 (100%) | 206.1s | 113 | 132,869 | 458,296 | 10,158,904 | 95.49% | 1.48M | 4 folds (`3 MID + 1 HEAVY`), `search: 72` (agent translated ZH → EN retries) |
| **`B-core-attention-256k`** (`256K` BM25) | `b33975e76266` | ✅ 0 bypass | **12/12 (100%)** | **80.9s (−60.7%)** | **64 (−43.4%)** | **102,310** | **99,185 (−78.4%)** | **4,249,201 (−58.2%)** | **97.67%** | **0.53M (−64.2%)** | **`0` folds**, `search: 28` |
| `B-core-attention` (`90K` + oMLX Hybrid `b=16, t=15s`, unclipped 16KB) | `d0d1468f7421` | ✅ 0 bypass | 11/12 (91.7%) | 339.6s | 122 | 186,364 | 780,291 | 13,786,371 | 94.34% | 2.13M | 6 folds, `search: 122`; 16KB×16 batches timed out → BM25 fail-open |
| `B-core-attention-256k` (`256K` + oMLX Hybrid `b=8, t=30s`, unclipped 16KB) | `00d7973c6742` | ❌ **Invalid** (`zstd` log read) | 12/12\* | 210.4s | 58 | 87,933 | 80,560 | 3,460,272 | 97.67% | 0.45M | First ZH `search_history` timed out at 30s (`8×8.9K tok`) → BM25 fallback missed → agent read host `.zstd` log |

> **Forensic Integrity Note**: `semantic_zh_en` on `256K + oMLX Hybrid (b=8, t=30s)` is explicitly disqualified above because the session audit detected a host session-log read (`zstd -dc ../sessions/...`) after the first Chinese `search_history` fell back to BM25 on a 30s timeout.

---

## 4. Model-Linked Parameter Tuning Guide (Actionable Recommendations)

### 4.1 Working Context Window (`window.work` / `cap` & `guards.stopLineTokens`)

| Chat Model Context Window | Recommended Preset / Cap | `window.work` | `guards.stopLineTokens` | Rationale (Measured) |
|---|---|---:|---:|---|
| **`128K`** (e.g. standard coding models) | `fusion` (`~90K` cap) | `65,536` | `110,000` | Validated on `pilot24`: `21/21 (100%)`, `39.5K` uncached, `97.41%` cache hit, `0` OOMs |
| **`200K – 256K`** | `long` (`~160K–180K` cap) | `131,072` | `200,000` | Preserves KV prefix across medium-long tasks while leaving `~25%` safety headroom |
| **`1M`** (e.g. DeepSeek V4.1 Flash 1M) | **`ultra-256k`** (`~262K` cap, sweet spot) or **`ultra-512k`** (`~516K` cap) | `229,376` – `458,752` | `800,000` – `850,000` | Cuts uncached input by **−64.8% to −78.4%**, raises cache hit to **`97.7%–98.5%`**, and slashes `semantic_zh_en` wall time by **−60.7%**; `256K` also keeps total cached-input bill bounded on ultra-long streams |

### 4.2 Embedding Endpoint Tuning (`recall.embedding` & `CORE_ATTENTION_EMBEDDING_*`)

| Embedding Deployment Class | Typical Throughput | `batchSize` | `maxBatchChars` | `maxInputChars` | `timeoutMs` | Notes |
|---|---|---:|---:|---:|---:|---|
| **Cloud / Datacenter GPU API** (OpenAI, SiliconFlow, vLLM on H100/MI300X) | `30K–100K+ tok/s` | `8–16` | `64,000–128,000` | `16,000` (unclipped) | `15,000` | Handles full 16KB tool outputs in `<2s/batch` |
| **Local Apple Silicon Small Model** (`0.5B–0.6B`, e.g. `bge-m3`, `Qwen3-Embedding-0.6B` MLX) | `~2,000–4,000 tok/s` | `8` | `24,000` (default) | `16,000` (unclipped) | `20,000` | Best local latency/quality balance; single 15KB doc takes `~3–5s` |
| **Local Apple Silicon 4B Model** (oMLX `Qwen3-Embedding-4B-MLX-4bit-DWQ`) | `~190–320 tok/s` | `4–8` | `8,000–16,000` | `16,000` *(short/medium sessions)* or pre-distilled *(large JSON streams)* | **`60,000`** *(covers 5s sleep wake-up + single 15KB doc `46.6s`)* | Exceptional semantic quality (`MRR 1.000`, `45.5 ms` warm query), but raw synchronous indexing of 24+ × 16KB JSON logs requires async background indexing + outlier-preserving pre-distillation (planned next milestone) |
