# Parameter Cross-Matrix & Local oMLX Hybrid Embedding Benchmark

> Date: 2026-12-30  
> Core Attention Baseline: **`v0.1.0` / `v0.1.1`** + post-`v0.1.1` hybrid pipeline fixes (length-bucketed padded-budget batching `DEFAULT_BATCH_SIZE=8` / `DEFAULT_MAX_BATCH_CHARS=24000` with unclipped `DEFAULT_MAX_INPUT_CHARS=16000`, single-flight `activeFlush`, `tool/result/pruned` dedup, turn/compaction-gated Channel-1 recall, and cross-lingual salient-outlier `excerpt()`)  
> Chat Model: **DeepSeek V4.1 Flash (1214)** (`1M` window)  
> Local Embedding Endpoint: Apple Silicon **oMLX** (`/v1/embeddings`, models `Qwen3-Embedding-0.6B-MLX-4bit-DWQ` & `Qwen3-Embedding-4B-MLX-4bit-DWQ`, MRL `dimensions: 1024`, `vectorWeight: 0.6`, `rrfK: 60`)

---

## 1. Controlled Retrieval Quality: Pure BM25 vs Hybrid `0.6B` vs Hybrid `4B` (`48` docs, `12` target memos + `36` distractors)

Directly evaluated `@core-attention/core` (`BM25Index`) vs `@core-attention/retriever-hybrid` (`HybridRetriever`, `batchSize=8`, `dimensions=1024`) against live local oMLX for both `0.6B` and `4B`:

| Track | Retriever / Model | Recall@1 | Recall@3 | MRR | Avg Query Latency | Total 48-Doc + 24-Query Time | Warnings / Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|
| **A. Cross-Lingual ZH → EN Semantic** (0 lexical overlap, 12 Chinese queries → English postmortems) | Pure BM25 (`v0.1.1`) | 0 / 12 (0.0%) | 0 / 12 (0.0%) | 0.000 | 0.1 ms | <0.01 s | 0 |
| **A. Cross-Lingual ZH → EN Semantic** | **Hybrid RRF + oMLX `Qwen3-Embedding-0.6B-MLX-4bit-DWQ`** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | **124.2 ms** *(incl. 1.11s cold 48-doc batch)* | **1.71 s** | **0** |
| **A. Cross-Lingual ZH → EN Semantic** | Hybrid RRF + oMLX `Qwen3-Embedding-4B-MLX-4bit-DWQ` | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | 1,081.7 ms *(incl. cold 48-doc batch)* | 14.00 s | **0** |
| **B. Exact Identifier / Code Lookup** (12 verbatim IDs/thresholds, warm vectors) | Pure BM25 (`v0.1.1`) | 12 / 12 (100.0%) | 12 / 12 (100.0%) | 1.000 | 0.0 ms | — | 0 |
| **B. Exact Identifier / Code Lookup** (warm) | **Hybrid RRF + oMLX `Qwen3-Embedding-0.6B-MLX-4bit-DWQ`** | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | **17.7 ms** *(2.6× faster than 4B)* | **1.71 s** *(8.2× faster)* | **0** |
| **B. Exact Identifier / Code Lookup** (warm) | Hybrid RRF + oMLX `Qwen3-Embedding-4B-MLX-4bit-DWQ` | **12 / 12 (100.0%)** | **12 / 12 (100.0%)** | **1.000** | 45.5 ms | 14.00 s | **0** |

---

## 2. Local oMLX Distinct-Token Scaling Physics: `0.6B` vs `4B`

Probing live Apple Silicon oMLX with **distinct** JSON telemetry shards (`dimensions: 1024`; JSON punctuation + hex IDs tokenize densely at **~1.7 chars/token**):

| Input Chars / Doc | Prompt Tokens / Doc | `0.6B` `batch=1` | `0.6B` Throughput | `4B` `batch=1` | `4B` Throughput | `0.6B` Speedup | `0.6B` `batch=4` / `8` | `4B` `batch=4` / `8` |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| Cold wake-up (`5 tok`) | `5` | **0.91 s** | — | ~3.4 s | — | **3.7×** | — | — |
| `512` | `299` | **0.15 s** | **`1,991 tok/s`** | 1.01 s | `295 tok/s` | **6.8×** | — | — |
| `1,024` | `600` | **0.28 s** | **`2,112 tok/s`** | 1.85 s | `324 tok/s` | **6.5×** | — | — |
| `2,048` | `1,206` | **0.60 s** | **`2,018 tok/s`** | 3.86 s | `312 tok/s` | **6.5×** | **2.39 s** / **4.73 s** | 13.97 s / 29.75 s |
| `4,096` | `2,414` | **1.54 s** | **`1,569 tok/s`** | 8.20 s | `294 tok/s` | **5.3×** | **6.76 s** / **13.78 s** | 33.36 s / >65 s |
| `8,192` | `4,832` | **3.91 s** | **`1,237 tok/s`** | 20.30 s | `238 tok/s` | **5.2×** | — | >80 s / >160 s |
| **`15,120` (unclipped)** | **`8,952`** | **11.43 s** | **`783 tok/s`** | 46.62 s | `192 tok/s` | **4.1×** | **46.33 s** (`b=4`) / **23.46 s** (`b=2`) | >185 s / >370 s |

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
| **`B-core-attention-256k`** (`256K` + oMLX **`0.6B`** Hybrid, **post-fix**, `maxBatchChars=24K, t=45s`, unclipped 16KB) | `0719ea44c935` | ✅ **0 bypass** | **12/12 (100%)** | 309.2s\* | **46** | **100,919** | **96,866** | **2,714,978** | 96.43% | **0.37M** | **15/15 real RRF (`0` fallbacks, `0` timeouts), `read_history: 0`**, `9/15` surfaced English postmortem directly in `search_history` excerpt (`−30.2%` CostEq vs `256K` BM25, `−75.0%` vs `90K` BM25) |
| `B-core-attention-256k` (`256K` + oMLX `0.6B` Hybrid, pre-fix, `maxBatchChars=24K, t=30s`, unclipped 16KB) | `9d5191fc4243` | ✅ 0 bypass | `exit=124` (900s cap) | 900.0s | 70 | — | 145,038 | 5,628,558 | 97.42% | — | 29/29 real RRF (`0` fallbacks), but pre-fix per-step `_injectRecallBlock` + duplicate pruned copies burned `708.2s` during ingestion |
| `B-core-attention-256k` (`256K` + oMLX `4B` Hybrid `b=8, t=30s`, unclipped 16KB) | `00d7973c6742` | ❌ **Invalid** (`zstd` log read) | 12/12\* | 210.4s | 58 | 87,933 | 80,560 | 3,460,272 | 97.67% | 0.45M | First ZH `search_history` timed out at 30s (`8×8.9K tok`) → BM25 fallback missed → agent read host `.zstd` log |

*\*Phase breakdown of the verified `309.2s` post-fix `0.6B` E2E run: **Phase 1 (24-shard ingestion) = `58.0s`** (down from `708.2s` pre-fix — **12.2× faster**); **Phase 2 (single-flight 24×16KB local 0.6B embedding + 15 RRF queries + final JSON audit) = `246.1s`** (~220s physical Apple Silicon 0.6B prefill of ~215K unclipped JSON tokens + ~26s LLM/audit).*

> **Five Verified Engineering Fixes That Unlocked `900s (0/12)` → `309.2s (12/12, 0.37M CostEq)`**:
> 1. **Turn/compaction-gated Channel-1 `_injectRecallBlock`** (`orchestrator.ts`): only refreshes Channel-1 recall on a new `user/message` or after a compaction/offload transition (cut 24-shard ingestion from `708.2s` → `58.0s`).
> 2. **Skip DSH `compaction/prune` duplicate `tool/result` copies** (`dsh-log-port.ts`): maps pruned replacement events (whose `sourceEventSeqs` points to another `tool/result`) to `tool/result/pruned` so `LogIndex` embeds each raw shard once.
> 3. **Cross-lingual salient-outlier `excerpt()`** (`log-index.ts`): when literal substring match finds no hit (ZH query → EN shard), preserves a 160-char header + surfaces the highest-salience outlier prose line (`Postmortem note:` directly inside `search_history`, reducing `read_history` calls to **`0`**).
> 4. **Single-flight `activeFlush` lock** (`hybrid.ts`): parallel `search_history` tool calls emitted in the same assistant step share one pending flush instead of stampeding the embedding server with duplicate batches.
> 5. **Length-bucketed padded-budget batching** (`hybrid.ts`): sorts pending docs by clipped length and bounds `(chunk.length + 1) × maxDocChars <= maxBatchChars`, preventing mixed `[50B, 50B, 15KB]` batches from triggering a `2.2×` sequence-padding latency blowup (`18.2s` solo → `39.9s` mixed on local MLX).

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
| **Local Apple Silicon Small Model (Recommended Local Default)** (`Qwen3-Embedding-0.6B-MLX-4bit-DWQ`) | **`783–2,112 tok/s`** | `8` | `24,000` (default) | `16,000` (unclipped) | `25,000–30,000` | **Best local speed/quality sweet spot**: matches `4B` (`100% R@1 / MRR 1.000` ZH→EN & exact), **2.6× faster warm queries (`17.7 ms`)**, **4.1×–6.8× faster prefill** (`11.4s` for unclipped 15KB JSON), **0 timeouts / 29/29 live RRF hits** |
| **Local Apple Silicon 4B Model** (oMLX `Qwen3-Embedding-4B-MLX-4bit-DWQ`) | `~190–320 tok/s` | `4–8` | `8,000–16,000` | `16,000` *(short/medium sessions)* or pre-distilled *(large JSON streams)* | **`60,000`** *(covers 5s sleep wake-up + single 15KB doc `46.6s`)* | Exceptional semantic quality (`MRR 1.000`, `45.5 ms` warm query), but raw synchronous indexing of 24+ × 16KB JSON logs requires async background indexing + outlier-preserving pre-distillation (planned next milestone) |
