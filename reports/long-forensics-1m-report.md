# Long-Context Forensics Benchmark Report (361K Smoke & 1.8M Ultra-Long on 1M Window)

> Date: 2026-12-29  
> Model: **DeepSeek V4.1 Flash (1214)** (real native **`contextWindow: 1,000,000`**, `maxTokens: 16,384`)  
> Harness: DeepSeek Harness (`dsh 0.3.0-rc.2`), isolated headless profile, identical workspace & prompt per arm  
> Benchmark: `tasks.long_forensics` — sequential chained telemetry shards with 12 verbatim `[INCIDENT_FINDING]` needles planted dead-center across Early / Mid / Late thirds, followed by `unlock_audit.py` which **deletes the source bundle** and unlocks 12 delayed exact-match forensic questions graded deterministically (`0/12`–`12/12`).

---

## 1. Stage 1 — ~230K Stream Smoke (`smoke220k`: 16 shards, 361K Real Provider Tokens)

Each shard is ~54 KB; total raw stream measured **361,144** real provider tokens in `A-basic` (uncompacted inside the 1M window).

| Arm | Score (Early / Mid / Late) | Wall Time | Peak Prompt | Uncached Input | Cache Read | Total Input | Output | Steps | Recall Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B-core-attention`** (`@core-attention/dsh`, 90K) | **12/12 (4/4, 4/4, 4/4)** | **41.2s** | **54,130** | **48,499** | **854,272** | **902,771** | **3,011** | **25** | `search_history: 2` |
| **`A-basic`** (1M native, no compact) | 12/12 (4/4, 4/4, 4/4) | 73.0s | 361,144 | 356,448 | 6,689,792 | 7,046,240 | 3,115 | 28 | 0 |
| **`D-live-compact`** (`v1.3.5`) | 12/12 (4/4, 4/4, 4/4) | 159.6s | 103,518 | 95,939 | 5,010,176 | 5,106,115 | 11,671 | 85 | `live_compact_context: 60` |

**Takeaways (361K Smoke)**:
- **`B-core-attention` vs `A-basic`**: identical **12/12** accuracy with **−87.2%** total input (`0.90M` vs `7.05M`), **−86.4%** uncached input (`48.5K` vs `356.4K`), **−85.0%** peak prompt, and **−43.5%** wall time (`41.2s` vs `73.0s`).
- **`B-core-attention` vs `D-live-compact@1.3.5`**: identical **12/12** accuracy with **−82.3%** total input (`0.90M` vs `5.11M`), **−49.4%** uncached input, **−74.2%** wall time (**3.87× faster**), and **2** global BM25 `search_history` calls vs **60** per-card `live_compact_context` calls.

---

## 2. Stage 2 — Ultra-Long Stress Exceeding the 1M Native Window (1.69M–1.8M Real Tokens)

### 2.1 Native Window Ceiling & Baseline Behavior (`ultra1600k`: 75 shards, 4.07 MB raw)

| Arm | Exit | Shards Reached | Score | Wall Time | Peak Prompt | Uncached Input | Total Input | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`C-none`** (compaction disabled) | **1** | 48 / 75 | **0/12** | 148.2s | **1,024,819** | 1,021,476 | 24,828,964 | Hard crash: `400 CONTEXT_WINDOW_EXCEEDED` (`1,062,799 > 1,048,576` max limit) |
| **`A-basic`** (shipped `compaction-basic`) | 0 | 16 / 75 | **0/12** | 36.3s | 355,276 | 350,569 | 3,102,057 | Premature stop under unpruned 355K context bloat ("pause to report progress: 16/75") |

> **Production Bug Caught & Fixed During First 1.69M Run**: When `B-core-attention` first crossed its 90K budget at step 65 on log-heavy shards, `localFold` returned a `SummaryResult` without `provider`/`model`, triggering DSH `0.3.0-rc.2`'s strict JSON-serializable check (`session event "compaction/summary" carries non-JSON-serializable data`). Fixed in `packages/adapter-dsh/src/engine.ts` by populating `provider: 'core-attention-local'` and `model: 'extractive-fold'`/`'offload-preview'`.  
> We also discovered DSH's 50 KB per-tool-result formatter cap was spilling the middle of 54 KB shards to temp files; for the clean head-to-head below, shard size was set to **44 KB** (`0` spill files) across **88 shards** (`3.89 MB` / **~1.8M real tokens**).

### 2.2 Clean Zero-Spill 1.8M Head-to-Head (`ultra1600k_clean`: 88 shards, 4.38 MB ingested, `spill=0`, `suspicious=0`)

| Metric | **`B-core-attention`** (`@core-attention/dsh`) | **`D-live-compact`** (`v1.3.5`) | Core Attention vs Live Compact |
|---|---:|---:|---|
| **Hidden Audit Score (Early / Mid / Late)** | **12/12 (4/4, 4/4, 4/4)** | 12/12 (4/4, 4/4, 4/4) | Tied **100%** |
| **Spill Files / Policy Violations** | `0` / `0` | `0` / `0` | 100% clean & fair |
| **Wall-Clock Time** | **158.7s (2m 39s)** | **877.2s (14m 37s)** | **−81.9% (5.53× faster)** |
| **Total LLM Steps** | **96** | **409** | **−76.5% (4.26× fewer steps)** |
| **Recall Tool Calls** | **`search_history`: 11** | **`live_compact_context`: 317** | **−96.5% (28.8× fewer calls)** |
| **Peak Prompt Size** | **184,529** | **607,594** | **−69.6% (3.29× smaller peak)** |
| **Total Input Tokens** | **10,326,205 (10.3M)** | **78,784,509 (78.8M)** | **−86.9% (7.63× less total input)** |
| **Cache Read Tokens** | **9,439,488 (9.4M)** | **77,907,456 (77.9M)** | **−87.9% (8.25× less cache read)** |
| **Output Tokens** | **8,552** | **48,783** | **−82.5% (5.70× less output)** |
| **Uncached Input Tokens** | 886,717 (`91.41%` hit) | 877,053 (`98.89%` hit) | +1.1% (from 5 prefix-resetting `demote→MID` folds) |
| **Compactions Committed** | **5 `demote→MID` (`llm_calls: 0`, `localFold: 5`, `failed: 0`)** | 0 (`prune: 6`) | **0 LLM compaction calls**, 77,791 tokens folded locally |

### Estimated Effective Cost Index (at standard 0.1× cache-read & 3× output pricing)

- **`B-core-attention`**: `886.7K + 0.1 × 9,439.5K + 3 × 8.6K` = **`1.86M` cost-equivalent tokens**
- **`D-live-compact@1.3.5`**: `877.1K + 0.1 × 77,907.5K + 3 × 48.8K` = **`8.81M` cost-equivalent tokens** (**4.75× higher total cost**)

---

## 3. Architectural Conclusions

1. **Beyond 1M Native Windows, Global Indexed Recall Scales `O(queries)` Instead of `O(shards)`**:
   - Across 88 shards (~1.8M real tokens), `D-live-compact`'s per-card archive lookup required **317 `live_compact_context` calls** across **409 steps** (14m 37s, 78.8M input tokens, 607K peak prompt).
   - Core Attention's session-wide BM25 × Salience `LogIndex` retrieved all 12 Early/Mid/Late verbatim facts in **11 `search_history` calls** across **96 steps** (2m 39s, 10.3M input tokens, 184K peak prompt), while 5 zero-LLM `localFold` `demote → MID` transitions held window pressure cleanly below 20% of the 1M ceiling.
2. **Next Optimization Opportunity**:
   - Each of Core Attention's 5 `demote → MID` transitions reset the prefix cache (~150K uncached tokens per fold), leaving uncached input (`886.7K`) roughly equal to `D-live-compact` (`877.1K`). Adding a 1M-class preset with a larger work tier (e.g., `work: 131072`) or higher `growthFloorTokens` will cut transition frequency in half and push uncached input well below `D-live-compact` as well.
