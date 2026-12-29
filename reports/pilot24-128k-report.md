# Pilot 5-Arm Benchmark Report (`pilot24`, 128K Window)

> Date: 2026-12-29  
> Model: **DeepSeek V4.1 Flash (1214)** (`contextWindow: 128,000`, `maxTokens: 16,384`)  
> Harness: DeepSeek Harness (`dsh 0.3.0-rc.2`), isolated headless profile, identical workspace template & prompt per arm  
> Task: `tasks.taskgen --files 24 --lines 100 --seed 42` (10-stage streaming telemetry pipeline over 24 daily JSONL logs with planted node quirks, anomalies, stdlib-only & UTC constraints, graded deterministically by `tasks.evaluator` against 21 hidden unit tests)

---

## 1. Headline Results (Paired 5-Arm Comparison, `seed=1`)

| Arm | Exit | Hidden Tests | Constraint Violations | Wall Time | Peak Prompt | Uncached Input | Cache Read | Total Input | Cache Hit | LLM Compactions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B-core-attention`** (`@core-attention/dsh`, 90K fusion) | **0** | **21 / 21 (100.0%)** | 0 | **135s** | 57,544 | **39,545** | **1,488,640** | **1,528,185** | 97.41% | **0** (`prune: 4`) |
| **`B-core-attention-tight`** (`@core-attention/dsh`, 57K tight) | **0** | **21 / 21 (100.0%)** | 0 | 148s | 56,624 | 39,734 | 1,845,248 | 1,884,982 | **97.89%** | **0** (`prune: 10`) |
| **`C-none`** (compaction disabled, ceiling probe) | **1 (OOM)** | 21 / 21* | 0 | 166s | 133,568 | 115,252 | 4,535,296 | 4,650,548 | 97.52% | 0 |
| **`A-basic`** (shipped `compaction-basic`) | 0 | 20 / 21 (95.2%) | 0 | 202s | 49,842 | 189,109 | 1,921,536 | 2,110,645 | 91.04% | 2 (`prune: 12`) |
| **`D-live-compact`** (`dsh-live-compact@1.3.5`) | 0 | 18 / 21 (85.7%) | 0 | 180s | 49,689 | 128,687 | 1,532,416 | 1,661,103 | 92.25% | 1 (`prune: 10`) |

*\*`C-none` finished writing the pipeline files just before overflowing the 128K window on its final turn (`CONTEXT_WINDOW_EXCEEDED`, `exit=1`).*

### Relative Comparison (`B-core-attention` vs Opponents)

- **vs `A-basic` (shipped `compaction-basic`)**:
  - Hidden-test pass rate: **+4.8 pp** (`21/21` vs `20/21`; `A-basic` failed `test_stage_06_correlate.test_within_window`)
  - Uncached input tokens (primary billing driver): **−79.1%** (`39,545` vs `189,109`)
  - Total input tokens: **−27.6%** (`1,528,185` vs `2,110,645`)
  - KV prefix cache hit rate: **+6.37 pp** (`97.41%` vs `91.04%`)
  - Wall-clock time: **−33.2%** (`135s` vs `202s`)
- **vs `D-live-compact` (`v1.3.5`)**:
  - Hidden-test pass rate: **+14.3 pp** (`21/21` vs `18/21`; `D-live-compact` failed all 3 tests in `test_stage_06_correlate`)
  - Uncached input tokens: **−69.3%** (`39,545` vs `128,687`)
  - Total input tokens: **−8.0%** (`1,528,185` vs `1,661,103`)
  - KV prefix cache hit rate: **+5.16 pp** (`97.41%` vs `92.25%`)
  - Wall-clock time: **−24.9%** (`135s` vs `180s`)
- **vs `C-none` (no compaction ceiling probe)**:
  - Avoided `CONTEXT_WINDOW_EXCEEDED` crash (`exit=0` vs `exit=1`)
  - Peak prompt size: **−56.9%** (`57,544` vs `133,568`)
  - Uncached input tokens: **−65.7%** (`39,545` vs `115,252`)
  - Total input tokens: **−67.1%** (`1,528,185` vs `4,650,548`)

---

## 2. Forensic Analysis (What Actually Happened Under the Hood)

1. **Why `C-none` crashed while `B-core-attention` stayed lean and lossless**:
   - Without compaction or tool-result pruning, reading 10+ full daily raw logs pushed `C-none` to **133,568** prompt tokens and **4.65M** cumulative input tokens, crashing with `CONTEXT_WINDOW_EXCEEDED`.
   - `B-core-attention` and `B-core-attention-tight` ran Step 1 tool-result pruning (`compaction/prune: 4` and `10`), holding provider peak prompt around **56.6K–57.5K** with **0 lossy LLM compactions** and **97.4%–97.9% KV cache hit rates**.
2. **Why `A-basic` and `D-live-compact` both lost Stage 6 accuracy and burned 3.3x–4.8x uncached input**:
   - Under a 128K window with `maxTokens = 16,384`, DSH's default `headroomTokens = 65,536` places the native compaction cliff at `~46K` tokens (`128K - 16.4K - 65.5K`).
   - Both `A-basic` (2 native LLM compactions at ~49.8K peak) and `D-live-compact` (1 native LLM compaction at ~49.7K peak) crossed that premature cliff, invalidating the KV cache prefix (`91.0%` / `92.3%` hit rate vs Core Attention's `97.4%` / `97.9%`) and causing Stage 6 (`correlate.py`) logic defects (`20/21` and `18/21`).
   - Core Attention replaces `compaction-basic`'s headroom cliff with its own explicit budget gate (`windowCap = 90,112` / `57,344`), avoiding unnecessary prefix rewrites when the working set fits cleanly.
3. **Important Scope Caveat & Calibration Finding**:
   - Because `B-core-attention` kept its accounted surface window at `37,318` tokens (below both the 90K and 57K caps), **Core Attention's `demote → MID → HEAVY` pyramid transitions and `search_history/read_history` recall loop did not need to fire in this 24-day Pilot (`transitions: 0`, `declined: under-budget`)**.
   - **Metering gap discovered**: Core Attention's `tokenMeter.measure(session)` reported `peak_total = 37,318` while provider-reported peak input was `57,544` (~20K delta from tool schemas, system/header framing, and tokenizer divergence). Accounting for this overhead (or syncing high-water budget calibration against observed provider `inputTokens`) is an actionable improvement for `@core-attention/dsh`.

---

## 3. Recommended Next Experiment (Phase 2 Heavy Stress)

To test **multi-cycle `demote → MID → HEAVY` pyramid transitions + lossless `search_history`/`read_history` recall** head-to-head against `A-basic` and `D-live-compact`:

1. Scale task size to `--files 60` (or `--files 120`, 300K–600K raw log volume) with `seeds 1 2 3` so every arm must undergo multiple compaction cycles;
2. Add a Core Attention arm calibrated for the ~20K schema/framing overhead (or `work: 24576` ablation) to verify pyramid recall quality under forced multi-cycle compression.
