# Core Attention Benchmarks

Reproducible evaluation harness, synthetic long-horizon tasks, gate-replay tools, and A/B comparison reports for [Core Attention](https://github.com/core-attention/core-attention).

## Planned Layout

- `tasks/` — synthetic long-horizon benchmark generators with planted constraints & needles
- `eval/` — multi-arm A/B runners (`raw-window` vs `compaction-basic` vs `dsh-live-compact` vs `core-attention`), gate replay, and session metrics analyzers
- `reports/` — pre-registered evaluation designs, aggregated metrics, and charts

## License

Original evaluation harnesses, synthetic task generators, scripts, and reports in this repository are licensed under the **Apache 2.0-NC License** (`LicenseRef-Apache-2.0-NC`, based on [try-works/apachenc](https://github.com/try-works/apachenc)). See [`LICENSE`](./LICENSE).

External upstream benchmarks (such as [LoCoBench-Agent](https://github.com/SalesforceAIResearch/LoCoBench) or SWE-bench) are referenced or downloaded separately and remain governed by their own upstream licenses (e.g. Apache-2.0 / MIT); they are not relicensed by this repository.
