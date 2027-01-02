"""Standalone synthetic long-horizon benchmark tasks for Core Attention.

The package is pure standard library and has no import-time dependency on the
rest of the repository. Use it via:

    python3 -m tasks.taskgen --dest generated_tasks/demo --files 12
    python3 -m tasks.evaluator --workspace <solved-workspace> --assets generated_tasks/demo/eval_assets

Modules:
  - `tasks.tokens`     — CJK-aware token estimation and window-safe truncation
  - `tasks.taskgen`    — deterministic task generator (specs, planted-needle dataset,
                         hidden unittest assets, probes, optional synthetic transcript)
  - `tasks.long_forensics` — chained-shard delayed-audit forensics generator & grader
  - `tasks.continuous_evolution` — multi-epoch continuous-evolution generator & grader
  - `tasks.evaluator`  — deterministic hidden-unittest + constraint checker
"""

from __future__ import annotations

from .tokens import count_cjk, estimate_tokens, truncate_for_window

__all__ = ["count_cjk", "estimate_tokens", "truncate_for_window"]
