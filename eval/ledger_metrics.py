#!/usr/bin/env python3
"""Summarize Core Attention JSONL ledgers.

Core Attention's runtime `Ledger` appends one JSON object per line to a JSONL file
(`ledger.path` in the plugin config / `CORE_ATTENTION_LEDGER_PATH`). Each record has a
`kind`:

  - `window`     — the accounted window at one request: `total`, `work`, `cap`,
                   `overBudget`, `tierTokens`, `tierCounts`, `convergence`, `sessionId`
  - `transition` — one committed tier transition: `op` (`demote` | `merge`), `to`,
                   `fromTokens`, `shadowedTokens`, `sessionId`
  - `decision`   — one gate verdict / commit / observe / failure: `action`, `reason`,
                   `sessionId`, `step`, `op`, `fromTokens`, ...
  - `usage`      — one provider usage report, normalized: `inputTokens`,
                   `outputTokens`, `cacheReadTokens`, `cacheWriteTokens`,
                   `uncachedInputTokens`, `cacheHitRate`, `sessionId`

This module reads such a ledger (or several, e.g. rotated generations) and reports
per-session and aggregate statistics with no dependencies beyond the standard library.
It is both a CLI and an importable module (`summarize_ledger` / `summarize_sessions`).

Usage:
    python3 eval/ledger_metrics.py <ledger.jsonl> [more...] [--json]
    python3 eval/ledger_metrics.py --selftest

With `--json`, emits one JSON object (sessions + aggregate) instead of text.
"""

from __future__ import annotations

import collections
import json
import math
import sys

# Reason tags a gate decline can carry. These mirror `SessionWindow.shouldCompact`
# (`under-budget`, `no-growth`, `saturated`, `fruitless`, `cooldown`, `turn-budget`)
# and the hard transition guards (`retains-tail`, `prefix-protected`,
# `reasoning-protected`). `invalid-span` and `no-transition` are also declines but are
# structural, so they are counted under "other" rather than in the named table.
DECLINE_REASONS = (
    "under-budget",
    "no-growth",
    "saturated",
    "fruitless",
    "cooldown",
    "turn-budget",
    "retains-tail",
    "prefix-protected",
    "reasoning-protected",
)

# Committed transition ops and offload reasons carried by `decision` records.
TRANSITION_OPS = ("demote", "merge")
OFFLOAD_REASON_PREFIX = "offload-"

# Provider usage keys recognized when normalizing a usage record. A ledger's own
# `usage` records are already normalized, but a raw provider usage object passed
# through (or a benchmark record) may use any of these shapes.
_USAGE_INPUT_KEYS = ("prompt_tokens", "input_tokens", "inputTokens")
_USAGE_OUTPUT_KEYS = ("completion_tokens", "output_tokens", "outputTokens")


def _is_object(value) -> bool:
    return isinstance(value, dict)


def _non_neg(value) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            return max(0.0, float(value))
        return 0.0
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0.0
        try:
            parsed = float(text)
        except ValueError:
            return 0.0
        return max(0.0, parsed) if math.isfinite(parsed) else 0.0
    return 0.0


def _pick(usage: dict, keys) -> float:
    """First defined key's value as a non-negative number, preserving an explicit 0."""
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return _non_neg(value)
    return 0.0


def normalize_usage(usage) -> dict:
    """Normalize one provider usage object into finite non-negative counters.

    Accepts OpenAI-, Anthropic-, DeepSeek- and camelCase-shaped objects, plus the
    exclusive-input shape where `totalTokens = inputTokens + outputTokens +
    cacheReadTokens + cacheWriteTokens` (some adapters report `inputTokens` as the
    uncached half only). When that shape is detected, `inputTokens` is widened to the
    full prompt and `uncachedInputTokens` is the raw uncached count.

    Returns `{inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens,
    uncachedInputTokens, cacheHitRate}`.
    """
    zero = {
        "inputTokens": 0.0,
        "outputTokens": 0.0,
        "cacheReadTokens": 0.0,
        "cacheWriteTokens": 0.0,
        "uncachedInputTokens": 0.0,
        "cacheHitRate": 0.0,
    }
    if not _is_object(usage):
        return zero

    raw_input = _pick(usage, _USAGE_INPUT_KEYS)
    output_tokens = _pick(usage, _USAGE_OUTPUT_KEYS)

    details = usage.get("prompt_tokens_details")
    details = details if _is_object(details) else {}
    cache_read_tokens = _non_neg(
        _first_defined(
            usage.get("cache_read_input_tokens"),
            details.get("cached_tokens"),
            usage.get("prompt_cache_hit_tokens"),
            usage.get("cached_tokens"),
            usage.get("cacheReadTokens"),
        )
    )
    cache_write_tokens = _non_neg(
        _first_defined(
            usage.get("cache_creation_input_tokens"),
            usage.get("cacheWriteTokens"),
        )
    )
    total_tokens = _non_neg(_first_defined(usage.get("total_tokens"), usage.get("totalTokens")))

    # Exclusive-input shape: total equals the sum of all four parts (tolerance 2 for
    # provider rounding), with a non-zero cache component.
    exclusive = (
        total_tokens > 0
        and (cache_read_tokens + cache_write_tokens) > 0
        and abs(raw_input + output_tokens + cache_read_tokens + cache_write_tokens - total_tokens) <= 2
    )
    if exclusive:
        input_tokens = raw_input + cache_read_tokens + cache_write_tokens
        uncached_input = raw_input
    else:
        input_tokens = raw_input
        uncached_input = max(0.0, input_tokens - cache_read_tokens)
    cache_hit_rate = min(1.0, cache_read_tokens / input_tokens) if input_tokens > 0 else 0.0

    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cacheReadTokens": cache_read_tokens,
        "cacheWriteTokens": cache_write_tokens,
        "uncachedInputTokens": uncached_input,
        "cacheHitRate": cache_hit_rate,
    }


def _first_defined(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _usage_from_record(record: dict) -> dict | None:
    """Extract normalized usage from a record, or None if it carries no usage.

    Ledger `usage` records are flat (normalized fields on the record itself). A
    record may also nest usage at `record["usage"]` or `record["metrics"]["usage"]`.
    A record with no recognizable token key returns None so non-LLM records are not
    counted as zero-token requests.
    """
    if not _is_object(record):
        return None
    if record.get("kind") == "usage":
        # The normalized fields live on the record itself.
        return normalize_usage(record)
    nested = record.get("usage")
    if _is_object(nested):
        return normalize_usage(nested)
    metrics = record.get("metrics")
    if _is_object(metrics):
        if _is_object(metrics.get("usage")):
            return normalize_usage(metrics["usage"])
        if any(key in metrics for key in _USAGE_INPUT_KEYS + _USAGE_OUTPUT_KEYS):
            return normalize_usage(metrics)
    if any(key in record for key in _USAGE_INPUT_KEYS + _USAGE_OUTPUT_KEYS):
        return normalize_usage(record)
    return None


def _new_bucket() -> dict:
    return {
        "records": 0,
        "record_kinds": collections.Counter(),
        "sessions": [],
        "window": {
            "count": 0,
            "peak_total": None,
            "final_total": None,
            "peak_work": None,
            "final_work": None,
            "over_budget": 0,
        },
        "transitions": {
            "count": 0,
            "demote": 0,
            "merge": 0,
            "offload": 0,
            "shadowed_total": 0.0,
        },
        "declined": collections.Counter(),
        "declined_other": collections.Counter(),
        "decisions": {
            "decline": 0,
            "commit": 0,
            "observe": 0,
            "failed": 0,
            "other": 0,
        },
        "offload": {"commits": 0, "by_reason": collections.Counter(), "shadowed_total": 0.0},
        "usage": {
            "requests": 0,
            "inputTokens": 0.0,
            "outputTokens": 0.0,
            "cacheReadTokens": 0.0,
            "cacheWriteTokens": 0.0,
            "uncachedInputTokens": 0.0,
        },
    }


def _apply_record(bucket: dict, record: dict) -> None:
    """Fold one ledger record into a bucket (mutates ``bucket``)."""
    if not _is_object(record):
        return
    bucket["records"] += 1
    kind = record.get("kind")
    if not isinstance(kind, str) or not kind:
        kind = "<none>"
    bucket["record_kinds"][kind] += 1
    session_id = record.get("sessionId")
    if isinstance(session_id, str) and session_id and session_id not in bucket["sessions"]:
        bucket["sessions"].append(session_id)

    if kind == "window":
        window = bucket["window"]
        window["count"] += 1
        total = record.get("total")
        work = record.get("work")
        if isinstance(total, (int, float)):
            window["peak_total"] = total if window["peak_total"] is None else max(window["peak_total"], total)
            window["final_total"] = total
        if isinstance(work, (int, float)):
            window["peak_work"] = work if window["peak_work"] is None else max(window["peak_work"], work)
            window["final_work"] = work
        if record.get("overBudget") is True:
            window["over_budget"] += 1
    elif kind == "transition":
        transitions = bucket["transitions"]
        transitions["count"] += 1
        op = record.get("op")
        if op == "demote":
            transitions["demote"] += 1
        elif op == "merge":
            transitions["merge"] += 1
        elif op == "offload":
            transitions["offload"] += 1
        shadowed = record.get("shadowedTokens")
        if isinstance(shadowed, (int, float)):
            transitions["shadowed_total"] += shadowed
    elif kind == "decision":
        action = record.get("action")
        reason = record.get("reason")
        if action == "decline":
            bucket["decisions"]["decline"] += 1
            if reason in DECLINE_REASONS:
                bucket["declined"][reason] += 1
            else:
                bucket["declined_other"][str(reason) if reason is not None else "unknown"] += 1
        elif action == "commit":
            bucket["decisions"]["commit"] += 1
            if reason in ("demoted", "merged"):
                # A committed demote/merge decision is the authoritative op counter
                # for transitions; `transition` records carry the same event when
                # emitted, so we count commits here and transitions separately.
                pass
            elif isinstance(reason, str) and reason.startswith(OFFLOAD_REASON_PREFIX):
                bucket["offload"]["commits"] += 1
                bucket["offload"]["by_reason"][reason[len(OFFLOAD_REASON_PREFIX):] or "unknown"] += 1
                from_tokens = record.get("fromTokens")
                if isinstance(from_tokens, (int, float)):
                    bucket["offload"]["shadowed_total"] += from_tokens
        elif action == "observe":
            bucket["decisions"]["observe"] += 1
        elif action == "failed":
            bucket["decisions"]["failed"] += 1
        else:
            bucket["decisions"]["other"] += 1

    usage = _usage_from_record(record)
    if usage is not None:
        totals = bucket["usage"]
        totals["requests"] += 1
        totals["inputTokens"] += usage["inputTokens"]
        totals["outputTokens"] += usage["outputTokens"]
        totals["cacheReadTokens"] += usage["cacheReadTokens"]
        totals["cacheWriteTokens"] += usage["cacheWriteTokens"]
        totals["uncachedInputTokens"] += usage["uncachedInputTokens"]


def _finalize_bucket(bucket: dict) -> dict:
    """Turn a bucket's counters into plain JSON-serializable stats."""
    usage = dict(bucket["usage"])
    input_tokens = usage["inputTokens"]
    # Weighted cache hit rate is recomputed from totals, never averaged across
    # requests: a 10-token call must not weigh the same as a 10k-token call.
    usage["cacheHitRate"] = min(1.0, usage["cacheReadTokens"] / input_tokens) if input_tokens > 0 else 0.0
    usage["uncachedInputTokens"] = max(0.0, input_tokens - usage["cacheReadTokens"])
    for key in ("inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens", "uncachedInputTokens"):
        usage[key] = int(usage[key]) if float(usage[key]).is_integer() else usage[key]
    usage["cacheHitRate"] = round(usage["cacheHitRate"], 6)

    declined = {reason: int(bucket["declined"].get(reason, 0)) for reason in DECLINE_REASONS}
    declined_total = sum(int(v) for v in bucket["declined"].values()) + sum(
        int(v) for v in bucket["declined_other"].values()
    )
    transitions = dict(bucket["transitions"])
    transitions["shadowed_total"] = int(transitions["shadowed_total"]) if float(transitions["shadowed_total"]).is_integer() else transitions["shadowed_total"]
    offload = {
        "commits": bucket["offload"]["commits"],
        "by_reason": dict(bucket["offload"]["by_reason"]),
        "shadowed_total": int(bucket["offload"]["shadowed_total"]) if float(bucket["offload"]["shadowed_total"]).is_integer() else bucket["offload"]["shadowed_total"],
    }
    return {
        "records": bucket["records"],
        "record_kinds": dict(bucket["record_kinds"]),
        "sessions": list(bucket["sessions"]),
        "window": dict(bucket["window"]),
        "transitions": transitions,
        "declined": declined,
        "declined_other": dict(bucket["declined_other"]),
        "declined_total": declined_total,
        "decisions": dict(bucket["decisions"]),
        "offload": offload,
        "usage": usage,
    }


def _records_from_paths(paths) -> list:
    """Read JSONL ledger files into a flat list of record dicts (tolerates torn lines)."""
    records = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    # A torn final line is expected while a ledger is still being written.
                    continue
                if _is_object(record):
                    records.append(record)
    return records


def summarize_sessions(records) -> dict:
    """Group ledger records by `sessionId` and compute per-session + aggregate stats.

    Records without a `sessionId` are attributed to the synthetic session `"unknown"`.
    Returns `{"sessions": {id: stats}, "aggregate": stats, "total_records": int}`.
    """
    per_session = {}
    aggregate_bucket = _new_bucket()
    for record in records:
        if not _is_object(record):
            continue
        session_id = record.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            session_id = "unknown"
        bucket = per_session.get(session_id)
        if bucket is None:
            bucket = per_session[session_id] = _new_bucket()
        _apply_record(bucket, record)
        _apply_record(aggregate_bucket, record)

    sessions = {session_id: _finalize_bucket(bucket) for session_id, bucket in per_session.items()}
    return {
        "sessions": sessions,
        "aggregate": _finalize_bucket(aggregate_bucket),
        "total_records": aggregate_bucket["records"],
    }


def summarize_ledger(paths) -> dict:
    """Read one or more JSONL ledger files and summarize them."""
    if isinstance(paths, (str, bytes)):
        paths = [paths]
    return summarize_sessions(_records_from_paths(list(paths)))


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render_block(title: str, stats: dict, indent: str = "") -> list:
    window = stats["window"]
    transitions = stats["transitions"]
    usage = stats["usage"]
    declined = stats["declined"]
    declined_line = ", ".join(f"{reason} {count}" for reason, count in declined.items() if count)
    lines = [
        f"{indent}== {title}",
        f"{indent}   records {stats['records']}  sessions {len(stats['sessions'])}  kinds {stats['record_kinds'] or '{}'}",
        f"{indent}   window: peak total {_fmt(window['peak_total'])}  final total {_fmt(window['final_total'])}  "
        f"peak work {_fmt(window['peak_work'])}  final work {_fmt(window['final_work'])}  "
        f"over-budget {window['over_budget']}/{window['count']}",
        f"{indent}   transitions: {transitions['count']} (demote {transitions['demote']}, merge {transitions['merge']}, "
        f"offload {transitions['offload']}), shadowed {_fmt(transitions['shadowed_total'])} tokens",
        f"{indent}   declined: {stats['declined_total']} total ({declined_line or 'none'})"
        + (f"  other {stats['declined_other']}" if stats["declined_other"] else ""),
        f"{indent}   offload commits: {stats['offload']['commits']} by reason {stats['offload']['by_reason'] or '{}'} "
        f"shadowed {_fmt(stats['offload']['shadowed_total'])} tokens",
        f"{indent}   usage: requests {usage['requests']}  input {usage['inputTokens']:,}  output {usage['outputTokens']:,}  "
        f"cacheRead {usage['cacheReadTokens']:,}  cacheWrite {usage['cacheWriteTokens']:,}  "
        f"uncached {usage['uncachedInputTokens']:,}  cacheHitRate {_fmt(usage['cacheHitRate'])}",
    ]
    return lines


def render(summary: dict) -> str:
    """Human-readable per-session blocks followed by the aggregate block."""
    lines = []
    for session_id, stats in sorted(summary["sessions"].items()):
        lines += _render_block(session_id, stats)
        lines.append("")
    lines += _render_block("AGGREGATE", summary["aggregate"])
    return "\n".join(lines)


def selftest() -> int:
    """Assert exact stats on a hand-built multi-session ledger. No files, no model calls."""
    failed = []

    def check(name, actual, want):
        if actual != want:
            failed.append((name, actual, want))
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    records = [
        # session s1: window + demote + merge + one offload commit
        {"ts": 1, "kind": "window", "sessionId": "s1", "total": 70000, "work": 40000, "cap": 90112,
         "overBudget": False, "tierTokens": {"LIGHT": 0, "MID": 0, "HEAVY": 0}, "convergence": {"step": 1}},
        {"ts": 2, "kind": "usage", "sessionId": "s1", "inputTokens": 5000, "outputTokens": 50,
         "cacheReadTokens": 4000, "cacheWriteTokens": 0, "uncachedInputTokens": 1000, "cacheHitRate": 0.8},
        {"ts": 3, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "under-budget", "step": 2},
        {"ts": 4, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "under-budget", "step": 3},
        {"ts": 5, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "no-growth", "step": 4},
        {"ts": 6, "kind": "transition", "sessionId": "s1", "op": "demote", "to": "MID", "fromTokens": 20000,
         "shadowedTokens": 12000},
        {"ts": 7, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "demoted", "step": 5},
        {"ts": 8, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "reasoning-protected", "step": 6},
        {"ts": 9, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "retains-tail", "step": 7},
        {"ts": 10, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "offload-size",
         "op": "offload", "fromTokens": 5000, "step": 8},
        {"ts": 11, "kind": "window", "sessionId": "s1", "total": 95000, "work": 66000, "cap": 90112,
         "overBudget": True, "tierTokens": {"LIGHT": 0, "MID": 3000, "HEAVY": 0}, "convergence": {"step": 9}},
        {"ts": 12, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "turn-budget", "step": 10},
        {"ts": 13, "kind": "transition", "sessionId": "s1", "op": "merge", "to": "HEAVY", "fromTokens": 9000,
         "shadowedTokens": 8000},
        {"ts": 14, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "merged", "step": 11},
        {"ts": 15, "kind": "usage", "sessionId": "s1", "inputTokens": 8000, "outputTokens": 100,
         "cacheReadTokens": 6000, "cacheWriteTokens": 0, "uncachedInputTokens": 2000, "cacheHitRate": 0.75},
        # session s2: one saturated decline, one prefix-protected, raw provider-shaped usage
        {"ts": 16, "kind": "window", "sessionId": "s2", "total": 50000, "work": 30000, "cap": 90112,
         "overBudget": False},
        {"ts": 17, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "saturated", "step": 1},
        {"ts": 18, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "prefix-protected", "step": 2},
        {"ts": 19, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "cooldown", "step": 3},
        {"ts": 20, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "fruitless", "step": 4},
        {"ts": 21, "kind": "usage", "sessionId": "s2", "prompt_tokens": 3000, "completion_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 1000}},
        # a record with no sessionId goes to "unknown"
        {"ts": 22, "kind": "window", "total": 10000, "work": 5000, "cap": 90112, "overBudget": False},
        # torn/non-object lines are skipped by the reader; a bad record kind is tolerated
        {"ts": 23, "kind": "unknown-kind", "sessionId": "s2"},
    ]

    summary = summarize_sessions(records)
    s1 = summary["sessions"]["s1"]
    s2 = summary["sessions"]["s2"]

    check("aggregate total_records", summary["total_records"], len(records))
    check("session ids", sorted(summary["sessions"]), ["s1", "s2", "unknown"])
    check("s1 window peak_total", s1["window"]["peak_total"], 95000)
    check("s1 window final_total", s1["window"]["final_total"], 95000)
    check("s1 window peak_work", s1["window"]["peak_work"], 66000)
    check("s1 window final_work", s1["window"]["final_work"], 66000)
    check("s1 window over_budget", s1["window"]["over_budget"], 1)
    check("s1 transitions demote", s1["transitions"]["demote"], 1)
    check("s1 transitions merge", s1["transitions"]["merge"], 1)
    check("s1 transitions shadowed_total", s1["transitions"]["shadowed_total"], 20000)
    check("s1 declined under-budget", s1["declined"]["under-budget"], 2)
    check("s1 declined no-growth", s1["declined"]["no-growth"], 1)
    check("s1 declined reasoning-protected", s1["declined"]["reasoning-protected"], 1)
    check("s1 declined retains-tail", s1["declined"]["retains-tail"], 1)
    check("s1 declined turn-budget", s1["declined"]["turn-budget"], 1)
    check("s1 declined total", s1["declined_total"], 6)
    check("s1 offload size commits", s1["offload"]["by_reason"], {"size": 1})
    check("s1 offload shadowed_total", s1["offload"]["shadowed_total"], 5000)
    check("s1 usage requests", s1["usage"]["requests"], 2)
    check("s1 usage inputTokens", s1["usage"]["inputTokens"], 13000)
    check("s1 usage outputTokens", s1["usage"]["outputTokens"], 150)
    check("s1 usage cacheReadTokens", s1["usage"]["cacheReadTokens"], 10000)
    check("s1 usage uncachedInputTokens", s1["usage"]["uncachedInputTokens"], 3000)
    # Weighted, not averaged: 10000 cacheRead / 13000 input = 0.769231 (a mean of the
    # per-request rates 0.8 and 0.75 would have been 0.775).
    check("s1 usage weighted cacheHitRate", s1["usage"]["cacheHitRate"], round(10000 / 13000, 6))

    check("s2 declined saturated", s2["declined"]["saturated"], 1)
    check("s2 declined prefix-protected", s2["declined"]["prefix-protected"], 1)
    check("s2 declined cooldown", s2["declined"]["cooldown"], 1)
    check("s2 declined fruitless", s2["declined"]["fruitless"], 1)
    check("s2 window peak_total", s2["window"]["peak_total"], 50000)
    # Raw provider usage shape (OpenAI prompt_tokens + nested cached_tokens).
    check("s2 usage requests", s2["usage"]["requests"], 1)
    check("s2 usage inputTokens", s2["usage"]["inputTokens"], 3000)
    check("s2 usage cacheReadTokens", s2["usage"]["cacheReadTokens"], 1000)
    check("s2 usage uncachedInputTokens", s2["usage"]["uncachedInputTokens"], 2000)
    check("s2 usage cacheHitRate", s2["usage"]["cacheHitRate"], round(1000 / 3000, 6))

    agg = summary["aggregate"]
    check("aggregate usage requests", agg["usage"]["requests"], 3)
    check("aggregate usage inputTokens", agg["usage"]["inputTokens"], 16000)
    check("aggregate usage cacheReadTokens", agg["usage"]["cacheReadTokens"], 11000)
    # Weighted aggregate: 11000 cached / 16000 input = 0.6875.
    check("aggregate usage cacheHitRate", agg["usage"]["cacheHitRate"], round(11000 / 16000, 6))
    check("aggregate usage uncachedInputTokens", agg["usage"]["uncachedInputTokens"], 5000)
    check("aggregate transitions demote+merge", (
        agg["transitions"]["demote"], agg["transitions"]["merge"]), (1, 1))
    check("aggregate declined_total", agg["declined_total"], 10)
    check("unknown session window count", summary["sessions"]["unknown"]["window"]["count"], 1)

    # Provider drift: cached reads larger than reported input clamp the rate at 1.0 and
    # floor uncached input at 0 instead of producing a negative cost.
    drift = normalize_usage({"inputTokens": 1000, "cacheReadTokens": 4000})
    check("drift cacheHitRate clamped", drift["cacheHitRate"], 1.0)
    check("drift uncachedInputTokens floored", drift["uncachedInputTokens"], 0.0)

    # Exclusive-input shape: inputTokens is uncached only, totalTokens is the full sum.
    exclusive = normalize_usage({
        "inputTokens": 1000, "outputTokens": 50, "cacheReadTokens": 4000,
        "cacheWriteTokens": 200, "totalTokens": 5250,
    })
    check("exclusive-input inputTokens widened", exclusive["inputTokens"], 5200)
    check("exclusive-input uncachedInputTokens", exclusive["uncachedInputTokens"], 1000)
    check("exclusive-input cacheHitRate", round(exclusive["cacheHitRate"], 6), round(4000 / 5200, 6))

    # Non-usage records must not be counted as zero-token requests.
    check("non-usage record yields None", _usage_from_record({"kind": "window", "total": 1}), None)

    if failed:
        print(f"selftest: {len(failed)} mismatch(es)")
        return 1
    print("selftest: ledger_metrics groups by session, computes peak/final totals, "
          "transition and decline counts, offload commits, and weighted usage/cacheHitRate")
    return 0


def main(argv: list) -> int:
    as_json = "--json" in argv
    if "--selftest" in argv:
        return selftest()
    paths = [arg for arg in argv if arg != "--json"]
    if not paths:
        print(__doc__)
        return 2
    summary = summarize_ledger(paths)
    if as_json:
        print(json.dumps(summary, indent=1, ensure_ascii=False))
    else:
        print(render(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
