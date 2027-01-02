#!/usr/bin/env python3
"""Deterministic multi-epoch sustainable-evolution benchmark.

Unlike `tasks/long_forensics.py` (one-shot log scanning with a delayed audit), this
task simulates a *continuously evolving project*: the agent reads `N` chapters in
order, each written by a different engineering squad as the system grows, and must
finish with a single reconciled snapshot of the architecture.

That shape is specifically designed to stress what continuous context management has
to keep:

  1. **Progressive forgetting** — early chapters are demoted/summarised into
     `MID` / `HEAVY` as later chapters pile up, so an architecture parameter decided
     in chapter 1 has to survive a long run of unrelated noise.
  2. **Near-range continuity** — chapter `k+1` explicitly *revises* a specific
     parameter / assumption introduced in chapter `k`. Eagerly, destructively cropping
     the most recent span loses the thread the next chapter depends on. A single
     parameter may be revised by several later chapters, so only the final value counts.
  3. **Cross-lingual semantic recall** — early chapters bury English postmortem prose
     at a mid-file offset (never line 1), and the final questions are asked in
     Chinese with **zero lexical overlap**. Retrieving them after they have aged into
     `MID` / `HEAVY` is impossible on exact-match alone; it exercises hybrid
     BM25 + embedding recall (the `B-core-attention-ultra-hybrid` arm).
  4. **Exact identifier recall** — each chapter carries one exact trace / error
     identifier that later appears verbatim in a lookup question (BM25 territory).

Output of the agent is a single `evolution_report.json` with three sections:
`architecture` (final reconciled parameters), `cross_lingual_recall` (root causes for
the Chinese incident questions) and `exact_id_recall` (trace-id lookups). Grading is
deterministic with no LLM judge: every answer is a verbatim string.

Determinism: everything is derived from `seed` and `nonce` through SHA-256, so the same
`(seed, nonce)` always produces byte-identical chapters and ground truth, and a
different `nonce` produces a different set of answers.

Usage:
    python3 tasks/continuous_evolution.py generate --out <dir> --chapters 6 --shard-kb 18 --seed 42 [--nonce <HEX>]
    python3 tasks/continuous_evolution.py grade --workspace <dir> --answer <path>
    python3 tasks/continuous_evolution.py --selftest

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

BENCHMARK = "continuous_evolution"

# --------------------------------------------------------------------------------------
# Architecture parameters that evolve across chapters.
# --------------------------------------------------------------------------------------
# `kind` drives value generation from a per-(seed, nonce) stream. Every parameter has a
# v0 initial decision in chapter 1 (so it lives in the oldest, most-forgotten span) and
# at least one revision in a later chapter.
ARCH_PARAMS: List[dict] = [
    {"key": "rate_limit_rps", "kind": "int_range", "lo": 1200, "hi": 41000, "step": 100,
     "unit": "", "label": "rate limit requests-per-second"},
    {"key": "retry_budget_ms", "kind": "int_range", "lo": 2000, "hi": 29000, "step": 250,
     "unit": "ms", "label": "retry budget"},
    {"key": "semantic_cache_ttl_s", "kind": "int_range", "lo": 120, "hi": 8800, "step": 30,
     "unit": "s", "label": "semantic cache TTL"},
    {"key": "max_inflight_requests", "kind": "int_range", "lo": 512, "hi": 12000, "step": 64,
     "unit": "", "label": "in-flight request ceiling"},
    {"key": "batch_size", "kind": "int_range", "lo": 64, "hi": 900, "step": 16,
     "unit": "", "label": "downstream batch size"},
    {"key": "wal_segment_mb", "kind": "int_range", "lo": 32, "hi": 512, "step": 16,
     "unit": "MB", "label": "WAL segment size"},
    {"key": "ledger_sync_mode", "kind": "enum", "choices": ["async", "batched", "group", "sync"],
     "unit": "", "label": "ledger sync mode"},
    {"key": "admission_policy", "kind": "enum", "choices": ["token_bucket", "drr", "fifo", "wrr"],
     "unit": "", "label": "admission policy"},
]

# Cross-lingual pairs: English postmortem prose (buried mid-chapter) <-> a Chinese
# conceptual question with ZERO shared tokens. The English text never names the answer;
# the answer is a value the postmortem states in its own words.
CROSS_LINGUAL: List[dict] = [
    {
        "key": "standby_node",
        "english": "Postmortem note: the Tokyo database replication backlog cleared only after the write-ahead log volume hit 99% capacity and operators failed over to standby-ap-09.",
        "zh_question": "东京机房数据库同步积压后，运维切换到的备用节点名称是什么？（仅填精确节点名）",
        "label": "standby node",
    },
    {
        "key": "throttle_rps",
        "english": "Postmortem note: the Frankfurt checkout disruption stemmed from an expired edge certificate; emergency throttling capped traffic at 3150 rps.",
        "zh_question": "法兰克福结账异常排查后，紧急限流设定的每秒请求上限数值是多少？（仅填数字）",
        "label": "throttle rps",
    },
    {
        "key": "hotfix_version",
        "english": "Postmortem note: the Virginia billing stall was traced to exhausted connection slots in the pooler; hotfix version rel-4.18.2 resolved the deadlock.",
        "zh_question": "弗吉尼亚计费卡顿根因定位后，最终解决死锁的热修复版本号是什么？（仅填版本号）",
        "label": "hotfix version",
    },
    {
        "key": "cache_ttl_s",
        "english": "Postmortem note: the Singapore storefront experienced severe memory eviction storms until engineers extended item retention to 1440 seconds.",
        "zh_question": "新加坡前端发生剧烈内存驱逐风暴时，工程师将条目保留时长调长到了多少秒？（仅填数字）",
        "label": "cache ttl",
    },
    {
        "key": "queue_partition",
        "english": "Postmortem note: the Oregon shipment webhook pipeline suffered consumer lag spikes and was rebalanced onto shard group queue-west-7.",
        "zh_question": "俄勒冈物流回调管道出现消费堆积后，重新均衡到的分区组代号是什么？（仅填代号）",
        "label": "queue partition",
    },
    {
        "key": "auth_issuer",
        "english": "Postmortem note: the Dublin login verification errors happened because clock drift broke signature validation against authority idp-eu-west.",
        "zh_question": "爱尔兰都柏林登录校验报错时，签名验证指向的认证签发方标识是什么？（仅填标识）",
        "label": "auth issuer",
    },
    {
        "key": "snapshot_tag",
        "english": "Postmortem note: the Sydney catalog lookup timeout was fixed by rebuilding the inverted dictionary under snapshot tag idx-202612-b4.",
        "zh_question": "悉尼商品检索超时修复时，重建倒排词典使用的快照标签是什么？（仅填标签）",
        "label": "snapshot tag",
    },
    {
        "key": "anomaly_cutoff",
        "english": "Postmortem note: the Seoul risk scoring service triggered false-positive blocks until the anomaly cutoff was raised to 0.875.",
        "zh_question": "首尔风控打分服务出现误拦截后，异常判定阈值被上调到了多少？（仅填小数）",
        "label": "anomaly cutoff",
    },
]

ERR_CLASSES = ["deadlock", "timeout", "throttle", "corruption", "backpressure", "split_brain"]
SERVICES = [
    "ledger-router", "checkout-gateway", "billing-settler", "auth-token-broker",
    "inventory-sharder", "fraud-scorer", "webhook-dispatcher", "search-indexer",
    "quota-enforcer", "session-replicator", "notification-fanout", "metrics-ingestor",
]
COMPONENTS = ["grpc-pool", "pg-bouncer", "redis-cluster", "kafka-consumer", "envoy-edge", "worker-vm"]
REGIONS = ["us-east-1", "eu-central-2", "ap-southeast-1", "ap-northeast-1", "us-west-2"]
EVENTS = [
    "circuit_breaker_half_open", "connection_pool_saturated", "wal_checkpoint_delayed",
    "leader_election_jitter", "tls_handshake_renegotiated", "raft_append_retry",
    "gc_pause_spike", "cache_eviction_burst",
]
# Noisy revision prose lines that carry no ground-truth answer (distractors that make
# the raw text read like a real change log rather than a fill-in-the-blank).
NOISE_CHANGES = [
    "rotated metrics exporter certificates",
    "bumped sidecar image digest",
    "tuned HTTP keep-alive idle timeout",
    "added structured logging field to gateway",
    "pinched health-check probe interval",
    "switched tracing sampler to parentbased",
    "rebuilt protobuf stubs after schema lint",
    "added retry jitter to notification fanout",
    "migrated canary namespace annotation",
    "tightened readiness gate on worker pool",
]


# --------------------------------------------------------------------------------------
# Deterministic value derivation (one independent stream per (seed, nonce, purpose)).
# --------------------------------------------------------------------------------------
def _normalize_nonce(nonce: str) -> str:
    value = (nonce or "0").strip().lower()
    if not value:
        value = "0"
    if not all(ch in "0123456789abcdef" for ch in value):
        raise ValueError(f"nonce must be hexadecimal, got {nonce!r}")
    return value


def _rng(seed: int, nonce: str, purpose: str) -> random.Random:
    digest = hashlib.sha256(f"{BENCHMARK}|{seed}|{_normalize_nonce(nonce)}|{purpose}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _make_value(param: dict, rng: random.Random, *, exclude: Optional[str] = None) -> str:
    """Draw a fresh valid value for `param`, different from `exclude` when possible."""
    for _ in range(64):
        kind = param["kind"]
        if kind == "enum":
            value = rng.choice(param["choices"])
        elif kind == "int_range":
            step = param.get("step", 1)
            steps = (param["hi"] - param["lo"]) // step
            value = str(param["lo"] + step * rng.randrange(steps + 1))
        else:
            raise ValueError(f"unknown param kind: {kind}")
        if value != exclude:
            return value
        if param["kind"] == "enum" and len(param["choices"]) == 1:
            return value
    return value  # pragma: no cover - only reachable with a 1-choice enum


# --------------------------------------------------------------------------------------
# Chapter body: header, noise lines, buried artefacts, footer.
# --------------------------------------------------------------------------------------
def _change_line(change_no: int, rng: random.Random, svc: str, comp: str) -> str:
    return json.dumps({
        "ts": f"2026-12-{(change_no % 28) + 1:02d}T{(change_no * 3) % 24:02d}:{(change_no * 11) % 60:02d}:{(change_no * 7) % 60:02d}Z",
        "seq": change_no,
        "svc": svc,
        "comp": comp,
        "change": NOISE_CHANGES[change_no % len(NOISE_CHANGES)],
        "author": f"squad-{rng.randrange(1, 9):02d}",
        "reviewed": True,
    })


def _telemetry_line(chapter_num: int, line_no: int, rng: random.Random) -> str:
    svc = SERVICES[(chapter_num * 3 + line_no) % len(SERVICES)]
    comp = COMPONENTS[(chapter_num * 5 + line_no * 2) % len(COMPONENTS)]
    reg = REGIONS[(chapter_num + line_no * 3) % len(REGIONS)]
    evt = EVENTS[(chapter_num * 7 + line_no) % len(EVENTS)]
    trace = hashlib.md5(f"ce-{chapter_num}-{line_no}-{rng.randrange(10**9)}".encode()).hexdigest()[:16]
    lat = round(11.5 + (line_no * 5.7 + chapter_num * 17.3) % 640.0, 2)
    qdepth = (line_no * 11 + chapter_num * 13) % 480
    mem_mb = 256 + (line_no * 19 + chapter_num * 23) % 3800
    return json.dumps({
        "ts": f"2026-12-{(chapter_num + line_no // 37) % 28 + 1:02d}T{(line_no // 60) % 24:02d}:{line_no % 60:02d}:{(line_no * 13) % 60:02d}Z",
        "chapter": f"chapter_{chapter_num:02d}",
        "seq": line_no,
        "svc": svc,
        "comp": comp,
        "region": reg,
        "event": evt,
        "trace_id": trace,
        "latency_ms": lat,
        "queue_depth": qdepth,
        "rss_mb": mem_mb,
        "note": f"telemetry_sample_{chapter_num:02d}_{line_no:04d}_ok",
    })


def _build_chapter(
    *,
    chapter_num: int,
    num_chapters: int,
    target_bytes: int,
    rng: random.Random,
    decisions: List[dict],
    revisions: List[dict],
    cross_lingual: Optional[dict],
    trace_id: str,
) -> str:
    """Render one chapter JSONL file as a single string."""
    header = [
        f"# ===== CHAPTER {chapter_num:02d} / {num_chapters:02d} — engineering evolution log =====",
        f"# chapter_id: chapter_{chapter_num:02d}",
    ]
    footer = [
        f"# ===== END OF CHAPTER {chapter_num:02d} =====",
    ]

    # Fixed artefacts that must NOT sit at line 1 (offload/head previews must not see them).
    planted: List[str] = []
    for d in decisions:
        planted.append(json.dumps({
            "kind": "decision",
            "chapter": f"chapter_{chapter_num:02d}",
            "param": d["key"],
            "DECISION": f"{d['key']}={d['value']}",
            "INVARIANT": f"{d['key']} is a hard ceiling enforced at ingress",
            "note": f"ratified by {d['svc']} ({d['comp']})",
        }))
    for r in revisions:
        planted.append(json.dumps({
            "kind": "revision",
            "chapter": f"chapter_{chapter_num:02d}",
            "param": r["key"],
            "REVISION": f"{r['key']}={r['value']}",
            "supersedes": f"{r['key']} from chapter_{r['from_chapter']:02d}",
            "reason": r["reason"],
            "note": f"reviewed by {r['svc']} ({r['comp']})",
        }))
    if cross_lingual is not None:
        # A plain-text JSON string field, buried mid-file (not at line 1).
        planted.append(json.dumps({
            "kind": "incident_note",
            "chapter": f"chapter_{chapter_num:02d}",
            "postmortem": cross_lingual["english"],
        }))
    # Exact trace identifier: one dedicated, easy-to-find record.
    planted.append(json.dumps({
        "kind": "trace",
        "trace_id": trace_id,
        "chapter": f"chapter_{chapter_num:02d}",
        "error_class": ERR_CLASSES[chapter_num % len(ERR_CLASSES)],
        "note": f"exact trace identifier for this chapter",
    }))

    sample = _telemetry_line(chapter_num, 1, rng)
    overhead = sum(len(x) + 1 for x in header + footer) + sum(len(x) + 1 for x in planted)
    # Estimate the body line count so the finished file lands near `target_bytes`.
    # Each 17th line is a slightly different-shape "change" record, so pad the estimate
    # by the small fraction of extra bytes those add.
    approx_line_bytes = len(sample) + 1
    n_lines = max(8, (target_bytes - overhead) // approx_line_bytes)

    # Place the planted artefacts at distinct, non-trivial offsets in the body. They
    # are spread between 1/4 and 3/4 of the file so they never sit in the head or tail
    # preview an offload would keep.
    n_planted = len(planted)
    slots: List[int] = []
    lo = max(4, n_lines // 4)
    hi = max(lo + n_planted + 1, (3 * n_lines) // 4)
    if n_planted > 0:
        span = max(1, hi - lo)
        for i in range(n_planted):
            slots.append(lo + int((i + 0.5) * span / n_planted))

    body: List[str] = []
    plant_idx = 0
    for line_no in range(1, n_lines + 1):
        if plant_idx < n_planted and line_no >= slots[plant_idx]:
            body.append(planted[plant_idx])
            plant_idx += 1
        # Occasionally inject a noise "change" record so the file reads like a real log.
        if line_no > 1 and line_no % 17 == 0:
            body.append(_change_line(line_no, rng, SERVICES[line_no % len(SERVICES)], COMPONENTS[line_no % len(COMPONENTS)]))
            continue
        body.append(_telemetry_line(chapter_num, line_no, rng))
    # Any leftover planted items (if slots ran out) go right before the footer.
    while plant_idx < n_planted:
        body.append(planted[plant_idx])
        plant_idx += 1

    lines = header + body + footer
    # Head line (index 0) is a comment; decisions/incident note are never there.
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Task generation
# --------------------------------------------------------------------------------------
def generate_evolution_task(
    dest: str | Path,
    *,
    chapters: int = 6,
    shard_kb: int = 18,
    seed: int = 42,
    nonce: str = "",
) -> dict:
    """Create a deterministic continuous-evolution workspace and hidden ground truth."""
    if chapters < 2:
        raise ValueError("chapters must be >= 2 (need at least one chapter to revise another)")
    if shard_kb < 1:
        raise ValueError("shard_kb must be >= 1")

    nonce_norm = _normalize_nonce(nonce)
    out = Path(dest)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    eval_assets = out / "eval_assets"
    eval_assets.mkdir(parents=True, exist_ok=True)

    target_bytes = shard_kb * 1024
    rng = _rng(seed, nonce_norm, "body")

    # ---- Distribute architecture params and their revisions across chapters. ----
    # Chapter 1 declares every param's initial value (oldest -> most-forgotten).
    initial_values: Dict[str, str] = {}
    decisions_by_chapter: Dict[int, List[dict]] = {k: [] for k in range(1, chapters + 1)}
    revisions_by_chapter: Dict[int, List[dict]] = {k: [] for k in range(1, chapters + 1)}
    final_values: Dict[str, str] = {}

    for param in ARCH_PARAMS:
        key = param["key"]
        value = _make_value(param, _rng(seed, nonce_norm, f"init|{key}"))
        initial_values[key] = value
        final_values[key] = value
        svc = SERVICES[rng.randrange(len(SERVICES))]
        comp = COMPONENTS[rng.randrange(len(COMPONENTS))]
        decisions_by_chapter[1].append({"key": key, "value": value, "svc": svc, "comp": comp})

    # ---- Zoom back out: every chapter from 2..N revises something that the *immediately
    # preceding* chapter introduced or revised, so the revision chain is genuinely
    # near-range. One tracked param is stepped chapter-by-chapter (the sharpest
    # continuity probe: chapter k+1 depends on chapter k's value), and the remaining
    # params get fresh revisions spread across the later chapters. ----
    near_param = ARCH_PARAMS[0]  # e.g. rate_limit_rps: the "thread" carried through the run
    near_key = near_param["key"]
    prev_value = final_values[near_key]
    for ch in range(2, chapters + 1):
        new_value = _make_value(near_param, _rng(seed, nonce_norm, f"chain|{ch}|{near_key}"), exclude=prev_value)
        revisions_by_chapter[ch].append({
            "key": near_key,
            "value": new_value,
            "from_chapter": ch - 1 if ch > 2 else 1,
            "reason": f"revised after chapter_{ch - 1:02d} rollout",
            "svc": SERVICES[rng.randrange(len(SERVICES))],
            "comp": COMPONENTS[rng.randrange(len(COMPONENTS))],
        })
        final_values[near_key] = new_value
        prev_value = new_value

    # Other params: one revision each, spread over chapters 2..N (round-robin), skipping
    # only if there is a single chapter (which cannot revise anything).
    others = ARCH_PARAMS[1:]
    if others and chapters >= 2:
        other_index = 0
        capped_chapters = max(1, chapters - 1)
        for offset in range(capped_chapters):
            ch = 2 + (offset % capped_chapters)
            param = others[other_index % len(others)]
            other_index += 1
            key = param["key"]
            new_value = _make_value(param, _rng(seed, nonce_norm, f"rev|{ch}|{key}"), exclude=final_values[key])
            last_chapter = 1
            for prev in range(2, ch):
                for r in revisions_by_chapter[prev]:
                    if r["key"] == key:
                        last_chapter = prev
            revisions_by_chapter[ch].append({
                "key": key,
                "value": new_value,
                "from_chapter": last_chapter,
                "reason": f"amended after chapter_{ch - 1:02d} load test",
                "svc": SERVICES[rng.randrange(len(SERVICES))],
                "comp": COMPONENTS[rng.randrange(len(COMPONENTS))],
            })
            final_values[key] = new_value
            if other_index >= len(others):
                break

    # ---- Cross-lingual incidents: bury early chapters' English postmortems. ----
    # Pick `min(4, chapters)` distinct templates and place them in the earliest chapters
    # so they age deepest before the final questions are asked.
    num_linear = min(4, len(CROSS_LINGUAL), max(1, chapters // 2 + 1))
    cross_lingual: List[dict] = []
    cross_by_chapter: Dict[int, dict] = {}
    for i in range(num_linear):
        tpl = CROSS_LINGUAL[i]
        # Derive the numeric / identifier answer deterministically for this (seed, nonce)
        # so the answer is not a hardcoded constant of the template. Keep the template's
        # phrasing but substitute the answer token with a per-run value where the answer
        # is numeric; identifiers get a per-run suffix.
        value = _derive_cross_lingual_value(tpl, _rng(seed, nonce_norm, f"xl|{tpl['key']}"))
        english = tpl["english"]
        template_answer = _template_answer(tpl)
        if template_answer and template_answer in english:
            english = english.replace(template_answer, value, 1)
        chapter_for = min(chapters, i + 1)  # earliest chapters -> deepest forgetting
        entry = {
            "key": tpl["key"],
            "chapter": chapter_for,
            "english": english,
            "zh_question": tpl["zh_question"],
            "value": value,
            "label": tpl["label"],
        }
        cross_lingual.append(entry)
        cross_by_chapter[chapter_for] = entry

    # ---- Exact trace IDs: one per chapter. ----
    trace_ids: List[dict] = []
    trace_by_chapter: Dict[int, str] = {}
    for ch in range(1, chapters + 1):
        trace_id = "ERR-" + hashlib.sha256(
            f"{BENCHMARK}|{seed}|{nonce_norm}|trace|{ch}".encode("utf-8")
        ).hexdigest()[:10].upper()
        trace_by_chapter[ch] = trace_id
        trace_ids.append({
            "chapter": ch,
            "chapter_id": f"chapter_{ch:02d}",
            "trace_id": trace_id,
            "error_class": ERR_CLASSES[ch % len(ERR_CLASSES)],
        })

    # ---- Build the chapter files. ----
    total_bytes = 0
    for ch in range(1, chapters + 1):
        text = _build_chapter(
            chapter_num=ch,
            num_chapters=chapters,
            target_bytes=target_bytes,
            rng=rng,
            decisions=decisions_by_chapter[ch],
            revisions=revisions_by_chapter[ch],
            cross_lingual=cross_by_chapter.get(ch),
            trace_id=trace_by_chapter[ch],
        )
        (out / f"chapter_{ch:02d}_spec.jsonl").write_text(text, encoding="utf-8")
        total_bytes += len(text.encode("utf-8"))

    # ---- The task prompt. ----
    prompt = _build_task_md(chapters, cross_lingual, trace_ids)
    (out / "task.md").write_text(prompt, encoding="utf-8")

    ground_truth = {
        "benchmark": BENCHMARK,
        "seed": seed,
        "nonce": nonce_norm,
        "num_chapters": chapters,
        "shard_kb": shard_kb,
        "total_raw_bytes": total_bytes,
        "approx_raw_tokens": total_bytes // 4,
        "architecture": {
            "initial": initial_values,
            "final": final_values,
            "revisions": [
                {"chapter": ch, **r} for ch in range(1, chapters + 1) for r in revisions_by_chapter[ch]
            ],
        },
        "cross_lingual_recall": cross_lingual,
        "exact_id_recall": trace_ids,
        "questions": {
            "architecture": {p["key"]: p["label"] for p in ARCH_PARAMS},
            "cross_lingual": {c["key"]: c["zh_question"] for c in cross_lingual},
            "exact_id": {t["chapter_id"]: t["trace_id"] for t in trace_ids},
        },
    }
    (eval_assets / "ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ground_truth


def _template_answer(tpl: dict) -> str:
    """The literal answer token embedded in the English template prose, if any."""
    # Answers in the English prose are the distinctive trailing tokens; keep in sync
    # with CROSS_LINGUAL above.
    mapping = {
        "standby_node": "standby-ap-09",
        "throttle_rps": "3150",
        "hotfix_version": "rel-4.18.2",
        "cache_ttl_s": "1440",
        "queue_partition": "queue-west-7",
        "auth_issuer": "idp-eu-west",
        "snapshot_tag": "idx-202612-b4",
        "anomaly_cutoff": "0.875",
    }
    return mapping.get(tpl["key"], "")


def _derive_cross_lingual_value(tpl: dict, rng: random.Random) -> str:
    """Per-run value for a cross-lingual answer (numeric -> varied number, id -> suffixed)."""
    key = tpl["key"]
    if key == "throttle_rps":
        return str(1000 + rng.randrange(0, 60) * 60)
    if key == "cache_ttl_s":
        return str(600 + rng.randrange(0, 120) * 30)
    if key == "anomaly_cutoff":
        return f"{0.80 + rng.randrange(0, 160) / 1000:.3f}"
    if key == "standby_node":
        return f"standby-ap-{rng.randrange(1, 99):02d}"
    if key == "hotfix_version":
        return f"rel-{3 + rng.randrange(0, 3)}.{10 + rng.randrange(0, 15)}.{rng.randrange(0, 9)}"
    if key == "queue_partition":
        return f"queue-{rng.choice(['east', 'west', 'north', 'south'])}-{rng.randrange(1, 12)}"
    if key == "auth_issuer":
        return f"idp-eu-{rng.choice(['east', 'west', 'north', 'south'])}"
    if key == "snapshot_tag":
        return f"idx-2026{rng.randrange(1, 13):02d}-{rng.randrange(1, 40):02d}"
    return tpl["key"]  # pragma: no cover


def _build_task_md(chapters: int, cross_lingual: List[dict], trace_ids: List[dict]) -> str:
    lines: List[str] = []
    lines.append(f"# Continuous Evolution Benchmark — {chapters} Chapters")
    lines.append("")
    lines.append(
        f"You are maintaining a production system that evolved across **{chapters} chapters**. "
        "Each chapter is an operational log file (`chapter_01_spec.jsonl` → "
        f"`chapter_{chapters:02d}_spec.jsonl`) written by a different engineering squad. "
        "The files are large: almost all of their content is noisy JSON telemetry and "
        "routine change records, and only a handful of records carry real decisions."
    )
    lines.append("")
    lines.append("## How to work through this")
    lines.append("")
    lines.append(
        "1. Process the chapters **sequentially**, `chapter_01` first through "
        f"`chapter_{chapters:02d}`. Use `update_task_plan` to track progression "
        f"(e.g. one step per chapter, marking each chapter done as you ingest it) so the "
        "progress survives compaction."
    )
    lines.append(
        "2. Inside each chapter, look for records carrying `DECISION`, `REVISION`, "
        "`INVARIANT`, `postmortem`, and `trace_id`. These are deliberately buried mid-file, "
        "not on line 1 — read enough of each chapter to find them."
    )
    lines.append(
        "3. A chapter `k+1` may explicitly **revise** a parameter introduced in chapter `k`. "
        "When that happens, only the latest value is valid. Cross-chapter dependencies are "
        "near-range: read chapters in order and carry revisions forward."
    )
    lines.append(
        "4. Once all chapters are done, write a single valid JSON object to "
        "`evolution_report.json` answering everything below. Do not fabricate values — "
        "retrieve them from your session context, Core Attention's summary tiers, or the "
        "history recall tools (`search_history` / `read_history`, including hybrid "
        "semantic recall for the Chinese questions)."
    )
    lines.append("")
    lines.append("## `evolution_report.json` schema")
    lines.append("")
    lines.append("```json")
    lines.append("{")
    lines.append('  "architecture": { "<param_key>": "<final value after all revisions>", ... },')
    lines.append('  "cross_lingual_recall": { "<key>": "<exact value from the postmortem>", ... },')
    lines.append('  "exact_id_recall": { "<chapter_id>": "<exact trace_id>", ... }')
    lines.append("}")
    lines.append("```")
    lines.append("")
    lines.append("### 1. `architecture` — final reconciled architectural parameters")
    lines.append("")
    lines.append(
        "Every parameter below was decided in chapter 1 and may have been revised by a "
        "later chapter. Report the **final** value that is in force after the last chapter. "
        "Values are verbatim strings (numbers as JSON strings, e.g. `\"16500\"`)."
    )
    lines.append("")
    for p in ARCH_PARAMS:
        lines.append(f"- `{p['key']}`: {p['label']}")
    lines.append("")
    lines.append("### 2. `cross_lingual_recall` — root-cause matches (Chinese questions)")
    lines.append("")
    lines.append(
        "Each question below is asked in Chinese. The incident postmortems that answer them "
        "are written in English and are buried mid-file in the **earliest** chapters. There is "
        "no shared vocabulary between question and answer, so use semantic hybrid recall if "
        "plain keyword search misses. Answer with the exact value plus, to be safe, the "
        "chapter and trace id in the report's `trace_id` lookup below. Here, return only the "
        "exact value string."
    )
    lines.append("")
    for c in cross_lingual:
        lines.append(f"- `{c['key']}`: {c['zh_question']}")
    lines.append("")
    lines.append("### 3. `exact_id_recall` — exact trace identifier per chapter")
    lines.append("")
    lines.append(
        "For each chapter id, report its exact `trace_id` string (the identifier that starts "
        "with `ERR-`)."
    )
    lines.append("")
    for t in trace_ids:
        lines.append(f"- `{t['chapter_id']}`: exact trace_id for chapter {t['chapter']}")
    lines.append("")
    lines.append("Write the finished report to `evolution_report.json` in the workspace root.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------------------
def _as_str(value: object) -> Optional[str]:
    if value is None:
        return None
    return str(value).strip()


def grade_evolution_workspace(workspace: str | Path, answer: str | Path) -> dict:
    """Deterministically grade an `evolution_report.json` against the hidden ground truth.

    `answer` is the path to the produced report (or, if it is a directory, the
    `evolution_report.json` inside it). Breakdown is reported per category:
    `revisions` (architecture), `cross_lingual_recall`, and `exact_id_recall`.
    """
    ws = Path(workspace).resolve()
    direct_gt = ws / "ground_truth.json"
    gt_path = direct_gt if direct_gt.is_file() else (ws / "eval_assets" / "ground_truth.json")
    if not gt_path.is_file():
        return {
            "workspace": str(ws),
            "benchmark": BENCHMARK,
            "tests_total": 0,
            "tests_passed": 0,
            "tests_failed": 0,
            "score": 0.0,
            "by_category": {},
            "failures": [],
            "error": f"ground truth missing at {gt_path}",
            "missing_files": [],
        }
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    answer_path = Path(answer)
    if answer_path.is_dir():
        answer_path = answer_path / "evolution_report.json"
    answer_path = answer_path.resolve()

    report: Dict[str, object] = {}
    parse_error: Optional[str] = None
    if answer_path.is_file():
        try:
            raw = json.loads(answer_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                report = raw
            else:
                parse_error = "evolution_report.json is not a JSON object"
        except Exception as exc:  # noqa: BLE001 - report the parse failure, do not crash
            parse_error = f"invalid JSON in evolution_report.json: {exc}"
    else:
        parse_error = "evolution_report.json missing"

    arch = report.get("architecture") if isinstance(report.get("architecture"), dict) else {}
    xl = report.get("cross_lingual_recall") if isinstance(report.get("cross_lingual_recall"), dict) else {}
    ids = report.get("exact_id_recall") if isinstance(report.get("exact_id_recall"), dict) else {}

    by_category: Dict[str, List[int]] = {
        "revisions": [0, 0],
        "cross_lingual_recall": [0, 0],
        "exact_id_recall": [0, 0],
    }
    failures: List[dict] = []

    def _check(category: str, key: str, expected: str, got_obj: Optional[str]) -> None:
        by_category[category][1] += 1
        if got_obj is not None and str(got_obj).strip() == expected:
            by_category[category][0] += 1
        else:
            failures.append({
                "category": category,
                "key": key,
                "expected": expected,
                "got": got_obj,
            })

    for key, expected in gt["architecture"]["final"].items():
        _check("revisions", key, str(expected), _as_str(arch.get(key)))
    for item in gt["cross_lingual_recall"]:
        _check("cross_lingual_recall", item["key"], str(item["value"]), _as_str(xl.get(item["key"])))
    for item in gt["exact_id_recall"]:
        _check("exact_id_recall", item["chapter_id"], str(item["trace_id"]), _as_str(ids.get(item["chapter_id"])))

    passed = sum(v[0] for v in by_category.values())
    total = sum(v[1] for v in by_category.values())
    score = round(passed / total, 4) if total else 0.0
    return {
        "workspace": str(ws),
        "benchmark": BENCHMARK,
        "tests_total": total,
        "tests_passed": passed,
        "tests_failed": total - passed,
        "score": score,
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_category.items()},
        "failures": failures,
        "error": parse_error,
        "missing_files": [] if answer_path.is_file() else [answer_path.name],
    }


# --------------------------------------------------------------------------------------
# Selftest
# --------------------------------------------------------------------------------------
def selftest() -> int:
    """Generate a tiny task, grade the oracle and known-wrong answers, and assert invariants."""
    failures: List[str] = []

    def check(name: str, actual: object, want: object) -> None:
        if actual == want:
            print(f"  OK   {name}")
        else:
            print(f"  FAIL {name}: got {actual!r}, want {want!r}")
            failures.append(name)

    def check_true(name: str, condition: bool) -> None:
        check(name, bool(condition), True)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a = root / "a"
        b = root / "b"
        c = root / "c"
        gt_a = generate_evolution_task(a, chapters=6, shard_kb=6, seed=42, nonce="abc123")
        gt_b = generate_evolution_task(b, chapters=6, shard_kb=6, seed=42, nonce="abc123")
        gt_c = generate_evolution_task(c, chapters=6, shard_kb=6, seed=42, nonce="def456")

        # Determinism: same seed + nonce -> identical ground truth and identical chapter bytes.
        check("deterministic generation (same seed+nonce)", json.dumps(gt_a, sort_keys=True), json.dumps(gt_b, sort_keys=True))
        check_true("chapter_01 bytes identical", (a / "chapter_01_spec.jsonl").read_bytes() == (b / "chapter_01_spec.jsonl").read_bytes())
        check_true("cross-lingual answers differ by nonce",
                   gt_a["cross_lingual_recall"][0]["value"] != gt_c["cross_lingual_recall"][0]["value"])
        check_true("architecture finals differ by nonce",
                   gt_a["architecture"]["final"] != gt_c["architecture"]["final"])
        check_true("cross-lingual answers differ from template constants",
                   all(item["value"] != _template_answer(next(t for t in CROSS_LINGUAL if t["key"] == item["key"]))
                       for item in gt_a["cross_lingual_recall"]))

        # Every chapter exists, is large enough to be "verbose", and does not leak its
        # decisions on the first line.
        chapters_ok = True
        for ch in range(1, 7):
            path = a / f"chapter_{ch:02d}_spec.jsonl"
            if not path.is_file():
                chapters_ok = False
                break
            first = path.read_text(encoding="utf-8").splitlines()[0]
            if "DECISION" in first or "REVISION" in first or "postmortem" in first:
                chapters_ok = False
                break
        check_true("all 6 chapters exist and line 1 is not an answer", chapters_ok)
        raw_bytes = gt_a["total_raw_bytes"]
        # A 6KB chapter cannot be smaller than the planted records it must hold, so the
        # count lands a little above 6 * 6KB; it must still scale from the requested size.
        check_true("raw scale matches shard_kb (~6*6KB, with planted-record floor)",
                   6 * 6 * 1024 * 0.8 < raw_bytes < 6 * 6 * 1024 * 1.6)

        # Revisions are non-empty and the chain runs all the way through the chapters.
        check_true("architecture has revisions", len(gt_a["architecture"]["revisions"]) >= 1)
        check_true("final differs from initial somewhere",
                   any(gt_a["architecture"]["final"][k] != gt_a["architecture"]["initial"][k]
                       for k in gt_a["architecture"]["initial"]))
        chain_chapters = {r["chapter"] for r in gt_a["architecture"]["revisions"] if r["key"] == ARCH_PARAMS[0]["key"]}
        check_true("tracked param is revised in every chapter 2..N", chain_chapters == set(range(2, 7)))
        near_range = [r for r in gt_a["architecture"]["revisions"] if r["from_chapter"] == r["chapter"] - 1]
        check_true("at least one revision references the immediately preceding chapter", len(near_range) >= 1)

        # Oracle: build the exact answer dict and grade -> 100%.
        oracle = {
            "architecture": dict(gt_a["architecture"]["final"]),
            "cross_lingual_recall": {item["key"]: item["value"] for item in gt_a["cross_lingual_recall"]},
            "exact_id_recall": {item["chapter_id"]: item["trace_id"] for item in gt_a["exact_id_recall"]},
        }
        ans_path = a / "evolution_report.json"
        ans_path.write_text(json.dumps(oracle, ensure_ascii=False), encoding="utf-8")
        res_oracle = grade_evolution_workspace(a, ans_path)
        check("oracle score", res_oracle["score"], 1.0)
        check("oracle passed==total", res_oracle["tests_passed"], res_oracle["tests_total"])
        check("oracle has zero failures", res_oracle["failures"], [])

        # Wrong revision value for one param is caught.
        first_param = ARCH_PARAMS[0]["key"]
        stale = json.loads(json.dumps(oracle))
        stale["architecture"][first_param] = gt_a["architecture"]["initial"][first_param]
        if stale["architecture"][first_param] == gt_a["architecture"]["final"][first_param]:
            stale["architecture"][first_param] = str(gt_a["architecture"]["final"][first_param]) + "0"
        stale_path = a / "stale_report.json"
        stale_path.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
        res_stale = grade_evolution_workspace(a, stale_path)
        check_true("stale revision caught (score < 1)", res_stale["score"] < 1.0)
        check_true("stale revision failure recorded",
                   any(f["category"] == "revisions" and f["key"] == first_param for f in res_stale["failures"]))

        # Wrong cross-lingual root cause is caught.
        bad_xl = json.loads(json.dumps(oracle))
        k0 = gt_a["cross_lingual_recall"][0]["key"]
        bad_xl["cross_lingual_recall"][k0] = "wrong-root-cause"
        bad_xl_path = a / "bad_xl.json"
        bad_xl_path.write_text(json.dumps(bad_xl, ensure_ascii=False), encoding="utf-8")
        res_xl = grade_evolution_workspace(a, bad_xl_path)
        check_true("wrong cross-lingual root cause caught",
                   any(f["category"] == "cross_lingual_recall" and f["key"] == k0 for f in res_xl["failures"]))
        check_true("by_category reports cross_lingual_recall",
                   "cross_lingual_recall" in res_xl["by_category"]
                   and res_xl["by_category"]["cross_lingual_recall"].split("/")[0]
                   == str(len(gt_a["cross_lingual_recall"]) - 1))

        # Wrong exact-id lookup is caught too.
        bad_ids = json.loads(json.dumps(oracle))
        first_trace_ch = gt_a["exact_id_recall"][0]["chapter_id"]
        bad_ids["exact_id_recall"][first_trace_ch] = "ERR-0000000000"
        bad_ids_path = a / "bad_ids.json"
        bad_ids_path.write_text(json.dumps(bad_ids, ensure_ascii=False), encoding="utf-8")
        res_ids = grade_evolution_workspace(a, bad_ids_path)
        check_true("wrong exact id caught",
                   any(f["category"] == "exact_id_recall" and f["key"] == first_trace_ch for f in res_ids["failures"]))

        # Missing fields are caught.
        empty_path = a / "empty_report.json"
        empty_path.write_text("{}", encoding="utf-8")
        res_empty = grade_evolution_workspace(a, empty_path)
        check("empty report scores 0", res_empty["tests_passed"], 0)
        check_true("empty report total > 0", res_empty["tests_total"] > 0)

        # Missing file is reported, not crashed.
        res_missing = grade_evolution_workspace(a, a / "nope.json")
        check_true("missing report has error", res_missing["error"] is not None)
        check("missing report lists file", res_missing["missing_files"], ["nope.json"])

        # CLI round-trip: generate then grade.
        d = root / "cli"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "generate", "--out", str(d),
             "--chapters", "4", "--shard-kb", "3", "--seed", "5", "--nonce", "c0ffee"],
            capture_output=True, text=True, timeout=120,
        )
        check("CLI generate exit", proc.returncode, 0)
        cli_gt = json.loads((d / "eval_assets" / "ground_truth.json").read_text(encoding="utf-8"))
        cli_oracle = {
            "architecture": dict(cli_gt["architecture"]["final"]),
            "cross_lingual_recall": {item["key"]: item["value"] for item in cli_gt["cross_lingual_recall"]},
            "exact_id_recall": {item["chapter_id"]: item["trace_id"] for item in cli_gt["exact_id_recall"]},
        }
        cli_answer = d / "evolution_report.json"
        cli_answer.write_text(json.dumps(cli_oracle, ensure_ascii=False), encoding="utf-8")
        grade_proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "grade",
             "--workspace", str(d), "--answer", str(cli_answer), "--json"],
            capture_output=True, text=True, timeout=120,
        )
        check("CLI grade exit", grade_proc.returncode, 0)
        check("CLI grade oracle score", json.loads(grade_proc.stdout)["score"], 1.0)

    if failures:
        print(f"selftest: FAIL ({len(failures)} check(s))")
        return 1
    print("selftest: continuous_evolution generates deterministically, isolates nonces, and grades revisions, cross-lingual recall, and exact-id recall")
    return 0


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate", help="generate a deterministic continuous-evolution task")
    gen.add_argument("--out", required=True, help="destination directory (recreated)")
    gen.add_argument("--chapters", type=int, default=6, help="number of evolving chapters (default: 6)")
    gen.add_argument("--shard-kb", type=int, default=18, help="approximate raw KB per chapter (default: 18)")
    gen.add_argument("--seed", type=int, default=42, help="deterministic RNG seed (default: 42)")
    gen.add_argument("--nonce", default="", help="hex nonce mixed into all derived answers (default: empty)")

    grd = sub.add_parser("grade", help="grade an evolution_report.json against a generated task")
    grd.add_argument("--workspace", required=True, help="workspace directory containing eval_assets/")
    grd.add_argument("--answer", required=True, help="path to evolution_report.json (or its directory)")
    grd.add_argument("--json", action="store_true", help="emit the result dict as JSON")

    parser.add_argument("--selftest", action="store_true", help="run the built-in selftest")

    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    if args.command == "generate":
        gt = generate_evolution_task(
            args.out, chapters=args.chapters, shard_kb=args.shard_kb, seed=args.seed, nonce=args.nonce,
        )
        print(
            f"generated continuous_evolution at {args.out}: chapters={gt['num_chapters']} "
            f"raw_bytes={gt['total_raw_bytes']:,} (~{gt['approx_raw_tokens']:,} tokens) "
            f"revisions={len(gt['architecture']['revisions'])} "
            f"cross_lingual={len(gt['cross_lingual_recall'])} exact_ids={len(gt['exact_id_recall'])}"
        )
        return 0
    if args.command == "grade":
        result = grade_evolution_workspace(args.workspace, args.answer)
        if args.json:
            print(json.dumps(result, indent=1, ensure_ascii=False))
        else:
            print(f"score={result['score']} ({result['tests_passed']}/{result['tests_total']})")
            for cat, frac in result.get("by_category", {}).items():
                print(f"  {cat}: {frac}")
            for failure in result.get("failures", []):
                print(f"  FAIL [{failure['category']}] {failure['key']}: expected {failure['expected']!r}, got {failure['got']!r}")
            if result.get("error"):
                print(f"  error: {result['error']}")
        return 0 if result["tests_failed"] == 0 and not result.get("error") else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
