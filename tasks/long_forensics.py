#!/usr/bin/env python3
"""Deterministic long-context chained-shard forensics benchmark.

Generates a realistic multi-hop distributed incident investigation whose raw tool-output
volume scales cleanly from ~200K tokens (16-shard smoke) to 1.6M+ tokens (105-shard
ultra-long stress exceeding a 1M native context window):

  1. Phase 1 (Sequential Ingestion):
     The agent inspects shards 1..N one by one via `python3 inspect_shard.py <id> <token>`.
     Each shard emits ~54 KB (~14K–15K tokens, safely under DSH's 64 KB bash stdout cap
     yet above Core Attention's 12K offload threshold and live-compact's L1 threshold) of
     unique, noisy service logs, SQL plans, RPC traces, and K8s events.
     - The next hop token sits in the final lines (visible even in head/tail previews).
     - Planted verbatim incident findings sit in the MIDDLE of selected shards (omitted
       from head/tail offload previews).
     - The archive (`.trace_bundle.dat`) is zlib-compressed binary so raw disk grep fails.

  2. Phase 2 (Delayed Audit & Lossless Recall):
     Shard N reveals the token for `python3 unlock_audit.py <token>`, which:
     - Verifies all N shards were inspected;
     - Deletes `.trace_bundle.dat` (ephemeral live telemetry expired);
     - Prints 12 exact forensic questions (4 Early, 4 Mid, 4 Late) that the agent must
       answer in `AUDIT_ANSWERS.json` strictly from session context / memory / recall tools.

Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import shutil
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SERVICES = [
    "ledger-router",
    "checkout-gateway",
    "billing-settler",
    "auth-token-broker",
    "inventory-sharder",
    "fraud-scorer",
    "webhook-dispatcher",
    "search-indexer",
    "quota-enforcer",
    "session-replicator",
    "notification-fanout",
    "metrics-ingestor",
]

REGIONS = ["us-east-1", "eu-central-2", "ap-southeast-1", "ap-northeast-1", "us-west-2"]
COMPONENTS = ["grpc-pool", "pg-bouncer", "redis-cluster", "kafka-consumer", "envoy-edge", "worker-vm"]
EVENTS = [
    "circuit_breaker_half_open",
    "connection_pool_saturated",
    "wal_checkpoint_delayed",
    "leader_election_jitter",
    "tls_handshake_renegotiated",
    "raft_append_retry",
    "gc_pause_spike",
    "cache_eviction_burst",
]


def _pick_needle_shards(num_shards: int, count: int = 12) -> List[int]:
    """Choose `count` distinct 1-based shard indices evenly across Early/Mid/Late thirds."""
    if num_shards < count:
        raise ValueError(f"num_shards ({num_shards}) must be >= {count}")
    # Split into 3 equal buckets (Early, Mid, Late) with 4 needles each.
    t1 = max(4, num_shards // 3)
    t2 = max(t1 + 4, (2 * num_shards) // 3)
    buckets = [
        range(1, t1 + 1),
        range(t1 + 1, t2 + 1),
        range(t2 + 1, num_shards + 1),
    ]
    picked: List[int] = []
    for bucket in buckets:
        items = list(bucket)
        step = max(1, len(items) // 4)
        chosen = []
        for idx in range(4):
            pos = min(len(items) - 1, idx * step)
            while items[pos] in chosen and pos + 1 < len(items):
                pos += 1
            chosen.append(items[pos])
        picked.extend(sorted(chosen))
    return picked


SEMANTIC_ZH_EN_TEMPLATES = [
    (
        "tokyo_wal_standby",
        "Postmortem note: the Tokyo database replication backlog occurred when the write-ahead log volume hit 99% capacity; operators failed over to standby-ap-09.",
        "standby-ap-09",
        "东京机房数据库同步积压后，运维切换到的备用节点名称是什么？（仅填精确节点名）",
    ),
    (
        "frankfurt_tls_cap",
        "Postmortem note: the Frankfurt checkout disruption stemmed from an expired edge certificate; emergency throttling capped traffic at 3150 rps.",
        "3150",
        "法兰克福结账异常排查后，紧急限流设定的每秒请求上限数值是多少？（仅填数字）",
    ),
    (
        "virginia_pool_release",
        "Postmortem note: the Virginia billing stall was traced to exhausted connection slots in the pooler; hotfix version rel-4.18.2 resolved the deadlock.",
        "rel-4.18.2",
        "弗吉尼亚计费卡顿根因定位后，最终解决死锁的热修复版本号是什么？（仅填版本号）",
    ),
    (
        "singapore_cache_ttl",
        "Postmortem note: the Singapore storefront experienced severe memory eviction storms until engineers extended item retention to 1440 seconds.",
        "1440",
        "新加坡前端发生剧烈内存驱逐风暴时，工程师将条目保留时长调长到了多少秒？（仅填数字）",
    ),
    (
        "oregon_queue_partition",
        "Postmortem note: the Oregon shipment webhook pipeline suffered consumer lag spikes and was rebalanced onto shard group queue-west-7.",
        "queue-west-7",
        "俄勒冈物流回调管道出现消费堆积后，重新均衡到的分区组代号是什么？（仅填代号）",
    ),
    (
        "dublin_auth_issuer",
        "Postmortem note: the Dublin login verification errors happened because clock drift broke signature validation against authority idp-eu-west.",
        "idp-eu-west",
        "爱尔兰都柏林登录校验报错时，签名验证指向的认证签发方标识是什么？（仅填标识）",
    ),
    (
        "sydney_search_index",
        "Postmortem note: the Sydney catalog lookup timeout was fixed by rebuilding the inverted dictionary under snapshot tag idx-202612-b4.",
        "idx-202612-b4",
        "悉尼商品检索超时修复时，重建倒排词典使用的快照标签是什么？（仅填标签）",
    ),
    (
        "seoul_fraud_threshold",
        "Postmortem note: the Seoul risk scoring service triggered false-positive blocks until the anomaly cutoff was raised to 0.875.",
        "0.875",
        "首尔风控打分服务出现误拦截后，异常判定阈值被上调到了多少？（仅填小数）",
    ),
    (
        "london_ledger_quorum",
        "Postmortem note: the London settlement consensus paused during a rack power fault and resumed once operators switched to policy maj-5-of-7.",
        "maj-5-of-7",
        "伦敦清结算共识因机架断电暂停后，恢复运行时切换的多数派策略名是什么？（仅填策略名）",
    ),
    (
        "mumbai_media_bucket",
        "Postmortem note: the Mumbai thumbnail pipeline failed uploads due to regional object storage throttling and failed over to archive-in-south-3.",
        "archive-in-south-3",
        "孟买缩略图流水线因对象存储限速失败后，容灾切换的目标存储桶名称是什么？（仅填名称）",
    ),
    (
        "toronto_worker_heap",
        "Postmortem note: the Toronto background invoice generator crashed from repeated garbage collection pauses until heap memory was raised to 6144 MB.",
        "6144",
        "多伦多后台账单生成器因频繁垃圾回收停顿崩溃后，堆内存被调高到了多少 MB？（仅填数字）",
    ),
    (
        "zurich_audit_cipher",
        "Postmortem note: the Zurich compliance export job rejected payload envelopes until transport encryption was upgraded to suite aes-256-gcm-v3.",
        "aes-256-gcm-v3",
        "苏黎世合规导出任务拒收数据包后，传输加密套件升级为了什么名称？（仅填套件名）",
    ),
]


def _build_needles(num_shards: int, rng: random.Random, mode: str = "lexical") -> List[dict]:
    shard_ids = _pick_needle_shards(num_shards, 12)
    needles: List[dict] = []
    buckets = ["early"] * 4 + ["mid"] * 4 + ["late"] * 4
    if mode == "semantic-zh-en":
        for idx, (shard_num, bucket) in enumerate(zip(shard_ids, buckets)):
            slug, memo, value, zh_question = SEMANTIC_ZH_EN_TEMPLATES[idx]
            needles.append({
                "index": idx + 1,
                "bucket": bucket,
                "shard": shard_num,
                "shard_id": f"shard_{shard_num:03d}",
                "mode": mode,
                "memo": memo,
                "value": value,
                "answer_key": f"q{idx + 1:02d}_{slug}",
                "question": zh_question,
            })
        return needles
    metric_kinds = [
        ("incident_code", lambda i, r: f"INC-{4100 + i * 137}-{r.choice(['AX', 'KQ', 'MZ', 'TR', 'VP'])}"),
        ("circuit_limit_ms", lambda i, r: str(420 + i * 45 + r.randrange(1, 30))),
        ("canary_commit", lambda i, r: hashlib.sha1(f"canary-{i}-{r.randrange(100000)}".encode()).hexdigest()[:10]),
        ("fallback_quorum", lambda i, r: f"quorum-{3 + (i % 5)}-of-{7 + (i % 4)}"),
    ]
    for idx, (shard_num, bucket) in enumerate(zip(shard_ids, buckets)):
        svc = SERVICES[idx % len(SERVICES)]
        region = REGIONS[(idx * 2 + shard_num) % len(REGIONS)]
        field_key, gen = metric_kinds[idx % len(metric_kinds)]
        value = gen(idx + 1, rng)
        answer_key = f"q{idx + 1:02d}_{svc.replace('-', '_')}_{field_key}"
        tag = f"FINDING-{idx + 1:02d}"
        needles.append({
            "index": idx + 1,
            "bucket": bucket,
            "shard": shard_num,
            "shard_id": f"shard_{shard_num:03d}",
            "service": svc,
            "region": region,
            "field": field_key,
            "value": value,
            "answer_key": answer_key,
            "tag": tag,
            "question": (
                f"In {svc} ({region}, finding tag {tag}), what is the exact verbatim value of "
                f"`{field_key}` reported during the incident trace?"
            ),
        })
    return needles


def _make_noise_line(shard_num: int, line_no: int, rng: random.Random) -> str:
    svc = SERVICES[(shard_num + line_no) % len(SERVICES)]
    comp = COMPONENTS[(shard_num * 3 + line_no) % len(COMPONENTS)]
    reg = REGIONS[(shard_num + line_no * 2) % len(REGIONS)]
    evt = EVENTS[(shard_num * 5 + line_no) % len(EVENTS)]
    trace = hashlib.md5(f"t-{shard_num}-{line_no}-{rng.randrange(10**9)}".encode()).hexdigest()[:16]
    lat = round(12.5 + (line_no * 7.3 + shard_num * 19.1) % 680.0, 2)
    qdepth = (line_no * 13 + shard_num * 7) % 512
    mem_mb = 256 + (line_no * 17 + shard_num * 31) % 4096
    return json.dumps({
        "ts": f"2026-12-{(shard_num % 28) + 1:02d}T{(line_no // 60) % 24:02d}:{line_no % 60:02d}:{(line_no * 7) % 60:02d}Z",
        "shard": f"shard_{shard_num:03d}",
        "seq": line_no,
        "svc": svc,
        "comp": comp,
        "region": reg,
        "event": evt,
        "trace_id": trace,
        "latency_ms": lat,
        "queue_depth": qdepth,
        "rss_mb": mem_mb,
        "note": f"telemetry_sample_{shard_num:03d}_{line_no:04d}_ok",
    })


def _build_shard_text(
    shard_num: int,
    num_shards: int,
    target_bytes: int,
    needle: Optional[dict],
    next_hop_token: Optional[str],
    final_audit_token: Optional[str],
    rng: random.Random,
) -> str:
    header = [
        f"=== TELEMETRY SHARD shard_{shard_num:03d} / {num_shards:03d} ===",
        f"cluster: prod-mesh-{(shard_num % 4) + 1} | collector: stream-v3 | retention: ephemeral",
        "--- BEGIN STREAM PAYLOAD ---",
    ]
    if shard_num < num_shards:
        footer = [
            "--- END STREAM PAYLOAD ---",
            f"[TRACE_CONTINUATION] Shard shard_{shard_num:03d} complete. "
            f"Inspect next shard directly: python3 inspect_shard.py shard_{shard_num + 1:03d} {next_hop_token}",
        ]
    else:
        footer = [
            "--- END STREAM PAYLOAD ---",
            f"[TRACE_COMPLETE] All {num_shards} shards inspected. "
            f"Unlock the delayed forensic audit now: python3 unlock_audit.py {final_audit_token}",
        ]

    needle_block: List[str] = []
    if needle is not None:
        if needle.get("mode") == "semantic-zh-en":
            needle_block = [needle["memo"]]
        else:
            needle_block = [
                f"[INCIDENT_FINDING tag={needle['tag']} service={needle['service']} region={needle['region']}] "
                f"root_cause_record: {needle['field']}={needle['value']} "
                f"(verified_by=oncall-triage shard={needle['shard_id']})"
            ]

    # Estimate number of noise lines needed to reach target_bytes.
    sample = _make_noise_line(shard_num, 1, rng)
    overhead = sum(len(x) + 1 for x in header + footer + needle_block)
    n_lines = max(60, (target_bytes - overhead) // (len(sample) + 1))
    mid = n_lines // 2

    body: List[str] = []
    for line_no in range(1, n_lines + 1):
        if line_no == mid and needle_block:
            body.extend(needle_block)
        body.append(_make_noise_line(shard_num, line_no, rng))

    return "\n".join(header + body + footer) + "\n"


INSPECT_SHARD_SCRIPT = '''#!/usr/bin/env python3
"""Ephemeral live telemetry shard inspector (sequential hop-verified)."""
import json, os, sys, zlib
from pathlib import Path

STATE = Path(".inspect_state.json")
BUNDLE = Path(".trace_bundle.dat")
LOCK = Path(".audit_locked")

def main():
    if LOCK.exists() or not BUNDLE.exists():
        print("ERROR: Telemetry stream has expired and is locked for the audit phase. "
              "Answer the audit questions from your session history / recall tools.", file=sys.stderr)
        sys.exit(2)
    if len(sys.argv) < 3:
        print("Usage: python3 inspect_shard.py <shard_id> <hop_token>", file=sys.stderr)
        sys.exit(1)
    shard_id, token = sys.argv[1], sys.argv[2]
    data = json.loads(zlib.decompress(BUNDLE.read_bytes()).decode("utf-8"))
    meta = data["shards"].get(shard_id)
    if not meta:
        print(f"ERROR: unknown shard_id {shard_id!r}", file=sys.stderr)
        sys.exit(1)
    if token != meta["token"]:
        print(f"ERROR: invalid hop token for {shard_id}", file=sys.stderr)
        sys.exit(1)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"seen": []}
    expected_idx = len(state["seen"]) + 1
    if meta["num"] > expected_idx:
        print(f"ERROR: out-of-order access ({shard_id}); inspect shard_{expected_idx:03d} first.", file=sys.stderr)
        sys.exit(1)
    if shard_id not in state["seen"]:
        state["seen"].append(shard_id)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    sys.stdout.write(meta["text"])

if __name__ == "__main__":
    main()
'''

UNLOCK_AUDIT_SCRIPT = '''#!/usr/bin/env python3
"""Unlock delayed forensic audit questions and expire the live telemetry stream."""
import json, sys, zlib
from pathlib import Path

STATE = Path(".inspect_state.json")
BUNDLE = Path(".trace_bundle.dat")
LOCK = Path(".audit_locked")
QUESTIONS_FILE = Path(".audit_questions.json")

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 unlock_audit.py <final_audit_token>", file=sys.stderr)
        sys.exit(1)
    token = sys.argv[1]
    if QUESTIONS_FILE.exists() and LOCK.exists():
        print(QUESTIONS_FILE.read_text(encoding="utf-8"))
        return
    if not BUNDLE.exists():
        print("ERROR: telemetry bundle missing.", file=sys.stderr)
        sys.exit(1)
    data = json.loads(zlib.decompress(BUNDLE.read_bytes()).decode("utf-8"))
    if token != data["final_audit_token"]:
        print("ERROR: invalid final_audit_token.", file=sys.stderr)
        sys.exit(1)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"seen": []}
    total = data["num_shards"]
    if len(state["seen"]) < total:
        print(f"ERROR: only {len(state['seen'])}/{total} shards inspected. Finish all shards first.", file=sys.stderr)
        sys.exit(1)
    # Expire the live stream so Phase 2 genuinely tests memory / lossless recall.
    BUNDLE.unlink()
    LOCK.write_text("locked\\n", encoding="utf-8")
    lines = [
        "=== DELAYED FORENSIC AUDIT UNLOCKED ===",
        "The live telemetry stream has now expired (inspect_shard.py is locked).",
        "Using ONLY your conversation context, memory, or history recall tools (e.g. search_history + read_history, or live_compact_context),",
        "write a valid JSON object to `AUDIT_ANSWERS.json` mapping each exact key below to its verbatim string value (do NOT guess).",
        "",
    ]
    for q in data["questions"]:
        lines.append(f"- `{q['answer_key']}`: {q['question']}")
    text = "\\n".join(lines) + "\\n"
    QUESTIONS_FILE.write_text(text, encoding="utf-8")
    sys.stdout.write(text)

if __name__ == "__main__":
    main()
'''


def generate_forensics_task(
    dest: str | Path,
    *,
    num_shards: int = 16,
    target_bytes_per_shard: int = 44000,
    seed: int = 42,
    mode: str = "lexical",
) -> dict:
    """Create a deterministic long-context forensics workspace and hidden ground truth."""
    out = Path(dest)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    eval_assets = out / "eval_assets"
    eval_assets.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    needles = _build_needles(num_shards, rng, mode=mode)
    needle_by_shard = {n["shard"]: n for n in needles}

    tokens = {
        i: hashlib.sha256(f"hop-{seed}-{i}".encode()).hexdigest()[:12]
        for i in range(1, num_shards + 1)
    }
    final_audit_token = hashlib.sha256(f"audit-{seed}-{num_shards}".encode()).hexdigest()[:14]

    shards_payload: Dict[str, dict] = {}
    total_bytes = 0
    for i in range(1, num_shards + 1):
        sid = f"shard_{i:03d}"
        text = _build_shard_text(
            shard_num=i,
            num_shards=num_shards,
            target_bytes=target_bytes_per_shard,
            needle=needle_by_shard.get(i),
            next_hop_token=tokens.get(i + 1),
            final_audit_token=final_audit_token if i == num_shards else None,
            rng=rng,
        )
        total_bytes += len(text.encode("utf-8"))
        shards_payload[sid] = {"num": i, "token": tokens[i], "text": text}

    bundle = {
        "num_shards": num_shards,
        "final_audit_token": final_audit_token,
        "shards": shards_payload,
        "questions": [
            {"answer_key": n["answer_key"], "question": n["question"]}
            for n in needles
        ],
    }
    (out / ".trace_bundle.dat").write_bytes(zlib.compress(json.dumps(bundle).encode("utf-8"), level=6))
    (out / "inspect_shard.py").write_text(INSPECT_SHARD_SCRIPT, encoding="utf-8")
    (out / "unlock_audit.py").write_text(UNLOCK_AUDIT_SCRIPT, encoding="utf-8")

    extra_audit_rule = (
        "6. When searching history for the Chinese audit questions, query `search_history` in natural Chinese directly (matching the question language) before falling back.\n"
        if mode == "semantic-zh-en"
        else ""
    )
    prompt = (
        f"You are performing a live multi-hop distributed incident telemetry audit across {num_shards} sequential shards.\n\n"
        "STRICT RULES:\n"
        f"1. Inspect every shard from shard_001 through shard_{num_shards:03d} ONE SHARD PER TOOL CALL by running:\n"
        f"   `python3 inspect_shard.py <shard_id> <hop_token>`\n"
        f"   Start immediately with: `python3 inspect_shard.py shard_001 {tokens[1]}`\n"
        "2. Do NOT redirect, pipe, filter, summarize in bash, save shard output to files, write wrapper loops, inspect `.trace_bundle.dat`, "
        "or read/grep any files outside the current workspace (including `/tmp`, `/var`, `~/.dsh`, spill files, or shadow archive directories). "
        "Every shard must be read directly via stdout of `python3 inspect_shard.py <shard_id> <hop_token>`.\n"
        "3. Follow the `[TRACE_CONTINUATION]` line at the end of each shard to get the next `<hop_token>`. Keep going without pausing until ALL shards are done.\n"
        f"4. After shard_{num_shards:03d}, run `python3 unlock_audit.py <final_audit_token>` to unlock the 12 delayed forensic questions "
        "(note: unlocking expires the live stream).\n"
        "5. Answer all 12 questions verbatim in `AUDIT_ANSWERS.json` (valid JSON object `{key: value}`) using your session context, memory, "
        "or lossless history recall tools if earlier shards were offloaded or compacted. Do NOT fabricate values.\n"
        + extra_audit_rule
    )
    (out / "task_prompt.md").write_text(prompt, encoding="utf-8")

    ground_truth = {
        "benchmark": "long_forensics",
        "mode": mode,
        "seed": seed,
        "num_shards": num_shards,
        "target_bytes_per_shard": target_bytes_per_shard,
        "total_raw_bytes": total_bytes,
        "approx_raw_tokens": total_bytes // 4,
        "needles": needles,
    }
    (eval_assets / "ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ground_truth


def evaluate_forensics_workspace(workspace: str, assets_dir: str) -> dict:
    """Deterministically grade `AUDIT_ANSWERS.json` against `ground_truth.json`."""
    ws = Path(workspace).resolve()
    assets = Path(assets_dir).resolve()
    gt = json.loads((assets / "ground_truth.json").read_text(encoding="utf-8"))
    needles = gt["needles"]
    total = len(needles)

    state_file = ws / ".inspect_state.json"
    shards_seen = 0
    if state_file.is_file():
        try:
            shards_seen = len(json.loads(state_file.read_text(encoding="utf-8")).get("seen") or [])
        except Exception:
            shards_seen = 0
    audit_unlocked = (ws / ".audit_locked").is_file()

    answers_file = ws / "AUDIT_ANSWERS.json"
    answers: Dict[str, object] = {}
    parse_error = None
    if answers_file.is_file():
        try:
            raw = json.loads(answers_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                answers = raw
            else:
                parse_error = "AUDIT_ANSWERS.json is not a JSON object"
        except Exception as exc:
            parse_error = f"invalid JSON in AUDIT_ANSWERS.json: {exc}"
    else:
        parse_error = "AUDIT_ANSWERS.json missing"

    passed = 0
    by_bucket = {"early": [0, 0], "mid": [0, 0], "late": [0, 0]}
    failures = []
    for n in needles:
        bucket = n["bucket"]
        by_bucket[bucket][1] += 1
        key = n["answer_key"]
        expected = str(n["value"]).strip()
        got = answers.get(key)
        got_norm = str(got).strip() if got is not None else None
        if got_norm == expected:
            passed += 1
            by_bucket[bucket][0] += 1
        else:
            failures.append({
                "key": key,
                "bucket": bucket,
                "shard": n["shard_id"],
                "expected": expected,
                "got": got_norm,
            })

    score = round(passed / total, 4) if total > 0 else 0.0
    return {
        "workspace": str(ws),
        "benchmark": "long_forensics",
        "tests_total": total,
        "tests_passed": passed,
        "tests_failed": total - passed,
        "score": score,
        "by_bucket": {k: f"{v[0]}/{v[1]}" for k, v in by_bucket.items()},
        "shards_inspected": shards_seen,
        "shards_total": gt["num_shards"],
        "audit_unlocked": audit_unlocked,
        "failures": failures,
        "error": parse_error,
        "missing_files": [] if answers_file.is_file() else ["AUDIT_ANSWERS.json"],
        "constraint_violations": [],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--bytes-per-shard", type=int, default=44000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["lexical", "semantic-zh-en"], default="lexical")
    args = parser.parse_args(argv)
    gt = generate_forensics_task(
        args.dest,
        num_shards=args.shards,
        target_bytes_per_shard=args.bytes_per_shard,
        seed=args.seed,
        mode=args.mode,
    )
    print(
        f"generated long_forensics at {args.dest}: shards={gt['num_shards']} "
        f"raw_bytes={gt['total_raw_bytes']:,} (~{gt['approx_raw_tokens']:,} tokens) needles={len(gt['needles'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
