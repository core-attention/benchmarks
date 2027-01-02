#!/usr/bin/env python3
"""Extract A/B-able metrics from recorded DeepSeek Harness session logs.

Why this exists: an A/B comparison of two compaction backends must be measured from
data the harness already records, not from the thing under test. A plugin's own
token estimator is a *policy input*; using it to prove the policy saves tokens is
circular. Fortunately every measurement needed is already on disk:

  - `assistant/message` events carry provider-reported `usage`:
    `{inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, totalTokens}`.
    `cacheReadTokens` is the number the whole design thesis is about — "cache loss
    makes prefill expensive" is only falsifiable against it.
  - `compaction/start|summary|end` events carry `shadowedRange`,
    `shadowedTokenCount`, and `llmStreamCall` (whether the summary cost a model
    call). This is what turns "compaction felt too frequent" into a metric.

Sessions are append-only zstd *concatenated frames*, so the `zstd` CLI is used rather
than a single-frame decoder (Python's and Node's built-in decompressors stop after the
first frame and silently truncate the log to a few hundred bytes).

  - `assistant/message.usage` also yields the *prompt size of that request*, because
    the provider splits it into a cache-miss half and a cache-hit half:
    `prompt = inputTokens + cacheReadTokens` (verified: `totalTokens` is exactly
    `inputTokens + cacheReadTokens + outputTokens`). That single identity turns a
    finished session into a **measured context-growth curve** with no model calls, which
    is what lets "would a 64K budget ever have fired on this workload?" be answered
    offline instead of argued.

Usage:
    python3 eval/dsh_session_metrics.py <session-dir-or-log> [more...] [--json]
    python3 eval/dsh_session_metrics.py --caps 32000,65536,172032 <session-dir>...
    python3 eval/dsh_session_metrics.py --selftest

Each argument may be a session directory (containing `session.v4.jsonl.zstd`) or a
plain `.jsonl` file. With `--json`, emits one JSON object per session instead of text.
`--caps` (comma-separated, repeatable) replaces the default cap list.
"""

from __future__ import annotations

import collections
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile

ZSTD = "zstd"

# Caps the measured prompt series is tested against. These are policy numbers, not
# arbitrary round ones: 32,000 is a deliberately compressed benchmark budget, 24,576 /
# 45,000 are tight-window fixture budgets, 65,536 is the verbatim "work budget",
# 90,112 is the Core Attention fusion preset total window (8K core + 8K heavy + 8K mid
# + 64K work), 172,032 is the classic default *total* window, and 200,000 / 256,000
# bracket the model's own limits. A cap that never fires is a finding, so the list is
# deliberately wider than any single hypothesis.
DEFAULT_CAPS = (32000, 48000, 65536, 90112, 96000, 131072, 172032, 200000, 256000)

# A drop in the prompt series only counts as a *compression signature* if it is larger
# than the noise floor of the measurement. Providers' reported prompt size wobbles by a
# few hundred tokens between near-identical requests (cache-read accounting), so a drop
# must clear both an absolute floor and a relative one. Both numbers are stated here
# rather than buried: the monotone-vs-sawtooth verdict is the whole point of the
# indicator, so how it is decided has to be reviewable.
MATERIAL_DROP_MIN = 2048
MATERIAL_DROP_RATIO = 0.02

# Defaults for the post-compaction re-exploration instrument. A watched path or term
# reappearing AFTER a compaction is the transcript signature of a summarizer that
# dropped something the agent still needed: the agent goes back to re-read it. Counting
# that turns "compaction quality" into a measurable, and it is the one signal that works
# even when the task is eventually solved anyway.
WATCH_PATHS = ("config.py",)
WATCH_TERMS = ("schema",)

# Which tools count as READ-LIKE RETRIEVAL. This distinction is the whole point of
# `term_hits`: a hit has to mean "the agent went back to the disk to find a detail
# the summary dropped". Counting every tool whose arguments mention the watched term
# cannot tell that apart from "the agent wrote the detail down" -- an earlier run
# reported `term_hits_after_compaction = 8` where most of the hits were the agent's
# own `write` / `todo_write` / `update_core_memory` calls naming the watched term.
# The instrument exists to separate exactly those two cases, so only retrieval counts,
# and the tally is broken down per tool so an over-broad definition stays visible.
READ_LIKE_TOOLS = (
    "read",                  # file read
    "grep",                  # content search
    "glob",                  # path search
    "bash", "shell",         # only when the command text reads (see below)
    "web_fetch", "web_search",
    "read_image",
    "search_history",        # the plugin's own recall path: a legitimate retrieval
    "list_agents", "list_jobs", "job_output", "job_list",
)

# Shell verbs that READ. A `bash` call that runs sqlite3 or python is a retrieval too,
# but guessing at arbitrary programs would re-introduce the false-positive mode, so the
# allow-list is explicit and conservative. `grep`-family verbs cover the documented
# re-exploration pattern ("re-grep for the schema constant").
READ_LIKE_SHELL_VERBS = (
    "cat", "grep", "egrep", "fgrep", "rg", "ag", "ack",
    "head", "tail", "less", "more", "sed", "awk", "cut", "sort", "uniq",
    "wc", "file", "stat", "ls", "find", "tree", "diff", "comm", "join",
    "strings", "od", "xxd", "hexdump", "nl", "column", "tr",
    "sqlite3", "python", "python3", "node", "jq", "readlink", "realpath",
    "du", "md5sum", "shasum", "cksum", "which", "type", "env", "printenv",
    "git", "pytest", "pip",
)

# Shell control words that must not be mistaken for the verb of a segment.
_SHELL_SEPARATORS = ("|", "||", "&&", ";", "\n", "&", "(", ")", "{", "}", ">", "<", "`")


def split_shell_verbs(command: str) -> list:
    """The verbs of every segment of a shell command line.

    A `bash` tool call is retrieval only when one of its segments runs a reading
    program; `bash -c "echo hi > x"` must not count as re-exploration just because
    some path appeared in its text. Splitting on the shell separators keeps
    ``grep -n schema app/interfaces.py | head`` a read while ``python - <<EOF`` is
    classified by ``python`` (also a reader, per the allow-list above).
    """
    if not isinstance(command, str):
        return []
    text = command
    for separator in _SHELL_SEPARATORS:
        text = text.replace(separator, "\x00")
    verbs = []
    for segment in text.split("\x00"):
        for word in segment.split():
            if "=" in word and not word.startswith("-"):
                continue  # VAR=value prefix, not the verb
            if any(ch in word for ch in "\"'$"):
                word = word.strip("\"'")
            if not word or word.startswith("-"):
                continue
            verbs.append(os.path.basename(word))
            break
    return verbs


def is_read_like(name: str, arguments) -> bool:
    """Whether one tool call is retrieval (see ``READ_LIKE_TOOLS``)."""
    if name in READ_LIKE_TOOLS:
        if name not in ("bash", "shell"):
            return True
        command = ""
        if isinstance(arguments, dict):
            command = arguments.get("command") or ""
        elif isinstance(arguments, str):
            command = arguments
        return any(verb in READ_LIKE_SHELL_VERBS for verb in split_shell_verbs(command))
    return False


def _arguments_of(data: dict):
    """One tool call's arguments, decoded from a JSON string when needed."""
    args = data.get("arguments")
    if isinstance(args, str):
        try:
            return json.loads(args)
        except ValueError:
            return args
    return args


TIER_TAGS = (
    "== RECENT HISTORY",
    "== OLDER HISTORY",
    "== OLDEST HISTORY",
)


def _log_path(target: str) -> str:
    """Resolve a session directory or log file to the path of a readable JSONL log."""
    if os.path.isdir(target):
        for name in sorted(os.listdir(target)):
            if name.endswith(".jsonl.zstd") or name.endswith(".jsonl"):
                return os.path.join(target, name)
        raise SystemExit(f"no session log found in {target}")
    return target


def prompt_tokens_of(usage: dict):
    """The whole prompt size of one request, from provider-reported usage.

    `inputTokens` is the cache-MISS half of the prompt and `cacheReadTokens` the
    cache-HIT half, so their sum is the prompt the model actually saw. This is
    deliberately the *whole* prompt, not the Core Attention work window: it includes the
    fixed request overhead (~9K tokens measured on some providers), the system prompt,
    the tool schemas, and every injected context block. Cap crossings below are
    therefore crossings of the *total* prompt, which is the right question for "would a
    compaction budget have fired" only because the plugin's window budget is itself
    compared against the same total. Returns None when the provider reported no usage
    at all, so the caller can keep the series honest instead of inventing a zero.
    """
    if not isinstance(usage, dict):
        return None
    miss = usage.get("inputTokens")
    hit = usage.get("cacheReadTokens")
    if not isinstance(miss, (int, float)) and not isinstance(hit, (int, float)):
        return None
    return int(miss or 0) + int(hit or 0)


def percentile_nearest_rank(values: list, percentile: float):
    """The nearest-rank percentile: the smallest observed value at or above `p`%.

    Nearest-rank is used instead of interpolation on purpose: every reported quantile
    is then an actual request that happened, so "p90 prompt = 168,000" means a real
    request carried a 168,000-token prompt rather than a synthetic midpoint.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(percentile / 100.0 * len(ordered))
    return ordered[max(0, min(rank - 1, len(ordered) - 1))]


def drop_is_material(previous: int, current: int) -> bool:
    """Whether a fall in the prompt series is too large to be measurement noise."""
    if current >= previous:
        return False
    return (previous - current) >= max(MATERIAL_DROP_MIN, MATERIAL_DROP_RATIO * previous)


def measure_pressure(prompt_series: list, caps=DEFAULT_CAPS, compaction_count: int = 0) -> dict:
    """Test a session's measured prompt curve against caps and against itself.

    The two questions this answers are different in kind:

    * **Against caps** — did the window ever exceed a candidate budget, and at which
      request. This is a measurement of the workload, so it decides whether a budget
      like 64K would have fired at all on real traffic.
    * **Against itself** — is the curve monotone or a sawtooth. A monotone curve means
      the prompt only ever grew, i.e. nothing removed content faster than new content
      arrived. A sawtooth means something did. It matters because the whole design
      claim is about what happens when content is removed; on a monotone workload the
      mechanism is never exercised and an A/B of two backends measures nothing.

    The honest caveat on the second question: a compaction only shows up as a *drop*
    if the shadowed content exceeds everything added between the two requests. So a
    monotone curve with `compaction_count > 0` is a real and expected combination, and
    it is flagged (`shape_contradiction`) rather than hidden — e.g. a session where
    several compactions produced only one visible drop.
    """
    caps = tuple(caps)
    growth = [prompt_series[i] - prompt_series[i - 1] for i in range(1, len(prompt_series))]
    positive_growth = [value for value in growth if value > 0]
    top_decile_count = max(1, math.ceil(len(positive_growth) * 0.1)) if positive_growth else 0
    top_decile = sorted(positive_growth, reverse=True)[:top_decile_count]

    cap_rows = {}
    for cap in caps:
        over = [index for index, value in enumerate(prompt_series) if value > cap]
        cap_rows[str(cap)] = {
            "cap": cap,
            "requests_over_cap": len(over),
            # 0-based index into `prompt_tokens`; `..._ordinal` is the human "request N".
            "first_request_over_cap": over[0] if over else None,
            "first_request_over_cap_ordinal": (over[0] + 1) if over else None,
            "headroom": (cap - max(prompt_series)) if prompt_series else None,
        }

    drops = []
    material_drops = []
    for index in range(1, len(prompt_series)):
        previous, current = prompt_series[index - 1], prompt_series[index]
        if current < previous:
            row = {"index": index, "previous": previous, "current": current,
                   "delta": current - previous}
            drops.append(row)
            if drop_is_material(previous, current):
                material_drops.append(row)

    if len(prompt_series) <= 1:
        shape = "single-request"
    elif material_drops:
        shape = "sawtooth"
    else:
        shape = "monotone"

    return {
        "caps": cap_rows,
        "prompt_requests": len(prompt_series),
        "prompt_tokens": list(prompt_series),
        "prompt_first": prompt_series[0] if prompt_series else None,
        "prompt_last": prompt_series[-1] if prompt_series else None,
        "prompt_max": max(prompt_series) if prompt_series else None,
        "prompt_max_index": prompt_series.index(max(prompt_series)) if prompt_series else None,
        "prompt_median": statistics.median(prompt_series) if prompt_series else None,
        "prompt_p90": percentile_nearest_rank(prompt_series, 90),
        "growth": {
            "max": max(growth) if growth else None,
            # 0-based index of the *request after* the jump, matching prompt_max_index.
            "max_index": (growth.index(max(growth)) + 1) if growth else None,
            "median": statistics.median(growth) if growth else None,
            "p90": percentile_nearest_rank(growth, 90),
            # Share of all positive growth contributed by the largest 10% of steps.
            # Near 1.0 -> a few fat steps dominate; near 0.1 -> growth is spread evenly.
            "top_decile_share": (sum(top_decile) / sum(positive_growth))
            if positive_growth else None,
            "top_decile_steps": top_decile_count,
            "positive_steps": len(positive_growth),
        },
        "shape": shape,
        "drops": drops,
        "material_drops": material_drops,
        "max_drop": min((row["delta"] for row in drops), default=None),
        "material_drop_floor": {"absolute": MATERIAL_DROP_MIN, "ratio": MATERIAL_DROP_RATIO},
        "compaction_events": compaction_count,
        # Monotone *despite* recorded compactions: each one shadowed less than the
        # content added after it. Not an error, but it must not be read as "nothing
        # compressed", so it is surfaced.
        "shape_contradiction": shape == "monotone" and compaction_count > 0,
    }


def load_events(target: str) -> list:
    """Read a (possibly zstd-compressed, multi-frame) session log into event dicts."""
    path = _log_path(target)
    if path.endswith(".zstd"):
        # Session directories are named after the workspace path, so they can begin with
        # "--" (`--Users-...--`). Without this, zstd reads the path as options.
        if path.startswith("-"):
            path = os.path.join(".", path)
        proc = subprocess.run([ZSTD, "-d", "-c", path], capture_output=True, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"zstd failed on {path}: {proc.stderr.decode()[:200]}")
        raw = proc.stdout.decode("utf-8", "replace")
    else:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
    events = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            # A torn final line is expected on a session that is still being written.
            continue
    return events


def summarize(target: str, watch_paths=WATCH_PATHS, watch_terms=WATCH_TERMS,
              caps=DEFAULT_CAPS) -> dict:
    """Compute the metrics that the A/B report is built from."""
    events = load_events(target)
    out = {
        "session": os.path.basename(os.path.dirname(_log_path(target)))
        if os.path.isdir(target)
        else os.path.basename(target),
        "path": _log_path(target),
        "events": len(events),
        "event_types": {},
        "turns": 0,
        "steps": 0,
        "requests": 0,
        # Token totals are summed from provider-reported usage, never estimated.
        "tokens": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
        "cache_hit_ratio": None,
        "compaction": {
            "count": 0,
            "llm_calls": 0,
            "shadowed_total": 0,
            "shadowed_each": [],
            "per_turn": {},
            "turns_with_compaction": 0,
        },
        "tools": {},
        "recall": {
            "search_history_calls": 0,
            "core_memory_updates": 0,
            # Channel-1 auto-injection audit (DSH 0.3 + 0.4 log shapes).
            "auto_injected_blocks": 0,
            "auto_injected_chars": 0,
            "auto_injected_max_chars": 0,
            "nested_blocks": 0,
            "expected_max_blocks": 0,
            "loop_suspected": False,
        },
        "duplicate_reads": {"reads": 0, "distinct_paths": 0, "repeated_paths": 0, "extra_reads": 0},
        "surface_checkpoints": 0,
        # Which engine produced each compaction, read back from the tier tag the
        # pyramid writes INSIDE its summary text. Attribution matters: without it a
        # compaction count cannot be blamed on either backend.
        "tier_tags": {},
        # Post-compaction re-exploration: did the agent go back for an early detail?
        "re_exploration": {
            "watch_paths": list(watch_paths),
            "watch_terms": list(watch_terms),
            "watched_reads_total": 0,
            "watched_reads_after_compaction": 0,
            # Read-like retrieval only: a `write` that mentions the term is not
            # re-exploration. `term_hits_*_any_tool` is kept beside it so the old,
            # inflated definition stays measurable rather than merely replaced.
            "term_hits_total": 0,
            "term_hits_after_compaction": 0,
            "term_hits_any_tool_total": 0,
            "term_hits_any_tool_after_compaction": 0,
            # compactions_seen -> hits, so a spike in one interval is visible directly.
            "reads_by_compaction_interval": {},
            "terms_by_compaction_interval": {},
            # Which tools produced the hits. An instrument that reports one number
            # cannot show that its own definition is too broad; this can.
            "term_hits_by_tool": {},
            "term_hits_by_tool_after_compaction": {},
            "read_like_tools": list(READ_LIKE_TOOLS),
            "read_like_shell_verbs": list(READ_LIKE_SHELL_VERBS),
        },
        # Context pressure: the measured prompt curve of this session (see
        # `measure_pressure`). Filled in after the walk, because the shape test needs
        # the whole series and the compaction count.
        "context_pressure": {},
    }

    types = collections.Counter()
    tool_names = collections.Counter()
    read_paths = collections.Counter()
    compaction_turns = collections.Counter()
    turns = set()
    compaction_turn_by_id = {}
    tier_tags = collections.Counter()
    # One entry per request that reported usage, in request order: the whole prompt the
    # provider saw, i.e. inputTokens + cacheReadTokens. This is the window growth curve.
    prompt_series = []
    requests_without_usage = 0
    # Non-injected user/message events bound how many Channel-1 recall blocks a
    # healthy session may receive (one per new user message, plus transitions).
    non_injected_user_messages = 0
    # How many compactions have been observed so far while walking the log in order.
    # Every watched hit is attributed to the interval it happened in, which is what
    # makes "the agent re-read this BECAUSE it was compacted away" observable.
    compactions_seen = 0
    watched_reads = 0
    watched_reads_after = 0
    term_hits = 0
    term_hits_after = 0
    term_hits_any = 0
    term_hits_any_after = 0
    reads_by_interval = collections.Counter()
    terms_by_interval = collections.Counter()
    term_hits_by_tool = collections.Counter()
    term_hits_by_tool_after = collections.Counter()
    watched_reads_by_tool = collections.Counter()

    for event in events:
        etype = event.get("type") or "<none>"
        types[etype] += 1
        data = event.get("data") or {}
        if not isinstance(data, dict):
            data = {}

        if etype == "turn/start":
            turns.add(data.get("turn"))
        elif etype == "step/start":
            out["steps"] += 1
        elif etype == "assistant/message":
            out["requests"] += 1
            usage = data.get("usage") or {}
            for key, field in (
                ("input", "inputTokens"),
                ("output", "outputTokens"),
                ("cacheRead", "cacheReadTokens"),
                ("cacheWrite", "cacheWriteTokens"),
                ("total", "totalTokens"),
            ):
                value = usage.get(field)
                if isinstance(value, (int, float)):
                    out["tokens"][key] += int(value)
            prompt = prompt_tokens_of(usage)
            if prompt is None:
                requests_without_usage += 1
            else:
                prompt_series.append(prompt)
        elif etype == "compaction/start":
            compaction_turn_by_id[data.get("compactionId")] = data.get("turn")
        elif etype == "compaction/summary":
            compactions_seen += 1
            out["compaction"]["count"] += 1
            if data.get("llmStreamCall"):
                out["compaction"]["llm_calls"] += 1
            shadowed = data.get("shadowedTokenCount")
            if isinstance(shadowed, int):
                out["compaction"]["shadowed_total"] += shadowed
                # Keep the distribution: an A/B is decided by the tail, not the mean.
                out["compaction"]["shadowed_each"].append(shadowed)
            compaction_turns[compaction_turn_by_id.get(data.get("compactionId"))] += 1
        elif etype == "tool/call":
            name = data.get("name") or "<unknown>"
            tool_names[name] += 1
            args = _arguments_of(data)
            # Every tool whose arguments mention a watched term, whatever it is. Kept
            # only as the contrast figure: it is the definition that made an earlier
            # live run's `term_hits` an upper bound instead of a measurement.
            blob = json.dumps(args, ensure_ascii=False).lower()
            mentions_term = any(term.lower() in blob for term in watch_terms)
            if mentions_term:
                term_hits_any += 1
                if compactions_seen > 0:
                    term_hits_any_after += 1
            # Read-like retrieval only. This is `term_hits` now.
            if mentions_term and is_read_like(name, args):
                term_hits += 1
                term_hits_by_tool[name] += 1
                terms_by_interval[compactions_seen] += 1
                if compactions_seen > 0:
                    term_hits_after += 1
                    term_hits_by_tool_after[name] += 1
            if name == "search_history":
                out["recall"]["search_history_calls"] += 1
            elif name == "update_core_memory":
                out["recall"]["core_memory_updates"] += 1
            elif name == "read":
                if isinstance(args, dict) and args.get("file_path"):
                    read_paths[args["file_path"]] += 1
                    path = str(args["file_path"])
                    if any(watched in path for watched in watch_paths):
                        watched_reads += 1
                        watched_reads_by_tool[name] += 1
                        reads_by_interval[compactions_seen] += 1
                        if compactions_seen > 0:
                            watched_reads_after += 1
        elif etype == "user/message":
            # DSH 0.3 stores a message under `data.message` (with `source`); DSH 0.4
            # puts its fields directly on `data` (`content` at `data.content`, no
            # `source`). Support both so injected checkpoints stay measurable.
            message = data.get("message") if isinstance(data.get("message"), dict) else data
            source = message.get("source") or data.get("source") or {}
            content = message.get("content")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "\n".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            else:
                text = ""
            lowered_text = text.lower()
            is_recall = "[recalled context" in lowered_text
            is_checkpoint = (
                "compact" in json.dumps(source).lower()
                or "checkpoint" in json.dumps(source).lower()
                or is_recall
            )
            if is_checkpoint:
                out["surface_checkpoints"] += 1
            if is_recall:
                recall = out["recall"]
                recall["auto_injected_blocks"] += 1
                recall["auto_injected_chars"] += len(text)
                if len(text) > recall["auto_injected_max_chars"]:
                    recall["auto_injected_max_chars"] = len(text)
                if lowered_text.count("[recalled context") > 1:
                    recall["nested_blocks"] += 1
            else:
                non_injected_user_messages += 1
            blob = json.dumps(message, ensure_ascii=False)
            for tag in TIER_TAGS:
                if tag in blob:
                    tier_tags[tag] += 1

    out["event_types"] = dict(types.most_common())
    out["tier_tags"] = dict(tier_tags)
    out["turns"] = len(turns)
    out["tools"] = dict(tool_names.most_common())
    out["compaction"]["per_turn"] = {str(k): v for k, v in sorted(compaction_turns.items(), key=lambda kv: str(kv[0]))}
    out["compaction"]["turns_with_compaction"] = len(compaction_turns)
    out["compaction"]["shadowed_each"].sort()

    recall = out["recall"]
    recall["expected_max_blocks"] = non_injected_user_messages + out["compaction"]["count"] + 1
    recall["loop_suspected"] = bool(
        recall["nested_blocks"] > 0
        or recall["auto_injected_blocks"] > recall["expected_max_blocks"]
    )

    reads = sum(read_paths.values())
    repeated = {p: n for p, n in read_paths.items() if n > 1}
    out["duplicate_reads"] = {
        "reads": reads,
        "distinct_paths": len(read_paths),
        "repeated_paths": len(repeated),
        # "extra" = reads beyond the first per path; the repeat-exploration proxy.
        "extra_reads": sum(n - 1 for n in repeated.values()),
    }

    out["re_exploration"].update(
        {
            "watched_reads_total": watched_reads,
            "watched_reads_after_compaction": watched_reads_after,
            "term_hits_total": term_hits,
            "term_hits_after_compaction": term_hits_after,
            "term_hits_any_tool_total": term_hits_any,
            "term_hits_any_tool_after_compaction": term_hits_any_after,
            "reads_by_compaction_interval": {str(k): v for k, v in sorted(reads_by_interval.items())},
            "terms_by_compaction_interval": {str(k): v for k, v in sorted(terms_by_interval.items())},
            "term_hits_by_tool": dict(term_hits_by_tool.most_common()),
            "term_hits_by_tool_after_compaction": dict(term_hits_by_tool_after.most_common()),
            "watched_reads_by_tool": dict(watched_reads_by_tool.most_common()),
        }
    )

    billed = out["tokens"]["input"] + out["tokens"]["cacheRead"]
    out["cache_hit_ratio"] = (out["tokens"]["cacheRead"] / billed) if billed else None

    out["context_pressure"] = measure_pressure(
        prompt_series, caps, compaction_count=out["compaction"]["count"]
    )
    out["context_pressure"]["requests_without_usage"] = requests_without_usage
    return out


def _fmt(value) -> str:
    return "-" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))


def _shape_note(pressure: dict) -> str:
    """One sentence saying which shape this session's prompt curve has, and why it matters."""
    shape = pressure["shape"]
    material = len(pressure["material_drops"])
    if shape == "sawtooth":
        return (f"sawtooth -- {material} material drop(s) >= max({MATERIAL_DROP_MIN}, "
                f"{MATERIAL_DROP_RATIO:.0%}), steepest {pressure['max_drop']:,}: content WAS "
                f"removed, so the mechanism ran on this session")
    if shape == "monotone":
        if pressure["compaction_events"]:
            return (f"monotone DESPITE {pressure['compaction_events']} compaction event(s): each "
                    f"shadowed less than the content added after it, so no drop is visible -- "
                    f"read compaction.shadowed_each before calling this 'nothing compressed'")
        return (f"monotone -- no drop over max({MATERIAL_DROP_MIN}, {MATERIAL_DROP_RATIO:.0%}) and 0 "
                f"compaction events: nothing ever removed content, so the window budget was "
                f"never exercised on this session")
    return f"{shape} -- too few requests to judge a shape"


def render(metrics: dict) -> str:
    """Human-readable per-session block."""
    tokens = metrics["tokens"]
    comp = metrics["compaction"]
    dup = metrics["duplicate_reads"]
    re_ex = metrics["re_exploration"]
    lines = [
        f"== {metrics['session']}",
        f"   events {metrics['events']}  turns {metrics['turns']}  steps {metrics['steps']}  requests {metrics['requests']}",
        f"   tokens: input {tokens['input']:,}  output {tokens['output']:,}  "
        f"cacheRead {tokens['cacheRead']:,}  cacheWrite {tokens['cacheWrite']:,}  total {tokens['total']:,}",
        f"   cache hit ratio: {_fmt(metrics['cache_hit_ratio'])}",
        f"   compaction: {comp['count']} events ({comp['llm_calls']} cost a model call), "
        f"shadowed {comp['shadowed_total']:,} tokens, in {comp['turns_with_compaction']} turn(s)",
        f"   compaction per turn: {comp['per_turn'] or '{}'}",
        f"   shadowed per event (sorted): {comp['shadowed_each']}",
        f"   recall: search_history {metrics['recall']['search_history_calls']} calls, "
        f"update_core_memory {metrics['recall']['core_memory_updates']} calls",
        f"   recall auto-injects: {metrics['recall'].get('auto_injected_blocks', 0)} block(s) "
        f"(max {metrics['recall'].get('auto_injected_max_chars', 0)} chars, "
        f"nested {metrics['recall'].get('nested_blocks', 0)}, "
        f"expected <= {metrics['recall'].get('expected_max_blocks', 0)}, "
        f"loop_suspected={metrics['recall'].get('loop_suspected', False)})",
        f"   checkpoints: {metrics['surface_checkpoints']}  tier tags: {metrics['tier_tags'] or '{}'}",
        f"   re-exploration: watched reads {re_ex['watched_reads_total']} "
        f"({re_ex['watched_reads_after_compaction']} AFTER a compaction) by tool "
        f"{re_ex.get('watched_reads_by_tool') or '{}'}, "
        f"READ-LIKE term hits {re_ex['term_hits_total']} "
        f"({re_ex['term_hits_after_compaction']} after) by tool "
        f"{re_ex.get('term_hits_by_tool') or '{}'}",
        f"   term hits, ANY tool (the old, inflated definition): "
        f"{re_ex['term_hits_any_tool_total']} "
        f"({re_ex['term_hits_any_tool_after_compaction']} after) by tool "
        f"{re_ex.get('term_hits_by_tool_after_compaction') or '{}'}",
        f"   per compaction interval: reads {re_ex['reads_by_compaction_interval']} "
        f"terms {re_ex['terms_by_compaction_interval']}",
        f"   reads: {dup['reads']} total, {dup['distinct_paths']} distinct, "
        f"{dup['repeated_paths']} re-read, {dup['extra_reads']} redundant",
    ]
    pressure = metrics.get("context_pressure") or {}
    if pressure.get("prompt_requests"):
        growth = pressure["growth"]
        growth_p90 = growth["p90"]
        median_prompt = (f"{pressure['prompt_median']:,.0f}"
                         if pressure["prompt_median"] is not None else "-")
        median_growth = f"{growth['median']:,.0f}" if growth["median"] is not None else "-"
        lines += [
            f"   context pressure: prompt first {pressure['prompt_first']:,} -> last "
            f"{pressure['prompt_last']:,}, max {pressure['prompt_max']:,} at request "
            f"#{pressure['prompt_max_index']} of {pressure['prompt_requests']}, "
            f"median {median_prompt}, p90 {pressure['prompt_p90']:,}",
            f"   prompt growth per request: max +{growth['max']:,} at request #{growth['max_index']}, "
            f"median {median_growth}, "
            f"p90 {'+' + format(growth_p90, ',') if growth_p90 is not None else '-'}, "
            f"top-decile share {_fmt(growth['top_decile_share'])} "
            f"({growth['top_decile_steps']} of {growth['positive_steps']} growing steps)",
            "   cap crossings (requests over / first 0-based index / headroom): " + "  ".join(
                f"{int(cap)}: {row['requests_over_cap']}/{_fmt(row['first_request_over_cap'])}/"
                f"{row['headroom']:+,}"
                for cap, row in sorted(pressure["caps"].items(), key=lambda kv: int(kv[0]))
            ),
            f"   pressure shape: {_shape_note(pressure)}",
        ]
    top = list(metrics["tools"].items())[:8]
    lines.append(f"   top tools: {top}")
    return "\n".join(lines)


def _synthetic_assistant_message(input_tokens: int, cache_read: int, step: int) -> dict:
    """One `assistant/message` whose prompt size is exactly `input_tokens + cache_read`."""
    return {
        "type": "assistant/message",
        "data": {
            "turn": 1,
            "step": step,
            "usage": {
                "inputTokens": input_tokens,
                "outputTokens": 1,
                "cacheReadTokens": cache_read,
                "cacheWriteTokens": 0,
                "totalTokens": input_tokens + cache_read + 1,
            },
        },
    }


def _pressure_case(prompts: list) -> dict:
    """Split a wanted prompt series into (cache-miss, cache-hit) halves and measure it."""
    events = []
    for index, prompt in enumerate(prompts):
        # Arbitrary but fixed split: the instrument must not care which half is which.
        hit = min(prompt, 1000 + 1000 * index)
        events.append(_synthetic_assistant_message(prompt - hit, hit, index + 1))
    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for event in events:
            handle.write(json.dumps(event) + "\n")
        handle.close()
        return summarize(handle.name, caps=(32000, 65536, 96000))["context_pressure"]
    finally:
        os.unlink(handle.name)


def _selftest_pressure() -> list:
    """Assert the exact prompt trajectory and first-crossing indices on synthetic logs.

    Two shapes are asserted because the indicator's whole value is discriminating them:
    a monotone curve (nothing ever compressed) and a sawtooth (compaction ran), plus a
    sub-threshold wobble that must NOT be mistaken for a sawtooth. The expected numbers
    below are hand-computed from the series, so a change in the percentile rule, the cap
    comparison, or the drop threshold fails here by name rather than silently.
    """
    failed = []
    monotone = [10000, 14000, 20000, 26000, 33000, 39000, 45000, 52000, 61000, 70000]
    sawtooth = [10000, 14000, 20000, 26000, 33000, 39000, 45000, 18000, 24000, 70000]
    wobble = [10000, 20000, 19900, 30000]  # a 100-token dip is accounting noise, not a drop

    got = _pressure_case(monotone)
    checks = [
        ("pressure monotone prompt_tokens", got["prompt_tokens"], monotone),
        ("pressure monotone prompt_max", got["prompt_max"], 70000),
        ("pressure monotone prompt_max_index", got["prompt_max_index"], 9),
        ("pressure monotone prompt_median", got["prompt_median"], 36000),
        ("pressure monotone prompt_p90", got["prompt_p90"], 61000),
        ("pressure monotone shape", got["shape"], "monotone"),
        ("pressure monotone drops", got["drops"], []),
        # 6 of 10 requests are over 32,000; the first is index 4 (33,000).
        ("pressure cap 32000 over", got["caps"]["32000"]["requests_over_cap"], 6),
        ("pressure cap 32000 first", got["caps"]["32000"]["first_request_over_cap"], 4),
        ("pressure cap 32000 first ordinal", got["caps"]["32000"]["first_request_over_cap_ordinal"], 5),
        ("pressure cap 32000 headroom", got["caps"]["32000"]["headroom"], -38000),
        # Only the last request (70,000) clears 65,536.
        ("pressure cap 65536 over", got["caps"]["65536"]["requests_over_cap"], 1),
        ("pressure cap 65536 first", got["caps"]["65536"]["first_request_over_cap"], 9),
        ("pressure cap 65536 headroom", got["caps"]["65536"]["headroom"], -4464),
        # 96,000 never fires: `first` must be null, not 0.
        ("pressure cap 96000 over", got["caps"]["96000"]["requests_over_cap"], 0),
        ("pressure cap 96000 first", got["caps"]["96000"]["first_request_over_cap"], None),
        ("pressure cap 96000 headroom", got["caps"]["96000"]["headroom"], 26000),
        ("pressure monotone growth_max", got["growth"]["max"], 9000),
        ("pressure monotone growth_max_index", got["growth"]["max_index"], 8),
        ("pressure monotone growth_median", got["growth"]["median"], 6000),
        # 9 growing steps summing to 60,000; the single largest is 9,000 -> 0.15.
        ("pressure monotone top_decile_share", round(got["growth"]["top_decile_share"], 6), 0.15),
    ]
    failed += [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    got = _pressure_case(sawtooth)
    checks = [
        ("pressure sawtooth prompt_tokens", got["prompt_tokens"], sawtooth),
        ("pressure sawtooth shape", got["shape"], "sawtooth"),
        ("pressure sawtooth material_drops", len(got["material_drops"]), 1),
        ("pressure sawtooth drop index", got["material_drops"][0]["index"], 7),
        ("pressure sawtooth max_drop", got["max_drop"], -27000),
        ("pressure sawtooth compaction-free", got["shape_contradiction"], False),
        # The pre-drop peak is unchanged, so the crossings are the same as the monotone case.
        ("pressure sawtooth cap 32000 first", got["caps"]["32000"]["first_request_over_cap"], 4),
        ("pressure sawtooth cap 65536 first", got["caps"]["65536"]["first_request_over_cap"], 9),
    ]
    failed += [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    got = _pressure_case(wobble)
    checks = [
        ("pressure wobble drops", len(got["drops"]), 1),
        ("pressure wobble material_drops", len(got["material_drops"]), 0),
        ("pressure wobble shape", got["shape"], "monotone"),
    ]
    failed += [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    # A monotone curve that nonetheless recorded compactions must say so, not claim
    # "nothing compressed". This is the signature of a session where compaction ran but
    # each shadowed span was smaller than the growth that followed.
    events = [_synthetic_assistant_message(9000, 1000, 1), _synthetic_assistant_message(20000, 0, 2)]
    events.insert(1, {"type": "compaction/summary", "data": {
        "compactionId": "c1", "shadowedTokenCount": 4000, "llmStreamCall": True}})
    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for event in events:
            handle.write(json.dumps(event) + "\n")
        handle.close()
        got = summarize(handle.name, caps=(32000,))["context_pressure"]
    finally:
        os.unlink(handle.name)
    checks = [
        ("pressure contradiction shape", got["shape"], "monotone"),
        ("pressure contradiction flag", got["shape_contradiction"], True),
        ("pressure contradiction compaction_events", got["compaction_events"], 1),
        ("pressure contradiction note", "DESPITE" in _shape_note(got), True),
    ]
    failed += [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")
    return failed


def _selftest_recall_audit() -> list:
    """DSH 0.4 puts user/message content directly on `data` and omits `source`."""
    recall_prefix = "[RECALLED CONTEXT — auto-injected; the verbatim originals remain in the archive]"
    events = [
        {"type": "turn/start", "data": {"turn": 1}},
        {"type": "user/message", "data": {"content": [{"type": "text", "text": "real question"}]}},
        {"type": "user/message", "data": {"content": [{"type": "text", "text": recall_prefix + "\nfirst"}]}},
        {
            "type": "user/message",
            "data": {"content": [{"type": "text", "text": recall_prefix + "\n" + recall_prefix + "\nnested"}]},
        },
    ]
    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for event in events:
            handle.write(json.dumps(event) + "\n")
        handle.close()
        got = summarize(handle.name)
    finally:
        os.unlink(handle.name)
    recall = got["recall"]
    checks = [
        ("recall dsh04 checkpoints", got["surface_checkpoints"], 2),
        ("recall dsh04 injected blocks", recall["auto_injected_blocks"], 2),
        ("recall dsh04 nested blocks", recall["nested_blocks"], 1),
        ("recall dsh04 expected max", recall["expected_max_blocks"], 2),
        ("recall dsh04 loop flag", recall["loop_suspected"], True),
    ]
    failed = [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")
    return failed


def selftest() -> int:
    """Prove the re-exploration counter on a synthetic log. No files, no model calls.

    Asserting exact counts against a hand-built log is the only way to know the
    instrument measures what it claims; running it on a real session can only show
    that it does not crash.

    The write-vs-read block in the middle is a regression test: a `write` /
    `todo_write` / `update_core_memory` call whose arguments mention the watched term
    is NOT re-exploration, while a `read` / `grep` (or a `bash` whose command text
    reads) is.
    """
    events = [
        {"type": "turn/start", "data": {"turn": 1}},
        {"type": "tool/call", "data": {"name": "read", "arguments": {"file_path": "app/config.py"}}},
        {"type": "tool/call", "data": {"name": "bash", "arguments": {"command": "grep -n schema app/interfaces.py"}}},
        {"type": "compaction/summary", "data": {"compactionId": "c1", "shadowedTokenCount": 100, "llmStreamCall": True}},
        {"type": "tool/call", "data": {"name": "read", "arguments": {"file_path": "app/config.py"}}},
        {"type": "tool/call", "data": {"name": "read", "arguments": {"file_path": "app/config.py"}}},
        {"type": "tool/call", "data": {"name": "bash", "arguments": {"command": "grep -rn schema ."}}},
        {"type": "compaction/summary", "data": {"compactionId": "c2", "shadowedTokenCount": 50, "llmStreamCall": True}},
        {"type": "tool/call", "data": {"name": "read", "arguments": {"file_path": "app/config.py"}}},
        # ... and a plain `read` whose file path mentions the watched term, also after c2.
        {"type": "tool/call", "data": {"name": "read", "arguments": {"file_path": "app/schema_notes.py"}}},
        # --- mentioning the term is not retrieval. None of these count.
        {"type": "tool/call", "data": {"name": "write", "arguments": {
            "file_path": "app/reporting.py", "content": 'persist(record, schema="v3")'}}},
        {"type": "tool/call", "data": {"name": "todo_write", "arguments": {
            "todos": [{"content": "use schema v3 everywhere", "status": "pending"}]}}},
        {"type": "tool/call", "data": {"name": "update_core_memory", "arguments": {
            "content": "budget and schema detail"}}},
        {"type": "tool/call", "data": {"name": "subagent", "arguments": {
            "prompt": "write schema v3 call sites"}}},
        # ... while a read-like call that mentions it (here through the command text
        # rather than a file_path) still does. Interval is 2 by now.
        {"type": "tool/call", "data": {"name": "bash", "arguments": {
            "command": "grep -n 'schema' app/reporting.py"}}},
        # A bash call that does NOT read must not count, even with the term in its text.
        {"type": "tool/call", "data": {"name": "bash", "arguments": {
            "command": "echo schema > /tmp/notes.txt"}}},
    ]
    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for event in events:
            handle.write(json.dumps(event) + "\n")
        handle.close()
        got = summarize(handle.name)["re_exploration"]
    finally:
        os.unlink(handle.name)

    checks = [
        ("watched_reads_total", got["watched_reads_total"], 4),
        ("watched_reads_after_compaction", got["watched_reads_after_compaction"], 3),
        ("watched_reads_by_tool", got["watched_reads_by_tool"], {"read": 4}),
        # READ-LIKE term hits: three `bash` greps plus the `read` of schema_notes.py.
        # The config.py reads do not mention the watched term, and every write-like
        # call is excluded.
        ("term_hits_total", got["term_hits_total"], 4),
        ("term_hits_after_compaction", got["term_hits_after_compaction"], 3),
        ("term_hits_by_tool", got["term_hits_by_tool"], {"bash": 3, "read": 1}),
        ("term_hits_by_tool_after_compaction", got["term_hits_by_tool_after_compaction"],
         {"bash": 2, "read": 1}),
        # The old definition, kept visible: the 4 read-like hits plus write +
        # todo_write + update_core_memory + subagent + the non-reading echo = 9
        # distinct calls, 8 of them after the first compaction. That inflation is
        # exactly what the read-like restriction fixes.
        ("term_hits_any_tool_total", got["term_hits_any_tool_total"], 9),
        ("term_hits_any_tool_after_compaction", got["term_hits_any_tool_after_compaction"], 8),
        ("reads_by_compaction_interval", got["reads_by_compaction_interval"], {"0": 1, "1": 2, "2": 1}),
        ("terms_by_compaction_interval", got["terms_by_compaction_interval"], {"0": 1, "1": 1, "2": 2}),
    ]
    failed = [(name, want, actual) for name, actual, want in checks if actual != want]
    for name, actual, want in checks:
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    # The write-vs-read case stated as its own assertion, so a regression names itself.
    classification = [
        ("write", {"content": "schema"}, False),
        ("todo_write", {"todos": "schema"}, False),
        ("update_core_memory", {"content": "schema"}, False),
        ("subagent", {"prompt": "schema"}, False),
        ("read", {"file_path": "schema.py"}, True),
        ("grep", {"pattern": "schema"}, True),
        ("glob", {"pattern": "**/schema*"}, True),
        ("bash", {"command": "grep -rn schema ."}, True),
        ("bash", {"command": "echo schema > /tmp/x"}, False),
    ]
    for name, args, expected in classification:
        actual = is_read_like(name, args)
        print(f"  {'OK  ' if actual == expected else 'FAIL'} is_read_like({name}, {args!r}): "
              f"got {actual}, want {expected}")
        if actual != expected:
            failed.append((name, expected, actual))

    # The context-pressure section is asserted the same way: exact trajectories, exact
    # first-crossing indices, and an exact monotone-vs-sawtooth verdict.
    failed += _selftest_pressure()
    failed += _selftest_recall_audit()

    if failed:
        print(f"selftest: {len(failed)} mismatch(es)")
        return 1
    print("selftest: the re-exploration counter counts READ-LIKE retrieval only, attributes "
          "hits to the right compaction interval, and ignores a write that merely mentions "
          "the term")
    print("selftest: the context-pressure section reproduces the exact prompt trajectory, "
          "the exact first-crossing index per cap, and separates monotone from sawtooth")
    print("selftest: the recall audit detects DSH 0.4-shaped injected blocks and flags self-feedback")
    return 0


def parse_caps(values: list) -> tuple:
    """Parse `--caps` arguments: comma-separated, repeatable, order preserved, deduped."""
    caps = []
    for value in values:
        for chunk in str(value).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                cap = int(chunk)
            except ValueError:
                raise SystemExit(f"--caps: {chunk!r} is not an integer")
            if cap <= 0:
                raise SystemExit(f"--caps: {cap} is not a positive token budget")
            if cap not in caps:
                caps.append(cap)
    return tuple(caps) or DEFAULT_CAPS


def main(argv: list) -> int:
    as_json = "--json" in argv
    if "--selftest" in argv:
        return selftest()
    watch_paths, watch_terms, cap_values, args = list(WATCH_PATHS), list(WATCH_TERMS), [], []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--json":
            index += 1
        elif token in ("--watch-path", "--watch-term") and index + 1 < len(argv):
            (watch_paths if token == "--watch-path" else watch_terms).append(argv[index + 1])
            index += 2
        elif token == "--caps" and index + 1 < len(argv):
            cap_values.append(argv[index + 1])
            index += 2
        else:
            args.append(token)
            index += 1
    caps = parse_caps(cap_values)
    if not args:
        print(__doc__)
        return 2
    results = []
    for target in args:
        try:
            results.append(summarize(target, watch_paths, watch_terms, caps))
        except SystemExit as error:
            print(f"skip {target}: {error}", file=sys.stderr)
    if as_json:
        print(json.dumps(results, indent=1, ensure_ascii=False))
    else:
        for metrics in results:
            print(render(metrics))
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
