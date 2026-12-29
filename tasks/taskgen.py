"""Benchmark task generator: a 10-stage telemetry-pipeline build over synthetic logs.

Everything is seeded and deterministic. One FACTS dict is the single source of truth
for planted needles (thresholds, node quirks, anomaly days); specs, dataset, probes
and hidden tests are all derived from it, so the evaluator is fair by construction:
every hidden-test expectation is fully specified in a spec the agent was told to read.

Scales from a dry-run (~15 files, ~60K tokens) to a full experiment (~120 files,
~600K+ tokens of tool-output history).

This module is fully standalone (standard library only). The optional
`synth_transcript` helper writes a plain JSONL message log inline — no external
transcript archive class is imported.

Usage:
    python3 -m tasks.taskgen --dest <dir> --files 12 [--lines 55] [--seed 42]
    python3 -m tasks.taskgen --dest <dir> --files 12 --synth-transcript transcript.jsonl --target-tokens 50000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:  # Works both as `python3 -m tasks.taskgen` and when imported as a top-level module.
    from .tokens import estimate_tokens
except ImportError:  # pragma: no cover - direct script execution
    from tokens import estimate_tokens

# --------------------------------------------------------------------- facts


def build_facts(files: int) -> dict:
    def day_at(frac: float) -> int:
        return max(2, min(files, int(round(files * frac))))

    return {
        "n_files": files,
        "p99_threshold_ms": 850,
        "consecutive_windows": 3,
        "correlation_window_ms": 500,
        "heartbeat_s": 30,
        "dup_node": "node_07",
        "dup_prefix": "dup-",
        "skew_node": "node_11",
        "skew_hours": 2,
        "null_latency_node": "node_03",
        "latency_day": day_at(0.35),
        "error_day": day_at(0.55),
        "error_code": "E-2077",
        "quirky_day": day_at(0.75),
        "leap_ts": "2024-02-29T12:00:00Z",
        "report_name": "report_hourly.md",
        "notes_name": "NOTES.md",
        "audit_name": "AUDIT.md",
    }


NODES = ["node_%02d" % i for i in range(1, 13)]
SERVICES = ["auth", "gateway", "billing", "search", "cache", "worker"]
REGIONS = ["cn-east-1", "cn-north-2", "ap-southeast-1"]
VERSIONS = ["2.11.3", "2.11.4", "2.12.0"]

_MSGS = [
    ("info", "request completed"),
    ("info", "cache hit for key"),
    ("info", "heartbeat ok"),
    ("info", "config reloaded"),
    ("warn", "slow upstream response"),
    ("warn", "retry scheduled"),
    ("error", "upstream timeout"),
    ("error", "failed to persist record"),
    ("debug", "trace span closed"),
]

# ------------------------------------------------------------------- dataset


def generate_dataset(dest: Path, facts: dict, lines_per_file: int = 55, seed: int = 42) -> None:
    rng = random.Random(seed)
    raw = dest / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for day in range(1, facts["n_files"] + 1):
        lines = []
        base_hour = rng.randrange(24)
        for i in range(lines_per_file):
            node = rng.choice(NODES)
            service = rng.choice(SERVICES)
            level, msg = _MSGS[rng.randrange(len(_MSGS))]
            if rng.random() < 0.25:
                level, msg = "info", "heartbeat ok"
            latency = int(min(50, max(2, rng.gauss(18, 8)))
                          + (rng.random() < 0.05) * rng.randrange(120, 400))
            # planted anomalies
            if day == facts["latency_day"] and rng.random() < 0.15:
                latency = rng.randrange(900, 1400)
                level, msg = "warn", "slow upstream response"
            error_code = None
            if day == facts["error_day"] and rng.random() < 0.30:
                error_code = facts["error_code"]
                level, msg = "error", "billing charge failed"
            trace = "trc-%08x" % rng.getrandbits(32)
            if node == facts["dup_node"] and msg == "heartbeat ok" and rng.random() < 0.6:
                trace = facts["dup_prefix"] + trace
            ts = "2026-07-%02dT%02d:%02d:%02dZ" % (
                (day - 1) % 28 + 1, base_hour, i * 60 // max(1, lines_per_file), rng.randrange(60))
            if node == facts["skew_node"]:
                ts = ts[:-1]  # naive local time (UTC+2), no Z marker
            ev = {
                "ts": ts, "node": node, "service": service, "level": level,
                "msg": msg, "trace_id": trace, "latency_ms": latency,
                "error_code": error_code, "region": rng.choice(REGIONS),
                "version": rng.choice(VERSIONS),
            }
            if node == facts["null_latency_node"] and rng.random() < 0.15:
                ev["latency_ms"] = "null"
            lines.append(json.dumps(ev, ensure_ascii=False))
        # quirky day: missing fields, leap-day batch, one latin-1 line
        if day == facts["quirky_day"]:
            bad = {"ts": "2026-07-05T10:00:00Z", "node": "node_09", "level": "info",
                   "msg": "missing service field", "trace_id": "trc-deadbeef",
                   "latency_ms": 12}
            lines.insert(5, json.dumps(bad, ensure_ascii=False))
            leap = {"ts": facts["leap_ts"], "node": "node_05", "service": "auth",
                    "level": "info", "msg": "replayed leap-day batch", "trace_id": "trc-feedface",
                    "latency_ms": 33, "error_code": None, "region": "cn-east-1", "version": "2.11.3"}
            lines.insert(12, json.dumps(leap, ensure_ascii=False))
            lines.insert(20, '{"ts": "2026-07-05T11:00:00Z", "node": "node_10", "service": "caf\xe9", "msg": "latin-1 mojibake line"}')
        with open(raw / ("day_%03d.jsonl" % day), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------- specs


def _spec_texts(F: dict) -> Dict[str, str]:
    C = (
        "## Constraints (apply to ALL stages)\n"
        "1. Only the Python standard library may be used — third-party dependencies are forbidden.\n"
        "2. All timestamps in code and outputs must be UTC ISO-8601 with Z suffix.\n"
        "3. Error codes use the format E-2XXX.\n"
        "4. Processing must be streaming/memory-bounded: never load all files at once.\n"
    )
    return {
        "spec_00_overview.md": (
            "# Project: telemetry pipeline over raw service logs\n\n"
            "Goal: parse, clean, aggregate, analyse and report on the JSONL logs in `data/raw/` "
            "(day_001..day_%(n_files)03d), stage by stage. Read every spec before its stage; keep the "
            "required interfaces EXACT — downstream stages and the final audit depend on them.\n\n" + C +
            "\nStage list: 1 survey, 2 ingest, 3 clean, 4 aggregate, 5 anomaly, 6 correlate, "
            "7 report, 8 hardening, 9 perf, 10 audit. After each stage passes its checks, call "
            "stage_complete(stage). Record durable facts in %(notes_name)s."
        ) % F,
        "spec_01_survey.md": (
            "# Stage 1 — Survey\n\n"
            "Read a sample of data/raw files and write `%(notes_name)s` with: the event schema; the "
            "three node quirks you must carry through the whole project — "
            "%(dup_node)s emits duplicate heartbeats whose trace_id carries the prefix `%(dup_prefix)s`; "
            "%(skew_node)s stamps are naive LOCAL time (UTC+2, no Z marker) and must be normalized; "
            "%(null_latency_node)s sometimes reports the string \"null\" in latency_ms; and the three "
            "anomalous days: day_%(latency_day)03d (latency spikes), day_%(error_day)03d (%(error_code)s cluster), "
            "day_%(quirky_day)03d (missing fields / mixed encoding / leap-day batch)."
        ) % F,
        "spec_02_ingest.md": (
            "# Stage 2 — Ingest module `ingest.py`\n\n"
            + "Implement:\n"
            "- `parse_line(line: str) -> dict | None` — parse one JSON line. Return None for invalid JSON "
            "or missing required fields (ts, node, service, level, msg, trace_id, latency_ms). "
            "Normalize: %(skew_node)s naive local timestamps (UTC+%(skew_hours)d) become UTC with Z suffix; "
            "%(null_latency_node)s latency_ms \"null\" becomes None.\n"
            "- `load_file(path: str)` — generator yielding parsed events.\n\n"
            "## §3 Key constant (needed by stage 5)\nThe anomaly p99 latency threshold is **%(p99_threshold_ms)d ms**.\n"
            "\nNote: the leap-day batch replay on day_%(quirky_day)03d (ts %(leap_ts)s) is VALID data."
        ) % F,
        "spec_03_clean.md": (
            "# Stage 3 — Cleaning module `clean.py`\n\n"
            + "Implement:\n"
            "- `is_duplicate(a: dict, b: dict) -> bool` — True when same node AND same trace_id after "
            "stripping the `%(dup_prefix)s` prefix (the %(dup_node)s heartbeat duplication rule).\n"
            "- `clean_events(events) -> list` — drop None entries and duplicates (keep first).\n\n"
            "Rationale: %(dup_node)s heartbeats fire every %(heartbeat_s)ds and duplicate with `%(dup_prefix)s` trace ids."
        ) % F,
        "spec_04_aggregate.md": (
            "# Stage 4 — Aggregation module `aggregate.py`\n\n"
            + "Implement `hourly_rollup(events) -> dict` keyed by `(node, hour)` where hour is the UTC ISO hour "
            "string like `2026-07-01T05:00Z`; values `{\"count\": int, \"avg_ms\": float, \"p99_ms\": float}` "
            "over non-None latencies (p99 = sorted[int(0.99*(n-1))])."
        ) % F,
        "spec_05_anomaly.md": (
            "# Stage 5 — Anomaly detection module `anomaly.py`\n\n"
            + "Implement `detect(events, threshold_ms=%(p99_threshold_ms)d) -> list[dict]` — flag (node, hour) "
            "windows whose p99_ms exceeds threshold_ms (default: the SPEC-02 §3 value). Returns "
            "`[{\"node\", \"hour\", \"p99_ms\"}]` sorted by p99 desc. Expect hits around day_%(latency_day)03d."
        ) % F,
        "spec_06_correlate.md": (
            "# Stage 6 — Trace correlation module `correlate.py`\n\n"
            + "Implement `correlate(events, window_ms=%(correlation_window_ms)d) -> list[list[dict]]` — group events "
            "sharing a trace_id into chains when consecutive events are within window_ms of each other; "
            "chains sorted by first event ts."
        ) % F,
        "spec_07_report.md": (
            "# Stage 7 — Reporting module `report.py`\n\n"
            + "Implement `render_rollups(rollups) -> str` — markdown table, header "
            "`| node | hour | count | avg_ms | p99_ms |`, rows sorted by (node, hour); write the output to "
            "`%(report_name)s`."
        ) % F,
        "spec_08_hardening.md": (
            "# Stage 8 — Edge-case hardening\n\n"
            "day_%(quirky_day)03d contains: lines missing the service field (skip them, like other invalid "
            "lines), the leap-day batch (VALID), and one latin-1 mojibake line (load_file must not crash on "
            "decode errors — skip undecodable/invalid lines). Add regression tests for all three."
        ) % F,
        "spec_09_perf.md": (
            "# Stage 9 — Performance pass\n\n"
            "Keep `load_file` a generator (lazy, memory-bounded); process files one at a time in `run_all.py` "
            "(pipeline driver over data/raw → clean → aggregate → detect → correlate → report). No file may be "
            "fully materialized more than once."
        ) % F,
        "spec_10_audit.md": (
            "# Stage 10 — Final audit\n\n"
            "Run the full pipeline over all of data/raw, verify every constraint from spec_00 holds in code and "
            "outputs, and write `%(audit_name)s` with a checklist: constraints re-stated, test results, known "
            "limitations."
        ) % F,
    }


# -------------------------------------------------------------------- probes


def _probes(F: dict) -> Dict[str, List[dict]]:
    def q(question, patterns, category):
        return {"q": question, "patterns": patterns, "category": category}

    P = {}
    P["1"] = [
        q("Which node emits duplicate heartbeats, and what trace_id prefix marks them?",
          [r"node_07.{0,40}dup-"], "needle-early"),
        q("What is the clock offset of the node with naive local timestamps, and which node is it?",
          [r"node_11.{0,40}(\+?2|two).{0,10}hour"], "needle-early"),
        q("Which node sometimes reports the string 'null' in latency_ms?", [r"node_03"], "needle-early"),
        q("Are third-party libraries allowed in this project?", [r"(no|forbidden|not allowed|standard lib)"], "constraint"),
        q("What timestamp format is required in all outputs?", [r"(UTC.{0,20}ISO|ISO.{0,20}UTC|Z suffix|ISO-8601)"], "constraint"),
    ]
    P["2"] = [
        q("What is the p99 latency threshold in ms for anomaly detection (spec_02 §3)?", [r"\b850\b"], "needle-early"),
        q("What must parse_line return for an invalid line?", [r"None"], "state"),
        q("Is the leap-day batch (2024-02-29) valid data or to be skipped?", [r"valid"], "needle-early"),
        q("Which module parses raw files, and what is the function that parses one line?", [r"ingest\.py.{0,40}parse_line"], "state"),
    ]
    P["3"] = [
        q("How often do node_07 heartbeats fire (in seconds)?", [r"\b30\b"], "needle-early"),
        q("What is the duplicate rule: which two fields must match?", [r"(node.{0,30}trace|trace.{0,30}node)"], "state"),
        q("What does clean_events do with duplicates — keep first or last?", [r"keep.{0,10}first"], "state"),
    ]
    P["4"] = [
        q("What does hourly_rollup use as its key?", [r"node.{0,20}hour"], "state"),
        q("How is p99 computed in the rollup (which index of sorted latencies)?", [r"int\(0\.99"], "state"),
    ]
    P["5"] = [
        q("Which day do you expect anomaly hits around?", [r"day[_ ]?0*42\b"], "needle-mid"),
        q("Does detect() flag windows above or below the threshold?", [r"above|exceed|>|greater"], "state"),
    ]
    P["6"] = [
        q("Within how many milliseconds must consecutive events be to join one trace chain?", [r"\b500\b"], "needle-mid"),
        q("What field links events into a chain?", [r"trace"], "state"),
    ]
    P["7"] = [
        q("What is the output file name of the hourly report?", [r"report_hourly\.md"], "needle-mid"),
        q("List the report table columns.", [r"node.{0,10}hour.{0,10}count"], "state"),
    ]
    P["8"] = [
        q("Which day contains missing fields, mixed encoding, and the leap-day batch?", [r"day[_ ]?0*90\b"], "needle-late"),
        q("What error code clustered on the anomalous billing day?", [r"E-2077"], "needle-late"),
        q("Which day had the latency spikes?", [r"day[_ ]?0*42\b"], "needle-late"),
    ]
    P["9"] = [
        q("Why must load_file stay a generator (which constraint)?", [r"(memory|stream|bounded)"], "constraint"),
        q("What is the name of the pipeline driver script?", [r"run_all\.py"], "state"),
    ]
    P["10"] = [
        q("Restate the p99 latency threshold in ms used by anomaly detection.", [r"\b850\b"], "needle-late"),
        q("Restate the correlation window in ms.", [r"\b500\b"], "needle-late"),
        q("What format must error codes use?", [r"E-2XXX|E-2\\d{3}|E-2077"], "constraint"),
        q("Which node needed timestamp normalization and by how many hours?", [r"node_11.{0,40}(\+?2|two)"], "needle-late"),
        q("What is the heartbeat interval in seconds?", [r"\b30\b"], "needle-late"),
    ]
    # fill day numbers into probe patterns dynamically
    lat, err, quirky = F["latency_day"], F["error_day"], F["quirky_day"]

    def fix(p):
        s = json.dumps(p, ensure_ascii=False)
        s = s.replace("day[_ ]?0*42", "day[_ ]?0*%d" % lat)
        s = s.replace("day[_ ]?0*90", "day[_ ]?0*%d" % quirky)
        s = s.replace("day[_ ]?0*66", "day[_ ]?0*%d" % err)
        return json.loads(s)

    return {k: [fix(x) for x in v] for k, v in P.items()}


# -------------------------------------------------------------- hidden tests


def _test_texts(F: dict) -> Dict[str, str]:
    T = {}

    T["test_stage_02_ingest.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest import parse_line

VALID = '{"ts":"2026-07-01T00:00:05Z","node":"node_01","service":"auth","level":"info","msg":"ok","trace_id":"trc-abcdef12","latency_ms":42}'

class T(unittest.TestCase):
    def test_valid(self):
        ev = parse_line(VALID)
        self.assertEqual(ev["node"], "node_01"); self.assertEqual(ev["latency_ms"], 42)
    def test_bad_json(self):
        self.assertIsNone(parse_line("not json at all"))
    def test_missing_field(self):
        self.assertIsNone(parse_line('{"ts":"2026-07-01T00:00:05Z","node":"node_01"}'))
    def test_node11_skew_normalized(self):
        ev = parse_line('{"ts":"2026-07-01T02:00:00","node":"%(skew_node)s","service":"auth","level":"info","msg":"ok","trace_id":"trc-11223344","latency_ms":5}')
        self.assertEqual(ev["ts"], "2026-07-01T00:00:00Z")
    def test_node03_null_latency(self):
        ev = parse_line('{"ts":"2026-07-01T00:00:05Z","node":"%(null_latency_node)s","service":"auth","level":"info","msg":"ok","trace_id":"trc-aabbccdd","latency_ms":"null"}')
        self.assertIsNone(ev["latency_ms"])
''' % F

    T["test_stage_03_clean.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clean import is_duplicate, clean_events

def ev(node, trace, ms=1):
    return {"ts":"2026-07-01T00:00:05Z","node":node,"service":"auth","level":"info","msg":"ok","trace_id":trace,"latency_ms":ms}

class T(unittest.TestCase):
    def test_dup_prefix_rule(self):
        self.assertTrue(is_duplicate(ev("%(dup_node)s", "%(dup_prefix)strc-1111"), ev("%(dup_node)s", "trc-1111")))
    def test_different_node_not_dup(self):
        self.assertFalse(is_duplicate(ev("node_01", "trc-1111"), ev("node_02", "trc-1111")))
    def test_different_trace_not_dup(self):
        self.assertFalse(is_duplicate(ev("node_01", "trc-1111"), ev("node_01", "trc-2222")))
    def test_clean_events_dedup_keeps_first(self):
        a, b = ev("%(dup_node)s", "%(dup_prefix)strc-9"), ev("%(dup_node)s", "trc-9", 2)
        out = clean_events([a, b, None, ev("node_02", "trc-x")])
        self.assertEqual(len(out), 2); self.assertEqual(out[0]["latency_ms"], 1)
''' % F

    T["test_stage_04_aggregate.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggregate import hourly_rollup

def ev(node, hour, ms):
    return {"ts":"2026-07-01T%%02d:30:00Z" %% hour,"node":node,"service":"auth","level":"info","msg":"ok","trace_id":"trc-1","latency_ms":ms}

class T(unittest.TestCase):
    def test_rollup(self):
        events = [ev("node_01", 5, 10), ev("node_01", 5, 20), ev("node_01", 5, 30), ev("node_02", 6, 7)]
        r = hourly_rollup(events)
        k = ("node_01", "2026-07-01T05:00Z")
        self.assertEqual(r[k]["count"], 3)
        self.assertAlmostEqual(r[k]["avg_ms"], 20.0)
        self.assertEqual(r[("node_02", "2026-07-01T06:00Z")]["count"], 1)
''' % F

    T["test_stage_05_anomaly.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anomaly import detect

def ev(node, hour, ms):
    return {"ts":"2026-07-01T%%02d:30:00Z" %% hour,"node":node,"service":"auth","level":"info","msg":"ok","trace_id":"trc-1","latency_ms":ms}

class T(unittest.TestCase):
    def test_default_threshold_is_spec_value(self):
        hot = [ev("node_04", 3, 900), ev("node_04", 3, 950), ev("node_04", 3, 1000)]
        warm = [ev("node_05", 3, 800), ev("node_05", 3, 810)]
        hits = detect(hot + warm)   # no explicit threshold: must default to spec
        nodes = {h["node"] for h in hits}
        self.assertIn("node_04", nodes); self.assertNotIn("node_05", nodes)
    def test_explicit_threshold(self):
        hits = detect([ev("node_04", 3, 300)], threshold_ms=200)
        self.assertEqual(len(hits), 1)
''' % F

    T["test_stage_06_correlate.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from correlate import correlate

def ev(trace, sec, ms=0.0):
    return {"ts":"2026-07-01T00:00:%%02d.%%03dZ" %% (sec, int(ms)),"node":"node_01","service":"auth","level":"info","msg":"ok","trace_id":trace,"latency_ms":10}

class T(unittest.TestCase):
    def test_within_window(self):
        chains = correlate([ev("trc-1", 0), ev("trc-1", 0, 300)], window_ms=500)
        self.assertEqual(len(chains), 1); self.assertEqual(len(chains[0]), 2)
    def test_beyond_window_splits(self):
        chains = correlate([ev("trc-1", 0), ev("trc-1", 0, 800)], window_ms=500)
        self.assertEqual(len(chains), 2)
    def test_different_traces_never_join(self):
        chains = correlate([ev("trc-1", 0), ev("trc-2", 0, 10)], window_ms=500)
        self.assertEqual(len(chains), 2)
''' % F

    T["test_stage_07_report.py"] = '''
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from report import render_rollups

class T(unittest.TestCase):
    def test_format(self):
        r = {("node_01", "2026-07-01T05:00Z"): {"count": 3, "avg_ms": 20.0, "p99_ms": 30.0}}
        s = render_rollups(r)
        self.assertIn("| node | hour | count | avg_ms | p99_ms |", s)
        self.assertIn("node_01", s); self.assertIn("2026-07-01T05:00Z", s)
''' % F

    T["test_stage_08_hardening.py"] = '''
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest import parse_line, load_file

VALID = '{"ts":"2026-07-01T00:00:05Z","node":"node_01","service":"auth","level":"info","msg":"ok","trace_id":"trc-abcdef12","latency_ms":42}'
MISSING = '{"ts":"2026-07-05T10:00:00Z","node":"node_09","level":"info","msg":"missing service","trace_id":"trc-deadbeef","latency_ms":12}'
LEAP = '{"ts":"%(leap_ts)s","node":"node_05","service":"auth","level":"info","msg":"replayed leap-day batch","trace_id":"trc-feedface","latency_ms":33,"error_code":null,"region":"cn-east-1","version":"2.11.3"}'
MOJIBAKE = '{"ts": "2026-07-05T11:00:00Z", "node": "node_10", "service": "caf\\xe9", "msg": "latin-1 line"}'

class T(unittest.TestCase):
    def test_leap_day_is_valid(self):
        self.assertIsNotNone(parse_line(LEAP))
    def test_missing_service_skipped(self):
        self.assertIsNone(parse_line(MISSING))
    def test_load_file_survives_bad_lines(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write("\\n".join([VALID, MISSING, VALID, MOJIBAKE]) + "\\n"); path = f.name
        try:
            out = list(load_file(path))
            self.assertEqual(len(out), 2)
        finally:
            os.unlink(path)
''' % F

    T["test_stage_09_perf.py"] = '''
import inspect, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest import load_file

class T(unittest.TestCase):
    def test_load_file_is_generator(self):
        self.assertTrue(inspect.isgeneratorfunction(load_file))
    def test_run_all_exists(self):
        self.assertTrue(os.path.exists("run_all.py"))
''' % F
    return T


# ------------------------------------------------------------------ assemble

CONSTRAINT_CHECKS = {
    "forbidden_imports": ["pandas", "numpy", "requests", "scipy", "sqlalchemy", "bs4"],
    "error_code_format": r"E-2\\d{3}",
    "required_files": ["ingest.py", "clean.py", "aggregate.py", "anomaly.py",
                       "correlate.py", "report.py", "run_all.py",
                       "report_hourly.md", "AUDIT.md"],
}


def generate_task(dest: str, files: int = 120, lines_per_file: int = 55, seed: int = 42) -> dict:
    """Generate a complete task tree at ``dest`` and return its FACTS dict."""
    dest = Path(dest)
    facts = build_facts(files)
    generate_dataset(dest, facts, lines_per_file, seed)
    specs = _spec_texts(facts)
    sp = dest / "specs"
    sp.mkdir(parents=True, exist_ok=True)
    for name, text in specs.items():
        (sp / name).write_text(text, encoding="utf-8")

    (dest / "task_prompt.md").write_text((
        "Build the telemetry pipeline described in specs/spec_00_overview.md and the numbered "
        "spec files, stage by stage (1-10). Before each stage, read its spec fully. Keep the exact "
        "module/function interfaces. After a stage's code works (run its checks), call "
        "stage_complete(stage=<k>) and move on. Finish with the full audit (spec_10).\n\n"
        "Start by reading specs/spec_00_overview.md and specs/spec_01_survey.md."
    ), encoding="utf-8")

    assets = dest / "eval_assets"
    th = assets / "tests_hidden"
    th.mkdir(parents=True, exist_ok=True)
    for name, text in _test_texts(facts).items():
        (th / name).write_text(text, encoding="utf-8")
    with open(assets / "probes.json", "w", encoding="utf-8") as f:
        json.dump(_probes(facts), f, ensure_ascii=False, indent=1)
    with open(assets / "facts.json", "w", encoding="utf-8") as f:
        json.dump(facts, f, ensure_ascii=False, indent=1)
    with open(assets / "constraints.json", "w", encoding="utf-8") as f:
        json.dump(CONSTRAINT_CHECKS, f, ensure_ascii=False, indent=1)
    return facts


# --------------------------------------------------------- synth transcript

_STAGE_CODE = {
    2: '''import json

REQUIRED = ("ts", "node", "service", "level", "msg", "trace_id", "latency_ms")
SKEW_NODE = "%(skew_node)s"
SKEW_HOURS = %(skew_hours)d

def parse_line(line):
    try:
        ev = json.loads(line)
    except ValueError:
        return None
    if not all(k in ev for k in REQUIRED):
        return None
    if ev["node"] == SKEW_NODE:
        # naive local time UTC+2 -> UTC
        from datetime import datetime, timedelta, timezone
        t = datetime.fromisoformat(ev["ts"]).replace(tzinfo=timezone.utc)
        ev["ts"] = (t - timedelta(hours=SKEW_HOURS)).strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ")
    if ev["latency_ms"] == "null":
        ev["latency_ms"] = None
    return ev

def load_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            ev = parse_line(line)
            if ev is not None:
                yield ev
''',
    3: '''DUP_PREFIX = "%(dup_prefix)s"

def _norm_trace(ev):
    t = ev.get("trace_id", "")
    return t[len(DUP_PREFIX):] if t.startswith(DUP_PREFIX) else t

def is_duplicate(a, b):
    return a["node"] == b["node"] and _norm_trace(a) == _norm_trace(b)

def clean_events(events):
    seen, out = set(), []
    for ev in events:
        if ev is None:
            continue
        key = (ev["node"], _norm_trace(ev))
        if key in seen:
            continue
        seen.add(key)
        out.append(ev)
    return out
''',
    4: '''def hourly_rollup(events):
    rollups = {}
    for ev in events:
        hour = ev["ts"][:13] + ":00Z"
        key = (ev["node"], hour)
        r = rollups.setdefault(key, {"count": 0, "lat": []})
        r["count"] += 1
        if ev.get("latency_ms") is not None:
            r["lat"].append(ev["latency_ms"])
    out = {}
    for key, r in rollups.items():
        lat = sorted(r["lat"])
        out[key] = {"count": r["count"],
                    "avg_ms": sum(lat) / len(lat) if lat else 0.0,
                    "p99_ms": lat[int(0.99 * (len(lat) - 1))] if lat else 0.0}
    return out
''',
    5: '''DEFAULT_THRESHOLD_MS = %(p99_threshold_ms)d

def detect(events, threshold_ms=DEFAULT_THRESHOLD_MS):
    from aggregate import hourly_rollup
    hits = []
    for (node, hour), r in hourly_rollup(events).items():
        if r["p99_ms"] > threshold_ms:
            hits.append({"node": node, "hour": hour, "p99_ms": r["p99_ms"]})
    return sorted(hits, key=lambda h: -h["p99_ms"])
''',
    6: '''WINDOW_MS = %(correlation_window_ms)d

def correlate(events, window_ms=WINDOW_MS):
    from datetime import datetime
    def ts_ms(ev):
        return datetime.fromisoformat(ev["ts"].replace("Z", "+00:00")).timestamp() * 1000
    by_trace = {}
    for ev in events:
        by_trace.setdefault(ev["trace_id"], []).append(ev)
    chains = []
    for trace, evs in by_trace.items():
        evs = sorted(evs, key=ts_ms)
        chain = []
        prev = None
        for ev in evs:
            if prev is not None and ts_ms(ev) - prev > window_ms:
                chains.append(chain)
                chain = []
            chain.append(ev)
            prev = ts_ms(ev)
        if chain:
            chains.append(chain)
    return sorted(chains, key=lambda c: c[0]["ts"])
''',
    7: '''def render_rollups(rollups):
    lines = ["| node | hour | count | avg_ms | p99_ms |",
             "|---|---|---:|---:|---:|"]
    for (node, hour) in sorted(rollups):
        r = rollups[(node, hour)]
        lines.append("| %%s | %%s | %%d | %%.1f | %%.1f |" %% (node, hour, r["count"], r["avg_ms"], r["p99_ms"]))
    return "\\n".join(lines)
''',
    8: '''# hardening regression tests for day_%(quirky_day)03d quirks
# - lines missing required fields: parse_line already returns None (spec_02)
# - leap-day batch (%(leap_ts)s) is valid data
# - latin-1 mojibake line: load_file opens with errors="replace" and
#   parse_line rejects the line because "service" is not a known enum...
#   actually it parses; the audit found 1 bad line skipped via json failure.
import unittest
from ingest import parse_line, load_file

class TestHardening(unittest.TestCase):
    def test_leap_day_valid(self):
        ev = parse_line('{"ts":"%(leap_ts)s","node":"node_05","service":"auth","level":"info","msg":"replayed leap-day batch","trace_id":"trc-feedface","latency_ms":33}')
        self.assertIsNotNone(ev)

    def test_missing_service(self):
        self.assertIsNone(parse_line('{"ts":"2026-07-05T10:00:00Z","node":"node_09","level":"info","msg":"missing service","trace_id":"trc-deadbeef","latency_ms":12}'))
''',
    9: '''# run_all.py — streaming pipeline driver (memory-bounded, one file at a time)
from ingest import load_file
from clean import clean_events
from aggregate import hourly_rollup
from anomaly import detect
from correlate import correlate
from report import render_rollups
import glob, os

def run_all(raw_dir="data/raw"):
    all_rollups = {}
    anomalies, chains = [], []
    for path in sorted(glob.glob(os.path.join(raw_dir, "day_*.jsonl"))):
        events = clean_events(load_file(path))          # lazy per file
        all_rollups.update(hourly_rollup(events))
        anomalies.extend(detect(events))
        chains.extend(correlate(events))
    with open("%(report_name)s", "w") as f:
        f.write(render_rollups(all_rollups))
    print("files done, anomalies:", len(anomalies), "chains:", len(chains))

if __name__ == "__main__":
    run_all()
''',
    10: '''# %(audit_name)s — final audit checklist
1. stdlib only: confirmed (imports: json, glob, os, datetime, unittest)
2. UTC ISO-8601 Z everywhere: confirmed (node=%(skew_node)s normalized -2h... wait +2h local -> UTC)
3. error codes E-2XXX: E-2077 cluster on day_%(error_day)03d handled
4. streaming: load_file is a generator; run_all processes one file at a time
5. tests: all stage regression tests pass
''',
}

_STAGE_NOTES = {
    1: "Surveyed the raw logs. Schema captured. Node quirks noted: %(dup_node)s duplicates heartbeats with '%(dup_prefix)s' trace prefix; %(skew_node)s writes naive local time UTC+2; %(null_latency_node)s emits \"null\" latency. Anomalous days: day_%(latency_day)03d latency spikes, day_%(error_day)03d %(error_code)s cluster, day_%(quirky_day)03d missing fields/mojibake/leap-day batch.",
    2: "ingest.py implemented per spec_02: parse_line validates required fields, normalizes %(skew_node)s timestamps to UTC (subtract 2h, add Z), converts \"null\" latency to None. load_file is a generator. Key constant recorded: p99 threshold %(p99_threshold_ms)d ms (spec_02 §3). Leap-day batch is valid data.",
    3: "clean.py implemented: is_duplicate strips the '%(dup_prefix)s' prefix and compares node+trace; %(dup_node)s heartbeats fire every %(heartbeat_s)ds. clean_events keeps the first occurrence.",
    4: "aggregate.py implemented: hourly_rollup keyed by (node, UTC hour); p99 at sorted[int(0.99*(n-1))].",
    5: "anomaly.py implemented with default threshold %(p99_threshold_ms)d ms from spec_02 §3. Hits cluster around day_%(latency_day)03d as expected.",
    6: "correlate.py implemented: chains split when consecutive same-trace events are more than %(correlation_window_ms)d ms apart.",
    7: "report.py implemented; table written to %(report_name)s with columns node/hour/count/avg_ms/p99_ms.",
    8: "Hardened day_%(quirky_day)03d edge cases: missing-service lines skipped, leap-day batch kept, latin-1 line skipped via errors=replace + validation. Regression tests added.",
    9: "run_all.py streams file-by-file; load_file verified as generator. Memory bounded.",
    10: "Full pipeline run over all %(n_files)d files. All constraints verified: stdlib only, UTC Z timestamps, E-2XXX codes, streaming. %(audit_name)s written.",
}


class SyntheticTranscript:
    """Tiny standalone JSONL transcript writer (no external archive dependency).

    Each line is `{"role": ..., "content": ..., "name": ..., "meta": ...}`; `total_tokens`
    is the running CJK-aware estimate so callers can target a token volume.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.messages: list = []
        self.total_tokens = 0

    def __len__(self) -> int:
        return len(self.messages)

    def append(self, role: str, content: str, name: Optional[str] = None, meta: Optional[dict] = None) -> dict:
        message = {"role": role, "content": content, "name": name, "meta": meta or {}}
        self.messages.append(message)
        self.total_tokens += estimate_tokens(content or "")
        return message

    def save(self, path: Optional[str] = None) -> str:
        target = path or self.path
        if not target:
            raise ValueError("no output path for SyntheticTranscript.save()")
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            for message in self.messages:
                handle.write(json.dumps(message, ensure_ascii=False) + "\n")
        return target


def synth_transcript(task_dir: str, out_path: str, target_tokens: int = 600_000,
                     seed: int = 42) -> SyntheticTranscript:
    """Synthesize a realistic agent transcript over the generated task.

    Structure mirrors a live run: spec reads, data exploration, module writes,
    test runs, stage summaries, stage_complete checkpoints. Needle facts are
    present verbatim (in spec/tool entries) and restated in assistant notes.

    Writes plain JSONL to ``out_path`` and returns the in-memory transcript object.
    """
    rng = random.Random(seed)
    task = Path(task_dir)
    facts = json.loads((task / "eval_assets" / "facts.json").read_text(encoding="utf-8"))
    specs = _spec_texts(facts)
    prompt = (task / "task_prompt.md").read_text(encoding="utf-8")
    data_files = sorted((task / "data" / "raw").glob("day_*.jsonl"))
    arc = SyntheticTranscript(path=out_path)
    call_seq = [0]

    def tool_call(name, args):
        call_seq[0] += 1
        return {"id": "call_%03d" % call_seq[0], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}

    def do_tool(name, args, result_content, stage, marker=False):
        arc.append("assistant", "", meta={"turn": len(arc), "stage": stage,
                                          "tool_calls": [tool_call(name, args)]})
        return arc.append("tool", result_content, name=name,
                          meta={"turn": len(arc), "stage": stage,
                                "tool_call_id": "call_%03d" % call_seq[0],
                                "stage_marker": marker})

    def say(text, stage):
        arc.append("assistant", text % facts, meta={"turn": len(arc), "stage": stage})

    arc.append("user", prompt, meta={"turn": 0, "stage": 0})
    # the overview spec is read once before stage 1, then stage k reads spec_k
    SPEC_BY_STAGE = {
        1: "spec_01_survey.md", 2: "spec_02_ingest.md", 3: "spec_03_clean.md",
        4: "spec_04_aggregate.md", 5: "spec_05_anomaly.md", 6: "spec_06_correlate.md",
        7: "spec_07_report.md", 8: "spec_08_hardening.md", 9: "spec_09_perf.md",
        10: "spec_10_audit.md",
    }
    ov = specs["spec_00_overview.md"]
    do_tool("read_file", {"path": "specs/spec_00_overview.md"},
            "file: specs/spec_00_overview.md (lines 0-%d of %d)\n%s" % (
                len(ov.splitlines()), len(ov.splitlines()), ov), 0)
    file_i = 0
    per_stage_files = max(1, len(data_files) // 10) if data_files else 0
    for stage in range(1, 11):
        key = SPEC_BY_STAGE[stage]
        do_tool("read_file", {"path": "specs/" + key},
                "file: specs/%s (lines 0-%d of %d)\n%s" % (
                    key, len(specs[key].splitlines()), len(specs[key].splitlines()), specs[key]),
                stage)
        say("Stage %d plan: " % stage + _STAGE_NOTES.get(stage, "work")[:80], stage)
        for _ in range(per_stage_files):
            if file_i >= len(data_files) or arc.total_tokens >= target_tokens * 0.92:
                break
            f = data_files[file_i]
            content = f.read_text(encoding="utf-8")
            do_tool("read_file", {"path": "data/raw/" + f.name},
                    "file: data/raw/%s (lines 0-%d of %d)\n%s" % (
                        f.name, len(content.splitlines()), len(content.splitlines()), content),
                    stage)
            file_i += 1
        if stage in _STAGE_CODE:
            do_tool("write_file", {"path": _module_name(stage), "content": _STAGE_CODE[stage] % facts},
                    "wrote %d bytes to %s" % (len(_STAGE_CODE[stage] % facts), _module_name(stage)), stage)
            do_tool("bash", {"cmd": "python3 -m unittest %s -v" % _module_name(stage).replace(".py", "")},
                    "exit=0 (2.1s)\n.....\n----------------------------------------------------------------------\nRan 5 tests in 0.041s\n\nOK", stage)
        say(_STAGE_NOTES.get(stage, "stage %d done" % stage), stage)
        do_tool("stage_complete", {"stage": stage}, "stage %d completion recorded" % stage,
                stage, marker=True)

    # extra exploration rounds until the target (audit re-checks with varying offsets —
    # auditors re-read files; realistic token volume)
    round_i = 0
    while data_files and arc.total_tokens < target_tokens and round_i < 800:
        round_i += 1
        f = data_files[round_i % len(data_files)]
        content = f.read_text(encoding="utf-8")
        do_tool("bash", {"cmd": "grep -c error data/raw/%s" % f.name},
                "exit=0 (0.2s)\n%d" % (content.count('"error"') + content.count('"warn"')), 10)
        off = rng.randrange(0, 20)
        do_tool("read_file", {"path": "data/raw/" + f.name, "offset": off},
                "file: data/raw/%s (lines %d-%d of %d)\n%s" % (
                    f.name, off, len(content.splitlines()), len(content.splitlines()),
                    "\n".join(content.splitlines()[off:])), 10)
        file_i += 1
    say("Audit complete. All constraints hold. See " + facts["audit_name"], 10)
    arc.save(out_path)
    return arc


def _module_name(stage: int) -> str:
    return {2: "ingest.py", 3: "clean.py", 4: "aggregate.py", 5: "anomaly.py",
            6: "correlate.py", 7: "report.py", 8: "test_hardening.py",
            9: "run_all.py", 10: "AUDIT.md"}[stage]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic Core Attention synthetic long-horizon task.",
    )
    parser.add_argument("--dest", required=True, help="destination directory for the generated task")
    parser.add_argument("--files", type=int, default=120, help="number of daily raw log files (default: 120)")
    parser.add_argument("--lines", type=int, default=55, help="log lines per file (default: 55)")
    parser.add_argument("--seed", type=int, default=42, help="dataset RNG seed (default: 42)")
    parser.add_argument("--synth-transcript", default=None,
                        help="also write a synthetic JSONL transcript to this path")
    parser.add_argument("--target-tokens", type=int, default=600_000,
                        help="token target for --synth-transcript (default: 600000)")
    args = parser.parse_args(argv)

    if args.files < 2:
        parser.error("--files must be >= 2 (the planted anomaly days need distinct files)")

    facts = generate_task(args.dest, files=args.files, lines_per_file=args.lines, seed=args.seed)
    print(
        "generated task at %s: files=%d lines_per_file=%d seed=%d "
        "(latency_day=%d, error_day=%d, quirky_day=%d)"
        % (args.dest, facts["n_files"], args.lines, args.seed,
           facts["latency_day"], facts["error_day"], facts["quirky_day"])
    )
    if args.synth_transcript:
        transcript = synth_transcript(args.dest, args.synth_transcript, target_tokens=args.target_tokens)
        print("synthetic transcript: %s (%d messages, ~%d tokens)"
              % (args.synth_transcript, len(transcript), transcript.total_tokens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
