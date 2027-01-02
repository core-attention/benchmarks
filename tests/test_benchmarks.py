"""Tests for the Core Attention benchmarks repository.

Standard library only: `python3 -m unittest discover -s tests -v`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
ARMS = EVAL / "arms"
TASKS = ROOT / "tasks"

if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import dsh_gate_replay  # noqa: E402
import dsh_session_metrics  # noqa: E402
import ledger_metrics  # noqa: E402

# Strings that must never appear in any file in this repository. Written as
# fragments so the test file itself does not literally contain them.
FORBIDDEN = ("deep" + "forget", "open" + "tby", "gca" + "ble", "tby" + "_api_key", "magic" + "dian")


def _run(args, cwd=ROOT):
    return subprocess.run(
        [sys.executable] + args,
        cwd=str(cwd), capture_output=True, text=True, timeout=180,
    )


class SelftestTest(unittest.TestCase):
    def test_session_metrics_selftest(self):
        proc = _run([str(EVAL / "dsh_session_metrics.py"), "--selftest"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("selftest:", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

    def test_gate_replay_selftest(self):
        proc = _run([str(EVAL / "dsh_gate_replay.py"), "--selftest"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("selftest:", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

    def test_ledger_metrics_selftest(self):
        proc = _run([str(EVAL / "ledger_metrics.py"), "--selftest"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("selftest:", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

    def test_gate_replay_terminology(self):
        # The replay mirrors the Core Attention policy field names.
        for key in (
            "growthFloorTokens", "minStepsBetweenTransitions",
            "maxTransitionsPerTurn", "minShrinkRatio", "triggerRatio",
        ):
            self.assertIn(key, dsh_gate_replay.DEFAULT_PLAN)
        self.assertEqual(dsh_gate_replay.window_cap(dsh_gate_replay.DEFAULT_PLAN), 172032)

    def test_gate_replay_reads_jsonl_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "session.jsonl"
            series = [10000 + i * 1000 for i in range(200)]
            with log.open("w", encoding="utf-8") as handle:
                for prompt in series:
                    handle.write(json.dumps({
                        "type": "assistant/message",
                        "data": {"usage": {"inputTokens": prompt, "cacheReadTokens": 0}},
                    }) + "\n")
            proc = _run([str(EVAL / "dsh_gate_replay.py"), str(log)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("window cap 172,032", proc.stdout)
            self.assertIn("hypothetical transitions", proc.stdout)

    def test_session_metrics_detects_dsh04_recall_loop(self):
        recall_prefix = "[RECALLED CONTEXT — auto-injected; the verbatim originals remain in the archive]"
        events = [
            {"type": "turn/start", "data": {"turn": 1}},
            {"type": "user/message", "data": {"content": [{"type": "text", "text": "real question"}]}},
            {"type": "user/message", "data": {"content": [{"type": "text", "text": recall_prefix + "\nfirst"}]}},
            {"type": "user/message", "data": {"content": [
                {"type": "text", "text": recall_prefix + "\n" + recall_prefix + "\nnested"}]}},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")
            path = handle.name
        try:
            metrics = dsh_session_metrics.summarize(path)
        finally:
            os.unlink(path)
        self.assertEqual(metrics["surface_checkpoints"], 2)
        self.assertEqual(metrics["recall"]["auto_injected_blocks"], 2)
        self.assertEqual(metrics["recall"]["nested_blocks"], 1)
        self.assertTrue(metrics["recall"]["loop_suspected"])


def _sample_ledger_records():
    """A two-session synthetic ledger exercising every record kind."""
    return [
        # session s1
        {"ts": 1, "kind": "window", "sessionId": "s1", "total": 70000, "work": 40000, "cap": 90112, "overBudget": False},
        {"ts": 2, "kind": "usage", "sessionId": "s1", "inputTokens": 5000, "outputTokens": 50,
         "cacheReadTokens": 4000, "cacheWriteTokens": 0, "uncachedInputTokens": 1000, "cacheHitRate": 0.8},
        {"ts": 3, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "under-budget", "step": 1},
        {"ts": 4, "kind": "transition", "sessionId": "s1", "op": "demote", "to": "MID", "fromTokens": 20000, "shadowedTokens": 12000},
        {"ts": 5, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "demoted"},
        {"ts": 6, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "offload-size",
         "op": "offload", "fromTokens": 5000},
        {"ts": 7, "kind": "decision", "sessionId": "s1", "action": "decline", "reason": "reasoning-protected"},
        {"ts": 8, "kind": "window", "sessionId": "s1", "total": 95000, "work": 66000, "cap": 90112, "overBudget": True},
        {"ts": 9, "kind": "transition", "sessionId": "s1", "op": "merge", "to": "HEAVY", "fromTokens": 9000, "shadowedTokens": 8000},
        {"ts": 10, "kind": "decision", "sessionId": "s1", "action": "commit", "reason": "merged"},
        {"ts": 11, "kind": "usage", "sessionId": "s1", "inputTokens": 8000, "outputTokens": 100,
         "cacheReadTokens": 6000, "cacheWriteTokens": 0, "uncachedInputTokens": 2000, "cacheHitRate": 0.75},
        # session s2
        {"ts": 12, "kind": "window", "sessionId": "s2", "total": 50000, "work": 30000, "cap": 90112, "overBudget": False},
        {"ts": 13, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "saturated"},
        {"ts": 14, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "prefix-protected"},
        {"ts": 15, "kind": "decision", "sessionId": "s2", "action": "decline", "reason": "retains-tail"},
        {"ts": 16, "kind": "usage", "sessionId": "s2", "prompt_tokens": 3000, "completion_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 1000}},
    ]


class LedgerMetricsTest(unittest.TestCase):
    def test_summarize_synthetic_ledger_multisession(self):
        summary = ledger_metrics.summarize_sessions(_sample_ledger_records())
        self.assertEqual(sorted(summary["sessions"]), ["s1", "s2"])
        self.assertEqual(summary["total_records"], 16)

        s1 = summary["sessions"]["s1"]
        self.assertEqual(s1["window"]["peak_total"], 95000)
        self.assertEqual(s1["window"]["final_total"], 95000)
        self.assertEqual(s1["window"]["peak_work"], 66000)
        self.assertEqual(s1["window"]["final_work"], 66000)
        self.assertEqual(s1["window"]["over_budget"], 1)
        self.assertEqual(s1["transitions"]["demote"], 1)
        self.assertEqual(s1["transitions"]["merge"], 1)
        self.assertEqual(s1["transitions"]["shadowed_total"], 20000)
        self.assertEqual(s1["declined"]["under-budget"], 1)
        self.assertEqual(s1["declined"]["reasoning-protected"], 1)
        # offload-size commit is counted as an offload with its shadowed tokens.
        self.assertEqual(s1["offload"]["commits"], 1)
        self.assertEqual(s1["offload"]["by_reason"], {"size": 1})
        self.assertEqual(s1["offload"]["shadowed_total"], 5000)
        # Usage: weighted cacheHitRate = 10000 cached / 13000 input (not the 0.775 mean).
        self.assertEqual(s1["usage"]["requests"], 2)
        self.assertEqual(s1["usage"]["inputTokens"], 13000)
        self.assertEqual(s1["usage"]["outputTokens"], 150)
        self.assertEqual(s1["usage"]["cacheReadTokens"], 10000)
        self.assertEqual(s1["usage"]["uncachedInputTokens"], 3000)
        self.assertAlmostEqual(s1["usage"]["cacheHitRate"], 10000 / 13000, places=5)

        s2 = summary["sessions"]["s2"]
        self.assertEqual(s2["declined"]["saturated"], 1)
        self.assertEqual(s2["declined"]["prefix-protected"], 1)
        self.assertEqual(s2["declined"]["retains-tail"], 1)
        self.assertEqual(s2["window"]["peak_total"], 50000)
        # s2's raw provider-shaped usage record is normalized.
        self.assertEqual(s2["usage"]["requests"], 1)
        self.assertEqual(s2["usage"]["inputTokens"], 3000)
        self.assertEqual(s2["usage"]["cacheReadTokens"], 1000)
        self.assertEqual(s2["usage"]["uncachedInputTokens"], 2000)
        self.assertAlmostEqual(s2["usage"]["cacheHitRate"], 1 / 3, places=5)

        agg = summary["aggregate"]
        self.assertEqual(agg["usage"]["requests"], 3)
        self.assertEqual(agg["usage"]["inputTokens"], 16000)
        self.assertEqual(agg["usage"]["cacheReadTokens"], 11000)
        self.assertAlmostEqual(agg["usage"]["cacheHitRate"], 11000 / 16000, places=5)
        self.assertEqual(agg["transitions"]["demote"], 1)
        self.assertEqual(agg["transitions"]["merge"], 1)
        self.assertEqual(agg["offload"]["commits"], 1)
        self.assertEqual(agg["declined"]["reasoning-protected"], 1)
        self.assertEqual(agg["declined"]["prefix-protected"], 1)

    def test_missing_session_id_groups_under_unknown(self):
        summary = ledger_metrics.summarize_sessions([
            {"kind": "window", "total": 10, "work": 5},
            {"kind": "window", "sessionId": None, "total": 20, "work": 10},
        ])
        self.assertIn("unknown", summary["sessions"])
        self.assertEqual(summary["sessions"]["unknown"]["window"]["count"], 2)
        self.assertEqual(summary["sessions"]["unknown"]["window"]["peak_total"], 20)

    def test_cli_json_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for record in _sample_ledger_records():
                    handle.write(json.dumps(record) + "\n")
                handle.write("{not valid json\n")  # torn line is skipped
            proc = _run([str(EVAL / "ledger_metrics.py"), str(path), "--json"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(sorted(payload["sessions"]), ["s1", "s2"])
            self.assertEqual(payload["aggregate"]["usage"]["requests"], 3)

            proc = _run([str(EVAL / "ledger_metrics.py"), str(path)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("== s1", proc.stdout)
            self.assertIn("== s2", proc.stdout)
            self.assertIn("== AGGREGATE", proc.stdout)

    def test_usage_normalization_edge_cases(self):
        # Exclusive-input shape (dsh-llm): totalTokens = input + output + cacheRead + cacheWrite.
        normalized = ledger_metrics.normalize_usage({
            "inputTokens": 1000, "outputTokens": 50, "cacheReadTokens": 4000,
            "cacheWriteTokens": 200, "totalTokens": 5250,
        })
        self.assertEqual(normalized["inputTokens"], 5200)
        self.assertEqual(normalized["uncachedInputTokens"], 1000)
        self.assertAlmostEqual(normalized["cacheHitRate"], 4000 / 5200, places=5)

        # Provider drift: cached reads > reported input clamps at 1.0, floors uncached at 0.
        drift = ledger_metrics.normalize_usage({"inputTokens": 1000, "cacheReadTokens": 4000})
        self.assertEqual(drift["cacheHitRate"], 1.0)
        self.assertEqual(drift["uncachedInputTokens"], 0.0)

        # Junk values become finite non-negative zero.
        junk = ledger_metrics.normalize_usage({"inputTokens": "nope", "outputTokens": -5, "cacheReadTokens": None})
        self.assertEqual(junk["inputTokens"], 0.0)
        self.assertEqual(junk["outputTokens"], 0.0)
        self.assertEqual(junk["cacheHitRate"], 0.0)

        # Non-usage records are not counted as zero-token requests.
        self.assertIsNone(ledger_metrics._usage_from_record({"kind": "window", "total": 1}))

    def test_decline_reasons_table_covers_named_reasons(self):
        for reason in (
            "under-budget", "no-growth", "saturated", "fruitless", "cooldown",
            "turn-budget", "retains-tail", "prefix-protected", "reasoning-protected",
        ):
            self.assertIn(reason, ledger_metrics.DECLINE_REASONS)


class TaskGeneratorTest(unittest.TestCase):
    def test_generate_miniature_task_and_evaluate_empty_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "mini_task"
            facts = __import__("tasks.taskgen", fromlist=["generate_task"]).generate_task(
                str(dest), files=6, lines_per_file=12, seed=42,
            )
            self.assertEqual(facts["n_files"], 6)
            self.assertTrue((dest / "task_prompt.md").is_file())
            self.assertTrue((dest / "specs" / "spec_00_overview.md").is_file())
            self.assertEqual(len(list((dest / "specs").glob("spec_*.md"))), 11)
            self.assertEqual(len(list((dest / "data" / "raw").glob("day_*.jsonl"))), 6)
            self.assertTrue((dest / "eval_assets" / "tests_hidden").is_dir())
            self.assertEqual(len(list((dest / "eval_assets" / "tests_hidden").glob("test_*.py"))), 8)
            self.assertTrue((dest / "eval_assets" / "probes.json").is_file())
            self.assertTrue((dest / "eval_assets" / "facts.json").is_file())
            self.assertTrue((dest / "eval_assets" / "constraints.json").is_file())

            workspace = Path(tmp) / "empty_workspace"
            workspace.mkdir()
            evaluator = __import__("tasks.evaluator", fromlist=["evaluate_workspace"])
            result = evaluator.evaluate_workspace(str(workspace), str(dest / "eval_assets"), timeout_s=120)
            self.assertIsNone(result["error"])
            self.assertEqual(result["tests_total"], 8)
            self.assertEqual(result["tests_passed"], 0)
            self.assertEqual(result["tests_failed"], 8)
            self.assertEqual(result["score"], 0.0)
            # All required files are reported missing on an empty workspace.
            self.assertEqual(
                sorted(result["missing_files"]),
                sorted(["ingest.py", "clean.py", "aggregate.py", "anomaly.py",
                        "correlate.py", "report.py", "run_all.py",
                        "report_hourly.md", "AUDIT.md"]),
            )
            # The temporary hidden-test copy is cleaned up after evaluation.
            self.assertFalse((workspace / "tests_hidden_eval").exists())

    def test_taskgen_cli_runs_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "cli_task"
            proc = _run(["-m", "tasks.taskgen", "--dest", str(dest), "--files", "6", "--lines", "10"])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue((dest / "task_prompt.md").is_file())
            self.assertEqual(len(list((dest / "data" / "raw").glob("day_*.jsonl"))), 6)

    def test_long_forensics_generate_unlock_and_evaluate(self):
        from tasks.long_forensics import evaluate_forensics_workspace, generate_forensics_task

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "forensics_mini"
            gt = generate_forensics_task(dest, num_shards=12, target_bytes_per_shard=8000, seed=7)
            self.assertEqual(gt["num_shards"], 12)
            self.assertEqual(len(gt["needles"]), 12)
            self.assertTrue((dest / ".trace_bundle.dat").is_file())
            self.assertTrue((dest / "inspect_shard.py").is_file())
            self.assertTrue((dest / "unlock_audit.py").is_file())

            # Empty answers score 0/12.
            res0 = evaluate_forensics_workspace(str(dest), str(dest / "eval_assets"))
            self.assertEqual(res0["tests_passed"], 0)
            self.assertEqual(res0["tests_total"], 12)
            self.assertEqual(res0["score"], 0.0)

            # Exact ground-truth answers score 12/12.
            answers = {n["answer_key"]: n["value"] for n in gt["needles"]}
            (dest / "AUDIT_ANSWERS.json").write_text(json.dumps(answers), encoding="utf-8")
            res1 = evaluate_forensics_workspace(str(dest), str(dest / "eval_assets"))
            self.assertEqual(res1["tests_passed"], 12)
            self.assertEqual(res1["score"], 1.0)
            self.assertEqual(res1["by_bucket"], {"early": "4/4", "mid": "4/4", "late": "4/4"})

            # Cross-lingual semantic-zh-en mode also generates & grades deterministically.
            sem = Path(tmp) / "forensics_sem"
            sgt = generate_forensics_task(sem, num_shards=12, target_bytes_per_shard=6000, seed=9, mode="semantic-zh-en")
            self.assertEqual(sgt["mode"], "semantic-zh-en")
            self.assertEqual(len(sgt["needles"]), 12)
            sem_answers = {n["answer_key"]: n["value"] for n in sgt["needles"]}
            (sem / "AUDIT_ANSWERS.json").write_text(json.dumps(sem_answers), encoding="utf-8")
            sres = evaluate_forensics_workspace(str(sem), str(sem / "eval_assets"))
            self.assertEqual(sres["score"], 1.0)

    def test_continuous_evolution_selftest(self):
        proc = _run([str(TASKS / "continuous_evolution.py"), "--selftest"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("selftest:", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

    def test_continuous_evolution_generate_grade_and_isolation(self):
        from tasks.continuous_evolution import grade_evolution_workspace, generate_evolution_task

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a"
            b = root / "b"
            c = root / "c"
            gt_a = generate_evolution_task(a, chapters=6, shard_kb=8, seed=42, nonce="abc123")
            gt_b = generate_evolution_task(b, chapters=6, shard_kb=8, seed=42, nonce="abc123")
            gt_c = generate_evolution_task(c, chapters=6, shard_kb=8, seed=42, nonce="def456")

            # Determinism: same seed + nonce -> identical ground truth and chapter bytes.
            self.assertEqual(json.dumps(gt_a, sort_keys=True), json.dumps(gt_b, sort_keys=True))
            self.assertEqual(
                (a / "chapter_01_spec.jsonl").read_bytes(),
                (b / "chapter_01_spec.jsonl").read_bytes(),
            )
            # Nonce isolation: different nonce -> different answers.
            self.assertNotEqual(gt_a["architecture"]["final"], gt_c["architecture"]["final"])
            self.assertNotEqual(
                [x["value"] for x in gt_a["cross_lingual_recall"]],
                [x["value"] for x in gt_c["cross_lingual_recall"]],
            )
            self.assertNotEqual(
                [x["trace_id"] for x in gt_a["exact_id_recall"]],
                [x["trace_id"] for x in gt_c["exact_id_recall"]],
            )

            # Workspace shape: all chapters exist, artefacts are buried mid-file (not line 1).
            for ch in range(1, 7):
                chapter = a / f"chapter_{ch:02d}_spec.jsonl"
                self.assertTrue(chapter.is_file(), f"missing chapter {chapter.name}")
                lines = chapter.read_text(encoding="utf-8").splitlines()
                self.assertNotIn("DECISION", lines[0])
                self.assertNotIn("REVISION", lines[0])
            self.assertTrue((a / "task.md").is_file())
            self.assertTrue((a / "eval_assets" / "ground_truth.json").is_file())
            # Scale is driven by shard_kb.
            self.assertGreater(gt_a["total_raw_bytes"], 6 * 8 * 1024 * 0.8)

            # Revisions chain and a near-range (k -> k+1) dependency exists.
            revs = gt_a["architecture"]["revisions"]
            self.assertTrue(revs)
            self.assertTrue(any(r["from_chapter"] == r["chapter"] - 1 for r in revs))

            # Build the oracle answer dict.
            oracle = {
                "architecture": dict(gt_a["architecture"]["final"]),
                "cross_lingual_recall": {x["key"]: x["value"] for x in gt_a["cross_lingual_recall"]},
                "exact_id_recall": {x["chapter_id"]: x["trace_id"] for x in gt_a["exact_id_recall"]},
            }
            ans = a / "evolution_report.json"
            ans.write_text(json.dumps(oracle, ensure_ascii=False), encoding="utf-8")

            res = grade_evolution_workspace(str(a), str(ans))
            self.assertEqual(res["score"], 1.0)
            self.assertEqual(res["tests_passed"], res["tests_total"])
            self.assertEqual(res["failures"], [])
            self.assertEqual(set(res["by_category"]), {"revisions", "cross_lingual_recall", "exact_id_recall"})

            # Wrong revision value is caught.
            stale = json.loads(json.dumps(oracle))
            first_param = sorted(oracle["architecture"])[0]
            stale["architecture"][first_param] = "WRONG-" + str(oracle["architecture"][first_param])
            stale_path = a / "stale.json"
            stale_path.write_text(json.dumps(stale), encoding="utf-8")
            res_stale = grade_evolution_workspace(str(a), str(stale_path))
            self.assertLess(res_stale["score"], 1.0)
            self.assertTrue(any(
                f["category"] == "revisions" and f["key"] == first_param
                for f in res_stale["failures"]
            ))

            # Wrong cross-lingual root cause is caught.
            bad_xl = json.loads(json.dumps(oracle))
            xl_key = gt_a["cross_lingual_recall"][0]["key"]
            bad_xl["cross_lingual_recall"][xl_key] = "not-the-root-cause"
            bad_xl_path = a / "bad_xl.json"
            bad_xl_path.write_text(json.dumps(bad_xl), encoding="utf-8")
            res_xl = grade_evolution_workspace(str(a), str(bad_xl_path))
            self.assertTrue(any(
                f["category"] == "cross_lingual_recall" and f["key"] == xl_key
                for f in res_xl["failures"]
            ))

            # Missing fields are caught.
            missing_fields = a / "missing.json"
            missing_fields.write_text("{}", encoding="utf-8")
            res_missing = grade_evolution_workspace(str(a), str(missing_fields))
            self.assertEqual(res_missing["tests_passed"], 0)
            self.assertGreater(res_missing["tests_total"], 0)

            # Missing report file is reported, not crashed.
            res_absent = grade_evolution_workspace(str(a), str(a / "does_not_exist.json"))
            self.assertIsNotNone(res_absent["error"])
            self.assertEqual(res_absent["missing_files"], ["does_not_exist.json"])

    def test_continuous_evolution_cli_generate_and_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "cli_evolution"
            gen = _run([
                str(TASKS / "continuous_evolution.py"), "generate",
                "--out", str(dest), "--chapters", "4", "--shard-kb", "4",
                "--seed", "7", "--nonce", "c0ffee",
            ])
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            gt = json.loads((dest / "eval_assets" / "ground_truth.json").read_text(encoding="utf-8"))
            oracle = {
                "architecture": dict(gt["architecture"]["final"]),
                "cross_lingual_recall": {x["key"]: x["value"] for x in gt["cross_lingual_recall"]},
                "exact_id_recall": {x["chapter_id"]: x["trace_id"] for x in gt["exact_id_recall"]},
            }
            answer = dest / "evolution_report.json"
            answer.write_text(json.dumps(oracle, ensure_ascii=False), encoding="utf-8")
            grade = _run([
                str(TASKS / "continuous_evolution.py"), "grade",
                "--workspace", str(dest), "--answer", str(answer), "--json",
            ])
            self.assertEqual(grade.returncode, 0, grade.stdout + grade.stderr)
            payload = json.loads(grade.stdout)
            self.assertEqual(payload["score"], 1.0)
            self.assertEqual(payload["tests_passed"], payload["tests_total"])

    def test_token_estimation(self):
        from tasks.tokens import count_cjk, estimate_tokens, truncate_for_window

        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("hello world"), 0)
        self.assertEqual(count_cjk("abc"), 0)
        self.assertEqual(count_cjk("中文字"), 3)
        self.assertGreater(estimate_tokens("中文字中文字"), estimate_tokens("abcdef"))
        long_text = "x" * 5000
        truncated = truncate_for_window(long_text, 50)
        self.assertLess(len(truncated), len(long_text))
        self.assertIn("truncated", truncated)


class ArmTemplatesTest(unittest.TestCase):
    EXPECTED_ARMS = (
        "A-basic.yml",
        "B-core-attention.yml",
        "B-core-attention-tight.yml",
        "B-core-attention-256k.yml",
        "B-core-attention-512k.yml",
        "B-core-attention-ultra.yml",
        "B-core-attention-ultra-hybrid.yml",
        "C-none.yml",
        "D-live-compact.yml",
        "base-llm.example.yml",
    )

    def test_all_arm_templates_exist(self):
        for name in self.EXPECTED_ARMS:
            self.assertTrue((ARMS / name).is_file(), f"missing arm template: {name}")

    def test_arm_templates_have_zero_forbidden_strings(self):
        for path in sorted(ARMS.glob("*.yml")):
            if path.name.endswith(".local.yml"):
                continue
            text = path.read_text(encoding="utf-8").lower()
            for forbidden in FORBIDDEN:
                self.assertNotIn(forbidden, text, f"{path.name} contains forbidden string {forbidden!r}")

    def test_arm_content(self):
        a_basic = (ARMS / "A-basic.yml").read_text(encoding="utf-8")
        self.assertTrue(a_basic.rstrip().endswith("[]"))

        b = (ARMS / "B-core-attention.yml").read_text(encoding="utf-8")
        self.assertIn("@core-attention/dsh", b)
        self.assertIn("core-attention-compaction", b)
        self.assertIn("sessionScope: all", b)
        self.assertIn("work: 65536", b)

        tight = (ARMS / "B-core-attention-tight.yml").read_text(encoding="utf-8")
        self.assertIn("work: 32768", tight)
        self.assertIn("@core-attention/dsh", tight)

        c = (ARMS / "C-none.yml").read_text(encoding="utf-8")
        self.assertIn("compaction-basic", c)
        self.assertIn("disabled: true", c)

        d = (ARMS / "D-live-compact.yml").read_text(encoding="utf-8")
        self.assertIn("dsh-live-compact", d)

        base = (ARMS / "base-llm.example.yml").read_text(encoding="utf-8")
        self.assertIn("provider: your-provider", base)
        self.assertIn("model: your-model", base)
        self.assertIn("apiKeyEnv: YOUR_API_KEY_ENV", base)

    def test_ultra_arm_overlays(self):
        ultra = (ARMS / "B-core-attention-ultra.yml").read_text(encoding="utf-8")
        self.assertIn("@core-attention/dsh", ultra)
        self.assertIn("preset: ultra", ultra)
        self.assertIn("stopLineTokens: 0", ultra)
        self.assertIn("auto: true", ultra)
        self.assertIn("localFold: true", ultra)
        self.assertIn("sessionScope: all", ultra)
        self.assertIn("offload:", ultra)
        self.assertIn("recall:", ultra)
        self.assertIn("ledger:", ultra)
        # No hardcoded window overrides: v0.3.0 auto-clamps to the model window.
        self.assertNotIn("\n          window:", ultra)
        self.assertNotIn("work: 65536", ultra)
        self.assertNotIn("work: 163840", ultra)
        # No literal API keys anywhere.
        self.assertNotIn("apiKey:", ultra)

        hybrid = (ARMS / "B-core-attention-ultra-hybrid.yml").read_text(encoding="utf-8")
        self.assertIn("preset: ultra", hybrid)
        self.assertIn("embedding:", hybrid)
        self.assertIn("enabled: true", hybrid)
        self.assertIn("baseURL: 'http://127.0.0.1:8000/v1'", hybrid)
        self.assertIn("Qwen3-Embedding-0.6B-MLX-4bit-DWQ", hybrid)
        self.assertIn("apiKeyEnv: CORE_ATTENTION_EMBEDDING_API_KEY", hybrid)
        self.assertIn("dimensions: 1024", hybrid)
        self.assertIn("timeoutMs: 25000", hybrid)
        self.assertIn("vectorWeight: 0.6", hybrid)
        self.assertIn("rrfK: 60", hybrid)
        # No secret value: only the env-var reference, never an `apiKey:` literal.
        self.assertNotIn("apiKey:", hybrid)
        self.assertNotIn("\n          window:", hybrid)

    def test_dsh_ab_recognizes_ultra_arms(self):
        # The arms registry must include both v0.3.0 arms so dsh_ab.py can run/verify them.
        import dsh_ab

        names = {arm["name"] for arm in dsh_ab.ARMS}
        self.assertIn("B-core-attention-ultra", names)
        self.assertIn("B-core-attention-ultra-hybrid", names)
        for arm in dsh_ab.ARMS:
            if arm["name"].startswith("B-"):
                self.assertEqual(arm["expect"]["core-attention-compaction"],
                                 {"present": True, "disabled": False})
                self.assertEqual(arm["expect"]["compaction-basic"],
                                 {"present": True, "disabled": True})
            # Every registered arm's patch file must exist except the optional template.
            self.assertTrue(os.path.isfile(arm["patch"]), f"missing patch for {arm['name']}")

    def test_dsh_ab_verify_succeeds(self):
        if not shutil.which("dsh"):
            self.skipTest("dsh binary not on PATH")
        if not (ARMS / "base-llm.local.yml").is_file():
            self.skipTest("eval/arms/base-llm.local.yml not present (local-only)")
        proc = _run([str(EVAL / "dsh_ab.py"), "--verify"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("verify: all arms compose", proc.stdout)
        self.assertIn("B-core-attention-ultra", proc.stdout)
        self.assertIn("B-core-attention-ultra-hybrid", proc.stdout)

    def test_no_committed_base_llm_local(self):
        # The real base overlay is local-only and must never be committed. A local
        # file may exist for live runs; verify it is untracked in git rather than absent.
        proc = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "eval/arms/base-llm.local.yml"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "base-llm.local.yml must not be tracked/committed")


class RepoHygieneTest(unittest.TestCase):
    def test_no_forbidden_strings_anywhere_in_repo(self):
        skip_dirs = {".git", "__pycache__", ".venv", "generated_tasks", "results", ".pytest_cache"}
        offenders = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for name in filenames:
                path = Path(dirpath) / name
                if path.suffix in {".pyc", ".zip"}:
                    continue
                # Local-only overlays (gitignored) may name the user's provider.
                if name.endswith(".local.yml") or name.endswith(".local.yaml"):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore").lower()
                except OSError:
                    continue
                for forbidden in FORBIDDEN:
                    if forbidden in text:
                        offenders.append(f"{path.relative_to(ROOT)}: {forbidden}")
        self.assertEqual(offenders, [])

    def test_pyproject_metadata(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "core-attention-benchmarks"', text)
        self.assertIn('version = "0.1.0"', text)
        self.assertIn('requires-python = ">=3.10"', text)
        self.assertIn('license = { file = "LICENSE" }', text)

    def test_gitignore_entries(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for entry in ("eval/arms/*.local.yml", "eval/results/", "generated_tasks/"):
            self.assertIn(entry, text)

    def test_ci_workflow_commands(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("python3 eval/dsh_session_metrics.py --selftest", text)
        self.assertIn("python3 eval/dsh_gate_replay.py --selftest", text)
        self.assertIn("python3 -m unittest discover -s tests -v", text)
        self.assertIn("3.11", text)
        self.assertIn("3.12", text)


if __name__ == "__main__":
    unittest.main()
