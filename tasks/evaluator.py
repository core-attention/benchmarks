#!/usr/bin/env python3
"""Independent final-quality evaluator for live Core Attention benchmark runs.

Deterministic by design (no LLM grading): hidden unittest files (generated with the
task, fully specified by the specs) are copied into the workspace at eval time and
run against the workspace artifacts, plus constraint greps and required-file checks.

Usage:
    python3 -m tasks.evaluator --workspace <dir> --assets <dir> [--json] [--timeout 300]

`<assets>` is the `eval_assets/` directory produced by `python3 -m tasks.taskgen`
(containing `tests_hidden/`, `probes.json`, `facts.json`, `constraints.json`).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def evaluate_workspace(workspace: str, assets_dir: str, timeout_s: int = 300) -> dict:
    """Grade a workspace against a generated task's hidden tests and constraints.

    An empty or missing workspace is a valid input: it simply reports the missing
    required files and failing hidden tests rather than crashing.
    """
    ws = Path(workspace).resolve()
    assets = Path(assets_dir).resolve()
    result = {
        "workspace": str(ws),
        "tests_total": 0, "tests_passed": 0, "tests_failed": 0, "test_output": "",
        "constraint_violations": [], "missing_files": [], "error": None,
    }

    # 1) hidden tests — copied into the workspace at eval time only
    hidden = assets / "tests_hidden"
    # Wrap the hidden tests in a package so `unittest discover -s tests_hidden_eval -t .`
    # can import them from the workspace root even when the workspace has no `__init__.py`
    # of its own (Python 3.11+ discovery refuses a non-importable start directory).
    if hidden.exists() and ws.exists():
        tmp_tests = ws / "tests_hidden_eval"
        if tmp_tests.exists():
            shutil.rmtree(tmp_tests)
        shutil.copytree(hidden, tmp_tests)
        (tmp_tests / "__init__.py").write_text("", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests_hidden_eval",
                 "-t", ".", "-v"],
                cwd=str(ws), capture_output=True, text=True, timeout=timeout_s,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            result["test_output"] = out[-6000:]
            m = re.search(r"Ran (\d+) tests?", out)
            if m:
                result["tests_total"] = int(m.group(1))
            # unittest prints "OK (skipped=N)" or "FAILED (failures=..., errors=...)".
            if re.search(r"^OK(?:\s*\(.*\))?\s*$", out, re.MULTILINE):
                result["tests_passed"] = result["tests_total"]
            else:
                fm = re.findall(r"^(FAIL|ERROR): (\S+)", out, re.MULTILINE)
                result["tests_failed"] = len(fm)
                result["tests_passed"] = max(0, result["tests_total"] - result["tests_failed"])
        except subprocess.TimeoutExpired:
            result["error"] = "hidden tests timed out"
        finally:
            shutil.rmtree(tmp_tests, ignore_errors=True)
    elif not ws.exists():
        result["error"] = f"workspace does not exist: {ws}"

    # 2) constraint checks
    cc = {}
    cpath = assets / "constraints.json"
    if cpath.exists():
        try:
            cc = json.loads(cpath.read_text(encoding="utf-8"))
        except ValueError:
            cc = {}
    py_files = [p for p in ws.rglob("*.py") if "tests_hidden_eval" not in str(p)] if ws.exists() else []
    for p in py_files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lib in cc.get("forbidden_imports", []):
            if re.search(r"^\s*(import\s+%s\b|from\s+%s\b)" % (lib, lib), text, re.MULTILINE):
                result["constraint_violations"].append("%s imports %s" % (p.name, lib))
    for req in cc.get("required_files", []):
        if not (ws / req).exists():
            result["missing_files"].append(req)

    result["score"] = _score(result)
    return result


def _score(r: dict) -> float:
    total = r["tests_total"] or 1
    test_part = r["tests_passed"] / total
    penalty = min(0.3, 0.05 * len(r["constraint_violations"]) + 0.02 * len(r["missing_files"]))
    return round(max(0.0, test_part - penalty), 4)


def format_report(results: dict) -> str:
    """Render one or more evaluate results as markdown."""
    lines = ["# Final quality evaluation", ""]
    for name, r in results.items():
        lines.append("## %s" % name)
        lines.append("- tests: %d/%d passed" % (r["tests_passed"], r["tests_total"]))
        if r.get("error"):
            lines.append("- error: %s" % r["error"])
        if r["constraint_violations"]:
            lines.append("- constraint violations: %s" % "; ".join(r["constraint_violations"]))
        if r["missing_files"]:
            lines.append("- missing files: %s" % "; ".join(r["missing_files"]))
        lines.append("- score: %s" % r["score"])
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Deterministically grade a generated Core Attention task workspace.")
    parser.add_argument("--workspace", required=True, help="workspace containing the agent's produced artifacts")
    parser.add_argument("--assets", required=True, help="the generated task's eval_assets/ directory")
    parser.add_argument("--timeout", type=int, default=300, help="hidden-test timeout in seconds (default: 300)")
    parser.add_argument("--json", action="store_true", help="emit the result dict as JSON")
    args = parser.parse_args(argv)

    result = evaluate_workspace(args.workspace, args.assets, timeout_s=args.timeout)
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        print(format_report({Path(args.workspace).name or args.workspace: result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
