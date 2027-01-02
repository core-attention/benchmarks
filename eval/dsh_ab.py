#!/usr/bin/env python3
"""A/B runner for the Core Attention compaction backend on DeepSeek Harness (`dsh`).

Design: ONE profile and ONE installed dependency set, with the treatment being a
single `--patch` overlay file (`eval/arms/*.yml`). This is the whole methodological
payoff of implementing the mechanism as a `ctx.compaction` backend: arms A, B and C
differ only by a loader row, so model, temperature, tool set, system prompt, task and
seed can be held literally identical. Most agent A/Bs cannot be made this clean.

Arms:
  A-basic             — shipped `compaction-basic` (the opponent, cliff compaction)
  B-core-attention    — Core Attention 90K fusion preset (@core-attention/dsh)
  B-core-attention-tight — Core Attention tight-window ablation (work: 32768)
  B-core-attention-ultra — Core Attention v0.3.0 ultra preset, no window overrides
  B-core-attention-ultra-hybrid — ultra preset + hybrid BM25/embedding recall
  C-none              — compaction disabled (raw window ceiling probe, NOT a control)
  D-live-compact      — comparator TEMPLATE for the community `dsh-live-compact`
                        plugin (not bundled; see eval/arms/D-live-compact.yml)

Nothing here spends money by default. `--verify` composes each arm with
`--dump-config` and asserts the expected rows — that validates the entire harness
plumbing (profile creation, plugin resolution, patch layering, single-owner service
swap) with zero model calls. Only `--live --confirm-cost` runs a task.

    python3 eval/dsh_ab.py --verify
    python3 eval/dsh_ab.py --live --confirm-cost --task-file task.txt --seeds 1 2 3
    python3 eval/dsh_ab.py --report

`--report` reads `eval/results/<arm>/<task>-<seed>.json` (written by a live run) and
prints paired comparisons with quantiles rather than bare means.

Provider route: the base overlay `eval/arms/base-llm.local.yml` (gitignored) selects
the model route and must exist before a live run; see `eval/arms/base-llm.example.yml`.
The plugin package is resolved from `--plugin-path`, else
`$CORE_ATTENTION_DSH_PLUGIN`, else the sibling `../core-attention/packages/adapter-dsh`
if it exists, else the npm package `@core-attention/dsh`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS_DIR = os.path.join(HERE, "arms")
RESULTS = os.path.join(HERE, "results")

# The plugin package. Overridable via --plugin-path or $CORE_ATTENTION_DSH_PLUGIN.
PLUGIN_NAME = "@core-attention/dsh"
PLUGIN_ENV = "CORE_ATTENTION_DSH_PLUGIN"
_DEFAULT_LOCAL_PLUGIN = os.path.normpath(os.path.join(ROOT, "..", "core-attention", "packages", "adapter-dsh"))

# Shared base overlay (gitignored): provider route + model. Required to exist for a
# live run or --verify; never committed. Local overrides can live in *.local.yml.
BASE_LLM = os.path.normpath(os.environ.get("CORE_ATTENTION_BASE_LLM") or os.path.join(ARMS_DIR, "base-llm.local.yml"))
# The second shared base layer: a headless run has no approval channel, so the agent
# needs a mode whose contract is "not confined at all". Shared, not per-arm, for the
# same reason the route is: an arm that also flipped the sandbox mode would differ in
# two ways at once.
BASE_SANDBOX = os.path.join(ARMS_DIR, "base-sandbox.yml")
# Resolved at call time by `base_patches()` so `--base-llm` / env overrides apply.
_BASE_LLM = BASE_LLM

# The dsh launcher. Overridable via DSH_BIN (default: on PATH).
DSH = os.environ.get("DSH_BIN") or "dsh"
# Captured at import, BEFORE dsh_run overrides DSH_HOME: the real home is where the
# user's credentials live, and an isolated home has none of its own.
AMBIENT_DSH_HOME = os.environ.get("DSH_HOME") or os.path.expanduser("~/.dsh")

# An arm is one overlay file. `expect` is what `--dump-config` must show. The row id
# for the Core Attention plugin is `core-attention-compaction` (see
# packages/adapter-dsh/cordis.patch.yml).
ARMS = [
    {
        "name": "A-basic",
        "patch": os.path.join(ARMS_DIR, "A-basic.yml"),
        "desc": "shipped compaction-basic (the opponent)",
        "expect": {"compaction-basic": {"present": True, "disabled": False}, "core-attention-compaction": {"present": False}},
    },
    {
        "name": "B-core-attention",
        "patch": os.path.join(ARMS_DIR, "B-core-attention.yml"),
        "desc": "Core Attention, 90K fusion preset",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "B-core-attention-tight",
        "patch": os.path.join(ARMS_DIR, "B-core-attention-tight.yml"),
        "desc": "Core Attention, tight-window ablation (work: 32768) — pipeline validation only",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "B-core-attention-256k",
        "patch": os.path.join(ARMS_DIR, "B-core-attention-256k.yml"),
        "desc": "Core Attention, 256K large-window ablation (work: 229376, cap: 262144)",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "B-core-attention-512k",
        "patch": os.path.join(ARMS_DIR, "B-core-attention-512k.yml"),
        "desc": "Core Attention, 512K large-window ablation (work: 458752, cap: 516096)",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "B-core-attention-ultra",
        "patch": os.path.join(ARMS_DIR, "B-core-attention-ultra.yml"),
        "desc": "Core Attention v0.3.0, ultra preset (no window overrides; auto-clamps to model window)",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "B-core-attention-ultra-hybrid",
        "patch": os.path.join(ARMS_DIR, "B-core-attention-ultra-hybrid.yml"),
        "desc": "Core Attention v0.3.0, ultra preset + hybrid BM25/embedding recall",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": True, "disabled": False}},
    },
    {
        "name": "C-none",
        "patch": os.path.join(ARMS_DIR, "C-none.yml"),
        "desc": "no compaction (ceiling probe, NOT a control)",
        "expect": {"compaction-basic": {"present": True, "disabled": True}, "core-attention-compaction": {"present": False}},
    },
    {
        "name": "D-live-compact",
        "patch": os.path.join(ARMS_DIR, "D-live-compact.yml"),
        "desc": "community dsh-live-compact comparator (optional third-party plugin)",
        "expect": {"compaction-spine": {"present": True, "disabled": False}},
    },
]


def _is_local_template(arm_name: str) -> bool:
    """Whether an arm may be skipped during --verify because it is optional/template."""
    return arm_name == "D-live-compact" and os.environ.get("CORE_ATTENTION_CHECK_TEMPLATE_ARM") != "1"


def resolve_plugin(plugin_path: str | None = None) -> str:
    """Resolve the plugin package to install: explicit path/env, sibling, or npm name."""
    if plugin_path:
        return plugin_path
    env = os.environ.get(PLUGIN_ENV)
    if env:
        return env
    if os.path.isdir(_DEFAULT_LOCAL_PLUGIN):
        return _DEFAULT_LOCAL_PLUGIN
    return PLUGIN_NAME


def dsh_run(args, home, timeout=180, extra_env=None, cwd=None):
    """Invoke the dsh launcher with an isolated DSH_HOME."""
    env = dict(os.environ)
    env["DSH_HOME"] = home
    # A profile-scoped session must not inherit the development profile's identity.
    env.pop("DSH_PROFILE", None)
    env.pop("DSH_PROFILE_DIR", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([DSH] + args, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)


def provision_credentials(home):
    """Symlink the real home's credential file into the isolated home.

    An isolated DSH_HOME has no credentials of its own, so a live run dies with
    MISSING_CREDENTIAL before the first model call. A SYMLINK is used rather than a copy
    so the secret is never duplicated into a temp directory, stays in sync, and can be
    revoked by deleting one link.

    Never implicit: the caller must pass --provision-credentials (or accept the
    default for --verify), so that reading the user's credential path is always a
    deliberate, visible act. Contents are never read or printed.
    """
    source = os.path.join(AMBIENT_DSH_HOME, ".credentials.yaml")
    target = os.path.join(home, ".credentials.yaml")
    if not os.path.exists(source):
        raise SystemExit(f"no credential file at {source}; pass --no-credentials to run without them")
    os.makedirs(home, exist_ok=True)
    if os.path.islink(target) or os.path.exists(target):
        print(f"  credentials: already provisioned ({target})")
        return
    os.symlink(source, target)
    print(f"  credentials: symlinked {source} -> {target} (contents never read)")


def _deselect_bundle(profile_dir, package):
    """Keep the plugin as a dependency, drop it from `dsh.profile.bundles`.

    `dsh plugin add` both installs the package AND selects it as a bundle, so the
    plugin's own `cordis.patch.yml` then applies to EVERY arm — including the control.
    Left in place, arm A is silently "shipped default + the plugin's own patch" and the
    treatment lives in two places at once, which invalidates the comparison.

    The dependency must stay: arm B's overlay `insert` row names the package, and the
    name only resolves because the package is in the profile's dependency closure.
    This is verified, not assumed — `--verify` asserts the control shows
    `compaction-basic` ENABLED and no Core Attention row, which is exactly the check
    that caught this in earlier runs.
    """
    manifest = os.path.join(profile_dir, "package.json")
    with open(manifest, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    bundles = ((data.get("dsh") or {}).get("profile") or {}).get("bundles") or []
    if package in bundles:
        bundles = [name for name in bundles if name != package]
        data["dsh"]["profile"]["bundles"] = bundles
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        print(f"  deselect: removed {package} from dsh.profile.bundles (dependency kept)")


def setup(home, profile, refresh=False, credentials=True, plugin=None):
    """Create an isolated profile from the headless template and install the plugin.

    The plugin is installed into EVERY arm so the dependency set is identical across
    arms; only the overlay row differs. Without this, arm B would differ from A in two
    ways at once and the comparison would be confounded.
    """
    plugin = plugin or resolve_plugin()
    profile_dir = os.path.join(home, "profiles", profile)
    if refresh and os.path.isdir(home):
        shutil.rmtree(home)
    if credentials:
        provision_credentials(home)
    if not os.path.isdir(profile_dir):
        os.makedirs(os.path.dirname(profile_dir), exist_ok=True)
        result = dsh_run([profile, "--from-default-profile", "headless", "--dump-config"], home)
        if not os.path.isdir(profile_dir):
            raise SystemExit(f"profile creation failed:\n{result.stdout[-800:]}\n{result.stderr[-800:]}")
    # Local link or npm package only: no model call.
    result = dsh_run(["plugin", "--profile", profile, "add", plugin], home)
    # Assert on the resulting manifest, not on pnpm's stdout: when the package is already
    # present pnpm prints only "Already up to date" and never names it, so scraping the
    # output reports a false failure on every run after the first.
    with open(os.path.join(profile_dir, "package.json"), "r", encoding="utf-8") as handle:
        dependencies = json.load(handle).get("dependencies") or {}
    if PLUGIN_NAME not in dependencies:
        raise SystemExit(f"plugin install failed ({PLUGIN_NAME}):\n{result.stdout[-800:]}\n{result.stderr[-800:]}")
    _deselect_bundle(profile_dir, PLUGIN_NAME)
    # Also deselect optional comparator bundle if installed in the same profile so
    # control/treatment arms are never contaminated by its bundle patch.
    _deselect_bundle(profile_dir, "dsh-live-compact")
    return profile_dir


def _require_base_llm():
    for path in (_BASE_LLM, BASE_SANDBOX):
        if not os.path.exists(path):
            hint = ""
            if path == _BASE_LLM:
                hint = " (copy eval/arms/base-llm.example.yml to eval/arms/base-llm.local.yml or pass --base-llm)"
            raise SystemExit(f"base overlay missing: {path}{hint}")


def compose(home, profile, arm):
    """Return the composed profile tree for one arm, or raise with the real error."""
    _require_base_llm()
    args = ["--profile", profile]
    for patch in (_BASE_LLM, BASE_SANDBOX):
        args += ["--patch", patch]
    args += ["--patch", arm["patch"], "--dump-config"]
    result = dsh_run(args, home)
    if result.returncode != 0:
        raise SystemExit(f"[{arm['name']}] dump-config failed:\n{result.stderr[-1200:]}")
    return result.stdout


def _config_value(tree: str, row_id: str, key: str):
    """Return the scalar configured at `row_id` for `key`, or None.

    Deliberately shallow: it reads the composed YAML text for the row's own `config:`
    block. A nested key would need a real YAML parse, so this covers only the flat
    rows `--verify` asserts.
    """
    lines = tree.split("\n")
    for index, line in enumerate(lines):
        if re.match(rf"^\s*-\s*id:\s*{re.escape(row_id)}\s*$", line):
            for follow in lines[index + 1 : index + 12]:
                if re.match(r"^\s*-\s*id:", follow):
                    break
                match = re.match(rf"^\s*{re.escape(key)}:\s*(\S+)\s*$", follow)
                if match:
                    return match.group(1)
            return None
    return None


def _entry_state(tree: str, row_id: str):
    """Find `- id: <row_id>` and whether `disabled: true` follows before the next row."""
    lines = tree.split("\n")
    for index, line in enumerate(lines):
        if re.match(rf"^\s*-\s*id:\s*{re.escape(row_id)}\s*$", line):
            for follow in lines[index + 1 : index + 6]:
                if re.match(r"^\s*-\s*id:", follow):
                    break
                if re.match(r"^\s*disabled:\s*true\s*$", follow):
                    return {"present": True, "disabled": True}
            return {"present": True, "disabled": False}
    return {"present": False, "disabled": False}


def verify(home, profile, refresh=False, credentials=True, plugin=None, arms=None, base_llm=None):
    """Compose every arm and assert the expected rows. No model calls, no cost."""
    global _BASE_LLM
    if base_llm:
        _BASE_LLM = os.path.abspath(base_llm)
    selected = [a for a in ARMS if not arms or a["name"] in arms]
    unknown = set(arms or []) - {a["name"] for a in selected}
    if unknown:
        raise SystemExit(f"unknown arm(s): {sorted(unknown)}; known: {[a['name'] for a in ARMS]}")
    setup(home, profile, refresh=refresh, credentials=credentials, plugin=plugin)
    failures = []
    for arm in selected:
        if _is_local_template(arm["name"]):
            print(f"[SKIP] {arm['name']:<22} {arm['desc']} (template arm; pass --arms {arm['name']} or set CORE_ATTENTION_CHECK_TEMPLATE_ARM=1)")
            continue
        tree = compose(home, profile, arm)
        problems = []
        for row_id, expected in arm["expect"].items():
            actual = _entry_state(tree, row_id)
            # Compare only the keys the arm asserts: an absent row legitimately has no
            # `disabled` notion, so requiring the full dict to match would report a
            # failure for a correct composition.
            wrong = {key: (want, actual.get(key)) for key, want in expected.items() if actual.get(key) != want}
            if wrong:
                problems.append(f"{row_id}: " + ", ".join(f"{key} expected {want} got {got}" for key, (want, got) in wrong.items()))
        # The shared base layer must be composed into EVERY arm, and its effect must be
        # the two rows that make a shell runnable in a headless run. A base overlay that
        # silently failed to compose would look exactly like a working one here -- which
        # is why this is asserted rather than assumed, and why the runtime claim still
        # needs a produced session without `no sandbox backend is usable`.
        mode = _config_value(tree, "sandbox-policy", "mode")
        policy = _config_value(tree, "approval", "policy")
        if mode != "danger-full-access":
            problems.append(f"sandbox-policy.mode expected danger-full-access got {mode!r} (base-sandbox.yml not composed?)")
        if policy != "never":
            problems.append(f"approval.policy expected never got {policy!r} (base-sandbox.yml not composed?)")
        status = "OK  " if not problems else "FAIL"
        print(f"[{status}] {arm['name']:<22} {arm['desc']}")
        for problem in problems:
            print(f"         {problem}")
            failures.append((arm["name"], problem))
    print()
    if failures:
        print(f"verify: {len(failures)} problem(s)")
        return 1
    print("verify: all arms compose as intended (0 model calls, $0)")
    return 0


def newest_session(home):
    """Locate the most recently modified session log under an isolated DSH_HOME."""
    sessions = os.path.join(home, "sessions")
    best, best_mtime = None, -1.0
    for dirpath, _dirnames, filenames in os.walk(sessions):
        for name in filenames:
            if ".jsonl" in name:
                path = os.path.join(dirpath, name)
                mtime = os.path.getmtime(path)
                if mtime > best_mtime:
                    best, best_mtime = path, mtime
    return best


def _ground_truth_benchmark(path):
    """Return the `benchmark` tag from a generated `ground_truth.json`, or None."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle).get("benchmark")
    except Exception:
        return None


def collect(home, arm_name, task_name, seed, *, workspace=None, eval_assets=None,
            ledger_path=None, elapsed_s=None, exit_code=None, run_nonce=None):
    """Analyze the session a live run produced and store its metrics."""
    log = newest_session(home)
    if not log:
        print(f"[{arm_name}] no session log found; nothing collected", file=sys.stderr)
        return None
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from dsh_session_metrics import summarize  # local module, same directory

    metrics = summarize(os.path.dirname(log))
    recall = metrics.get("recall") or {}
    if recall.get("loop_suspected"):
        print(
            f"[{arm_name}] WARNING: recall injection loop suspected: "
            f"{recall.get('auto_injected_blocks')} blocks, nested={recall.get('nested_blocks')}, "
            f"expected<={recall.get('expected_max_blocks')}",
            file=sys.stderr,
        )
    metrics["arm"] = arm_name
    metrics["task"] = task_name
    metrics["seed"] = seed
    if run_nonce is not None:
        metrics["run_nonce"] = run_nonce
    if elapsed_s is not None:
        metrics["wall_s"] = round(elapsed_s, 2)
    if exit_code is not None:
        metrics["exit_code"] = exit_code

    if ledger_path and os.path.isfile(ledger_path):
        from ledger_metrics import summarize_ledger

        metrics["core_attention_ledger"] = summarize_ledger([ledger_path])

    if workspace and eval_assets and os.path.isdir(eval_assets):
        if os.path.isfile(os.path.join(eval_assets, "ground_truth.json")):
            benchmark = _ground_truth_benchmark(os.path.join(eval_assets, "ground_truth.json"))
            if benchmark == "continuous_evolution":
                from tasks.continuous_evolution import grade_evolution_workspace

                # The task prompt asks for `evolution_report.json` in the workspace root;
                # `eval_assets` holds the hidden `ground_truth.json` outside the workspace.
                metrics["evaluation"] = grade_evolution_workspace(eval_assets, workspace)
            else:
                from tasks.long_forensics import evaluate_forensics_workspace

                metrics["evaluation"] = evaluate_forensics_workspace(workspace, eval_assets)
        else:
            from tasks.evaluator import evaluate_workspace

            metrics["evaluation"] = evaluate_workspace(workspace, eval_assets)

    out_dir = os.path.join(RESULTS, arm_name)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{task_name}-{seed}.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=1, ensure_ascii=False)
    return out


def _prepare_workspace(template_dir, run_home):
    """Copy a fresh workspace from `template_dir`, excluding `eval_assets/`."""
    workspace = os.path.join(run_home, "workspace")
    if os.path.exists(workspace):
        shutil.rmtree(workspace)
    shutil.copytree(
        template_dir,
        workspace,
        ignore=shutil.ignore_patterns("eval_assets", "__pycache__", "*.pyc"),
    )
    return workspace


def live(home, profile, task_file, seeds, timeout, refresh=False, credentials=True, arms=None,
         plugin=None, base_llm=None, workspace_template=None, eval_assets=None, cache_bust=True):
    """Run one task per arm per seed. Costs real tokens — requires --confirm-cost."""
    global _BASE_LLM
    if base_llm:
        _BASE_LLM = os.path.abspath(base_llm)
    with open(task_file, "r", encoding="utf-8") as handle:
        prompt = handle.read().strip()
    task_name = os.path.splitext(os.path.basename(task_file))[0]
    setup(home, profile, refresh=refresh, credentials=credentials, plugin=plugin)
    selected = [a for a in ARMS if not arms or a["name"] in arms]
    unknown = set(arms or []) - {a["name"] for a in selected}
    if unknown:
        raise SystemExit(f"unknown arm(s): {sorted(unknown)}; known: {[a['name'] for a in ARMS]}")
    _require_base_llm()
    if workspace_template and not os.path.isdir(workspace_template):
        raise SystemExit(f"workspace template does not exist: {workspace_template}")
    if eval_assets is None and workspace_template:
        candidate = os.path.join(workspace_template, "eval_assets")
        if os.path.isdir(candidate):
            eval_assets = candidate
    for seed in seeds:
        for arm in selected:
            run_home = os.path.join(home, f"run-{arm['name']}-{task_name}-{seed}")
            if os.path.isdir(run_home):
                shutil.rmtree(run_home)
            os.makedirs(run_home, exist_ok=True)
            # Symlink (do NOT copytree) the prepared profiles directory so pnpm's
            # depth-sensitive relative symlinks inside `node_modules/` stay valid
            # while each run still gets its own isolated `sessions/`, `storages/`,
            # and `workspace/` under `run_home`.
            profiles_dst = os.path.join(run_home, "profiles")
            if not os.path.exists(profiles_dst):
                os.symlink(os.path.realpath(os.path.join(home, "profiles")), profiles_dst)
            cred_src = os.path.join(home, ".credentials.yaml")
            cred_dst = os.path.join(run_home, ".credentials.yaml")
            if os.path.exists(cred_src) and not os.path.exists(cred_dst):
                os.symlink(os.path.realpath(cred_src), cred_dst)
            workspace = _prepare_workspace(workspace_template, run_home) if workspace_template else None
            extra_env = {}
            ledger_path = None
            if arm["name"].startswith("B-"):
                ledger_path = os.path.join(run_home, "core-attention-ledger.jsonl")
                extra_env["CORE_ATTENTION_LEDGER_PATH"] = ledger_path
            started = time.time()
            run_nonce = uuid.uuid4().hex[:12] if cache_bust else None
            effective_prompt = (
                f"[benchmark-run arm={arm['name']} task={task_name} seed={seed} nonce={run_nonce}]\n\n{prompt}"
                if run_nonce
                else prompt
            )
            print(f"[run] {arm['name']} seed={seed}" + (f" nonce={run_nonce}" if run_nonce else "") + " …", flush=True)
            run_args = ["--profile", profile]
            for patch in (_BASE_LLM, BASE_SANDBOX):
                run_args += ["--patch", patch]
            run_args += ["--patch", arm["patch"], effective_prompt]
            try:
                result = dsh_run(run_args, run_home, timeout=timeout, extra_env=extra_env or None, cwd=workspace)
                exit_code = result.returncode
                stderr_text = result.stderr or ""
                if "failed to import" in stderr_text:
                    print(f"      [WARN] plugin import failure detected in stderr!", flush=True)
                tail = (stderr_text or result.stdout).strip().split("\n")[-3:]
            except subprocess.TimeoutExpired:
                exit_code = 124
                tail = [f"TIMEOUT after {timeout}s"]
            elapsed = time.time() - started
            out = collect(
                run_home, arm["name"], task_name, seed,
                workspace=workspace, eval_assets=eval_assets,
                ledger_path=ledger_path, elapsed_s=elapsed, exit_code=exit_code,
                run_nonce=run_nonce,
            )
            score_note = ""
            if out:
                with open(out, "r", encoding="utf-8") as handle:
                    saved = json.load(handle)
                ev = saved.get("evaluation")
                if ev:
                    score_note = f" score={ev.get('score')} ({ev.get('tests_passed')}/{ev.get('tests_total')})"
            print(
                f"      exit={exit_code} in {elapsed:.0f}s{score_note} -> {out or 'no metrics'}",
                flush=True,
            )
            if exit_code != 0:
                print("      " + " | ".join(tail), flush=True)
    return 0


def _quantiles(values):
    if not values:
        return "-"
    ordered = sorted(values)

    def pick(frac):
        return ordered[min(len(ordered) - 1, int(frac * len(ordered)))]

    return f"min {ordered[0]:,}  p50 {pick(0.5):,}  max {ordered[-1]:,}"


def report(results_dir=None):
    """Paired comparison across arms: quantiles, never bare means.

    Compaction failures are an ASYMMETRIC tail — a steady average can conceal one run
    that lost the plot — so min/p50/max and per-run rows are printed alongside totals.
    """
    results_dir = results_dir or RESULTS
    if not os.path.isdir(results_dir):
        print("no results yet; run with --live --confirm-cost")
        return 1
    rows = []
    for arm_dir in sorted(os.listdir(results_dir)):
        full = os.path.join(results_dir, arm_dir)
        if not os.path.isdir(full):
            continue
        for name in sorted(os.listdir(full)):
            if name.endswith(".json"):
                with open(os.path.join(full, name), encoding="utf-8") as handle:
                    rows.append(json.load(handle))
    if not rows:
        print("no result files")
        return 1

    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)

    header = f"{'arm':<22} {'runs':>4} {'score':>12} {'input':>26} {'cacheRead':>26} {'cacheHit':>9} {'compactions':>12} {'compactCost':>12}"
    print(header)
    print("-" * len(header))
    for arm, arm_rows in sorted(by_arm.items()):
        inputs = [r["tokens"]["input"] for r in arm_rows]
        caches = [r["tokens"]["cacheRead"] for r in arm_rows]
        hits = [r["cache_hit_ratio"] for r in arm_rows if r["cache_hit_ratio"] is not None]
        comps = [r["compaction"]["count"] for r in arm_rows]
        cost = [r["compaction"]["llm_calls"] for r in arm_rows]
        scores = [r["evaluation"]["score"] for r in arm_rows if isinstance(r.get("evaluation"), dict) and r["evaluation"].get("score") is not None]
        mean_hit = f"{sum(hits) / len(hits):.3f}" if hits else "-"
        score_str = f"{sum(scores) / len(scores):.3f}" if scores else "-"
        print(
            f"{arm:<22} {len(arm_rows):>4} {score_str:>12} {_quantiles(inputs):>26} {_quantiles(caches):>26} "
            f"{mean_hit:>9} {sum(comps):>12} {sum(cost):>12}"
        )
    print()
    print("Read this as a paired comparison: A-basic is the opponent, B-core-attention is")
    print("the treatment, C-none is a ceiling probe (never a win), and a compaction cost that")
    print("rivals the session's own input is a self-defeating policy.")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="compose every arm and assert its rows (free)")
    parser.add_argument("--live", action="store_true", help="actually run the task (costs tokens)")
    parser.add_argument("--confirm-cost", action="store_true", help="required with --live")
    parser.add_argument("--report", action="store_true", help="print the paired comparison")
    parser.add_argument("--results-dir", default=None, help="directory of per-arm result JSONs for --report")
    parser.add_argument("--dsh-home", default="/tmp/dsh-ab", help="isolated DSH_HOME (never the dev profile)")
    parser.add_argument("--profile", default="ab", help="profile name inside that DSH_HOME")
    parser.add_argument("--plugin-path", default=None,
                        help=f"plugin package to install (default: ${PLUGIN_ENV}, sibling adapter-dsh, or {PLUGIN_NAME})")
    parser.add_argument("--base-llm", default=None,
                        help="base LLM overlay selecting the model route (default: eval/arms/base-llm.local.yml)")
    parser.add_argument("--task-file", help="file containing the task prompt")
    parser.add_argument("--workspace-template", default=None,
                        help="directory copied fresh per (arm, seed) as cwd (eval_assets/ excluded)")
    parser.add_argument("--eval-assets", default=None,
                        help="eval_assets directory for automatic tasks.evaluator grading")
    parser.add_argument("--seeds", type=int, nargs="*", default=[1])
    parser.add_argument("--arms", nargs="*", help="run only these arms (names as in ARMS), default: all")
    parser.add_argument("--timeout", type=int, default=1800, help="per-run timeout in seconds")
    parser.add_argument("--refresh", action="store_true", help="rebuild the isolated DSH_HOME first")
    parser.add_argument(
        "--no-cache-bust",
        dest="cache_bust",
        action="store_false",
        help="do not prepend a unique per-run nonce to the prompt (enabled by default to prevent cross-run KV prefix reuse)",
    )
    parser.add_argument(
        "--no-credentials",
        dest="credentials",
        action="store_false",
        help="do not symlink the real credential file into the isolated home (arms only compose, no run)",
    )
    args = parser.parse_args(argv)

    global _BASE_LLM
    if args.base_llm:
        _BASE_LLM = os.path.abspath(args.base_llm)
    plugin = resolve_plugin(args.plugin_path)

    if args.report:
        return report(args.results_dir)
    if args.verify:
        return verify(args.dsh_home, args.profile, refresh=args.refresh, credentials=args.credentials,
                      plugin=plugin, arms=args.arms, base_llm=args.base_llm)
    if args.live:
        if not args.task_file:
            parser.error("--live requires --task-file")
        if not args.confirm_cost:
            parser.error("--live spends real tokens; re-run with --confirm-cost once you accept the cost")
        return live(args.dsh_home, args.profile, args.task_file, args.seeds, args.timeout,
                    refresh=args.refresh, credentials=args.credentials, arms=args.arms,
                    plugin=plugin, base_llm=args.base_llm,
                    workspace_template=args.workspace_template, eval_assets=args.eval_assets,
                    cache_bust=args.cache_bust)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
