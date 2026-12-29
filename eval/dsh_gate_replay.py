#!/usr/bin/env python3
"""Hypothetical gate replay: run the Core Attention window policy over a RECORDED session.

Why this exists. Synthetic fixtures cannot reliably exercise the default budget: an
agent that scripts its work (grepping, summing, writing files) can keep module bodies
out of the model's context, so the managed window stays far below any real budget. No
fixture volume fixes that, because occupancy is a property of agent strategy, not
fixture size.

But real sessions already record the quantity the policy acts on, as measured by the
provider: each request's prompt size (`inputTokens + cacheReadTokens`, a verified
identity with `totalTokens`). So Core Attention's own `shouldCompact(accounted, plan)`
gate can be replayed over a REAL trajectory offline, at zero model cost, repeatably,
and without being defeated by an agent's scripting.

What this does claim:
  - the request indices where the recorded prompt crossed each cap
  - how many times the gate would have opened, and how the growth floor / saturation /
    cooldown / turn-budget gates would have paced transitions
  - the hypothetical shadowed size per transition (the window minus what the plan retains)

What this does NOT claim (stated here because the whole value of the tool is that it does
not overstate):
  - it does not reconstruct the plugin's *accounted surface* (the plugin prices the session
    surface, which is smaller than the whole prompt; the prompt also carries the fixed
    request overhead, the system prompt and tool schemas). Feeding the whole prompt in
    therefore makes the gate fire EARLIER than it would in reality — a conservative bias,
    and the direction of the bias is stated rather than hidden.
  - it does not know what a summarizer would have produced, so transition *cost* is not
    modelled — only shadowed size. A cost-ratio question needs a real run.
  - it does not know tool-pairing balance, so every transition is hypothetical: real
    transitions can only commit at a balanced boundary.

Usage:
    python3 eval/dsh_gate_replay.py <session-dir> [more...] [--caps 172032,90112,...]
                                     [--plan-json '{"work":65536,...}']
    python3 eval/dsh_gate_replay.py --selftest

With `--selftest`, asserts exact gate behaviour on synthetic trajectories.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ZSTD = "zstd"

# Default caps to sweep: the classic default plan total, the Core Attention fusion
# preset total (90,112 = 8K core + 8K heavy + 8K mid + 64K work), the tight fixture
# budget, and the classic default total for reference.
DEFAULT_CAPS = (172032, 106496, 90112, 65536, 24576)

# The plugin's defaultPlan() (packages/core/src/pyramid.ts), mirrored here so the
# replay uses the same numbers the plugin resolves. If defaultPlan changes, this must
# be updated — a mismatch would silently replay a different policy than the one shipped.
DEFAULT_PLAN = {
    "coreMemory": 8192,
    "heavy": 65536,
    "mid": 32768,
    "light": 0,
    "work": 65536,
    "triggerRatio": 1,
    "maxTransitionsPerCall": 4,
    "auto": True,
    "lightLogFraction": 0.5,
    "lightLocalCapTokens": 8192,
    "localShrinkRatio": 0.85,
    "growthFloorTokens": 8192,
    "minStepsBetweenTransitions": 2,
    "maxTransitionsPerTurn": 6,
    "minShrinkRatio": 0.1,
}

# The Core Attention fusion preset window (the 90K configuration): 8K core + 8K heavy
# + 8K mid + 0 light + 64K verbatim work. Named here so the output makes the cap math
# self-documenting; `--plan-json` can still override any key.
FUSION_PRESET_WINDOW = {
    "coreMemory": 8192,
    "heavy": 8192,
    "mid": 8192,
    "light": 0,
    "work": 65536,
}


def _log_path(target: str) -> str:
    if os.path.isdir(target):
        for name in sorted(os.listdir(target)):
            if name.endswith(".jsonl.zstd") or name.endswith(".jsonl"):
                return os.path.join(target, name)
        raise SystemExit(f"no session log found in {target}")
    return target


def load_events(target: str) -> list:
    path = _log_path(target)
    if path.endswith(".zstd"):
        # Session directories are named after the workspace path and may begin with
        # "--", which zstd would parse as options without this prefix.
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
            continue
    return events


def _prompt_series(events: list) -> list:
    """The per-request prompt size, from the verified identity
    totalTokens = inputTokens + cacheReadTokens + outputTokens."""
    series = []
    for event in events:
        if event.get("type") != "assistant/message":
            continue
        usage = (event.get("data") or {}).get("usage") or {}
        prompt = (usage.get("inputTokens") or 0) + (usage.get("cacheReadTokens") or 0)
        if prompt:
            series.append(prompt)
    return series


def window_cap(plan: dict) -> int:
    """The managed window ceiling implied by a plan (Core Attention `windowCap`)."""
    return sum(plan[key] for key in ("coreMemory", "heavy", "mid", "light", "work"))


def replay(series: list, plan: dict, caps: list) -> dict:
    """Replay the Core Attention gate logic over a recorded prompt trajectory.

    Mirrors `SessionWindow.shouldCompact` (packages/core/src/session-window.ts) gate for
    gate, in the same order — `under-budget`, `no-growth`, `saturated`, `cooldown`,
    `turn-budget`, `ok` — so a disagreement between this and the plugin is a bug in one
    of them and can be found by diffing the two.
    """
    cap = window_cap(plan)
    floor = plan["growthFloorTokens"]
    min_shrink = plan["minShrinkRatio"]
    cooldown = plan["minStepsBetweenTransitions"]
    per_turn = plan["maxTransitionsPerTurn"]

    last_tokens = 0
    last_step = -10 ** 9
    step = 0
    saturated = False
    transitions_this_turn = 0
    transitions = []
    gate_counts = {"under-budget": 0, "no-growth": 0, "saturated": 0, "cooldown": 0, "turn-budget": 0, "ok": 0}
    crossings = {}
    for threshold in caps:
        crossed = [index for index, value in enumerate(series) if value > threshold]
        crossings[str(threshold)] = {
            "requests_over_cap": len(crossed),
            "first_request_over_cap": crossed[0] if crossed else None,
            "headroom": (max(series) - threshold) if series else None,
        }

    for index, tokens in enumerate(series):
        step += 1
        if tokens <= cap * plan["triggerRatio"]:
            gate_counts["under-budget"] += 1
            continue
        if tokens < last_tokens + floor:
            gate_counts["no-growth"] += 1
            continue
        if saturated:
            # The plugin clears saturation on the first call that observes real growth; the
            # call that clears it still declines. Mirror that exactly.
            gate_counts["saturated"] += 1
            saturated = False
            continue
        if step - last_step < cooldown:
            gate_counts["cooldown"] += 1
            continue
        if transitions_this_turn >= per_turn:
            gate_counts["turn-budget"] += 1
            continue

        gate_counts["ok"] += 1
        before = tokens
        # Hypothetical shadowed size: everything above the cap. The real policy prices the
        # shadowed span from the surface, not the prompt, so this is an upper bound.
        shadowed = tokens - cap
        transitions.append(
            {
                "request": index,
                "prompt_before": before,
                "hypothetical_shadowed": shadowed,
                "shrink_ratio_of_window": round(shadowed / before, 4) if before else None,
                "would_saturate": shadowed < min_shrink * before,
            }
        )
        transitions_this_turn += 1
        last_tokens = tokens
        last_step = step
        if shadowed < min_shrink * before:
            saturated = True

    return {
        "requests": len(series),
        "prompt_first": series[0] if series else None,
        "prompt_max": max(series) if series else None,
        "window_cap": cap,
        "crossings": crossings,
        "gate_counts": gate_counts,
        "hypothetical_transitions": transitions,
        "hypothetical_transition_count": len(transitions),
        "shape": "sawtooth" if len(transitions) else "monotone",
    }


def render(name: str, result: dict) -> str:
    lines = [f"== {name}", f"   requests {result['requests']}  prompt max {result['prompt_max']:,}  window cap {result['window_cap']:,}"]
    for threshold, info in sorted(result["crossings"].items(), key=lambda kv: int(kv[0])):
        first = info["first_request_over_cap"]
        lines.append(
            f"   cap {int(threshold):>7,}: over-cap requests {info['requests_over_cap']:>4}  "
            f"first at request {first if first is None else f'#{first}'}  headroom {info['headroom']:,}"
        )
    gates = result["gate_counts"]
    lines.append(
        "   gate counts: "
        + ", ".join(f"{key} {value}" for key, value in gates.items() if value)
    )
    lines.append(f"   hypothetical transitions: {result['hypothetical_transition_count']}  shape: {result['shape']}")
    for transition in result["hypothetical_transitions"][:10]:
        lines.append(
            f"     @request {transition['request']:>4}  prompt {transition['prompt_before']:>8,}  "
            f"shadowed ~{transition['hypothetical_shadowed']:>8,}  "
            f"shrink {transition['shrink_ratio_of_window']}  saturate={transition['would_saturate']}"
        )
    if len(result["hypothetical_transitions"]) > 10:
        lines.append(f"     … and {len(result['hypothetical_transitions']) - 10} more")
    return "\n".join(lines)


def selftest() -> int:
    """Exact gate behaviour on synthetic trajectories."""
    plan = dict(DEFAULT_PLAN)
    cap = window_cap(plan)
    failures = []

    def check(name, actual, want):
        if actual != want:
            failures.append((name, actual, want))
        print(f"  {'OK  ' if actual == want else 'FAIL'} {name}: got {actual!r}, want {want!r}")

    # 0. The default plan and the fusion preset both add up to the documented caps.
    check("default plan windowCap", cap, 172032)
    check("fusion preset windowCap", window_cap(FUSION_PRESET_WINDOW), 90112)
    check("default plan convergence knobs", (
        plan["growthFloorTokens"], plan["minStepsBetweenTransitions"],
        plan["maxTransitionsPerTurn"], plan["minShrinkRatio"],
    ), (8192, 2, 6, 0.1))

    # 1. Monotone climb crossing the cap: first transition at the crossing request, then
    #    paced by the growth floor (8192 tokens of growth needed between transitions).
    climb = [10_000]
    while climb[-1] < cap + 60_000:
        climb.append(climb[-1] + 1_742)
    result = replay(climb, plan, [cap])
    first = result["crossings"][str(cap)]["first_request_over_cap"]
    check("first crossing index", first, next(i for i, v in enumerate(climb) if v > cap))
    check("at least one transition", result["hypothetical_transition_count"] >= 1, True)
    check("first transition is at the crossing", result["hypothetical_transitions"][0]["request"], first)
    # The growth floor must space transitions: consecutive ones differ by >= floor of growth.
    gaps = [b["prompt_before"] - a["prompt_before"] for a, b in zip(result["hypothetical_transitions"], result["hypothetical_transitions"][1:])]
    check("transitions spaced by >= growthFloorTokens", all(gap >= plan["growthFloorTokens"] for gap in gaps), True)

    # 2. A trajectory that never crosses: no transitions, all under-budget.
    low = [10_000 + i * 100 for i in range(50)]
    result = replay(low, plan, [cap])
    check("never crosses -> 0 transitions", result["hypothetical_transition_count"], 0)
    check("never crosses -> all under-budget", result["gate_counts"]["under-budget"], len(low))
    check("never crosses -> shape monotone", result["shape"], "monotone")

    # 3. Saturation: a transition whose shadowed size is below minShrinkRatio of the window
    #    must set saturated, and the next call declines with 'saturated'.
    #    Build a climb where the cap is crossed by a hair, so shadowed is tiny relative to
    #    the window: prompt just over cap by 1 token -> shadowed 1 << 10% of window.
    hair = [cap - 5_000, cap + 1, cap + 1 + 9_999, cap + 1 + 9_999 + 9_999]
    result = replay(hair, plan, [cap])
    # Two transitions, not one: request 1 saturates (shadowed 1 token), request 2 declines
    # as saturated AND clears the flag, request 3 has real growth (19,998 >= floor) so the
    # plugin allows it again. That clearing semantics is in session-window.ts and is
    # deliberately mirrored here — asserting 1 would have hidden it.
    check("hair-crossing produced 2 transitions", len(result["hypothetical_transitions"]), 2)
    check("first transition would saturate", result["hypothetical_transitions"][0]["would_saturate"], True)
    check("subsequent call declined as saturated", result["gate_counts"]["saturated"], 1)
    check("second transition shadowed is larger", result["hypothetical_transitions"][1]["hypothetical_shadowed"], 192031 - cap)

    # 4. The fusion preset (90K) fires earlier: replaying the same monotone climb against
    #    the 90K window must produce at least as many transitions as the 172K default.
    fusion_plan = dict(plan)
    fusion_plan.update(FUSION_PRESET_WINDOW)
    fusion_result = replay(climb, fusion_plan, [window_cap(fusion_plan)])
    check("fusion preset fires at least as often", fusion_result["hypothetical_transition_count"] >= result["hypothetical_transition_count"], True)

    if failures:
        print(f"selftest: {len(failures)} mismatch(es)")
        return 1
    print("selftest: gate replay reproduces crossing indices, growth-floor pacing and saturation")
    return 0


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", help="session dirs or logs")
    parser.add_argument("--caps", help="comma-separated caps to sweep (default: 172032, 106496, 90112, 65536, 24576)")
    parser.add_argument("--plan-json", help="override the plan (JSON object of window keys)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    plan = dict(DEFAULT_PLAN)
    if args.plan_json:
        plan.update(json.loads(args.plan_json))
        # A plan that omits a tier key would silently change the cap, so require them all.
        missing = [key for key in ("coreMemory", "heavy", "mid", "light", "work") if key not in plan]
        if missing:
            parser.error(f"--plan-json must include all tier keys, missing: {missing}")
    caps = [int(c) for c in args.caps.split(",")] if args.caps else list(DEFAULT_CAPS)

    if not args.targets:
        parser.print_help()
        return 2
    for target in args.targets:
        series = _prompt_series(load_events(target))
        if not series:
            print(f"skip {target}: no assistant/message usage recorded")
            continue
        name = os.path.basename(os.path.dirname(_log_path(target))) if os.path.isdir(target) else os.path.basename(target)
        print(render(name, replay(series, plan, caps)))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
