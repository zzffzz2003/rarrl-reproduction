"""Turn C1 measurements into a calibration profile for the abstract task-decomposition environment.

Mapping (documented in the C1 notes):
  inspect  p0 = executor grounding error on the target object, spread over the mean number of
                inspection steps; fatal (a wrong object makes the task fail).
  pick     p0 = physical pickup failure with the right object; retryable.
  deliver  p0 = receptacle grounding error + physical placement failure; the grounding share is fatal.
  navigate p0 = failure to reach an interactable pose; retryable; same for clear and hard regions.
  eta(level) = pooled reduction of grounding errors by the level's configuration, divided by the
               typical u(s) = 0.85 and capped at 1. Failed calls keep the executor's choice, so their
               effect is already inside the measured accuracy.
  cost(level) = 10th-90th percentile of total tokens per decision, scaled so the level-1 mean is
                7.5 abstract units (the scale of the earlier versions); budgets stay 50-100 units.

    python build_profile.py --c1 ../c1_results --level1 plan_low --level2 plan_low_verify_low \
        --inspect-steps 1.97 --out ../c1_results/profile.json
"""

import argparse
import json
import statistics
from pathlib import Path


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokens(result):
    return sum(c["input_tokens"] + c["output_tokens"] for c in result["calls"])


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1", type=Path, required=True)
    parser.add_argument("--level1", required=True)
    parser.add_argument("--level2", required=True)
    parser.add_argument("--inspect-steps", type=float, default=1.97,
                        help="mean inspection steps per task in the abstract environment")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-physical", action="store_true",
                        help="drop reach and placement failures, which come from the scripted placement "
                             "routine rather than from decisions reasoning can change")
    args = parser.parse_args()
    decisions = read(args.c1 / "decisions.jsonl")
    episodes = [e for e in read(args.c1 / "episodes.jsonl") if not e.get("skipped")]
    pick = [d for d in decisions if d["kind"] == "pick"]
    place = [d for d in decisions if d["kind"] == "place"]

    def error(rows, config=None):
        if config is None:
            return 1 - statistics.mean(r["executor_correct"] for r in rows)
        return 1 - statistics.mean(r["configs"][config]["correct"] for r in rows)

    reached = [e for e in episodes if "reach_target" in e]
    nav_fail = 1 - statistics.mean(e["reach_target"] for e in reached)
    picked = [e for e in reached if e["reach_target"]]
    pick_fail = 1 - statistics.mean(e["picked"] for e in picked)
    placing = [e for e in episodes if e.get("reach_receptacle")]
    place_fail = 1 - statistics.mean(e["placed"] for e in placing) if placing else 0.0

    if args.exclude_physical:
        nav_fail, pick_fail, place_fail = 0.0, 0.0, 0.0
    g_pick, g_place = error(pick), error(place)
    deliver = 1 - (1 - g_place) * (1 - place_fail)
    grounding = g_pick + g_place
    eta = []
    for config in (args.level1, args.level2):
        reduced = error(pick, config) + error(place, config)
        reduction = 1 - reduced / grounding if grounding else 0.0
        eta.append(round(min(1.0, max(0.0, reduction / 0.85)), 3))
    costs = {c: [tokens(r["configs"][c]) for r in decisions] for c in (args.level1, args.level2)}
    unit = statistics.mean(costs[args.level1]) / 7.5
    ranges = [[0, 0]] + [[max(1, round(quantile(costs[c], .1) / unit)), max(1, round(quantile(costs[c], .9) / unit))]
                         for c in (args.level1, args.level2)]
    floor = 1e-3
    profile = {
        "note": (f"From C1 ({len(episodes)} hostable ALFRED tasks, {len(pick)} pick and {len(place)} place "
                 f"decisions); level 1 = {args.level1}, level 2 = {args.level2}; 1 abstract unit = "
                 f"{unit:.1f} tokens." + (" Physical reach/placement failures excluded." if args.exclude_physical else "")),
        "NAV_RISK": {"clear": [max(floor, round(nav_fail, 3)), 0.0], "hard": [max(floor, round(nav_fail, 3)), 0.0]},
        "TASK_RISK": {
            "inspect": [max(floor, round(g_pick / args.inspect_steps, 3)), 1.0],
            "pick": [max(floor, round(pick_fail, 3)), 0.0],
            "deliver": [max(floor, round(deliver, 3)), round(g_place / deliver, 3) if deliver else 0.0],
        },
        "LOCAL_UNCERTAINTY": {"navigate": [0.2, 0.2], "inspect": [1.0, 1.0], "pick": 1.0, "deliver": 1.0},
        "EFFECTIVENESS": [0.0, *eta],
        "COST_RANGES": ranges,
    }
    measured = {
        "executor_grounding_error": {"pick": g_pick, "place": g_place},
        "llm_grounding_error": {c: {"pick": error(pick, c), "place": error(place, c)}
                                for c in pick[0]["configs"]},
        "physical_failure_measured": {
            "reach_target": 1 - statistics.mean(e["reach_target"] for e in reached),
            "pickup": 1 - statistics.mean(e["picked"] for e in picked),
            "placement": 1 - statistics.mean(e["placed"] for e in placing) if placing else None},
        "physical_failure_used": {"reach_target": nav_fail, "pickup": pick_fail, "placement": place_fail},
        "tokens_per_decision": {c: {"mean": statistics.mean(v), "p10": quantile(v, .1), "p90": quantile(v, .9)}
                                for c, v in costs.items()},
        "tokens_per_unit": unit,
    }
    args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    (args.out.with_name("measured.json")).write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(profile, indent=2))
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
