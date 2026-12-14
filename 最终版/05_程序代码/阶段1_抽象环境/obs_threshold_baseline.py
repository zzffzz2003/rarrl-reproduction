"""Observable-only threshold rule: the fair rule baseline for the transfer scheduler.

The standard threshold rule reads u(s), which the transfer observation hides and a 3D deployment
does not have. This rule only uses the share of failures among the last HISTORY decisions,
requests plan-and-verify at or above the threshold, and steps down to what the budget covers.
The threshold is selected on validation scenarios (3 replays) by return, then tested with
20 replays per test scenario, the same protocol as train.py.

    python -B obs_threshold_baseline.py --output runs/transfer/obs_threshold.csv
"""

import argparse
import json
from pathlib import Path

import simulator
from simulator import HISTORY, TASKS, fallback, scenarios
from train import evaluate, summarize, write_csv

SETTINGS = (0.01, 0.25, 0.5, 0.75, 1.0)


def obs_threshold(setting):
    def select(env, obs, u):
        recent = env.history[-HISTORY:]
        rate = sum(not ok for _, ok in recent) / len(recent) if recent else 0
        return fallback(2 if rate >= setting else 0, env.remaining_resource, env.phase_name)
    return select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="calibration profile, as in train.py")
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    args = parser.parse_args()
    if args.profile:
        simulator.apply_profile(json.loads(args.profile.read_text(encoding="utf-8")))
    rows = []
    for task in (TASKS if args.task == "both" else (args.task,)):
        validation, test = scenarios(task, "validation"), scenarios(task, "test")
        tuned = [(summarize(evaluate(validation, obs_threshold(s), 1.0, replays=3)[0]), s)
                 for s in SETTINGS]
        best = max(tuned, key=lambda x: (x[0]["return"], x[0]["success"]))[1]
        metrics = summarize(evaluate(test, obs_threshold(best), 1.0, replays=20)[0])
        rows.append({"task": task, "policy": "threshold_observable", "setting": best, **metrics})
        print(f"{task}: threshold {best}, success {metrics['success']:.3f}, "
              f"think {metrics['think_steps']:.2f}, discounted {metrics['discounted_return']:+.3f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
