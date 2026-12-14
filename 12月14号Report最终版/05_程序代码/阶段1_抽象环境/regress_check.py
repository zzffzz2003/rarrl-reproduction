"""Check that this version reproduces v5 test results exactly with the v5 weights (default profile)."""
import csv, json, sys
from pathlib import Path
from train import evaluate, learned_policy, rule, summarize
from compare import load_test_scenarios
from ppo import ActorCritic

run = Path(sys.argv[1])
for task in ("task_decomposition", "structured_navigation"):
    tasks = load_test_scenarios(run / task / "test_scenarios.jsonl", task)
    settings = json.loads((run / task / "baseline_settings.json").read_text(encoding="utf-8"))
    old = {r["policy"]: r for r in csv.DictReader(open(run / task / "test_metrics.csv", encoding="utf-8"))}
    model = ActorCritic.load(run / task / "ppo_weights.npz")
    for name, pol in (("ppo", learned_policy(model)), ("threshold", rule("threshold", settings["threshold"]))):
        new = summarize(evaluate(tasks, pol, 1.0, replays=20)[0])
        print(task, name, f"old {float(old[name]['success']):.4f} new {new['success']:.4f}",
              f"cost old {float(old[name]['reasoning_units']):.3f} new {new['reasoning_units']:.3f}")
