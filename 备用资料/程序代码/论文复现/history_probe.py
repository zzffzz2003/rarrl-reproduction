"""Does a trained policy react to the last outcome? P(reason) by phase after a success vs a failure."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import simulator
from simulator import Environment, PHASES
from compare import load_test_scenarios
from ppo import ActorCritic

run, task = Path(sys.argv[1]), sys.argv[2]
cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
simulator.apply_profile(cfg.get("profile", {}))
model = ActorCritic.load(run / task / "ppo_weights.npz")
tasks = load_test_scenarios(run / task / "test_scenarios.jsonl", task)
env = Environment(tasks, 0, observation=cfg.get("observation", "full"))
count = defaultdict(lambda: [0, 0])          # (phase, last, hard) -> [decisions, reasoned]
for rep in range(5):
    for s in tasks:
        obs = env.reset(s, s.seed + 701_000_000 + rep * 50_000_000)
        while not env.done:
            level = int(model.policy(obs[None], env.mask[None])[0][0].argmax())
            last = "start" if not env.history else ("fail" if not env.history[-1][1] else "ok")
            key = (env.phase_name, last, "hard" if env.decision.hard else "clear")
            count[key][0] += 1; count[key][1] += level > 0
            env.step(level)
            if not env.done:
                obs = env.observe()
for k in sorted(count):
    n, r = count[k]
    if n >= 30:
        print(f"{k[0]:9s} after {k[1]:5s} {k[2]:5s}: n={n:5d}  reason {r / n:.2f}")
