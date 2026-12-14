"""Where does the DP reason, by initial budget and phase (tight profile)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import simulator
from simulator import Environment
from compare import load_test_scenarios
from oracle import oracle_policy, solve
from ppo import ActorCritic
run = Path(sys.argv[1]); task = "task_decomposition"
cfg = json.loads((run / "config.json").read_text(encoding="utf-8")); simulator.apply_profile(cfg["profile"])
tasks = load_test_scenarios(run / task / "test_scenarios.jsonl", task)
settings = json.loads((run / task / "baseline_settings.json").read_text(encoding="utf-8"))
model = ActorCritic.load(run / task / "ppo_weights.npz")
stat = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for s in tasks[:120]:
    table = solve(s, settings)[1]["dp_return"]
    for name, pol in (("dp", oracle_policy({s.seed: table})), ("ppo", None)):
        env = Environment([s], 0, observation="transfer" if name == "ppo" else "full")
        for rep in range(5):
            obs = env.reset(s, s.seed + 701_000_000 + rep * 50_000_000)
            while not env.done:
                lv = int(model.policy(obs[None], env.mask[None])[0][0].argmax()) if name == "ppo" else pol(env, obs, 0)
                band = "25-29" if s.initial_resource < 30 else "30-39" if s.initial_resource < 40 else "40-50"
                c = stat[(name, band)][env.phase_name]; c[0] += 1; c[1] += lv > 0
                env.step(lv)
                if not env.done: obs = env.observe()
for key in sorted(stat):
    print(key, {p: f"{r/n:.2f}" for p, (n, r) in stat[key].items()})
