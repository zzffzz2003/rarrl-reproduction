"""Budget shock (paper Table III): halve the remaining budget once, mid-episode.

Uses already trained runs (no retraining): every policy is evaluated on the same test scenarios and
replays with and without the shock. The shock step is drawn uniformly from [first, last] per replay
from its own random stream, so outcome and cost draws are unchanged.

The DP reference solves the hard-budget problem without anticipating the shock; after the cut its
table is still optimal for the new remaining budget, since only one shock happens.

    python -B shock.py --run ../../01_程序运行结果/阶段1_抽象环境复现/主实验/w64-s100 ... --output ../runs/shock
"""

import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path

from train import evaluate, learned_policy, rule, summarize, write_csv, write_json

import numpy as np

from compare import load_test_scenarios
from oracle import oracle_policy, solve
from ppo import ActorCritic
import simulator
from simulator import TASKS

RULES = ("never", "always", "fixed", "threshold")
NAMES = {"never": "从不推理", "always": "每步推理（受预算）", "fixed": "固定间隔", "threshold": "不确定性阈值",
         "ppo": "PPO（贪心）", "dp_return": "DP·最优回报（不预知突降）"}
TASK_NAMES = {"task_decomposition": "任务分解", "structured_navigation": "结构化导航"}


def _dp_worker(job):
    scenario, settings, weight, replays, shock, profile = job
    simulator.apply_profile(profile)
    _, tables = solve(scenario, settings, weight)
    policy = oracle_policy({scenario.seed: tables["dp_return"]})
    return {mode: evaluate([scenario], policy, weight, replays=replays, shock=s)[0]
            for mode, s in (("plain", None), ("shock", shock))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, default=3)
    parser.add_argument("--last", type=int, default=7)
    parser.add_argument("--keep", type=float, default=.5)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    shock = (args.first, args.last, args.keep)
    configs = [json.loads((r / "config.json").read_text(encoding="utf-8")) for r in args.run]
    profile = configs[0].get("profile", {})
    replays = configs[0].get("test_replays", 20)
    weight = configs[0]["cost_weight"]
    simulator.apply_profile(profile)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, episodes = [], []
    for task in configs[0]["tasks"]:
        tasks = load_test_scenarios(args.run[0] / task / "test_scenarios.jsonl", task)
        settings = json.loads((args.run[0] / task / "baseline_settings.json").read_text(encoding="utf-8"))
        # Rules and DP do not depend on the PPO seed.
        shared = {name: {mode: evaluate(tasks, rule(name, settings.get(name)), weight, replays=replays,
                                        shock=s)[0]
                         for mode, s in (("plain", None), ("shock", shock))} for name in RULES}
        with Pool(args.workers) as pool:
            parts = pool.map(_dp_worker, [(s, settings, weight, replays, shock, profile) for s in tasks])
        shared["dp_return"] = {mode: sorted((r for p in parts for r in p[mode]),
                                            key=lambda r: (r["replay"], [s.seed for s in tasks].index(r["scenario_seed"])))
                               for mode in ("plain", "shock")}
        for name, by_mode in shared.items():
            for mode, eps in by_mode.items():
                rows.append({"task": task, "policy": name, "seed": "", "mode": mode, **summarize(eps)})
                episodes.extend({"task": task, "policy": name, "seed": "", "mode": mode, **e} for e in eps)
        for run, config in zip(args.run, configs):
            if json.dumps(config.get("profile", {}), sort_keys=True) != json.dumps(profile, sort_keys=True):
                raise ValueError("All runs must share the profile")
            model = ActorCritic.load(run / task / "ppo_weights.npz")
            obs, levels = config.get("observation", "full"), config.get("levels")
            for mode, s in (("plain", None), ("shock", shock)):
                eps = evaluate(tasks, learned_policy(model), weight, replays=replays, observation=obs,
                               levels=levels, shock=s)[0]
                rows.append({"task": task, "policy": "ppo", "seed": config["seed"], "mode": mode,
                             **summarize(eps)})
                episodes.extend({"task": task, "policy": "ppo", "seed": config["seed"], "mode": mode, **e}
                                for e in eps)
        print(f"{task}: done", flush=True)
    write_csv(args.output / "shock_metrics.csv", rows)
    write_csv(args.output / "shock_episodes.csv", episodes)
    write_json(args.output / "config.json", {"runs": [str(r) for r in args.run], "shock": shock,
                                             "replays": replays, "profile": profile})
    lines = [f"# 预算突降：第 {args.first}–{args.last} 步之间随机一步，剩余预算保留 {args.keep:.0%}", "",
             "每格为成功率；PPO 为 5 个种子的均值 ± 标准差。规则与 DP 和种子无关。", ""]
    for task in configs[0]["tasks"]:
        lines += [f"## {TASK_NAMES[task]}", "",
                  "| 策略 | 无突降 成功率 | 突降 成功率 | 下降（百分点） | 无突降 推理成本 | 突降 推理成本 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in (*RULES, "ppo", "dp_return"):
            def stat(mode, key):
                v = [r[key] for r in rows if r["task"] == task and r["policy"] == name and r["mode"] == mode]
                return float(np.mean(v)), float(np.std(v))
            (p, ps), (q, qs) = stat("plain", "success"), stat("shock", "success")
            d = [a["success"] - b["success"] for a, b in zip(
                [r for r in rows if r["task"] == task and r["policy"] == name and r["mode"] == "plain"],
                [r for r in rows if r["task"] == task and r["policy"] == name and r["mode"] == "shock"])]
            fmt = lambda m, s: f"{100 * m:.1f}%" + (f" ± {100 * s:.1f}" if name == "ppo" else "")
            lines.append(f"| {NAMES[name]} | {fmt(p, ps)} | {fmt(q, qs)} | {100 * np.mean(d):+.1f} | "
                         f"{stat('plain', 'reasoning_units')[0]:.1f} | {stat('shock', 'reasoning_units')[0]:.1f} |")
        lines.append("")
    text = "\n".join(lines)
    (args.output / "预算突降结果.md").write_text(text, encoding="utf-8")
    import sys
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
